"""首次等待计时和后台结果写入。"""

import asyncio
import time
from collections.abc import Callable, Coroutine
from contextvars import ContextVar, copy_context
from datetime import datetime
from types import UnionType
from typing import Annotated, Any, TypeAliasType, Union, get_args, get_origin, get_type_hints
from uuid import uuid4

import anyio
from loguru import logger
from pydantic import Field

from ....config.settings import settings
from ....provider.schema import ToolCallRequest
from ....utils.file_io import LockedFile, ensure_path_async
from ....utils.helper import format_exception2llm
from ..postprocess import PostProcessRequest, ToolExecutionResult, YieldRequest
from ..wait_tool import RunningTask, StoredResult, YieldTime, result_dir, running_receipt, yield_default

DEFAULT_YIELD_SECONDS = yield_default(10)
_YIELD_DESCRIPTION = (
    f"Wait up to this many seconds (default {DEFAULT_YIELD_SECONDS}). Return a task_id if still running. "
    "Retrieve the result with wait_tool in this session. Does not change the execution timeout."
)


_first_response: ContextVar[tuple[ToolCallRequest, asyncio.Future[ToolExecutionResult]] | None] = ContextVar(
    "first_tool_response", default=None,
)


def validate_background_return(function: Callable) -> None:
    """包装前检查原工具的返回注解，避免将需要主循环分发的工具注册到后台。"""
    pending = [get_type_hints(function).get("return")]
    seen: set[TypeAliasType] = set()
    while pending:
        annotation = pending.pop()
        if isinstance(annotation, TypeAliasType):
            if annotation not in seen:
                seen.add(annotation)
                pending.append(annotation.__value__)
        elif get_origin(annotation) in (Union, UnionType):
            pending.extend(get_args(annotation))
        elif get_origin(annotation) is Annotated:
            pending.append(get_args(annotation)[0])
        elif isinstance(annotation, type) and issubclass(annotation, PostProcessRequest):
            raise ValueError(
                f"Tool '{function.__name__}' cannot use background=True with return type {annotation.__name__}"
            )


def start_tool_call(
    call: ToolCallRequest, execution: Coroutine[Any, Any, ToolExecutionResult],
) -> tuple[asyncio.Task[ToolExecutionResult], asyncio.Future[ToolExecutionResult]]:
    """仅在这次执行中允许包装器提前返回，同一个协程继续执行。"""
    response = asyncio.get_running_loop().create_future()
    context = copy_context()
    context.run(_first_response.set, (call, response))
    task = asyncio.create_task(execution, context=context)

    def completed(task: asyncio.Task[ToolExecutionResult]) -> None:
        if response.done():
            return
        if task.cancelled():
            response.cancel()
        elif (error := task.exception()) is not None:
            response.set_exception(error)
        else:
            response.set_result(task.result())

    task.add_done_callback(completed)
    return task, response


async def cancel_tool_calls(*tasks: asyncio.Task[ToolExecutionResult]) -> None:
    """调用方中断时，只取消尚未交给后台写入的调用。"""
    for task in tasks:
        task.cancel()
    with anyio.CancelScope(shield=True):
        await asyncio.gather(*tasks, return_exceptions=True)


def yield_after(seconds: int) -> None:
    """参数校验和确认通过后才开始计时。直接调用时等待原工具完成。"""
    first = _first_response.get()
    task = asyncio.current_task()
    if first is None or task is None:
        return
    _first_response.set(None)
    call, response = first
    loop = asyncio.get_running_loop()
    start = loop.time()
    started_at = datetime.now().astimezone()

    def elapsed() -> None:
        if not response.done() and not task.done():
            response.set_result(ToolExecutionResult(call, YieldRequest(task), True, loop.time() - start, started_at))

    timer = loop.call_later(seconds, elapsed)
    task.add_done_callback(lambda _: timer.cancel())


# asyncio 只弱引用任务，写入完成前持有强引用。
_pending_writes: set[asyncio.Task[None]] = set()


async def _save_result(file: LockedFile, task: asyncio.Task[ToolExecutionResult]) -> None:
    try:
        result = await task
        if isinstance(result.value, PostProcessRequest):
            raise TypeError(f"后台任务不允许返回 {type(result.value).__name__}")
        output = StoredResult(succeeded=result.succeeded, value=result.value)
    except asyncio.CancelledError:
        output = StoredResult(succeeded=False, value="Tool task was cancelled.")
    except Exception as exc:  # noqa: BLE001 - 任务异常也需要保留给后续查询
        logger.exception("Background tool failed")
        output = StoredResult(succeeded=False, value=format_exception2llm(exc))

    try:
        await file.write_text(output.model_dump_json())
    except (OSError, ValueError):
        logger.exception("Failed to save background tool result path={}", file.path)


async def save_background_task(
    user_id: str, session_id: str, task: asyncio.Task[ToolExecutionResult],
) -> str:
    """先落盘运行状态，再返回回执，工具结束后原子替换同一文件。"""
    try:
        directory = await ensure_path_async(result_dir(user_id, session_id))
        task_id = uuid4().hex
        file = LockedFile(directory / f"{task_id}.json")
        running = RunningTask(deadline=time.time() + settings.tool.max_tool_timeout)
        if not await file.create_text(running.model_dump_json()):
            raise FileExistsError("Background task ID collision")
    except asyncio.CancelledError:
        await cancel_tool_calls(task)
        raise
    write = asyncio.create_task(_save_result(file, task))
    _pending_writes.add(write)
    write.add_done_callback(_pending_writes.discard)
    return running_receipt(task_id)


def yield_tool_fields() -> dict:
    return {"yield_time_seconds": (YieldTime, Field(default=DEFAULT_YIELD_SECONDS, description=_YIELD_DESCRIPTION))}

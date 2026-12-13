import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import anyio
from loguru import logger

from ..exceptions import PathProtectionError
from ..provider.schema import ToolCallRequest, ToolFunc
from ..utils.file_io import LockedFile, ensure_path_async
from ..utils.helper import format_exception2llm, format_now
from .tools.helper import get_tool_model_cls
from .tools.interactions import ExecutionRequest, QuestionRequest
from .tools.wrappers.background import WaitToolArgs, YieldRequest

TOOL_RESULT_DIRECTORY = "tool-results"
# read_file 是持久化结果的恢复路径。将其豁免，以避免出现“工具结果 -> read_file -> 另一个持久化工具结果”的循环。
# read_skill 直接返回完整技能正文。
# activate_defer_mcp_tools 的结果包含后续请求使用的激活标签。
TOOL_RESULT_OFFLOAD_EXEMPT_TOOLS = frozenset({"read_file", "read_skill", "activate_defer_mcp_tools"})


@dataclass(frozen=True)
class ToolExecutionResult:
    """记录一次工具调用的结果、状态与耗时。"""

    call: ToolCallRequest
    value: Any
    succeeded: bool
    duration_seconds: float
    started_at: datetime


class ToolTasks:
    """一次 AgentLoop.run 独享的任务表，任务完成后保留结果直到模型取走。"""

    def __init__(self) -> None:
        self._tasks: dict[str, asyncio.Task[ToolExecutionResult]] = {}

    def start(self, task: asyncio.Task[ToolExecutionResult]) -> str:
        task_id = uuid4().hex
        self._tasks[task_id] = task
        return task_id

    async def wait(
        self, call: ToolCallRequest, task_id: str, yield_time_ms: int, started_at: datetime, start_time: float,
    ) -> ToolExecutionResult:
        def reply(value: Any, success: bool) -> ToolExecutionResult:
            return ToolExecutionResult(call, value, success, time.perf_counter() - start_time, started_at)

        task = self._tasks.get(task_id)
        if task is not None and not task.done() and yield_time_ms:
            # 超过本次等待窗口不取消底层工具，同一个任务可继续等待。
            await asyncio.wait({task}, timeout=yield_time_ms / 1000)
        if task is None or self._tasks.get(task_id) is not task:
            return reply("Unknown or already collected task_id for this turn.", False)
        if not task.done():
            return reply(json.dumps({
                "status": "running", "task_id": task_id,
                "message": "Call wait_tool with this task_id before finishing. Do not restart the tool.",
            }), True)

        # 从检查到取走之间不挂起，重复或并发等待只能取走一次。
        del self._tasks[task_id]
        if task.cancelled():
            return reply("Tool task was cancelled.", False)
        result = task.result()
        # 将原始结果绑定到当前等待调用，保留多模态内容且不重复截断。
        return reply(result.value, result.succeeded)

    async def close(self) -> None:
        tasks = list(self._tasks.values())
        self._tasks.clear()
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


class ToolExecutor:
    """解析并发执行模型请求的工具调用。"""

    def __init__(
        self,
        workspace: Path,
        max_result_chars: int,
        max_tool_timeout: float = 300.0,
    ) -> None:
        if max_result_chars < 1:
            raise ValueError("max_result_chars must be positive")
        if max_tool_timeout <= 0:
            raise ValueError("max_tool_timeout must be positive")
        self._workspace = workspace.resolve()
        self._max_result_chars = max_result_chars
        self._max_tool_timeout = max_tool_timeout

    async def _limit_text(self, tool_call: ToolCallRequest, text: str, max_chars: int) -> str:
        if len(text) <= max_chars:
            return text
        result_directory = self._workspace / TOOL_RESULT_DIRECTORY / format_now()
        await ensure_path_async(result_directory)
        result_path = result_directory / f"{tool_call.name}-{uuid4().hex[:12]}.txt"
        await LockedFile(result_path).write_text(text)
        saved_path = result_path.relative_to(self._workspace).as_posix()
        return (
            text[:max_chars] + f"\n\n... [tool result contains {len(text):,} characters; showing the first "
            f"{max_chars:,} characters]\nFull result saved to: {saved_path}"
        )

    async def execute_one(
        self,
        tool_call: ToolCallRequest,
        *,
        tool_call_funcs: dict[str, ToolFunc],
        not_interactive: bool = False,
        loop_count: int | None = None,
        session_metadata: dict[str, str] | None = None,
        user_id: str | None = None,
        sender_name: str | None = None,
        channel: str | None = None,
        session_id: str | None = None,
        tool_tasks: ToolTasks | None = None,
    ) -> ToolExecutionResult:
        """执行单个工具调用，并将异常转换为模型可读的结果。"""
        tool_call_func = tool_call_funcs.get(tool_call.name)

        async def invoke() -> Any:
            if tool_call_func is None:
                raise ValueError(f"Tool is not registered for this request: {tool_call.name}")
            value = await self._call_tool_function(
                tool_call_func,
                tool_call.arguments,
                session_metadata=session_metadata,
                user_id=user_id,
                sender_name=sender_name,
                channel=channel,
                session_id=session_id,
            )
            if not_interactive:
                if isinstance(value, ExecutionRequest):
                    raise PermissionError("非交互模式下无法获取用户确认，拒绝执行该工具。")
                if isinstance(value, QuestionRequest):
                    raise PermissionError("非交互模式下无法等待用户回答，请根据已有信息继续。")
            return value

        return await self._run_tool_call(tool_call, invoke, loop_count=loop_count, tool_tasks=tool_tasks)

    async def execute_function(
        self,
        tool_call: ToolCallRequest,
        execution_function: Callable[..., Awaitable[Any]],
        arguments: dict[str, Any],
        *,
        loop_count: int | None = None,
        session_metadata: dict[str, str] | None = None,
        user_id: str | None = None,
        sender_name: str | None = None,
        channel: str,
        session_id: str | None = None,
        tool_tasks: ToolTasks | None = None,
    ) -> ToolExecutionResult:
        """执行指定的工具函数，共用参数注入、超时和错误处理。

        用于用户确认后的执行。
        """

        async def invoke() -> Any:
            return await self._call_tool_function(
                execution_function,
                arguments,
                session_metadata=session_metadata,
                user_id=user_id,
                sender_name=sender_name,
                channel=channel,
                session_id=session_id,
            )

        return await self._run_tool_call(tool_call, invoke, loop_count=loop_count, tool_tasks=tool_tasks)

    async def _call_tool_function(
        self,
        tool_call_func: Callable[..., Awaitable[Any]],
        arguments: dict[str, Any],
        *,
        session_metadata: dict[str, str] | None = None,
        user_id: str | None = None,
        sender_name: str | None = None,
        channel: str | None,
        session_id: str | None = None,
    ) -> Any:
        """按工具声明组装运行时上下文并调用工具函数。"""
        model_info = get_tool_model_cls(tool_call_func)
        kwargs = {}
        if model_info.has_session_metadata:
            kwargs["session_metadata"] = session_metadata
        if model_info.has_user_id:
            kwargs["user_id"] = user_id
        if model_info.has_sender_name:
            kwargs["sender_name"] = sender_name
        if model_info.has_channel:
            kwargs["channel"] = channel
        if model_info.has_session_id:
            kwargs["session_id"] = session_id
        if not model_info.has_pydantic_param:
            return await tool_call_func(**kwargs)
        return await tool_call_func(model_info.model_cls(**arguments), **kwargs)

    async def _run_tool_call(
        self,
        tool_call: ToolCallRequest,
        invoke: Callable[[], Awaitable[Any]],
        *,
        loop_count: int | None = None,
        tool_tasks: ToolTasks | None = None,
        deadline: float | None = None,
    ) -> ToolExecutionResult:
        """在超时保护内执行 invoke，并将异常转换为模型可读的结果。"""
        start_time = time.perf_counter()
        started_at = datetime.now().astimezone()
        if deadline is None:
            logger.info(
                "Tool call started loop_count={} tool_name={} args={}",
                loop_count,
                tool_call.name,
                tool_call.arguments,
            )
            deadline = asyncio.get_running_loop().time() + self._max_tool_timeout
        timeout_scope = asyncio.timeout_at(deadline)
        try:
            async with timeout_scope:
                value = await invoke()
                if isinstance(value, YieldRequest):
                    if tool_tasks is None:
                        # 非 Agent 调用（例如记忆整理）没有后续取回结果的机会。
                        value = await value.invoke()
                    else:
                        # 只有审批通过后的实际调用才能移交。子任务继承原截止时间。
                        task_id = tool_tasks.start(asyncio.create_task(self._run_tool_call(
                            tool_call, value.invoke, loop_count=loop_count, deadline=deadline,
                        )))
                        value = WaitToolArgs(task_id=task_id, yield_time_ms=value.yield_time_ms)
                if isinstance(value, WaitToolArgs):
                    if tool_tasks is None:
                        raise ValueError("No active tool tasks for this turn")
                    # 等待窗口独立于执行超时，避免截止时抢先丢失原任务的超时结果。
                    timeout_scope.reschedule(None)
                    return await tool_tasks.wait(
                        tool_call, value.task_id, value.yield_time_ms, started_at, start_time,
                    )
                if isinstance(value, str) and tool_call.name not in TOOL_RESULT_OFFLOAD_EXEMPT_TOOLS:
                    value = await self._limit_text(tool_call, value, self._max_result_chars)
        except Exception as exc:  # noqa: BLE001 - tool failures are returned to the model
            duration = time.perf_counter() - start_time
            if isinstance(exc, TimeoutError) and timeout_scope.expired():
                error = f"Tool call timed out after {self._max_tool_timeout:g}s"
                logger.warning(
                    "Tool call timed out loop_count={} tool_name={} args={} timeout={}s duration={:.2f}s",
                    loop_count,
                    tool_call.name,
                    tool_call.arguments,
                    self._max_tool_timeout,
                    duration,
                )
            else:
                error = format_exception2llm(exc)
                if isinstance(exc, PathProtectionError):
                    logger.warning(
                        "Tool call failed loop_count={} tool_name={} args={} exception={} duration={:.2f}s",
                        loop_count,
                        tool_call.name,
                        tool_call.arguments,
                        error,
                        duration,
                    )
                else:
                    logger.exception(
                        "Tool call failed loop_count={} tool_name={} args={} duration={:.2f}s",
                        loop_count,
                        tool_call.name,
                        tool_call.arguments,
                        duration,
                    )
            return ToolExecutionResult(
                call=tool_call,
                value=error,
                succeeded=False,
                duration_seconds=duration,
                started_at=started_at,
            )
        else:
            duration = time.perf_counter() - start_time
            logger.info(
                "Tool call successfully loop_count={} tool_name={} duration={:.2f}s",
                loop_count,
                tool_call.name,
                duration,
            )
            return ToolExecutionResult(
                call=tool_call,
                value=value,
                succeeded=True,
                duration_seconds=duration,
                started_at=started_at,
            )

    async def execute(
        self,
        tool_calls: list[ToolCallRequest],
        loop_count: int | None = None,
        session_metadata: dict[str, str] | None = None,
        user_id: str | None = None,
        sender_name: str | None = None,
        session_id: str | None = None,
        *,
        channel: str | None = None,
        tool_tasks: ToolTasks | None = None,
        not_interactive: bool = False,
        tool_call_funcs: dict[str, ToolFunc],
    ) -> AsyncIterator[ToolExecutionResult]:
        """并发执行工具调用，每完成一个就立即产出对应结果。"""

        # 生成器可能暂停在 yield 等待用户回答，不能跨 yield 持有 TaskGroup。
        # aclose() 注入的 GeneratorExit 会被 TaskGroup 包装成异常组。
        tasks = [
            asyncio.create_task(
                self.execute_one(
                    tool_call,
                    tool_call_funcs=tool_call_funcs,
                    not_interactive=not_interactive,
                    loop_count=loop_count,
                    session_metadata=session_metadata,
                    user_id=user_id,
                    sender_name=sender_name,
                    channel=channel,
                    session_id=session_id,
                    tool_tasks=tool_tasks,
                )
            )
            for tool_call in tool_calls
        ]
        try:
            for completed in asyncio.as_completed(tasks):
                yield await completed
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(*tasks, return_exceptions=True)

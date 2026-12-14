"""查询当前会话的后台工具任务，结果只能领取一次。"""

import asyncio
import json
from collections.abc import Callable
from datetime import datetime
from typing import Annotated, Any
from uuid import uuid4

from pydantic import BaseModel, Field

from ...provider.schema import ToolCallRequest
from .postprocess import ToolExecutionResult, YieldRequest

MAX_YIELD_MS = 300_000
RESULT_TTL_SECONDS = 3600
YieldTime = Annotated[int, Field(strict=True, ge=0, le=MAX_YIELD_MS)]


class WaitToolArgs(BaseModel):
    task_id: str = Field(min_length=1, description="Task ID returned by a tool in this session")
    yield_time_ms: YieldTime = Field(
        default=30_000, description="Wait up to this many milliseconds for completion. Zero checks once.",
    )


class ToolTaskError(Exception):
    """已由执行器格式化的任务错误。"""


class ToolTasks:
    """会话内共享的工具任务表。"""

    def __init__(self) -> None:
        self._tasks: dict[str, asyncio.Task[ToolExecutionResult]] = {}
        self._waiting: dict[asyncio.Task, tuple[ToolCallRequest, asyncio.Future[ToolExecutionResult]]] = {}
        self._expiry_handles: dict[str, asyncio.TimerHandle] = {}
        self._on_empty: Callable[["ToolTasks"], None] | None = None

    def set_on_empty(self, callback: Callable[["ToolTasks"], None] | None) -> None:
        """轮次结束后才允许移除空池，活跃轮次仍可能登记新任务。"""
        self._on_empty = callback
        if not self._tasks and callback is not None:
            callback(self)

    def watch(
        self, call: ToolCallRequest, task: asyncio.Task[ToolExecutionResult],
    ) -> asyncio.Future[ToolExecutionResult]:
        """首次响应由执行完成或等待窗口到期给出，原任务始终只执行一次。"""
        response = asyncio.get_running_loop().create_future()
        self._waiting[task] = (call, response)

        def completed(task: asyncio.Task[ToolExecutionResult]) -> None:
            self._waiting.pop(task, None)
            if response.done():
                return
            if task.cancelled():
                response.cancel()
            elif (error := task.exception()) is not None:
                response.set_exception(error)
            else:
                response.set_result(task.result())

        task.add_done_callback(completed)
        return response

    def yield_after(self, yield_time_ms: int) -> None:
        """参数校验和确认通过后，才开始计算首次等待时间。"""
        task = asyncio.current_task()
        if task is None or task not in self._waiting:
            return
        call, response = self._waiting[task]
        loop = asyncio.get_running_loop()
        start = loop.time()
        started_at = datetime.now().astimezone()

        def yield_task() -> None:
            if not response.done() and (yield_time_ms == 0 or not task.done()):
                response.set_result(ToolExecutionResult(call, YieldRequest(task), True, loop.time() - start, started_at))

        if yield_time_ms == 0:
            # 与任务完成回调按同一事件循环的调度顺序返回。
            loop.call_soon(yield_task)
        else:
            timer = loop.call_later(yield_time_ms / 1000, yield_task)
            task.add_done_callback(lambda _: timer.cancel())

    def is_registered(self, task: asyncio.Task[ToolExecutionResult]) -> bool:
        return task in self._tasks.values()

    def register(self, task: asyncio.Task[ToolExecutionResult]) -> str:
        task_id = uuid4().hex
        self._tasks[task_id] = task

        def completed(done: asyncio.Task[ToolExecutionResult]) -> None:
            # 回调调度前结果可能已被领取，或会话已关闭。
            if self._tasks.get(task_id) is done:
                self._expiry_handles[task_id] = done.get_loop().call_later(
                    RESULT_TTL_SECONDS, self._discard, task_id,
                )

        task.add_done_callback(completed)
        return self._running(task_id)

    def _discard(self, task_id: str) -> None:
        del self._tasks[task_id]
        handle = self._expiry_handles.pop(task_id, None)
        if handle is not None:
            handle.cancel()
        if not self._tasks and self._on_empty is not None:
            self._on_empty(self)

    @staticmethod
    def _running(task_id: str) -> str:
        return json.dumps({
            "status": "running", "task_id": task_id,
            "message": "Call wait_tool with this task_id in the same session. Do not restart the tool.",
        }, ensure_ascii=False)

    async def wait(self, task_id: str, yield_time_ms: int) -> Any:
        task = self._tasks.get(task_id)
        if task is not None and not task.done() and yield_time_ms:
            # 等待超时不取消原任务。
            await asyncio.wait({task}, timeout=yield_time_ms / 1000)
        if task is None or self._tasks.get(task_id) is not task:
            raise ToolTaskError("Unknown, expired or already collected task_id for this session.")
        if not task.done():
            return self._running(task_id)
        # 从检查到领取之间不挂起，并行等待也只能领取一次。
        self._discard(task_id)
        if task.cancelled():
            raise ToolTaskError("Tool task was cancelled.")
        result = task.result()
        if not result.succeeded:
            raise ToolTaskError(result.value)
        return result.value

    async def close(self) -> None:
        self._on_empty = None
        for handle in self._expiry_handles.values():
            handle.cancel()
        self._expiry_handles.clear()
        tasks = list(self._tasks.values())
        self._tasks.clear()
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


async def wait_tool(args: WaitToolArgs, *, tool_tasks: ToolTasks | None) -> Any:
    """Collect a prior task's result once, or return running with the same task_id. Never restarts the tool.

    Prefer a long wait when no independent work remains. Wait again if still running. Independent tasks can be waited on in parallel.
    Tasks can be collected in later turns of the same session. Uncollected results expire one hour after completion.
    """
    if tool_tasks is None:
        raise ValueError("No active tool tasks for this session")
    return await tool_tasks.wait(args.task_id, args.yield_time_ms)

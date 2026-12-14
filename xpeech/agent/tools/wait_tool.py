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
        self._expiry: asyncio.TimerHandle | None = None

    def cancel_expiry(self) -> None:
        if self._expiry is not None:
            self._expiry.cancel()
            self._expiry = None

    def expire_when_idle(self, seconds: float, discard: Callable[[], None]) -> None:
        """立即释放空池，运行中的工具仍遵守各自的执行超时。"""
        self.cancel_expiry()
        if not self._tasks:
            discard()
            return

        def expire() -> None:
            self._expiry = None
            if any(not task.done() for task in self._tasks.values()):
                self.expire_when_idle(seconds, discard)
            else:
                self._tasks.clear()
                discard()

        self._expiry = asyncio.get_running_loop().call_later(seconds, expire)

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
        return self._running(task_id)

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
        del self._tasks[task_id]
        if task.cancelled():
            raise ToolTaskError("Tool task was cancelled.")
        result = task.result()
        if not result.succeeded:
            raise ToolTaskError(result.value)
        return result.value

    async def close(self) -> None:
        self.cancel_expiry()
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
    Tasks can be collected in later turns of the same session.
    """
    if tool_tasks is None:
        raise ValueError("No active tool tasks for this session")
    return await tool_tasks.wait(args.task_id, args.yield_time_ms)

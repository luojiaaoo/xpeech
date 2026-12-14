"""查询当前会话的后台工具任务，结果只能领取一次。"""

import asyncio
import json
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Any
from uuid import uuid4

from pydantic import BaseModel, Field

from ...config.settings import settings
from ...provider.schema import ToolCallRequest
from .postprocess import ToolExecutionResult, YieldRequest

MAX_SESSION_TASKS = 64
PROTECTED_RECENT_TASKS = 8
# 等待参数只接受整秒。全局超时不足一秒时，执行器仍按实际配置提前终止调用。
YieldTime = Annotated[int, Field(strict=True, ge=1, le=max(1, int(settings.tool.max_tool_timeout)))]


def yield_default(seconds: int) -> int:
    return max(1, min(seconds, int(settings.tool.max_tool_timeout)))


class WaitToolArgs(BaseModel):
    task_id: str = Field(min_length=1, description="Task ID returned by a tool in this session")
    yield_time_seconds: YieldTime = Field(
        default=yield_default(30), description="Wait up to this many seconds for completion. Return sooner if ready.",
    )


class ToolTaskError(Exception):
    """已由执行器格式化的任务错误。"""


@dataclass
class _BackgroundTask:
    task: asyncio.Task[ToolExecutionResult]
    waiters: int = 0


class ToolTasks:
    """会话内共享的工具任务表。"""

    def __init__(self) -> None:
        self._tasks: OrderedDict[str, _BackgroundTask] = OrderedDict()
        self._cancelling: set[asyncio.Task[ToolExecutionResult]] = set()
        self._waiting: dict[asyncio.Task, tuple[ToolCallRequest, asyncio.Future[ToolExecutionResult]]] = {}
        self._on_empty: Callable[["ToolTasks"], None] | None = None

    def set_on_empty(self, callback: Callable[["ToolTasks"], None] | None) -> None:
        """轮次结束后才允许移除空池，活跃轮次仍可能登记新任务。"""
        self._on_empty = callback
        self._notify_if_empty()

    def _notify_if_empty(self) -> None:
        if not self._tasks and not self._cancelling and self._on_empty is not None:
            self._on_empty(self)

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

    def yield_after(self, yield_time_seconds: int) -> None:
        """参数校验和确认通过后，才开始计算首次等待时间。"""
        task = asyncio.current_task()
        if task is None or task not in self._waiting:
            return
        call, response = self._waiting[task]
        loop = asyncio.get_running_loop()
        start = loop.time()
        started_at = datetime.now().astimezone()

        def yield_task() -> None:
            if not response.done() and not task.done():
                response.set_result(ToolExecutionResult(call, YieldRequest(task), True, loop.time() - start, started_at))

        timer = loop.call_later(yield_time_seconds, yield_task)
        task.add_done_callback(lambda _: timer.cancel())

    def is_registered(self, task: asyncio.Task[ToolExecutionResult]) -> bool:
        return task in self._cancelling or any(entry.task is task for entry in self._tasks.values())

    def register(self, task: asyncio.Task[ToolExecutionResult]) -> str:
        if len(self._tasks) >= MAX_SESSION_TASKS:
            self._evict_one()
        task_id = uuid4().hex
        self._tasks[task_id] = _BackgroundTask(task)
        return self._running(task_id)

    def _evict_one(self) -> None:
        """按最久未使用顺序优先淘汰已完成任务，保护最近访问和正在等待的任务。"""
        oldest_running = None
        completed_in_use = False
        for task_id, entry in list(self._tasks.items())[:-PROTECTED_RECENT_TASKS]:
            if entry.task.done():
                if entry.waiters:
                    completed_in_use = True
                    continue
                del self._tasks[task_id]
                return
            if not entry.waiters and oldest_running is None:
                oldest_running = task_id

        # 已有结果即将被领取或全部候选都在等待时，允许临时超出上限。
        if completed_in_use or oldest_running is None:
            return
        task = self._tasks.pop(oldest_running).task
        self._cancelling.add(task)
        task.add_done_callback(self._finish_eviction)
        task.cancel()

    def _finish_eviction(self, task: asyncio.Task[ToolExecutionResult]) -> None:
        self._cancelling.discard(task)
        self._notify_if_empty()

    @staticmethod
    def _running(task_id: str) -> str:
        return json.dumps({
            "status": "running", "task_id": task_id,
            "message": "Call wait_tool with this task_id in the same session. Do not restart the tool.",
        }, ensure_ascii=False)

    async def wait(self, task_id: str, yield_time_seconds: int) -> Any:
        entry = self._tasks.get(task_id)
        if entry is None:
            raise ToolTaskError("Unknown, evicted or already collected task_id for this session.")
        self._tasks.move_to_end(task_id)
        task = entry.task
        if not task.done():
            entry.waiters += 1
            try:
                await asyncio.wait({task}, timeout=yield_time_seconds)
            finally:
                entry.waiters -= 1
            if self._tasks.get(task_id) is not entry:
                raise ToolTaskError("Task already collected or session closed.")
        if not task.done():
            return self._running(task_id)
        # 从检查到领取之间不挂起，并行等待也只能领取一次。
        del self._tasks[task_id]
        self._notify_if_empty()
        if task.cancelled():
            raise ToolTaskError("Tool task was cancelled.")
        result = task.result()
        if not result.succeeded:
            raise ToolTaskError(result.value)
        return result.value

    async def close(self) -> None:
        self._on_empty = None
        tasks = [entry.task for entry in self._tasks.values()]
        self._tasks.clear()
        for task in tasks:
            if not task.done():
                task.cancel()
        tasks.extend(self._cancelling)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


async def wait_tool(args: WaitToolArgs, *, tool_tasks: ToolTasks | None) -> Any:
    """Collect a prior task's result once, or return running with the same task_id. Never restarts the tool.

    Prefer a long wait when no independent work remains. Wait again if still running. Independent tasks can be waited on in parallel.
    Tasks can be collected in later turns of the same session. Older tasks may be evicted when the session reaches 64 tasks.
    """
    if tool_tasks is None:
        raise ValueError("No active tool tasks for this session")
    return await tool_tasks.wait(args.task_id, args.yield_time_seconds)

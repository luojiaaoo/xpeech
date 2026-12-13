"""查询本轮 Agent 后台工具任务，结果只能领取一次。"""

import asyncio
import json
from typing import TYPE_CHECKING, Annotated, Any
from uuid import uuid4

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from ..tool_executor import ToolExecutionResult

MAX_YIELD_MS = 300_000
YieldTime = Annotated[int, Field(strict=True, ge=0, le=MAX_YIELD_MS)]


class WaitToolArgs(BaseModel):
    task_id: str = Field(min_length=1, description="Running task ID returned by a tool in this turn")
    yield_time_ms: YieldTime = Field(
        default=30_000, description="Wait up to this many milliseconds for completion. Zero checks once.",
    )


class ToolTaskError(Exception):
    """已由执行器格式化的任务错误。"""


class ToolTasks:
    """每次 AgentLoop.run 独享的任务表。"""

    def __init__(self) -> None:
        self._tasks: dict[str, asyncio.Task[ToolExecutionResult]] = {}

    def register(self, task: asyncio.Task["ToolExecutionResult"]) -> str:
        task_id = uuid4().hex
        self._tasks[task_id] = task
        return self._running(task_id)

    @staticmethod
    def _running(task_id: str) -> str:
        return json.dumps({
            "status": "running", "task_id": task_id,
            "message": "Call wait_tool with this task_id before finishing. Do not restart the tool.",
        }, ensure_ascii=False)

    async def wait(self, task_id: str, yield_time_ms: int) -> Any:
        task = self._tasks.get(task_id)
        if task is not None and not task.done() and yield_time_ms:
            # 等待超时不取消原任务。
            await asyncio.wait({task}, timeout=yield_time_ms / 1000)
        if task is None or self._tasks.get(task_id) is not task:
            raise ToolTaskError("Unknown or already collected task_id for this turn.")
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
    Tasks are scoped to this turn and cancelled when it ends.
    """
    if tool_tasks is None:
        raise ValueError("No active tool tasks for this turn")
    return await tool_tasks.wait(args.task_id, args.yield_time_ms)

"""后台等待参数和当前 backend 进程内的会话任务池。"""

import asyncio
from copy import deepcopy

from pydantic import BaseModel, Field

from ..wait_tool import MAX_YIELD_MS, ToolTasks, YieldTime

DEFAULT_YIELD_MS = 10_000
SESSION_IDLE_SECONDS = 3600
SESSION_TOOL_TASKS: dict[tuple[str, str], ToolTasks] = {}
_YIELD_DESCRIPTION = (
    f"Wait this many milliseconds before returning a running task_id (default {DEFAULT_YIELD_MS}, 0 yields immediately). "
    "Retrieve the result with wait_tool in this session. Does not change the execution timeout."
)


def acquire_tool_tasks(user_id: str, session_id: str) -> ToolTasks:
    """按用户和会话复用任务池，并重置空闲计时。"""
    key = (user_id, session_id)
    if key not in SESSION_TOOL_TASKS:
        SESSION_TOOL_TASKS[key] = ToolTasks()
    pool = SESSION_TOOL_TASKS[key]
    pool.cancel_expiry()
    return pool


def release_tool_tasks(user_id: str, session_id: str) -> None:
    """轮次结束后释放空池，空闲回收只清理已完成的任务。"""
    key = (user_id, session_id)
    pool = SESSION_TOOL_TASKS.get(key)
    if pool is None:
        return

    def discard() -> None:
        if SESSION_TOOL_TASKS.get(key) is pool:
            del SESSION_TOOL_TASKS[key]

    pool.expire_when_idle(SESSION_IDLE_SECONDS, discard)


async def close_session_tool_tasks(user_id: str, session_id: str) -> None:
    key = (user_id, session_id)
    pool = SESSION_TOOL_TASKS.pop(key, None)
    if pool is not None:
        await pool.close()


async def close_all_tool_tasks() -> None:
    await asyncio.gather(*(close_session_tool_tasks(*key) for key in SESSION_TOOL_TASKS))


def yield_tool_fields(model: type[BaseModel]) -> dict:
    if "yield_time_ms" in model.model_fields:
        raise ValueError("Tool already defines yield_time_ms")
    return {"yield_time_ms": (YieldTime, Field(default=DEFAULT_YIELD_MS, description=_YIELD_DESCRIPTION))}


def yield_tool_schema(schema: dict) -> dict:
    """MCP 自有 schema 仅在注册时扩展，不修改共享的发现结果。"""
    schema = deepcopy(schema)
    function = schema["function"]
    parameters = function["parameters"]
    parameters.setdefault("properties", {})["yield_time_ms"] = {
        "type": "integer", "minimum": 0, "maximum": MAX_YIELD_MS, "description": _YIELD_DESCRIPTION,
    }
    if function.get("strict"):
        parameters.setdefault("required", []).append("yield_time_ms")
    return schema

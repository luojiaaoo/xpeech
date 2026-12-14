"""后台等待参数和当前 backend 进程内的会话任务池。"""

import asyncio
from copy import deepcopy

from pydantic import Field

from ..wait_tool import MAX_YIELD_SECONDS, MIN_YIELD_SECONDS, ToolTasks, YieldTime

DEFAULT_YIELD_SECONDS = 10
SESSION_TOOL_TASKS: dict[tuple[str, str], ToolTasks] = {}
_YIELD_DESCRIPTION = (
    f"Wait up to this many seconds (default {DEFAULT_YIELD_SECONDS}). Return a task_id if still running. "
    "Retrieve the result with wait_tool in this session. Does not change the execution timeout."
)


def acquire_tool_tasks(user_id: str, session_id: str) -> ToolTasks:
    """按用户和会话复用任务池，轮次内保留空池。"""
    key = (user_id, session_id)
    if key not in SESSION_TOOL_TASKS:
        SESSION_TOOL_TASKS[key] = ToolTasks()
    pool = SESSION_TOOL_TASKS[key]
    pool.set_on_empty(None)
    return pool


def release_tool_tasks(user_id: str, session_id: str) -> None:
    """轮次结束后，所有结果已领取且取消清理完成时释放空池。"""
    key = (user_id, session_id)
    pool = SESSION_TOOL_TASKS.get(key)
    if pool is None:
        return

    def discard(empty_pool: ToolTasks) -> None:
        if SESSION_TOOL_TASKS.get(key) is empty_pool:
            del SESSION_TOOL_TASKS[key]

    pool.set_on_empty(discard)


async def close_session_tool_tasks(user_id: str, session_id: str) -> None:
    key = (user_id, session_id)
    pool = SESSION_TOOL_TASKS.pop(key, None)
    if pool is not None:
        await pool.close()


async def close_all_tool_tasks() -> None:
    await asyncio.gather(*(close_session_tool_tasks(*key) for key in SESSION_TOOL_TASKS))


def yield_tool_fields() -> dict:
    return {"yield_time_seconds": (YieldTime, Field(default=DEFAULT_YIELD_SECONDS, description=_YIELD_DESCRIPTION))}


def yield_tool_schema(schema: dict) -> dict:
    """MCP 自有 schema 仅在注册时扩展，不修改共享的发现结果。"""
    schema = deepcopy(schema)
    function = schema["function"]
    parameters = function["parameters"]
    properties = parameters.setdefault("properties", {})
    if "yield_time_seconds" in properties:
        raise ValueError(f"Tool '{function['name']}' already defines reserved parameter: yield_time_seconds")
    properties["yield_time_seconds"] = {
        "type": "integer", "minimum": MIN_YIELD_SECONDS, "maximum": MAX_YIELD_SECONDS, "description": _YIELD_DESCRIPTION,
    }
    if function.get("strict"):
        parameters.setdefault("required", []).append("yield_time_seconds")
    return schema

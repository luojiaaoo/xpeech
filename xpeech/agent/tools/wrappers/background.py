"""将可等待的工具包装在执行确认内层，只在获准后创建实际调用。"""

from collections.abc import Callable
from copy import deepcopy
from typing import Any

from pydantic import Field, create_model

from ....utils.helper import ensure_async
from ..helper import get_tool_model_cls
from ..wait_tool import MAX_YIELD_MS, ToolTasks, YieldTime

DEFAULT_YIELD_MS = 10_000
_YIELD_DESCRIPTION = (
    f"Wait this many milliseconds before returning a running task_id (default {DEFAULT_YIELD_MS}, 0 yields immediately). "
    "Retrieve the result with wait_tool in this turn. Does not change the execution timeout."
)


def build_yield_tool(function: Callable) -> Callable:
    """为工具添加由模型逐次指定的等待时间。"""
    info = get_tool_model_cls(function)
    if "yield_time_ms" in info.model_cls.model_fields:
        raise ValueError("Tool already defines yield_time_ms")
    model = create_model(
        f"{function.__name__}YieldArgs", __base__=info.model_cls,
        yield_time_ms=(YieldTime, Field(default=DEFAULT_YIELD_MS, description=_YIELD_DESCRIPTION)),
    )
    execute = ensure_async(function)

    async def wrapped(args, *, tool_tasks: ToolTasks | None = None) -> Any:
        values = args.model_dump(exclude={"yield_time_ms"}, exclude_unset=True)
        original = (info.model_cls(**values),) if info.has_pydantic_param else ()
        # 记忆整理等直接调用没有本轮任务池，始终等待原函数完成。
        if tool_tasks is not None:
            tool_tasks.yield_after(args.yield_time_ms)
        return await execute(*original)

    wrapped.__name__ = function.__name__
    wrapped.__doc__ = function.__doc__
    wrapped.__annotations__ = {"args": model, "return": Any}
    return wrapped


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

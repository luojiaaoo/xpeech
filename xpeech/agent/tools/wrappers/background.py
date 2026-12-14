"""定义后台等待的工具参数及 MCP schema。"""

from copy import deepcopy

from pydantic import BaseModel, Field

from ..wait_tool import MAX_YIELD_MS, YieldTime

DEFAULT_YIELD_MS = 10_000
_YIELD_DESCRIPTION = (
    f"Wait this many milliseconds before returning a running task_id (default {DEFAULT_YIELD_MS}, 0 yields immediately). "
    "Retrieve the result with wait_tool in this turn. Does not change the execution timeout."
)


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

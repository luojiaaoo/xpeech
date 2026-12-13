"""将可等待的工具包装在执行确认内层，只在获准后创建实际调用。"""

from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from typing import Annotated, Any

from pydantic import BaseModel, Field, create_model

from ....utils.helper import ensure_async
from ..helper import get_tool_model_cls
from ..interactions import InteractionRequest

DEFAULT_YIELD_MS = 10_000
MAX_YIELD_MS = 300_000
YieldTime = Annotated[int, Field(strict=True, ge=0, le=MAX_YIELD_MS)]
_YIELD_DESCRIPTION = (
    f"Wait this many milliseconds before returning a running task_id (default {DEFAULT_YIELD_MS}, 0 yields immediately). "
    "Retrieve the result with wait_tool in this turn. Does not change the execution timeout."
)


@dataclass(frozen=True)
class YieldRequest(InteractionRequest):
    invoke: Callable[[], Awaitable[Any]]
    yield_time_ms: int


class WaitToolArgs(BaseModel, InteractionRequest):
    task_id: str = Field(min_length=1, description="Running task ID returned by a tool in this turn")
    yield_time_ms: YieldTime = Field(
        default=30_000, description="Wait up to this many milliseconds for completion. Zero checks once.",
    )


async def wait_tool(args: WaitToolArgs) -> WaitToolArgs:
    """Collect a prior task's result once, or return running with the same task_id. Never restarts the tool.

    Prefer a long wait when no independent work remains. Wait again if still running. Independent tasks can be waited on in parallel.
    Tasks are scoped to this turn and cancelled when it ends.
    """
    return args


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

    async def wrapped(args) -> YieldRequest:
        values = args.model_dump(exclude={"yield_time_ms"}, exclude_unset=True)
        original = (info.model_cls(**values),) if info.has_pydantic_param else ()
        return YieldRequest(partial(execute, *original), args.yield_time_ms)

    wrapped.__name__ = function.__name__
    wrapped.__doc__ = function.__doc__
    wrapped.__annotations__ = {"args": model, "return": YieldRequest}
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

"""统一注册内置和 MCP 工具，按需组合后台等待与执行确认。"""

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, create_model

from ....provider.schema import ToolCallRequest
from ....utils.answer import EXECUTION_PARAMETERS, build_execution_confirmation
from ....utils.helper import ensure_async
from ..helper import get_tool_model_cls, validate_tool_parameters
from ..postprocess import ExecutionRequest
from .background import validate_background_return, yield_after, yield_tool_fields
from .execution_request import (
    ExecutionConfirmationParam,
    ExecutionDecision,
    execution_request_description,
    execution_request_fields,
    execution_request_schema,
)

__all__ = ["ExecutionConfirmationParam", "ExecutionDecision", "register_tool", "wrap_tool"]


def wrap_tool(
    function: Callable,
    *,
    background: bool = False,
    requires_confirmation: ExecutionConfirmationParam | None = None,
) -> Callable:
    """按需扩展工具参数，在同一次调用中完成确认检查和后台等待。"""
    if not background and requires_confirmation is None:
        return function

    info = get_tool_model_cls(function)
    background_fields = yield_tool_fields() if background else {}
    reserved = set(background_fields)
    if requires_confirmation is not None:
        reserved.update(EXECUTION_PARAMETERS)

    conflicts = reserved.intersection(info.model_cls.model_fields)
    if conflicts:
        raise ValueError(f"Tool '{function.__name__}' already defines reserved parameter: {', '.join(sorted(conflicts))}")

    execute = ensure_async(function)
    execution_model = (
        create_model(f"{function.__name__}YieldArgs", __base__=info.model_cls, **background_fields)
        if background else info.model_cls
    )

    excluded = set(EXECUTION_PARAMETERS) if requires_confirmation is not None else set()
    if background:
        excluded.add("yield_time_ms")

    async def run(args: BaseModel) -> Any:
        values = args.model_dump(exclude=excluded, exclude_unset=True)
        original = (info.model_cls(**values),) if info.has_pydantic_param else ()
        if background:
            # 参数校验和确认通过后才开始计时，原工具继续在当前任务中执行。
            yield_after(getattr(args, "yield_time_ms"))
        return await execute(*original)

    # 工具注册通过 get_type_hints 读取动态生成的参数模型。
    run.__annotations__["args"] = execution_model
    run.__name__ = function.__name__
    run.__doc__ = function.__doc__
    if requires_confirmation is None:
        return run

    request_model = create_model(
        f"{function.__name__}ExecutionArgs",
        __base__=info.model_cls,
        **background_fields,
        **execution_request_fields(requires_confirmation),
    )

    # 执行器注入 tool_call_request，用于在确认卡片上展示工具名、请求参数和执行说明，并通过调用 ID 关联执行结果。
    async def wrapped(args: BaseModel, *, tool_call_request: ToolCallRequest) -> Any:
        if await requires_confirmation.should_confirm(args):
            return ExecutionRequest(
                confirmation=build_execution_confirmation(tool_call_request),
                execution_function=run if background else execute,
            )
        return await run(args)

    wrapped.__annotations__["args"] = request_model
    wrapped.__name__ = function.__name__
    wrapped.__doc__ = execution_request_description(function.__doc__ or function.__name__, requires_confirmation)
    return wrapped


def register_tool(
    provider: Any,
    function: Callable,
    *,
    background: bool = False,
    requires_confirmation: ExecutionConfirmationParam | None = None,
    mcp_schema: dict[str, Any] | None = None,
    defer_loading: bool = False,
) -> None:
    """默认直接注册。background=True 时，模型可在每次调用时通过 yield_time_ms 指定等待时间。

    传入空的 ExecutionConfirmationParam() 表示每次调用都需要用户确认。
    MCP 工具仅扩展确认参数，保留远端工具定义中的等待参数。
    """
    validate_tool_parameters(function)
    if mcp_schema is None:
        if background:
            validate_background_return(function)
        tool = wrap_tool(function, background=background, requires_confirmation=requires_confirmation)
        provider.register_function_tool(tool)
        return

    if requires_confirmation is not None:
        mcp_schema = execution_request_schema(mcp_schema, requires_confirmation=requires_confirmation)
        original_name = getattr(function, "mcp_original_name")
        function = wrap_tool(function, requires_confirmation=requires_confirmation)
        setattr(function, "mcp_original_name", original_name)
    provider.register_mcp_tool(function, tool_json=mcp_schema, defer_loading=defer_loading)

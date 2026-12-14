"""统一注册内置和 MCP 工具，按需组合后台等待与执行确认。"""

from collections.abc import Callable
from typing import Any

from pydantic import AliasChoices, AliasPath, BaseModel, create_model

from ....utils.answer import EXECUTION_PARAMETERS
from ....utils.helper import ensure_async
from ..helper import get_tool_model_cls
from .background import yield_after, yield_tool_fields
from .execution_request import (
    EXECUTION_REQUEST,
    ExecutionConfirmationParam,
    ExecutionDecision,
    execution_request_description,
    execution_request_fields,
    execution_request_schema,
)

__all__ = ["ExecutionConfirmationParam", "ExecutionDecision", "register_tool", "wrap_tool"]


def _input_names(model: type[BaseModel]) -> set[str]:
    """收集业务字段名和校验时可用的顶层别名。"""
    names = set(model.model_fields)
    for field in model.model_fields.values():
        alias = field.validation_alias
        if alias is None:
            continue
        choices = alias.choices if isinstance(alias, AliasChoices) else [alias]
        for choice in choices:
            names.add(choice.path[0] if isinstance(choice, AliasPath) else choice)
    return names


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

    conflicts = reserved & _input_names(info.model_cls)
    if conflicts:
        raise ValueError(f"Tool '{function.__name__}' already defines reserved parameter: {', '.join(sorted(conflicts))}")

    execute = ensure_async(function)
    execution_model = (
        create_model(f"{function.__name__}YieldArgs", __base__=info.model_cls, **background_fields)
        if background else info.model_cls
    )

    def make_wrapper(model: type[BaseModel], confirmation: ExecutionConfirmationParam | None = None) -> Callable:
        excluded = set(EXECUTION_PARAMETERS) if confirmation is not None else set()
        if background:
            excluded.add("yield_time_seconds")

        async def wrapped(args) -> Any:
            if confirmation is not None and await confirmation.should_confirm(args):
                return EXECUTION_REQUEST
            values = args.model_dump(exclude=excluded, exclude_unset=True)
            original = (info.model_cls(**values),) if info.has_pydantic_param else ()
            if background:
                # 参数校验和确认通过后才开始计时，原工具继续在当前任务中执行。
                yield_after(args.yield_time_seconds)
            return await execute(*original)

        wrapped.__name__ = function.__name__
        wrapped.__doc__ = function.__doc__
        wrapped.__annotations__ = {"args": model, "return": Any}
        return wrapped

    if requires_confirmation is None:
        return make_wrapper(execution_model)

    request_model = create_model(
        f"{function.__name__}ExecutionArgs",
        __base__=info.model_cls,
        **background_fields,
        **execution_request_fields(requires_confirmation),
    )
    wrapped = make_wrapper(request_model, requires_confirmation)
    wrapped.__doc__ = execution_request_description(function.__doc__ or function.__name__, requires_confirmation)
    wrapped.execution_function = make_wrapper(execution_model) if background else execute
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
    """默认直接注册。background=True 时，模型可在每次调用时通过 yield_time_seconds 指定等待时间。

    传入空的 ExecutionConfirmationParam() 表示每次调用都需要用户确认。
    MCP 工具仅扩展确认参数，保留远端工具定义中的等待参数。
    """
    if mcp_schema is None:
        tool = wrap_tool(function, background=background, requires_confirmation=requires_confirmation)
        provider.register_function_tool(tool)
        return

    if requires_confirmation is not None:
        mcp_schema = execution_request_schema(mcp_schema, requires_confirmation=requires_confirmation)
        original_name = function.mcp_original_name
        function = wrap_tool(function, requires_confirmation=requires_confirmation)
        function.mcp_original_name = original_name
    provider.register_mcp_tool(function, tool_json=mcp_schema, defer_loading=defer_loading)

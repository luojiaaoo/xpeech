"""按需请求执行确认的工具包装器。"""

from collections.abc import Awaitable, Callable
from copy import deepcopy
from enum import StrEnum
from typing import Any

from pydantic import Field, create_model

from ...provider.schema import ToolCallRequest
from ...utils.helper import ensure_async
from .helper import get_tool_model_cls
from .interactions import ExecutionRequest

EXECUTION_DESCRIPTION = "execution_description"
_DESCRIPTION = "说明本次执行具体要做什么以及目的。"
_ALWAYS_CONFIRM = "此工具每次调用都需要用户确认，非交互模式下不可用。"
_CONDITIONAL_CONFIRM = "非交互模式下只能执行无需用户确认的操作。"


class ExecutionDecision(StrEnum):
    """工具执行检查的结果。"""

    ALLOW = "allow"
    CONFIRM = "confirm"
    DENY = "deny"


def build_execution_request_tool(
    function: Callable,
    requires_confirmation: Callable[[str], ExecutionDecision | Awaitable[ExecutionDecision]] | None = None,
) -> Callable:
    """创建同名工具，默认返回本次调用的确认请求，交由 Agent 询问用户后执行。

    requires_confirmation 接收包含 execution_description 和原工具参数的 JSON
    字符串（仅包含调用时提供的字段），支持同步或异步函数。必须返回 ExecutionDecision：
    CONFIRM 时询问用户，ALLOW 时直接执行，DENY 时直接拒绝高危命令，不询问用户。
    异常或其他返回值按工具错误处理，不执行原函数。
    未提供回调时，每次调用都请求确认。是否能等待用户由执行器决定。
    """
    model_info = get_tool_model_cls(function)
    if EXECUTION_DESCRIPTION in model_info.model_cls.model_fields:
        raise ValueError(f"Tool already defines reserved parameter: {EXECUTION_DESCRIPTION}")
    model_cls = create_model(
        f"{function.__name__}ExecutionArgs",
        __base__=model_info.model_cls,
        execution_description=(str, Field(description=_DESCRIPTION, min_length=1, pattern=r"\S")),
    )

    execution_function = ensure_async(function)
    check_confirmation = ensure_async(requires_confirmation) if requires_confirmation is not None else None

    # 执行器注入 tool_call_request，用于在确认时向用户展示工具名、请求参数和执行说明。
    async def execution_request(args, *, tool_call_request: ToolCallRequest) -> Any:
        decision = ExecutionDecision.CONFIRM
        if check_confirmation is not None:
            decision = await check_confirmation(args.model_dump_json(exclude_unset=True))
        if not isinstance(decision, ExecutionDecision):
            raise TypeError("requires_confirmation must return an ExecutionDecision")
        if decision is ExecutionDecision.DENY:
            raise PermissionError("发现高危命令，直接拒绝执行。")
        if decision is ExecutionDecision.CONFIRM:
            return ExecutionRequest(
                tool_name=tool_call_request.name,
                arguments=tool_call_request.arguments,
                execution_function=execution_function,
            )
        arguments = args.model_dump(exclude={EXECUTION_DESCRIPTION}, exclude_unset=True)
        original_args = (model_info.model_cls(**arguments),) if model_info.has_pydantic_param else ()
        return await execution_function(*original_args)

    execution_request.__name__ = function.__name__
    execution_request.__annotations__["args"] = model_cls
    mode_notice = _ALWAYS_CONFIRM if check_confirmation is None else _CONDITIONAL_CONFIRM
    execution_request.__doc__ = f"{function.__doc__ or function.__name__}\n\n{_DESCRIPTION}\n\n{mode_notice}"
    return execution_request


def execution_request_schema(tool_json: dict[str, Any], *, always_confirm: bool = True) -> dict[str, Any]:
    """给 MCP 原始 schema 增加说明字段，保留其余约束且不修改服务器缓存。"""
    schema = deepcopy(tool_json)
    function = schema["function"]
    parameters = function.setdefault("parameters", {"type": "object", "properties": {}})
    properties = parameters.setdefault("properties", {})
    if EXECUTION_DESCRIPTION in properties:
        raise ValueError(f"Tool already defines reserved parameter: {EXECUTION_DESCRIPTION}")
    properties[EXECUTION_DESCRIPTION] = {
        "type": "string",
        "description": _DESCRIPTION,
        "minLength": 1,
        "pattern": r"\S",
    }
    parameters.setdefault("required", []).append(EXECUTION_DESCRIPTION)
    mode_notice = _ALWAYS_CONFIRM if always_confirm else _CONDITIONAL_CONFIRM
    function["description"] = f"{function.get('description', '')}\n\n{_DESCRIPTION}\n\n{mode_notice}".strip()
    return schema

"""定义执行确认规则、工具参数及 MCP schema。"""

from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from ....utils.answer import (
    DEFAULT_EXECUTION_TITLE,
    EXECUTION_DESCRIPTION,
    EXECUTION_PARAMETERS,
    EXECUTION_TITLE,
    REQUEST_USER_CONFIRMATION,
)
from ....utils.helper import ensure_async
from ..postprocess import ExecutionRequest

# 需要用户确认时返回的标记，Agent 主循环识别后询问用户再执行原函数。
EXECUTION_REQUEST = ExecutionRequest()
_DESCRIPTION = "说明本次执行具体要做什么以及目的。"
_TITLE = "根据本次操作生成简短的确认卡片标题。"
_REQUEST_USER_CONFIRMATION_DESCRIPTION = "根据工具说明中的判断规则决定是否需要用户确认；需要时为 true，否则为 false，默认 false。"


class ExecutionDecision(StrEnum):
    """工具执行检查的结果。"""

    ALLOW = "allow"
    CONFIRM = "confirm"
    DENY = "deny"


@dataclass(frozen=True)
class ExecutionConfirmationParam:
    """执行确认规则：回调与模型判断任一要求确认即询问用户，DENY 优先。"""

    callback: Callable[[str], ExecutionDecision | Awaitable[ExecutionDecision]] | None = None
    prompt: str | None = None

    async def should_confirm(self, args: BaseModel) -> bool:
        """传给回调的 JSON 仅包含调用时提供的字段。"""
        if self.callback is None:
            decision = ExecutionDecision.CONFIRM if self.prompt is None else ExecutionDecision.ALLOW
        else:
            callback = ensure_async(self.callback)
            decision = await callback(args.model_dump_json(exclude_unset=True))
        if not isinstance(decision, ExecutionDecision):
            raise TypeError("requires_confirmation.callback must return an ExecutionDecision")
        if decision is ExecutionDecision.DENY:
            raise PermissionError("发现高危命令，直接拒绝执行。")
        return decision is ExecutionDecision.CONFIRM or (
            self.prompt is not None and getattr(args, REQUEST_USER_CONFIRMATION)
        )


def execution_request_description(description: str, confirmation: ExecutionConfirmationParam) -> str:
    """内置工具和 MCP 工具共用相同的确认说明。"""
    parts = [description, _DESCRIPTION]
    if confirmation.prompt is not None:
        parts.append(
            f"请根据以下规则判断本次调用是否需要用户确认，并设置 {REQUEST_USER_CONFIRMATION}：\n"
            f"{confirmation.prompt}\n{_REQUEST_USER_CONFIRMATION_DESCRIPTION}"
        )
    if confirmation.callback is None and confirmation.prompt is None:
        parts.append("此工具每次调用都需要用户确认，非交互模式下不可用。")
    else:
        parts.append("非交互模式下只能执行无需用户确认的操作。不要为了执行操作而绕过确认规则。")
    return "\n\n".join(parts).strip()


def execution_request_fields(model: type[BaseModel], confirmation: ExecutionConfirmationParam) -> dict:
    for parameter in EXECUTION_PARAMETERS:
        if parameter in model.model_fields:
            raise ValueError(f"Tool already defines reserved parameter: {parameter}")
    fields = {
        EXECUTION_DESCRIPTION: (str, Field(description=_DESCRIPTION, min_length=1, pattern=r"\S")),
        EXECUTION_TITLE: (str, Field(default=DEFAULT_EXECUTION_TITLE, description=_TITLE, min_length=1, pattern=r"\S")),
    }
    if confirmation.prompt is not None:
        fields[REQUEST_USER_CONFIRMATION] = (
            bool, Field(default=False, description=_REQUEST_USER_CONFIRMATION_DESCRIPTION),
        )
    return fields


def execution_request_schema(
    tool_json: dict[str, Any], *, requires_confirmation: ExecutionConfirmationParam | None = None,
) -> dict[str, Any]:
    """给 MCP schema 增加确认字段和可选的模型判断提示词，保留约束且不修改服务器缓存。"""
    schema = deepcopy(tool_json)
    function = schema["function"]
    parameters = function.setdefault("parameters", {"type": "object", "properties": {}})
    properties = parameters.setdefault("properties", {})
    for name in EXECUTION_PARAMETERS:
        if name in properties:
            raise ValueError(f"Tool already defines reserved parameter: {name}")
    properties[EXECUTION_DESCRIPTION] = {
        "type": "string",
        "description": _DESCRIPTION,
        "minLength": 1,
        "pattern": r"\S",
    }
    properties[EXECUTION_TITLE] = {
        "type": "string",
        "description": _TITLE,
        "default": DEFAULT_EXECUTION_TITLE,
        "minLength": 1,
        "pattern": r"\S",
    }
    parameters.setdefault("required", []).append(EXECUTION_DESCRIPTION)
    confirmation = requires_confirmation or ExecutionConfirmationParam()
    function["description"] = execution_request_description(function.get("description") or "", confirmation)
    if confirmation.prompt is not None:
        properties[REQUEST_USER_CONFIRMATION] = {
            "type": "boolean",
            "description": _REQUEST_USER_CONFIRMATION_DESCRIPTION,
            "default": False,
        }
    return schema

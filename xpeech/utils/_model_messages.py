from enum import StrEnum
from itertools import takewhile
from typing import Any

CONTEXT_SCOPE = "context_scope"
_INTERNAL_FIELDS = {"timestamp", CONTEXT_SCOPE}


class ReminderScope(StrEnum):
    TURN = "turn"
    CONVERSATION = "conversation"


def is_fix_system_message(message: dict[str, Any]) -> bool:
    """识别 system 角色的系统提示词。"""
    return message.get("role") == "system"


def is_dynamic_system_message(message: dict[str, Any]) -> bool:
    """识别每轮重建的动态提醒。"""
    return message.get("role") == "user" and message.get(CONTEXT_SCOPE) == ReminderScope.TURN.value


def get_system_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按原顺序提取系统提示词和本轮动态提醒。"""
    return [
        message for message in messages
        if is_fix_system_message(message) or is_dynamic_system_message(message)
    ]


def split_fixed_system_message_prefix(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """分离开头连续的 system 消息，将本轮提醒留在对话中。"""
    prefix = list(takewhile(is_fix_system_message, messages))
    return prefix, messages[len(prefix):]


def remove_all_system_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """剔除系统提示词和本轮动态提醒，保留对话和会话提醒。"""
    return [
        message for message in messages
        if not is_fix_system_message(message) and not is_dynamic_system_message(message)
    ]


def messages_for_model(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """为模型和分词请求生成不含内部字段的消息副本。"""
    return [
        {key: value for key, value in message.items() if key not in _INTERNAL_FIELDS}
        for message in messages
    ]

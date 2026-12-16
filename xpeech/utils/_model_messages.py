from enum import StrEnum
from itertools import takewhile
from typing import Any

CONTEXT_SCOPE = "context_scope"
_INTERNAL_FIELDS = {"timestamp", CONTEXT_SCOPE}


class ReminderScope(StrEnum):
    TURN = "turn"
    CONVERSATION = "conversation"


def is_system_message(message: dict[str, Any]) -> bool:
    """识别每轮重建的系统提示词和动态提示词。"""
    return message.get("role") == "system" or (
        message.get("role") == "user" and message.get(CONTEXT_SCOPE) == ReminderScope.TURN.value
    )


def get_system_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按原顺序提取所有每轮重建的提示词。"""
    return [message for message in messages if is_system_message(message)]


def split_system_message_prefix(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """分离开头连续的系统上下文，保留余下消息的顺序。"""
    prefix = list(takewhile(is_system_message, messages))
    return prefix, messages[len(prefix):]


def remove_system_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """剔除每轮重建的提示词，保留对话和会话提醒。"""
    return [message for message in messages if not is_system_message(message)]


def messages_for_model(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """为模型和分词请求生成不含内部字段的消息副本。"""
    return [
        {key: value for key, value in message.items() if key not in _INTERNAL_FIELDS}
        for message in messages
    ]

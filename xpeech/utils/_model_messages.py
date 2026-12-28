from enum import StrEnum
from itertools import takewhile
from typing import Any

USER_MESSAGE_TYPE = "user_message_type"
_INTERNAL_FIELDS = {"timestamp", USER_MESSAGE_TYPE, "context_scope"}


class UserMessageType(StrEnum):
    """会话历史中 user 消息的用途。"""

    REQUEST = "request"  # 发起新回合的用户请求
    GUIDANCE = "guidance"  # 执行中通过 inbox 收到的用户引导
    RUNTIME_CONTEXT_REMINDER = "runtime_context_reminder"  # 每轮重建的历史摘录、备忘录和执行模式
    REPEATED_TOOL_CALL_REMINDER = "repeated_tool_call_reminder"
    MODEL_CALL_ERROR_REMINDER = "model_call_error_reminder"
    TOOL_RESULT_BLOCKS = "tool_result_blocks"  # 工具结果中移至 user 消息的内容块


def build_user_message(content: str | list[dict[str, Any]], message_type: UserMessageType) -> dict[str, Any]:
    """内部字段使用字符串，便于直接写入 YAML 历史。"""
    return {"role": "user", USER_MESSAGE_TYPE: message_type.value, "content": content}


def get_turn_start_timestamp(message: dict[str, Any]) -> float | None:
    """返回新回合首条用户请求的时间戳，其他消息返回 None。"""
    # 旧版历史只给用户原始请求写入时间戳。
    if message.get("role") == "user" and message.get(USER_MESSAGE_TYPE, UserMessageType.REQUEST) == UserMessageType.REQUEST:
        return message.get("timestamp")
    return None


def is_fix_system_message(message: dict[str, Any]) -> bool:
    """识别 system 角色的系统提示词。"""
    return message.get("role") == "system"


def is_dynamic_system_message(message: dict[str, Any]) -> bool:
    """识别每轮重建的动态提醒。"""
    return (
        message.get("role") == "user"
        and (
            message.get(USER_MESSAGE_TYPE) == UserMessageType.RUNTIME_CONTEXT_REMINDER
            or message.get("context_scope") == "turn"
        )
    )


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

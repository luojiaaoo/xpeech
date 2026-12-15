from copy import deepcopy
from typing import Any

def is_timestamped_user_message(message: dict[str, Any]) -> bool:
    """判断消息是否为带时间戳的用户原始请求。"""
    return message.get("role") == "user" and "timestamp" in message


def append_turn_message(
    messages_yaml: list[dict[str, Any]],
    turn_messages: list[dict[str, Any]] | None,
    message: dict[str, Any],
) -> None:
    """同步追加上下文和本轮独立归档，归档不受后续上下文压缩影响。"""
    messages_yaml.append(message)
    if turn_messages is not None:
        turn_messages.append(deepcopy(message))

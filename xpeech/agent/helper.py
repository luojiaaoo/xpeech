from typing import Any


def is_timestamped_user_message(message: dict[str, Any]) -> bool:
    """判断消息是否为带时间戳的用户原始请求。"""
    return message.get("role") == "user" and "timestamp" in message

from copy import deepcopy
from typing import Any


def append_turn_message(
    messages_yaml: list[dict[str, Any]],
    turn_messages: list[dict[str, Any]] | None,
    message: dict[str, Any],
) -> None:
    """同步追加上下文和本轮独立归档，归档不受后续上下文压缩影响。"""
    messages_yaml.append(message)
    if turn_messages is not None:
        turn_messages.append(deepcopy(message))

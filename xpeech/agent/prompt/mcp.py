"""Serialize the conversation's deferred MCP selection as a user reminder."""

import re
from typing import Any

from .helper import build_system_reminder, is_system_message

_ACTIVE_LIST = re.compile(
    r"\n<active_mcp_tools>\n((?:- mcp_[a-zA-Z0-9_-]+\n)*)</active_mcp_tools>\s*</system-reminder>\s*\Z"
)
_INSTRUCTIONS = """# 当前已激活的延迟加载 MCP 工具

下列工具可以直接调用，请按工具定义填写参数。
需要其他工具时，使用 tool_search 按名称或用途搜索。每次成功搜索会用排名前 8 的命中替换此列表。
tool_search 结果中列出的其他函数名可用于后续搜索。"""


def _match_active_mcp_context(message: dict[str, Any]) -> re.Match[str] | None:
    if message.get("role") != "user" or not is_system_message(message):
        return None
    return _ACTIVE_LIST.search(message["content"])


def is_active_mcp_context(message: dict[str, Any]) -> bool:
    return _match_active_mcp_context(message) is not None


def read_active_mcp_tools(messages: list[dict[str, Any]]) -> tuple[str, ...]:
    for message in messages:
        match = _match_active_mcp_context(message)
        if match is not None:
            return tuple(dict.fromkeys(line[2:] for line in match[1].splitlines()))[:8]
    return ()


def update_active_mcp_context(messages: list[dict[str, Any]], names: tuple[str, ...]) -> dict[str, Any]:
    tools = "".join(f"- {name}\n" for name in names)
    context = build_system_reminder(f"{_INSTRUCTIONS}\n\n<active_mcp_tools>\n{tools}</active_mcp_tools>")
    for index, message in enumerate(messages):
        if is_active_mcp_context(message):
            messages[index] = context
            break
        if not is_system_message(message):
            messages.insert(index, context)
            break
    else:
        messages.append(context)
    return context

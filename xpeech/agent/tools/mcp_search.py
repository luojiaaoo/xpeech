from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from itertools import pairwise
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from ...config.settings import normalize_mcp_server_name
from ...provider.schema import RegisteredTool

if TYPE_CHECKING:
    from .mcp_client import MCPServerRegistration

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_HAN_CHARACTER = re.compile(r"([㐀-䶿一-鿿\U00020000-\U000323af])")
_WORD = re.compile(r"[^\W_]+")
_K1 = 1.2
_B = 0.75
_NAME_WEIGHT = 2
_MAX_RESULTS = 8
_ACTIVATION_TOOL = "activate_defer_mcp_tools"
_MCP_TOOL_NAME = r"mcp__[a-zA-Z0-9_-]+__[a-zA-Z0-9_-]+"
_RESULT_PREFIX = r"(?:【工具调用】[^\n]*\n\n)?"
_ACTIVE_TOOLS_RESULT = re.compile(
    _RESULT_PREFIX + rf"<active_mcp_tools>\n((?:{_MCP_TOOL_NAME}\n)*)</active_mcp_tools>(?=\n|\Z)"
)


def active_defer_mcp_tool_names(messages: Sequence[dict[str, Any]]) -> tuple[str, ...]:
    """按上下文顺序合并仍保留的搜索命中。"""
    names: dict[str, None] = {}
    calls: dict[str, str] = {}
    for message in messages:
        role = message.get("role")
        if role == "tool":
            call_id = message.get("tool_call_id")
            name = calls.pop(call_id, None) if isinstance(call_id, str) else None
            content = message.get("content")
            if name == _ACTIVATION_TOOL and isinstance(content, str) and (match := _ACTIVE_TOOLS_RESULT.match(content)):
                names.update(dict.fromkeys(match[1].splitlines()))
            continue

        calls.clear()
        tool_calls = message.get("tool_calls")
        if role != "assistant" or not isinstance(tool_calls, list):
            continue
        for call in tool_calls:
            if not isinstance(call, dict) or not isinstance(call.get("id"), str):
                continue
            function = call.get("function")
            if isinstance(function, dict) and isinstance(name := function.get("name"), str):
                call_id = call["id"]
                calls[call_id] = "" if call_id in calls else name
    return tuple(names)


def _format_activation_result(selected: Sequence[str], connecting_servers: Sequence[str]) -> str:
    activation = "\n".join(("<active_mcp_tools>", *selected, "</active_mcp_tools>"))
    details = json.dumps(
        {"connecting_servers": connecting_servers},
        ensure_ascii=False,
        indent=2,
    )
    return f"{activation}\n\n{details}"


def _tokens(text: str) -> list[str]:
    text = _CAMEL_BOUNDARY.sub(" ", text)
    text = _HAN_CHARACTER.sub(r" \1 ", text)
    words = _WORD.findall(text.casefold())
    return words + [f"{left} {right}" for left, right in pairwise(words)]


class ToolSearchIndex:
    """BM25 over names and descriptions, with deterministic tie-breaking."""

    def __init__(self, tools: Mapping[str, RegisteredTool]) -> None:
        self._postings: dict[str, list[tuple[str, int]]] = {}
        lengths = {}
        for name, tool in tools.items():
            name_tokens = Counter(_tokens(name.removeprefix("mcp__")))
            name_tokens |= Counter(_tokens(getattr(tool.func, "mcp_original_name", name)))
            counts = Counter({term: frequency * _NAME_WEIGHT for term, frequency in name_tokens.items()})
            counts.update(_tokens(tool.tool_json["function"].get("description") or ""))
            lengths[name] = counts.total()
            for term, frequency in counts.items():
                self._postings.setdefault(term, []).append((name, frequency))

        average = (sum(lengths.values()) or 1) / max(len(lengths), 1)
        self._length_norm = {
            name: _K1 * (1 - _B + _B * length / average) for name, length in lengths.items()
        }

    def search(self, query: str, *, limit: int) -> list[str]:
        scores: Counter[str] = Counter()
        total = len(self._length_norm)
        for term in sorted(set(_tokens(query))):
            matches = self._postings.get(term, ())
            frequency = len(matches)
            inverse_frequency = math.log1p((total - frequency + 0.5) / (frequency + 0.5))
            for name, count in matches:
                weight = count * (_K1 + 1) / (count + self._length_norm[name])
                scores[name] += inverse_frequency * weight

        return sorted(scores, key=lambda name: (-scores[name], name))[:limit]


class ActivateDeferMCPToolsArgs(BaseModel):
    query: str = Field(
        pattern=r"\S",
        description=(
            "根据已加载的对应技能选择服务和工具。知道完整注册名时直接填写，例如 `mcp__lightpanda__markdown`。"
            "需要搜索时，填写服务名和关键词，例如 `lightpanda 网页正文`。"
            "只填服务名时，按工具注册名排序取前 `limit` 项。"
        ),
    )
    limit: int | None = Field(
        default=None, strict=True, ge=1, le=_MAX_RESULTS,
        description=(
            f"限制本次搜索激活的工具数，接受 1 到 {_MAX_RESULTS} 的整数。"
            f"省略或传 `null` 时使用 {_MAX_RESULTS}。只需要一个工具时可传 `1`。"
        ),
    )


def build_activate_defer_mcp_tools(
    provider: Any,
    *,
    registrations: Sequence[MCPServerRegistration],
) -> Callable[[ActivateDeferMCPToolsArgs], Awaitable[str]]:
    servers = {
        normalize_mcp_server_name(registration.config.server_name): registration for registration in registrations
    }

    async def activate_defer_mcp_tools(args: ActivateDeferMCPToolsArgs) -> str:
        """当当前工具列表里没有合适的工具时，搜索并激活延迟加载的 MCP 工具。

        激活前，用 `read_skill` 读取当前会话中该服务的技能，再按技能说明搜索或精确激活工具。
        当前会话缺少对应技能时，向用户说明该服务暂时无法按需激活。

        从下一次模型请求起，可按 `<active_mcp_tools>` 中的完整注册名调用工具。
        搜索调用及其结果保留在当前上下文期间，激活的工具会继续可用。

        如果没找到所需工具，且目标服务出现在 `connecting_servers` 中，
        说明服务仍在连接或发现工具，可以稍后重试。
        """
        connecting_servers = [
            name for name, registration in servers.items() if registration.get_status()["status"] == "connecting"
        ]
        query = args.query.strip()
        limit = args.limit if args.limit is not None else _MAX_RESULTS
        searchable_tools = provider.total_defer_mcp_tools
        parts = query.split(maxsplit=1)
        if re.fullmatch(_MCP_TOOL_NAME, query):
            names = [query] if query in searchable_tools else []
        elif parts and parts[0] in servers:
            service_name = parts[0]
            searchable_tools = {
                name: tool for name, tool in searchable_tools.items() if tool.mcp_server_name == service_name
            }
            if len(parts) == 1:
                names = sorted(searchable_tools)[:limit]
            else:
                names = ToolSearchIndex(searchable_tools).search(parts[1], limit=limit)
        else:
            names = ToolSearchIndex(searchable_tools).search(query, limit=limit)
        return _format_activation_result(names, connecting_servers)

    return activate_defer_mcp_tools

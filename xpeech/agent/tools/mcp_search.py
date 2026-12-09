from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from ...provider.schema import RegisteredTool

if TYPE_CHECKING:
    from .mcp_client import MCPServerRegistration

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_HAN_CHARACTER = re.compile(r"([㐀-䶿一-鿿\U00020000-\U000323af])")
_WORD = re.compile(r"[^\W_]+")
_K1 = 1.2
_B = 0.75
_NAME_WEIGHT = 2
_MAX_ACTIVE = 8
_MAX_ADDITIONAL = 16
_ACTIVE_TOOLS_RESULT = re.compile(
    r"(?:【工具调用】[^\n]*\n\n)?<active_mcp_tools>\n"
    rf"((?:mcp__[a-zA-Z0-9_-]+__[a-zA-Z0-9_-]+\n){{0,{_MAX_ACTIVE}}})</active_mcp_tools>(?=\n|\Z)"
)


@dataclass(frozen=True)
class ToolSearchResult:
    message_index: int
    call: dict[str, Any]
    active_names: tuple[str, ...]


def _tool_search_call_id(call: Any) -> str | None:
    if not isinstance(call, dict) or not isinstance(call.get("id"), str):
        return None
    function = call.get("function")
    if isinstance(function, dict) and function.get("name") == "tool_search":
        return call["id"]
    return None


def remove_tool_search_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """移除工具搜索调用及对应结果，保留同一条消息中的正文和其他调用。"""
    filtered = []
    search_ids: set[str] = set()
    for message in messages:
        role = message.get("role")
        if role == "assistant":
            search_ids.clear()
            calls = message.get("tool_calls")
            if isinstance(calls, list):
                other_calls = []
                for call in calls:
                    if (call_id := _tool_search_call_id(call)) is None:
                        other_calls.append(call)
                    else:
                        search_ids.add(call_id)
                if search_ids:
                    message = message.copy()
                    if other_calls:
                        message["tool_calls"] = other_calls
                    elif message.get("content"):
                        del message["tool_calls"]
                    else:
                        continue
        elif role == "tool":
            call_id = message.get("tool_call_id")
            if isinstance(call_id, str) and call_id in search_ids:
                continue
        filtered.append(message)
    return filtered


def find_last_tool_search(messages: Sequence[dict[str, Any]]) -> ToolSearchResult | None:
    """从最近的有效 tool_search 结果返回消息位置、对应调用和激活名单。"""
    results: dict[str, tuple[int, tuple[str, ...]]] = {}
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.get("role") == "tool":
            call_id = message.get("tool_call_id")
            content = message.get("content")
            if isinstance(call_id, str) and isinstance(content, str) and (match := _ACTIVE_TOOLS_RESULT.match(content)):
                results.setdefault(call_id, (index, tuple(match[1].splitlines())))
        elif message.get("role") == "assistant" and results:
            tool_calls = message.get("tool_calls")
            calls = {}
            for call in tool_calls if isinstance(tool_calls, list) else ():
                if (call_id := _tool_search_call_id(call)) is not None:
                    calls[call_id] = call
            for call_id, (result_index, names) in results.items():
                if call_id in calls:
                    return ToolSearchResult(result_index, calls[call_id], names)
            results.clear()
    return None


def _tokens(text: str) -> list[str]:
    text = _CAMEL_BOUNDARY.sub(" ", text)
    text = _HAN_CHARACTER.sub(r" \1 ", text)
    words = _WORD.findall(text.casefold())
    return words + [f"{left} {right}" for left, right in zip(words, words[1:])]


class ToolSearchIndex:
    """BM25 over names and descriptions, with deterministic tie-breaking."""

    def __init__(self, tools: Mapping[str, RegisteredTool]) -> None:
        self._postings: dict[str, list[tuple[str, int]]] = {}
        lengths = {}
        for name, tool in tools.items():
            # The registered name includes the server, while the original name may
            # preserve separators or words dropped when shortening the identifier.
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

    def search(self, query: str) -> list[str]:
        scores: Counter[str] = Counter()
        total = len(self._length_norm)
        for term in sorted(set(_tokens(query))):
            matches = self._postings.get(term, ())
            frequency = len(matches)
            inverse_frequency = math.log1p((total - frequency + 0.5) / (frequency + 0.5))
            for name, count in matches:
                weight = count * (_K1 + 1) / (count + self._length_norm[name])
                scores[name] += inverse_frequency * weight

        exact = query.strip()
        if exact in self._length_norm:
            scores[exact] = math.inf
        return sorted(scores, key=lambda name: (-scores[name], name))[:_MAX_ACTIVE + _MAX_ADDITIONAL]


class ToolSearchArgs(BaseModel):
    query: str = Field(pattern=r"\S", description="工具名称、动作或业务对象的关键词。")


def build_tool_search(
    provider: Any,
    *,
    registrations: Sequence[MCPServerRegistration],
) -> Callable[[ToolSearchArgs], Awaitable[str]]:
    async def tool_search(args: ToolSearchArgs) -> str:
        """查找并激活尚未出现在工具列表里的延迟 MCP 工具。任务需要某个延迟 MCP 的能力且当前没有合适工具时，先调用本工具。

        可以根据 query_unloaded_mcp_servers 工具描述中的服务用途选择服务，再用服务名、动作或业务对象的关键词搜索。
        用本次搜索的前 8 个命中替换已激活的延迟 MCP 工具，零命中时清空。
        <active_mcp_tools> 列出本次激活的工具名。已注册的工具从下一次模型请求起可直接调用。
        其余命中最多列出 16 个名称，可用完整名称再次搜索并激活。返回值也列出本次跳过的、正在连接的延迟 MCP 服务。
        """
        connecting_servers = []
        ready_names = set()
        for registration in registrations:
            status = registration.get_status()
            if status["status"] == "connecting":
                connecting_servers.append(registration.config.server_name)
            elif status["status"] == "ready":
                ready_names.update(status["tools"])
        searchable_tools = {
            name: tool for name, tool in provider.deferred_mcp_tools.items()
            if tool is not None and name in ready_names
        }
        names = ToolSearchIndex(searchable_tools).search(args.query)
        selected = provider.set_active_mcp_tools(names[:_MAX_ACTIVE])
        additional = names[_MAX_ACTIVE:]

        sections = ["\n".join(("<active_mcp_tools>", *selected, "</active_mcp_tools>"))]
        if additional:
            sections.append("其他匹配的 MCP 工具\n\n" + "\n".join(f"- `{name}`" for name in additional))
        if not names:
            sections.append("没有匹配的 MCP 工具。")
        if connecting_servers:
            sections.append("以下 MCP 正在连接，本次未搜索\n\n" + "\n".join(f"- `{name}`" for name in connecting_servers))
        return "\n\n".join(sections)

    return tool_search

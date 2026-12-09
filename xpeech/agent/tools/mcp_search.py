from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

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
    rf"((?:mcp_[a-zA-Z0-9_-]+\n){{0,{_MAX_ACTIVE}}})</active_mcp_tools>(?=\n|\Z)"
)


@dataclass(frozen=True)
class ToolSearchResult:
    message_index: int
    call: dict[str, Any]
    active_names: tuple[str, ...]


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
                if not isinstance(call, dict) or not isinstance(call.get("id"), str):
                    continue
                function = call.get("function")
                if isinstance(function, dict) and function.get("name") == "tool_search":
                    calls[call["id"]] = call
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

    def __init__(self, tools: Mapping[str, Any]) -> None:
        self._postings: dict[str, list[tuple[str, int]]] = {}
        lengths = {}
        for name, tool in tools.items():
            # The registered name includes the server, while the original name may
            # preserve separators or words dropped when shortening the identifier.
            name_tokens = Counter(_tokens(name.removeprefix("mcp_")))
            if tool is not None:
                name_tokens |= Counter(_tokens(getattr(tool.func, "mcp_original_name", name)))
            counts = Counter({term: frequency * _NAME_WEIGHT for term, frequency in name_tokens.items()})
            if tool is not None:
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
    registrations: Sequence[MCPServerRegistration] = (),
) -> Callable[[ToolSearchArgs], Awaitable[str]]:
    async def tool_search(args: ToolSearchArgs) -> str:
        """查找并激活尚未出现在工具列表里的延迟 MCP 工具。任务需要某个延迟 MCP 的能力且当前没有合适工具时，先调用本工具。

        可以根据 query_mcp_status 工具描述中的服务用途选择服务，再用服务名、动作或业务对象的关键词搜索。
        用本次搜索的前 8 个命中替换已激活的延迟 MCP 工具，零命中时清空。
        <active_mcp_tools> 列出本次激活的工具名。已注册的工具从下一次模型请求起可直接调用。
        正在连接的工具在列表外单独说明。其余命中最多列出 16 个名称，可用完整名称继续搜索以精确激活。
        """
        tools = provider.deferred_mcp_tools
        connecting_names = {
            name
            for registration in registrations
            if registration.get_status()["status"] == "connecting"
            for name in registration.configured_tool_names()
            if name in tools and tools[name] is None
        }
        searchable_tools = {name: tool for name, tool in tools.items() if tool is not None or name in connecting_names}
        names = ToolSearchIndex(searchable_tools).search(args.query)
        selected = provider.set_active_mcp_tools(names[:_MAX_ACTIVE])
        additional = names[_MAX_ACTIVE:]

        def format_match(name: str) -> str:
            """格式化命中项，并标记正在连接的工具。"""
            suffix = "（MCP 正在连接）" if name in connecting_names else ""
            return f"- `{name}`{suffix}"

        sections = ["\n".join(("<active_mcp_tools>", *selected, "</active_mcp_tools>"))]
        pending = [name for name in selected if name in connecting_names]
        if pending:
            sections.append("等待加载的 MCP 工具\n\n" + "\n".join(map(format_match, pending)))
        if additional:
            sections.append("其他匹配的 MCP 工具\n\n" + "\n".join(map(format_match, additional)))
        if not names:
            sections.append("没有匹配的 MCP 工具。")
        return "\n\n".join(sections)

    return tool_search

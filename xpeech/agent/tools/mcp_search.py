import math
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from pydantic import BaseModel, Field

from .mcp_client import MCPServerRegistration

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_HAN_CHARACTER = re.compile(r"([㐀-䶿一-鿿\U00020000-\U000323af])")
_WORD = re.compile(r"[^\W_]+")
_K1 = 1.2
_B = 0.75
_NAME_WEIGHT = 2
_MAX_ACTIVE = 8
_MAX_ADDITIONAL = 16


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
        """用本次搜索的前 8 个命中替换已激活的延迟 MCP 工具，零命中时清空。

        已注册的命中工具从下一次模型请求起可直接调用。正在连接的历史工具会标注状态。
        返回值列出其余命中的工具名称，最多 16 个，可用完整名称继续搜索以精确激活。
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
        selected = names[:_MAX_ACTIVE]
        provider.set_active_mcp_tools(selected)
        additional = names[_MAX_ACTIVE:]

        def format_match(name: str) -> str:
            """格式化命中项，并标记正在连接的工具。"""
            suffix = "（MCP 正在连接）" if name in connecting_names else ""
            return f"- `{name}`{suffix}"

        sections = []
        pending = [name for name in selected if name in connecting_names]
        if pending:
            sections.append("等待加载的 MCP 工具\n\n" + "\n".join(map(format_match, pending)))
        if additional:
            sections.append("其他匹配的 MCP 工具\n\n" + "\n".join(map(format_match, additional)))
        if sections:
            return "\n\n".join(sections)
        return "没有其他匹配的 MCP 工具。" if names else "没有匹配的 MCP 工具。"

    return tool_search

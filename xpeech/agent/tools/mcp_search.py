"""Rank and select deferred tools from the current Runner's MCP catalog."""

import asyncio
import math
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Collection, Mapping
from dataclasses import dataclass

from pydantic import BaseModel, Field

from .mcp_client import MCPServerRegistration, MCPToolBinding, MCPToolError

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_HAN_CHARACTER = re.compile(r"([\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af])")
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

    def __init__(self, tools: Mapping[str, MCPToolBinding]) -> None:
        self._postings: dict[str, list[tuple[str, int]]] = {}
        lengths = {}
        for name, binding in tools.items():
            # The registered name includes the server, while the original name may
            # preserve separators or words dropped when shortening the identifier.
            name_tokens = Counter(_tokens(name.removeprefix("mcp_")))
            name_tokens |= Counter(_tokens(binding.func.mcp_original_name))
            counts = Counter({term: frequency * _NAME_WEIGHT for term, frequency in name_tokens.items()})
            counts.update(_tokens(binding.schema["function"].get("description") or ""))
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


@dataclass(frozen=True)
class DeferredMCPServer:
    registration: MCPServerRegistration
    registered: asyncio.Task[list[MCPToolBinding]]

    @property
    def ready(self) -> bool:
        return (
            self.registered.done()
            and not self.registered.cancelled()
            and self.registered.exception() is None
            and self.registration.tools_ready
        )


class DeferredMCPTools:
    """Expose the shared discoveries through this Runner's filtered search catalog."""

    def __init__(self, servers: Mapping[str, DeferredMCPServer], registered_names: Collection[str]) -> None:
        self._servers = servers
        self._registered_names = registered_names
        self._ready_servers: tuple[str, ...] | None = None
        self._catalog: dict[str, MCPToolBinding] = {}
        self._index: ToolSearchIndex | None = None
        self._search_lock = asyncio.Lock()

    async def wait_for_discovery(self) -> None:
        await asyncio.gather(
            *(asyncio.shield(server.registered) for server in self._servers.values()),
            return_exceptions=True,
        )

    def _refresh_catalog(self) -> tuple[str, ...]:
        ready_servers = tuple(name for name, server in self._servers.items() if server.ready)
        if ready_servers != self._ready_servers:
            self._ready_servers = ready_servers
            self._catalog = {
                binding.func.__name__: binding
                for server_name in ready_servers
                for binding in self._servers[server_name].registered.result()
                if binding.func.__name__ in self._registered_names
            }
            self._index = None
        return ready_servers

    def available_names(self, names: list[str]) -> list[str]:
        if not names:
            return []
        self._refresh_catalog()
        return [name for name in names if name in self._catalog]

    async def search(self, query: str) -> list[str]:
        # Tool calls are started in model order. Serialize searches so an earlier
        # search finishes first even while shared discovery is still in flight.
        async with self._search_lock:
            await self.wait_for_discovery()
            ready_servers = self._refresh_catalog()
            if self._index is None:
                self._index = ToolSearchIndex(self._catalog)
            names = self._index.search(query)
            if not names and len(ready_servers) != len(self._servers):
                unavailable = sorted(self._servers.keys() - set(ready_servers))
                raise MCPToolError(f"MCP 工具搜索不完整，以下服务不可用：{', '.join(unavailable)}")
            return names


def build_tool_search(
    mcp_search: DeferredMCPTools, active_mcp_tools: list[str],
) -> Callable[[ToolSearchArgs], Awaitable[str]]:
    async def tool_search(args: ToolSearchArgs) -> str:
        """搜索延迟加载的 MCP 工具，最多激活前 8 个。

        激活列表从下一次模型请求起生效，每次成功搜索都会替换上一份列表。
        返回值列出其余命中的工具名称，最多 16 个，可用完整名称继续搜索。
        """
        names = await mcp_search.search(args.query)
        active_mcp_tools[:] = names[:_MAX_ACTIVE]
        additional = names[_MAX_ACTIVE:]
        if additional:
            return "其他匹配的 MCP 工具\n\n" + "\n".join(f"- `{name}`" for name in additional)
        return "没有其他匹配的 MCP 工具。" if names else "没有匹配的 MCP 工具。"

    return tool_search

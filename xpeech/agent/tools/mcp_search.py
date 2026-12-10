from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from ...provider.schema import RegisteredTool
from .mcp_client import mcp_server_name_for_model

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


class ActivateDeferMCPToolsArgs(BaseModel):
    query: str = Field(
        pattern=r"\S",
        description=(
            "在开头使用 query_unloaded_mcp_servers 返回的服务名，可限定服务，再追加工具名或用途关键词，"
            "例如 `crm export_customers` 或 `crm 导出客户`。"
            "已知工具的完整注册名时直接填写，例如 `mcp__crm__export_customers`。"
        ),
    )


def build_activate_defer_mcp_tools(
    provider: Any,
    *,
    registrations: Sequence[MCPServerRegistration],
) -> Callable[[ActivateDeferMCPToolsArgs], Awaitable[str]]:
    servers = {
        mcp_server_name_for_model(registration.config.server_name): registration for registration in registrations
    }

    async def activate_defer_mcp_tools(args: ActivateDeferMCPToolsArgs) -> str:
        """查找并激活尚未出现在工具列表里的延迟 MCP 工具。任务需要某个延迟 MCP 的能力且当前没有合适工具时，先调用本工具。

        可以根据 query_unloaded_mcp_servers 工具描述中的服务用途选择服务，再用服务名、动作或业务对象的关键词搜索。
        用本次搜索的前 8 个命中替换已激活的延迟 MCP 工具，零命中时清空。
        返回 JSON 对象，三个字段均为名称列表：
        - activated_tools：本次激活的工具的完整注册名，与下一次模型请求中的工具定义一致。
        - other_matches：其余最多 16 个候选，可用完整名称再次搜索。
        - connecting_servers：本次搜索跳过的、正在连接的延迟 MCP 服务名，与状态查询一致。
        """
        connecting_servers = []
        ready_names: set[str] = set()
        for server_name, registration in servers.items():
            status = registration.get_status()
            if status["status"] == "connecting":
                connecting_servers.append(server_name)
            elif status["status"] == "ready":
                ready_names.update(status["tools"])

        query = args.query.strip()
        service_name = query.split(maxsplit=1)[0] if query else ""
        requested_server = service_name if service_name in servers and query not in ready_names else None
        searchable_tools = {
            name: tool for name, tool in provider.total_defer_mcp_tools.items()
            if name in ready_names and (requested_server is None or tool.mcp_server_name == requested_server)
        }
        names = ToolSearchIndex(searchable_tools).search(query)
        if not names and requested_server is not None and query == service_name:
            names = sorted(searchable_tools)[:_MAX_ACTIVE + _MAX_ADDITIONAL]
        selected = provider.set_active_defer_mcp_tools(names[:_MAX_ACTIVE])
        return json.dumps(
            {
                "activated_tools": selected,
                "other_matches": names[_MAX_ACTIVE:],
                "connecting_servers": connecting_servers,
            },
            ensure_ascii=False,
            indent=2,
        )

    return activate_defer_mcp_tools

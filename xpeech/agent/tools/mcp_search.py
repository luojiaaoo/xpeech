from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field

from ...config.settings import normalize_mcp_server_name
from ...provider.schema import RegisteredTool, ToolRegistry
from .helper import get_tool_model_cls
from .interactions import ExecutionRequest

if TYPE_CHECKING:
    from .mcp_client import MCPServerRegistration

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_HAN_CHARACTER = re.compile(r"([㐀-䶿一-鿿\U00020000-\U000323af])")
_WORD = re.compile(r"[^\W_]+")
_K1 = 1.2
_B = 0.75
_NAME_WEIGHT = 2
_MAX_RESULTS = 8
_MCP_TOOL_NAME = r"mcp__[a-zA-Z0-9_-]+__[a-zA-Z0-9_-]+"


def _parameter_text(schema: Any) -> Iterator[str]:
    """索引参数名和说明，包括嵌套对象、数组及联合类型。"""
    if isinstance(schema, list):
        for branch in schema:
            yield from _parameter_text(branch)
    if not isinstance(schema, dict):
        return
    if isinstance(schema.get("description"), str):
        yield schema["description"]
    properties = schema.get("properties")
    if isinstance(properties, dict):
        for name, child in properties.items():
            yield name
            yield from _parameter_text(child)
    for key in ("items", "prefixItems", "anyOf", "oneOf", "allOf", "additionalProperties"):
        if key in schema:
            yield from _parameter_text(schema[key])


def _tokens(text: str) -> list[str]:
    text = _CAMEL_BOUNDARY.sub(" ", text)
    text = _HAN_CHARACTER.sub(r" \1 ", text)
    words = _WORD.findall(text.casefold())
    return words + [f"{left} {right}" for left, right in zip(words, words[1:])]


class ToolSearchIndex:
    """BM25 over names, descriptions and parameters, with deterministic tie-breaking."""

    def __init__(self, tools: Mapping[str, RegisteredTool]) -> None:
        self._postings: dict[str, list[tuple[str, int]]] = {}
        lengths = {}
        for name, tool in tools.items():
            name_tokens = Counter(_tokens(name.removeprefix("mcp__")))
            name_tokens |= Counter(_tokens(getattr(tool.func, "mcp_original_name", name)))
            counts = Counter({term: frequency * _NAME_WEIGHT for term, frequency in name_tokens.items()})
            function = tool.tool_json["function"]
            counts.update(_tokens(function.get("description") or ""))
            for field in _parameter_text(function.get("parameters")):
                counts.update(_tokens(field))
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


class ToolSearchArgs(BaseModel):
    query: str = Field(
        pattern=r"\S",
        description=(
            "知道完整注册名时直接填写，例如 `mcp__lightpanda__markdown`。"
            "可按服务名、工具名、用途或参数名搜索，例如 `lightpanda 网页正文`。"
            "只填服务名时，按工具注册名排序取前 `limit` 项。"
        ),
    )
    limit: int | None = Field(
        default=None, strict=True, ge=1, le=_MAX_RESULTS,
        description=(
            f"限制本次返回完整定义的工具数，接受 1 到 {_MAX_RESULTS} 的整数。"
            f"省略或传 `null` 时使用 {_MAX_RESULTS}。只需要一个工具时可传 `1`。"
        ),
    )


def build_tool_search(
    catalog: ToolRegistry,
    *,
    registrations: Sequence[MCPServerRegistration],
) -> Callable[[ToolSearchArgs], Awaitable[str]]:
    servers = {
        normalize_mcp_server_name(registration.config.server_name): registration for registration in registrations
    }

    async def tool_search(args: ToolSearchArgs) -> str:
        """查找延迟加载的 MCP 工具，返回工具名、说明和完整参数定义。

        根据 tools 中的 name 和 parameters 构造 tool_call 的 name 和 arguments。
        other_matches 仅列出更多匹配的名称，可按完整名称查询定义。
        如果目标服务在 connecting_servers 中，等待发现完成后重试。
        """
        connecting_servers = [
            name for name, registration in servers.items() if registration.get_status()["status"] == "connecting"
        ]
        query = args.query.strip()
        limit = args.limit or _MAX_RESULTS
        service, *keywords = query.split(maxsplit=1)
        if re.fullmatch(_MCP_TOOL_NAME, query):
            names = [query] if query in catalog else []
        elif service in servers:
            tools = {name: tool for name, tool in catalog.items() if tool.mcp_server_name == service}
            if keywords:
                names = ToolSearchIndex(tools).search(keywords[0], limit=2 * limit)
            else:
                names = sorted(tools)[:2 * limit]
        else:
            names = ToolSearchIndex(catalog).search(query, limit=2 * limit)

        return json.dumps({
            "tools": [catalog[name].tool_json["function"] for name in names[:limit]],
            "other_matches": names[limit:],
            "connecting_servers": connecting_servers,
        }, ensure_ascii=False, separators=(",", ":"))

    return tool_search


class ToolCallArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"\S", description="延迟加载的 MCP 工具完整注册名，区分大小写。")
    arguments: dict[str, Any] = Field(description="按目标工具的参数定义传入 JSON 对象。无参数时传空对象。")


def build_tool_call(catalog: ToolRegistry) -> Callable[..., Awaitable[str | list | ExecutionRequest]]:
    async def tool_call(args: ToolCallArgs) -> str | list | ExecutionRequest:
        """按完整注册名调用延迟加载的 MCP 工具。已知名称和参数时直接调用，缺少定义时用 tool_search 查询。"""
        tool = catalog.get(args.name)
        if tool is None:
            raise ValueError(f"当前会话没有可通过 tool_call 调用的工具 {args.name}，请用 tool_search 查询。")

        info = get_tool_model_cls(tool.func)
        if not info.has_pydantic_param:
            if args.arguments:
                raise ValueError(f"工具 {args.name} 无需参数，请传入空对象。")
            return await tool.func()
        parameters = info.model_cls.model_validate(args.arguments)
        result = await tool.func(parameters)
        if isinstance(result, ExecutionRequest):
            return ExecutionRequest(
                tool_name=args.name,
                arguments=args.arguments,
                execution_function=getattr(tool.func, "execution_function"),
            )
        return result

    return tool_call

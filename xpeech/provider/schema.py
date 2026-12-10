import asyncio
import json
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias, TypedDict

from pydantic import BaseModel, ConfigDict, Field


ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "default"]
ToolFunc: TypeAlias = Callable[..., Any]


@dataclass(frozen=True, slots=True)
class RegisteredTool:
    """A callable tool and the metadata needed to expose and execute it."""

    func: ToolFunc
    tool_json: dict[str, Any]
    source: Literal["system_tools", "mcp_tools"] = "system_tools"

    @property
    def mcp_server_name(self) -> str | None:
        """从已注册的 MCP 函数名读取服务名字段。"""
        if self.source != "mcp_tools":
            return None

        parts = getattr(self.func, "__name__", "").split("__", 2)
        if len(parts) == 3 and parts[0] == "mcp" and parts[1] and parts[2]:
            return parts[1]
        return None


ToolRegistry: TypeAlias = dict[str, RegisteredTool]


class LLMParameters(BaseModel):
    """Default generation and context parameters for the LLM."""

    model_config = ConfigDict(extra="forbid")

    max_tokens: int = Field(default=32768, gt=0)
    max_context_tokens: int = Field(default=200000, gt=0)
    temperature: float | None = Field(default=None, ge=0.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    repetition_penalty: float | None = Field(default=None, gt=0.0)
    reasoning_effort: ReasoningEffort | None = None

    def copy_with(self, overrides: "LLMParameters") -> "LLMParameters":
        """Return a copy with only explicitly set override fields applied."""

        updates = overrides.model_dump(include=overrides.model_fields_set)
        return self.model_copy(update=updates)


class Usage(TypedDict):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class ToolCallRequest(BaseModel):
    """A tool call request from the LLM."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolCallChunk:
    """A single tool-call delta from a streaming provider response."""

    index: int
    id: str | None = None
    name: str | None = None
    arguments: str | None = None


StreamChunk = tuple[Literal["reasoning_content", "content", "tool_calls"], str | ToolCallChunk]
EndChunk = tuple[Literal["reasoning_content_end", "content_end", "tool_calls_end"], None]
ChunkMix = StreamChunk | EndChunk


END_CHUNKS: dict[str, EndChunk] = {
    "reasoning_content": ("reasoning_content_end", None),
    "content": ("content_end", None),
    "tool_calls": ("tool_calls_end", None),
}


class LLMResponse:
    """Response from an LLM provider."""

    def __init__(
        self,
        *,
        iter_mix_chunks: AsyncGenerator[StreamChunk, None],
        tool_call_funcs: dict[str, ToolFunc],
    ) -> None:
        self._stream_done = asyncio.Event()
        self._chunks: list[ChunkMix] = []
        self._completion_callbacks: list[Callable[["LLMResponse"], None]] = []
        self.iter_mix_chunks = self._record(iter_mix_chunks)
        self.tool_call_funcs = tool_call_funcs
        self.finish_reason: str | None = None
        self.usage: Usage = {}

    def _record(self, source: AsyncGenerator[StreamChunk, None]) -> AsyncGenerator[ChunkMix, None]:
        async def _gen() -> AsyncGenerator[ChunkMix, None]:
            async with aclosing(source):
                previous_kind: str | None = None
                pending_content: list[StreamChunk] = []
                async for item in source:
                    kind, chunk = item
                    if isinstance(chunk, str) and not chunk:
                        continue

                    # 空白 content 先缓存：后面有可见内容时按原顺序补发，
                    # 如果先切换到其他类型，则整段空白内容直接丢弃。
                    if kind == "content" and isinstance(chunk, str) and not chunk.strip():
                        pending_content.append(item)
                        continue

                    # 将相同类型的连续块归在一起，并在切换类型时发出对应的结束标记。
                    if previous_kind is not None and previous_kind != kind:
                        end_chunk = END_CHUNKS[previous_kind]
                        self._chunks.append(end_chunk)
                        yield end_chunk

                    if kind == "content":
                        for pending_item in pending_content:
                            self._chunks.append(pending_item)
                            yield pending_item
                    pending_content.clear()

                    self._chunks.append(item)
                    yield item
                    previous_kind = kind
                if previous_kind is not None:
                    end_chunk = END_CHUNKS[previous_kind]
                    self._chunks.append(end_chunk)
                    yield end_chunk
                self._stream_done.set()
                for callback in self._completion_callbacks:
                    callback(self)

        return _gen()

    def add_completion_callback(self, callback: Callable[["LLMResponse"], None]) -> None:
        """Register a callback to run after the response stream is consumed."""
        if self._stream_done.is_set():
            raise RuntimeError("Cannot add callback after stream is done.")
        else:
            self._completion_callbacks.append(callback)

    def set_finish_reason(self, finish_reason: str) -> None:
        """Update the finish reason reported by the provider stream."""
        self.finish_reason = finish_reason

    def set_usage(self, usage: Usage) -> None:
        """Update token usage reported by the provider stream."""
        self.usage = usage

    @property
    def content(self) -> str | None:
        if not self._stream_done.is_set():
            raise ValueError("Content is not available until the stream is done.")
        # 空白 content 已在 _record 中丢弃，没有可见内容时为 None。
        return (
            "".join(
                chunk for kind, chunk in self._chunks if kind == "content" and isinstance(chunk, str)
            )
            or None
        )

    @property
    def reasoning(self) -> str:
        if not self._stream_done.is_set():
            raise ValueError("Reasoning is not available until the stream is done.")
        return "".join(
            chunk
            for kind, chunk in self._chunks
            if kind == "reasoning_content" and isinstance(chunk, str)
        )

    @property
    def tool_calls(self) -> list[ToolCallRequest]:
        if not self._stream_done.is_set():
            raise ValueError("Tool calls are not available until the stream is done.")
        tool_call_chunks = [
            chunk
            for kind, chunk in self._chunks
            if kind == "tool_calls" and isinstance(chunk, ToolCallChunk)
        ]
        if not tool_call_chunks:
            return []

        merged_calls: dict[int, dict[str, str]] = {}
        for chunk in tool_call_chunks:
            merged_call = merged_calls.setdefault(
                chunk.index,
                {"id": "", "name": "", "arguments": ""},
            )
            if chunk.id:
                merged_call["id"] = chunk.id
            if chunk.name:
                merged_call["name"] = chunk.name
            if chunk.arguments:
                merged_call["arguments"] += chunk.arguments

        tool_calls = []
        for index in sorted(merged_calls):
            merged_call = merged_calls[index]
            arguments = merged_call["arguments"]
            try:
                parsed_arguments = json.loads(arguments or "{}")
            except json.JSONDecodeError:
                parsed_arguments = {"raw": arguments}
            tool_calls.append(
                ToolCallRequest(
                    id=merged_call["id"],
                    name=merged_call["name"],
                    arguments=parsed_arguments,
                )
            )
        return tool_calls

    @property
    def has_tool_calls(self) -> bool:
        """Check if response contains tool calls."""
        if not self._stream_done.is_set():
            raise ValueError("Tool calls are not available until the stream is done.")
        return len(self.tool_calls) > 0

    async def flush(self) -> "LLMResponse":
        """Drain the stream and wait until the stream has finished."""
        async with aclosing(self.iter_mix_chunks) as chunks:
            async for _ in chunks:
                pass
        await self._stream_done.wait()
        return self

import functools
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import aclosing
from typing import Any

from fastapi import HTTPException, status
from openai import AsyncOpenAI
from pydantic import BaseModel

from ..agent.tools.helper import as_tool
from ..agent.tools.interactions import InteractionRequest
from ..utils.helper import ensure_async, token_counter
from .openai_stream import OpenAIStreamClient
from .schema import (
    LLMParameters,
    LLMResponse,
    RegisteredTool,
    StreamChunk,
    ToolCallChunk,
    ToolFunc,
    ToolRegistry,
)


class OpenAIProvider:
    """OpenAI 原生 SDK 的接口封装。"""

    def __init__(
        self,
        client: AsyncOpenAI,
        default_model: str,
        parameters: LLMParameters,
        support_image: bool = False,
        support_video: bool = False,
        support_json_output: bool = False,
    ):
        self.default_model = default_model
        self.parameters = parameters
        self.default_tools: ToolRegistry = {}
        self.deferred_mcp_tools: dict[str, RegisteredTool | None] = {}
        self._active_mcp_tools: tuple[str, ...] = ()
        self._active_mcp_tools_callbacks: list[Callable[[tuple[str, ...]], None]] = []
        self._support_image = support_image
        self._support_video = support_video
        self._support_json_output = support_json_output
        self._stream_client = OpenAIStreamClient(client)

    @property
    def default_context_token(self) -> int:
        """默认的上下文大小。"""

        return self.parameters.max_context_tokens

    @property
    def support_image(self) -> bool:
        """是否支持图片输入。"""

        return self._support_image

    @property
    def support_video(self) -> bool:
        """是否支持视频输入。"""

        return self._support_video

    @property
    def support_json_output(self) -> bool:
        """是否支持JSON输出。"""

        return self._support_json_output

    @property
    def active_mcp_tool_names(self) -> tuple[str, ...]:
        """按激活顺序返回工具名，包含仍在加载的工具。"""
        return self._active_mcp_tools

    def _build_function_tool(
        self,
        func_: Callable[[type[BaseModel] | None], str | list | InteractionRequest],
        *,
        tool_json: dict[str, Any] | None = None,
    ) -> RegisteredTool:
        def format_result(rt) -> str | list | InteractionRequest:
            if isinstance(rt, InteractionRequest):
                # 交互请求交由 Agent 主循环识别处理，原样透传。
                return rt
            if isinstance(rt, str) or (isinstance(rt, list) and all("type" in item for item in rt)):  # 必须是合法的消息
                return rt
            else:
                raise TypeError(f"Invalid return type: {type(rt)}")

        async_func = ensure_async(func_)

        @functools.wraps(func_)
        async def wrapper(*args, **kwargs) -> str | list | InteractionRequest:
            rt = await async_func(*args, **kwargs)
            return format_result(rt)

        return RegisteredTool(
            func=wrapper,
            tool_json=as_tool(func_) if tool_json is None else tool_json,
        )

    def _publish_tool(self, name: str, tool: RegisteredTool) -> None:
        """登记默认工具定义。"""
        self.default_tools[name] = tool

    def register_function_tool(
        self,
        func_: Callable[[type[BaseModel] | None], str | list],
    ) -> None:
        """注册普通函数工具，从函数生成 schema。"""

        self._publish_tool(func_.__name__, self._build_function_tool(func_))

    def register_mcp_tool(
        self,
        func_: Callable[[type[BaseModel] | None], str | list],
        *,
        tool_json: dict[str, Any],
        defer_loading: bool = False,
    ) -> None:
        """注册 MCP 函数。启用延迟加载时，工具在激活之前仅进入 MCP 目录。"""

        tool = self._build_function_tool(func_, tool_json=tool_json)
        registered = RegisteredTool(func=tool.func, tool_json=tool.tool_json, source="mcp_tools")
        name = func_.__name__
        if defer_loading:
            self.deferred_mcp_tools[name] = registered
        else:
            self._publish_tool(name, registered)

    def add_active_mcp_tools_changed_callback(self, callback: Callable[[tuple[str, ...]], None]) -> None:
        """注册回调，在每次设置激活名单时传入完整名单。"""
        self._active_mcp_tools_callbacks.append(callback)

    def set_active_mcp_tools(self, names: Sequence[str]) -> tuple[str, ...]:
        if not self._active_mcp_tools_callbacks:
            raise RuntimeError("An active MCP tools callback must be registered before activating MCP tools")
        active_names = tuple(name for name in dict.fromkeys(names) if name in self.deferred_mcp_tools)
        self._active_mcp_tools = active_names
        for callback in tuple(self._active_mcp_tools_callbacks):
            callback(active_names)
        return active_names

    async def _parse_tools(self, funcs: list[Callable[..., Any]]) -> ToolRegistry:
        """解析普通函数工具。"""

        tools: ToolRegistry = {}
        for func in funcs:
            tools[func.__name__] = self._build_function_tool(func)
        return tools

    async def _resolve_tools(
        self,
        tools: list[Callable[..., Any]] | None = None,
        *,
        remove_all_tools: bool = False,
        remove_default_tools: bool = False,
    ) -> ToolRegistry:
        """统一解析请求使用的工具，供模型调用和上下文统计复用。"""
        parsed_tools = await self._parse_tools(tools or [])
        if remove_all_tools:
            return {}
        if remove_default_tools:
            return parsed_tools
        active_mcp_tools: ToolRegistry = {}
        for name in self._active_mcp_tools:
            tool = self.deferred_mcp_tools.get(name)
            if tool is not None:
                active_mcp_tools[name] = tool
        return self.default_tools | active_mcp_tools | parsed_tools

    async def chat_count_tokens(
        self,
        messages: list[dict[str, Any]],
        tools: list[Callable[..., Any]] | None = None,
    ) -> int:
        """整包通过 vLLM 精确计算消息及启用的工具定义，供上下文压缩判断使用。"""
        registered_tools = await self._resolve_tools(tools)
        return await token_counter(messages, tools=[tool.tool_json for tool in registered_tools.values()] or None)

    async def chat_count_tool_tokens(self) -> dict[str, int]:
        """分别通过 vLLM 计算系统工具和 MCP 工具定义（含已激活的延迟工具）。"""
        counts = {}
        registered_tools = (await self._resolve_tools()).values()
        for source in ("system_tools", "mcp_tools"):
            schemas = [tool.tool_json for tool in registered_tools if tool.source == source]
            counts[source] = await token_counter(tools=schemas) if schemas else 0
        return counts

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[Callable[..., Any]] | None = None,
        parameters: LLMParameters | None = None,
        remove_all_tools: bool = False,
        remove_default_tools: bool = False,
        json_output: bool = False,
    ) -> LLMResponse:
        """调用模型；启用 JSON 输出且模型支持时，仅添加 response_format，不修改提示词。"""
        if json_output and not self.support_json_output:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="The configured model does not support JSON output",
            )
        parameters = self.parameters if parameters is None else self.parameters.copy_with(parameters)

        registered_tools = await self._resolve_tools(
            tools, remove_all_tools=remove_all_tools, remove_default_tools=remove_default_tools
        )
        tool_jsons = [tool.tool_json for tool in registered_tools.values()]
        tool_call_funcs = {name: tool.func for name, tool in registered_tools.items()}

        # 参数构建
        extra_body = {
            key: value
            for key, value in {
                "top_k": parameters.top_k,
                "min_p": parameters.min_p,
                "repetition_penalty": parameters.repetition_penalty,
            }.items()
            if value is not None
        }
        completion_kwargs = {
            "model": self.default_model,
            "messages": messages,
            "max_tokens": parameters.max_tokens,
            "temperature": parameters.temperature,
            "top_p": parameters.top_p,
            "presence_penalty": parameters.presence_penalty,
            "extra_body": extra_body or None,
            "response_format": {"type": "json_object"} if json_output else None,
            "reasoning_effort": parameters.reasoning_effort,
        }
        completion_kwargs = {key: value for key, value in completion_kwargs.items() if value is not None}

        # 注入工具
        if tool_jsons:
            completion_kwargs["tools"] = tool_jsons
            completion_kwargs["tool_choice"] = "auto"
        response = self._stream_client.create(**completion_kwargs)

        return self._parse_response(response, tool_call_funcs=tool_call_funcs)

    def _parse_response(
        self,
        response: AsyncGenerator[Any, None],
        tool_call_funcs: dict[str, ToolFunc],
    ) -> LLMResponse:
        """将 OpenAI 的流式响应解析为统一的混合内容流。"""
        response_holder: dict[str, LLMResponse] = {}

        async def iter_mix_chunks() -> AsyncGenerator[StreamChunk, None]:
            async with aclosing(response):
                async for chunk in response:
                    parsed_response = response_holder["response"]
                    usage = getattr(chunk, "usage", None)
                    if usage is not None:
                        parsed_response.set_usage(
                            {
                                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                                "completion_tokens": getattr(usage, "completion_tokens", None),
                                "total_tokens": getattr(usage, "total_tokens", None),
                            }
                        )

                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue

                    choice = choices[0]
                    if choice.finish_reason is not None:
                        parsed_response.set_finish_reason(choice.finish_reason)

                    delta = choice.delta
                    reasoning = getattr(delta, "reasoning", None)
                    if reasoning:
                        yield "reasoning", reasoning

                    content = getattr(delta, "content", None)
                    if content:
                        yield "content", content

                    for tool_call in getattr(delta, "tool_calls", None) or []:
                        index = getattr(tool_call, "index", 0) or 0
                        function = getattr(tool_call, "function", None)
                        yield (
                            "tool_calls",
                            ToolCallChunk(
                                index=index,
                                id=getattr(tool_call, "id", None),
                                name=getattr(function, "name", None),
                                arguments=getattr(function, "arguments", None),
                            ),
                        )

        parsed_response = LLMResponse(
            iter_mix_chunks=iter_mix_chunks(),
            tool_call_funcs=tool_call_funcs,
        )
        response_holder["response"] = parsed_response
        return parsed_response

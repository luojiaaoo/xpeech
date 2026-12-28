import asyncio
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from loguru import logger

from ..config.settings import settings
from ..exceptions import PathProtectionError
from ..provider.schema import ToolCallRequest, ToolFunc
from ..utils.file_io import LockedFile, ensure_path_async
from ..utils.helper import format_exception2llm, format_now
from .tools.helper import get_tool_model_cls
from .tools.postprocess import ToolExecutionResult, YieldRequest, check_noninteractive_result
from .tools.wait_tool import ToolTaskError
from .tools.wrappers.background import cancel_tool_calls, start_tool_call

TOOL_RESULT_DIRECTORY = "tool-results"
# read_file 是持久化结果的恢复路径。将其豁免，以避免出现“工具结果 -> read_file -> 另一个持久化工具结果”的循环。
# read_skill 直接返回完整技能正文。
# tool_search 的完整参数定义需要直接交给模型。
# wait_tool 取回的结果已由原工具处理。
TOOL_RESULT_OFFLOAD_EXEMPT_TOOLS = frozenset({"read_file", "read_skill", "tool_search", "wait_tool"})


class ToolExecutor:
    """解析并发执行模型请求的工具调用。"""

    def __init__(
        self,
        workspace: Path,
        max_result_chars: int,
        max_tool_timeout: float = settings.tool.max_tool_timeout,
    ) -> None:
        if max_result_chars < 1:
            raise ValueError("max_result_chars must be positive")
        if max_tool_timeout <= 0:
            raise ValueError("max_tool_timeout must be positive")
        self._workspace = workspace.resolve()
        self._max_result_chars = max_result_chars
        self._max_tool_timeout = max_tool_timeout

    async def _limit_text(self, tool_call_request: ToolCallRequest, text: str, max_chars: int) -> str:
        if len(text) <= max_chars:
            return text
        result_directory = self._workspace / TOOL_RESULT_DIRECTORY / format_now()
        await ensure_path_async(result_directory)
        result_path = result_directory / f"{tool_call_request.name}-{uuid4().hex[:12]}.txt"
        await LockedFile(result_path).write_text(text)
        saved_path = result_path.relative_to(self._workspace).as_posix()
        return (
            text[:max_chars] + f"\n\n... [tool result contains {len(text):,} characters; showing the first "
            f"{max_chars:,} characters]\nFull result saved to: {saved_path}"
        )

    async def execute_one(
        self,
        tool_call_request: ToolCallRequest,
        *,
        tool_call_funcs: dict[str, ToolFunc],
        not_interactive: bool,
        loop_count: int | None = None,
        session_metadata: dict[str, str] | None = None,
        user_id: str | None = None,
        sender_name: str | None = None,
        channel: str | None = None,
        session_id: str | None = None,
    ) -> ToolExecutionResult:
        """执行单个工具调用，并将异常转换为模型可读的结果。"""
        tool_call_func = tool_call_funcs.get(tool_call_request.name)

        async def invoke() -> Any:
            if tool_call_func is None:
                raise ValueError(f"Tool is not registered for this request: {tool_call_request.name}")
            return await self._call_tool_function(
                tool_call_func,
                tool_call_request,
                session_metadata=session_metadata,
                user_id=user_id,
                sender_name=sender_name,
                channel=channel,
                session_id=session_id,
            )

        return await self.run_tool_call(tool_call_request, invoke, loop_count=loop_count, not_interactive=not_interactive)

    async def execute_function(
        self,
        tool_call_request: ToolCallRequest,
        execution_function: Callable[..., Awaitable[Any]],
        arguments: dict[str, Any],
        *,
        loop_count: int | None = None,
        session_metadata: dict[str, str] | None = None,
        user_id: str | None = None,
        sender_name: str | None = None,
        channel: str,
        session_id: str | None = None,
    ) -> ToolExecutionResult:
        """执行用户已确认的工具，由 AgentLoop 接管可能返回的 YieldRequest。"""

        async def invoke() -> Any:
            return await self._call_tool_function(
                execution_function,
                tool_call_request.model_copy(update={"arguments": arguments}),
                session_metadata=session_metadata,
                user_id=user_id,
                sender_name=sender_name,
                channel=channel,
                session_id=session_id,
            )

        execution = self.run_tool_call(tool_call_request, invoke, loop_count=loop_count, not_interactive=False)
        task, response = start_tool_call(tool_call_request, execution)
        try:
            return await response
        except asyncio.CancelledError:
            await cancel_tool_calls(task)
            raise

    async def _call_tool_function(
        self,
        tool_call_func: Callable[..., Awaitable[Any]],
        tool_call_request: ToolCallRequest,
        *,
        session_metadata: dict[str, str] | None = None,
        user_id: str | None = None,
        sender_name: str | None = None,
        channel: str | None,
        session_id: str | None = None,
    ) -> Any:
        """按工具声明组装运行时上下文并调用工具函数。"""
        model_info = get_tool_model_cls(tool_call_func)
        kwargs = {}
        if model_info.has_session_metadata:
            kwargs["session_metadata"] = session_metadata
        if model_info.has_user_id:
            kwargs["user_id"] = user_id
        if model_info.has_sender_name:
            kwargs["sender_name"] = sender_name
        if model_info.has_channel:
            kwargs["channel"] = channel
        if model_info.has_session_id:
            kwargs["session_id"] = session_id
        if model_info.has_tool_call_request:
            kwargs["tool_call_request"] = tool_call_request
        if not model_info.has_pydantic_param:
            return await tool_call_func(**kwargs)
        return await tool_call_func(model_info.model_cls(**tool_call_request.arguments), **kwargs)

    async def run_tool_call(
        self,
        tool_call_request: ToolCallRequest,
        invoke: Callable[[], Awaitable[Any]],
        *,
        loop_count: int | None = None,
        not_interactive: bool,
    ) -> ToolExecutionResult:
        """在超时保护内执行 invoke，并将异常转换为模型可读的结果。"""
        start_time = time.perf_counter()
        started_at = datetime.now().astimezone()
        logger.info(
            "Tool call started loop_count={} tool_name={} args={}",
            loop_count,
            tool_call_request.name,
            tool_call_request.arguments,
        )
        timeout_scope = asyncio.timeout(self._max_tool_timeout)
        try:
            async with timeout_scope:
                value = await invoke()
                if not_interactive:
                    check_noninteractive_result(value)
                if isinstance(value, str) and tool_call_request.name not in TOOL_RESULT_OFFLOAD_EXEMPT_TOOLS:
                    value = await self._limit_text(tool_call_request, value, self._max_result_chars)
        except Exception as exc:  # noqa: BLE001 - tool failures are returned to the model
            duration = time.perf_counter() - start_time
            if isinstance(exc, ToolTaskError):
                error = str(exc)
            elif isinstance(exc, TimeoutError) and timeout_scope.expired():
                error = f"Tool call timed out after {self._max_tool_timeout:g}s"
                logger.warning(
                    "Tool call timed out loop_count={} tool_name={} args={} timeout={}s duration={:.2f}s",
                    loop_count,
                    tool_call_request.name,
                    tool_call_request.arguments,
                    self._max_tool_timeout,
                    duration,
                )
            else:
                error = format_exception2llm(exc)
                if isinstance(exc, PathProtectionError):
                    logger.warning(
                        "Tool call failed loop_count={} tool_name={} args={} exception={} duration={:.2f}s",
                        loop_count,
                        tool_call_request.name,
                        tool_call_request.arguments,
                        error,
                        duration,
                    )
                else:
                    logger.exception(
                        "Tool call failed loop_count={} tool_name={} args={} duration={:.2f}s",
                        loop_count,
                        tool_call_request.name,
                        tool_call_request.arguments,
                        duration,
                    )
            return ToolExecutionResult(
                call=tool_call_request,
                value=error,
                succeeded=False,
                duration_seconds=duration,
                started_at=started_at,
            )
        else:
            duration = time.perf_counter() - start_time
            logger.info(
                "Tool call successfully loop_count={} tool_name={} duration={:.2f}s",
                loop_count,
                tool_call_request.name,
                duration,
            )
            return ToolExecutionResult(
                call=tool_call_request,
                value=value,
                succeeded=True,
                duration_seconds=duration,
                started_at=started_at,
            )

    async def execute(
        self,
        tool_calls: list[ToolCallRequest],
        loop_count: int | None = None,
        session_metadata: dict[str, str] | None = None,
        user_id: str | None = None,
        sender_name: str | None = None,
        session_id: str | None = None,
        *,
        channel: str | None = None,
        tool_call_funcs: dict[str, ToolFunc],
        not_interactive: bool,
        allow_background: bool,
    ) -> AsyncGenerator[ToolExecutionResult, None]:
        """并发执行工具调用。开启 allow_background 时，调用方负责接管 YieldRequest。"""

        # 生成器可能在 yield 处被关闭，不能跨 yield 持有 TaskGroup。
        # aclose() 注入的 GeneratorExit 会被 TaskGroup 包装成异常组。
        tasks = set()
        responses = []
        for call in tool_calls:
            execution = self.execute_one(
                call,
                tool_call_funcs=tool_call_funcs,
                not_interactive=not_interactive,
                loop_count=loop_count,
                session_metadata=session_metadata,
                user_id=user_id,
                sender_name=sender_name,
                channel=channel,
                session_id=session_id,
            )
            if allow_background:
                task, response = start_tool_call(call, execution)
            else:
                task = response = asyncio.create_task(execution)
            tasks.add(task)
            responses.append(response)
        try:
            for completed in asyncio.as_completed(responses):
                result = await completed
                if isinstance(result.value, YieldRequest):
                    # 此后由接收 YieldRequest 的主循环负责交接或取消。
                    tasks.discard(result.value.task)
                yield result
        finally:
            await cancel_tool_calls(*tasks)

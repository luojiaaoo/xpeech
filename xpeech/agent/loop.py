import time
from collections.abc import AsyncGenerator
from contextlib import aclosing
from itertools import count
from pathlib import Path
from typing import Any, ClassVar

import anyio
from fastapi import HTTPException, status
from loguru import logger

from ..config.settings import Mem0Config, settings
from ..provider.mem0_client import Mem0Client
from ..provider.openai_provider import OpenAIProvider
from ..provider.schema import LLMResponse, ToolCallRequest
from ..utils._model_messages import ReminderScope, remove_all_system_messages
from ..utils.database import get_async_database_engine
from .commands import CHAT_COMMANDS
from .compression import AUTOCOMPACT_BUFFER_TOKENS, ConversationCompressor
from .helper import append_turn_message
from .history import YamlHistoryRepository
from .memory import MemoryConsolidator, MemoryStore
from .model_anomaly import ModelAnomalyGuard
from .prompt.consolidation import SUMMARY_TOKENS
from .prompt.helper import build_system_reminder, build_user_prompt
from .prompt.system import build_context_messages
from .record import ConversationRecord, ConversationRecordRepository
from .server.context import get_request_id
from .server.schema import CommandReply, InboundMessage, InputText
from .server.session_guard import SessionInbox
from .token_usage import TokenUsage
from .tool_batch import PendingAnswer, ToolCallBatch
from .tool_executor import ToolExecutor
from .tool_messages import ToolMessages


class AgentLoop:
    """Agent循环处理逻辑。"""

    PENDING_ANSWERS: ClassVar[dict[tuple[str, str], PendingAnswer]] = {}

    def __init__(
        self,
        provider: OpenAIProvider,
        workspace: Path,
        channel: str,
        user_organization: str | None = None,
        *,
        mem0_config: Mem0Config | None = None,
    ):
        """初始化模型提供方、会话组件和循环配置。"""
        self.provider = provider
        self.workspace = workspace
        self.channel = channel
        self.user_organization = user_organization
        self.mem0 = Mem0Client(mem0_config if mem0_config is not None else settings.mem0)
        # 为压缩和模型输出预留空间，按模型窗口的 90% 扣除摘要预算和固定 buffer。
        self.max_accept_token = (
            int(self.provider.default_context_token * 0.9) - SUMMARY_TOKENS - AUTOCOMPACT_BUFFER_TOKENS
        )
        self.history = YamlHistoryRepository(
            settings.path.session_history_path,
            max_history_days=settings.llm.max_history_days,
        )
        self.records = ConversationRecordRepository(get_async_database_engine())
        self._model_call_count = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self.tool_executor = ToolExecutor(
            workspace=self.workspace,
            max_result_chars=settings.tool.max_result_chars,
            max_tool_timeout=settings.tool.max_tool_timeout,
        )
        self.compressor = ConversationCompressor(
            chat=self.chat,
            max_accept_tokens=self.max_accept_token,
            target_tokens=self.max_accept_token // 2,
            token_counter=self._count_context_tokens,
        )
        self.memory_consolidator = MemoryConsolidator(
            store=MemoryStore(workspace=self.workspace),
            chat=self.chat,
            execute_tools=self.tool_executor.execute,
        )

    async def tool_call(
        self,
        response: LLMResponse,
        messages_yaml: list[dict[str, Any]],
        loop_count: int,
        user_id: str,
        session_id: str,
        sender_name: str,
        channel: str,
        session_metadata: dict[str, str] | None = None,
        turn_messages: list[dict[str, Any]] | None = None,
        *,
        not_interactive: bool,
    ) -> AsyncGenerator[dict[str, str], None]:
        """记录本批调用，按完成顺序推送交互事件和工具结果。"""
        calls = response.tool_calls
        logger.info("Processing tool calls loop_count={} count={}", loop_count, len(calls))
        # 初始化 messages_yaml / turn_messages
        messages = ToolMessages(messages_yaml, turn_messages)
        # tools 调用事件
        yield messages.start(response.content, calls)

        batch = ToolCallBatch(
            executor=self.tool_executor,
            tool_call_funcs=response.tool_call_funcs,
            pending_answers=self.PENDING_ANSWERS,
            loop_count=loop_count,
            user_id=user_id,
            session_id=session_id,
            sender_name=sender_name,
            channel=channel,
            session_metadata=session_metadata,
            not_interactive=not_interactive,
        )
        async with aclosing(batch.stream(calls)) as items:
            async for item in items:
                if isinstance(item, dict):
                    yield item
                else:
                    for event in messages.result(item):
                        yield event
        messages.finish()

    # ----------------- agent loop run -----------------

    async def run(
        self,
        message: InboundMessage,
        *,
        not_interactive: bool,
        inbox: SessionInbox | None = None,
    ):
        """运行 Agent 循环，在下一次模型调用前注入追加消息。"""
        start_time = time.perf_counter()
        request_id = get_request_id()
        if request_id is None:
            raise RuntimeError("Agent run requires a request_id")
        logger.info("Agent run started workspace={}", self.workspace)

        # 用户命令拦截器
        if not not_interactive and (command := message.command_text()) is not None:
            command_parts = command.split(maxsplit=1)
            command_name = command_parts[0]
            handler = CHAT_COMMANDS.get(command_name)
            if handler is None:
                reply = CommandReply(
                    type="raw",
                    content=f"Oops! I don't recognize {command}. Try entering /help for a list of commands.",
                )
            else:
                reply = await handler.execute(self, message)

            yield {"event": "command", "context": reply.model_dump_json()}
            if handler is None or not handler.accepts_prompt or len(command_parts) == 1:
                return

            # 将命令后的内容作为清空上下文后的第一条用户消息。
            message.content[0].text = command_parts[1].strip()

        user_question = self._user_text(message)
        history_messages = (
            []
            if not_interactive
            else await self.history.load(message.user_id, message.session_id, channel=message.channel)
        )
        context_messages = await build_context_messages(
            workspace=self.workspace,
            user_id=message.user_id,
            channel=self.channel,
            user_organization=self.user_organization,
            not_interactive=not_interactive,
        )
        base_dynamic_message = context_messages.dynamic_system_message
        memories = await self.mem0.recall(message.user_id, user_question)
        if memories:
            await context_messages.refresh_dynamic_reminder(memories)
        memory_inputs = [user_question]
        messages_yaml = [context_messages.system_message, *remove_all_system_messages(history_messages)]
        dynamic_system_message = context_messages.dynamic_system_message
        if dynamic_system_message is not None:
            messages_yaml.append(dynamic_system_message)
        # 时间戳标记真实用户请求，压缩时按完整回合切分。
        turn_messages: list[dict[str, Any]] = []
        append_turn_message(
            messages_yaml, turn_messages,
            await build_user_prompt(message=message, workspace=self.workspace),
        )

        try:
            if inbox is not None:
                inbox.start()
            final_content = None
            final_content_error = False
            anomaly_guard = ModelAnomalyGuard()
            for loop_count in count():
                # 判断是否需要压缩
                if await self.compressor.should_compress(messages_yaml):
                    reply = CommandReply(type="raw", content="♻️ 压缩上下文中，请稍等...")
                    yield {"event": "command", "context": reply.model_dump_json()}
                    await self.memory_consolidator.consolidate(messages_yaml)
                    messages_yaml = await self.compressor.compress(messages_yaml)

                for reminder in anomaly_guard.take_reminders():
                    append_turn_message(messages_yaml, turn_messages, reminder)

                logger.info("Calling provider chat loop_count={}", loop_count)

                try:
                    response = await self.chat(
                        messages=messages_yaml,
                        json_output=message.json_output,
                    )

                    async with aclosing(response.iter_mix_chunks) as chunks:
                        async for kind, chunk in chunks:
                            if kind == "reasoning" and isinstance(chunk, str):
                                yield {"event": "thinking", "context": chunk}
                            elif kind == "reasoning_end":
                                yield {"event": "thinking_end", "context": ""}
                            elif kind == "content" and isinstance(chunk, str):
                                yield {"event": "assistant", "context": chunk}
                            elif kind == "content_end":
                                yield {"event": "assistant_end", "context": ""}
                            elif (kind == "tool_calls" and isinstance(chunk, ToolCallRequest)) or (kind == "tool_calls_end"):
                                pass  # 工具调用事件在后续处理
                except HTTPException:
                    raise
                except Exception as exc:
                    logger.exception(
                        "Provider chat failed loop_count={}",
                        loop_count,
                    )
                    append_turn_message(
                        messages_yaml, turn_messages,
                        build_system_reminder(
                            f"The previous model call failed with this error: {exc}. "
                            "Please retry the request and adjust your approach if needed.",
                            scope=ReminderScope.CONVERSATION,
                        ),
                    )
                    raise HTTPException(
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        detail=str(exc),
                    ) from exc

                has_tool_calls = response.has_tool_calls
                logger.info(
                    "Provider chat completed loop_count={} has_tool_calls={}",
                    loop_count,
                    has_tool_calls,
                )

                if has_tool_calls:
                    async with aclosing(self.tool_call(
                        response,
                        messages_yaml,
                        loop_count,
                        message.user_id,
                        message.session_id,
                        message.sender_name,
                        session_metadata=message.session_metadata,
                        channel=message.channel,
                        turn_messages=turn_messages,
                        not_interactive=not_interactive,
                    )) as tool_events:
                        async for i in tool_events:
                            yield i
                else:
                    final_content = response.content

                # 获取 inbox 中的待处理消息。
                pending = []
                if inbox is not None:
                    pending = inbox.drain() if has_tool_calls else inbox.drain_or_close()

                # 只有没有工具调用且没有待处理消息时，才结束循环。
                if not (has_tool_calls or pending):
                    break

                if pending:
                    # 如果没有工具调用，则记录助手消息。
                    if not has_tool_calls and final_content is not None:
                        append_turn_message(
                            messages_yaml, turn_messages, {"role": "assistant", "content": final_content},
                        )
                    # 记录待处理消息。
                    for incoming in pending:
                        append_turn_message(
                            messages_yaml, turn_messages,
                            await build_user_prompt(message=incoming, workspace=self.workspace),
                        )
                    pending_text = [self._user_text(incoming) for incoming in pending]
                    memory_inputs.extend(pending_text)
                    recalled = await self.mem0.recall(message.user_id, "\n".join(pending_text))
                    if memories or recalled:
                        await context_messages.refresh_dynamic_reminder(recalled)
                    memories = recalled
                    if dynamic_system_message is not None:
                        messages_yaml.remove(dynamic_system_message)
                    dynamic_system_message = context_messages.dynamic_system_message
                    if dynamic_system_message is not None:
                        messages_yaml.insert(-1, dynamic_system_message)

                # 用户补充引导后，重新跟踪连续重复的工具调用。
                anomaly_guard.observe_tool_calls([] if pending else response.tool_calls)

            if final_content is None:
                final_content = "I've completed processing but have no response to give."
                final_content_error = True
                logger.warning("Agent loop finished without final content")

            # 先记录助手消息，再发送异常兜底内容。
            append_turn_message(messages_yaml, turn_messages, {"role": "assistant", "content": final_content})

            if final_content_error:
                yield {"event": "assistant", "context": final_content}
                yield {"event": "assistant_end", "context": ""}

        finally:
            # 取消请求时也保存已经加入上下文的消息。
            with anyio.CancelScope(shield=True):
                if inbox is not None:
                    inbox.close()
                    # 停止或异常时保留已接收但还没有处理的消息。
                    for incoming in inbox.drain():
                        append_turn_message(
                            messages_yaml, turn_messages,
                            await build_user_prompt(message=incoming, workspace=self.workspace),
                        )
                history_to_save = messages_yaml
                if memories and dynamic_system_message is not None:
                    history_to_save = messages_yaml.copy()
                    index = history_to_save.index(dynamic_system_message)
                    history_to_save[index:index + 1] = [base_dynamic_message] if base_dynamic_message is not None else []
                await self.history.save(
                    message.user_id,
                    message.session_id,
                    history_to_save,
                    channel=message.channel,
                )

        # 整个 loop 完成后只记录一次；中途入队的请求不单独创建 record。
        duration_s = time.perf_counter() - start_time
        record = ConversationRecord(
            user_id=message.user_id,
            session_id=message.session_id,
            request_id=request_id,
            channel=message.channel,
            sender_name=message.sender_name,
            user_question=user_question,
            model_response=final_content,
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            model_call_count=self._model_call_count,
            duration_s=duration_s,
        )
        await self.records.append(record, messages=turn_messages)
        if not final_content_error:
            await self.mem0.remember(message.user_id, "\n".join(memory_inputs))
        token_usage = TokenUsage(provider=self.provider, compression_threshold=self.max_accept_token)
        yield await token_usage.build_event(
            messages_yaml,
            prompt_counts=context_messages.token_counts,
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            model_call_count=self._model_call_count,
            duration_s=duration_s,
        )

        logger.info("Agent run completed")

    @staticmethod
    def _user_text(message: InboundMessage) -> str:
        return "\n".join(block.text for block in message.content if isinstance(block, InputText))

    async def _count_context_tokens(self, messages: list[dict[str, Any]]) -> int:
        """按 vLLM 整包计数判断是否需要压缩，与展示用的分项统计独立。"""
        return await self.provider.chat_count_tokens(messages=messages)

    async def chat(self, messages: list[dict[str, Any]], **kwargs) -> LLMResponse:
        """移除内部元数据后调用模型提供方。"""
        response = await self.provider.chat(messages=messages, **kwargs)
        self._model_call_count += 1
        response.add_completion_callback(self._record_usage)
        return response

    def _record_usage(self, response: LLMResponse) -> None:
        prompt_tokens = response.usage.get("prompt_tokens")
        completion_tokens = response.usage.get("completion_tokens")
        if prompt_tokens is None:
            logger.warning("Provider response missing prompt_tokens")
        if completion_tokens is None:
            logger.warning("Provider response missing completion_tokens")
        self._input_tokens += prompt_tokens or 0
        self._output_tokens += completion_tokens or 0

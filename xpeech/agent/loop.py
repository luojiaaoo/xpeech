import asyncio
import json
import time
from collections.abc import Coroutine
from contextlib import aclosing
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import count
from pathlib import Path
from typing import Any, ClassVar

import anyio
from fastapi import HTTPException, status
from loguru import logger

from ..config.settings import settings
from ..provider.openai_provider import OpenAIProvider
from ..provider.schema import LLMResponse, ToolCallRequest
from ..utils.answer import USER_TIMEOUT, build_execution_confirmation
from ..utils.database import get_async_database_engine
from ..utils.helper import token_counter
from .commands import CHAT_COMMANDS
from .compression import AUTOCOMPACT_BUFFER_TOKENS, ConversationCompressor
from .helper import strip_internal_message_metadata
from .history import YamlHistoryRepository
from .memory import MemoryConsolidator, MemoryStore
from .model_anomaly import ModelAnomalyGuard
from .prompt.consolidation import SUMMARY_TOKENS
from .prompt.context import build_context_messages
from .prompt.helper import (
    build_user_prompt,
    set_system_prompt,
)
from .prompt.system import build_system_prompt
from .record import ConversationRecord, ConversationRecordRepository
from .server.context import get_request_id
from .server.schema import CommandReply, InboundMessage, InputText
from .server.session_guard import SessionInbox
from .token_usage import TokenUsage
from .tool_executor import ToolExecutor
from .tools.postprocess import (
    ExecutionRequest,
    InteractivePostProcessRequest,
    NonInteractivePostProcessRequest,
    PostProcessRequest,
    QuestionRequest,
    SendFileRequest,
    ToolExecutionResult,
    WaitRequest,
    YieldRequest,
)
from .tools.wait_tool import RunningTask, running_receipt, wait_for_task
from .tools.wrappers.background import cancel_tool_calls, save_background_task


def _append_turn_message(
    messages_yaml: list[dict[str, Any]],
    turn_messages: list[dict[str, Any]] | None,
    message: dict[str, Any],
) -> None:
    """同步追加上下文和本轮独立归档，归档不受后续上下文压缩影响。"""
    messages_yaml.append(message)
    if turn_messages is not None:
        turn_messages.append(deepcopy(message))


@dataclass
class PendingAnswer:
    """保存等待用户回应时使用的事件和答复。"""

    event: asyncio.Event
    answer: str = ""


class AgentLoop:
    """Agent循环处理逻辑。"""

    PENDING_ANSWERS: ClassVar[dict[tuple[str, str], PendingAnswer]] = {}

    def __init__(
        self,
        provider: OpenAIProvider,
        workspace: Path,
        channel: str,
        user_organization: str | None = None,
    ):
        """初始化模型提供方、会话组件和循环配置。"""
        self.provider = provider
        self.workspace = workspace
        self.channel = channel
        self.user_organization = user_organization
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
        messages_yaml: list,
        loop_count: int,
        user_id: str,
        session_id: str,
        sender_name: str,
        channel: str,
        session_metadata: dict[str, str] | None = None,
        turn_messages: list[dict[str, Any]] | None = None,
        *,
        not_interactive: bool,
    ):
        """执行模型发起的工具调用，并逐步产生工具相关事件。"""
        logger.info(
            "Processing tool calls loop_count={} count={}",
            loop_count,
            len(response.tool_calls),
        )

        # 还原工具调用格式
        tool_call_dicts = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
            }
            for tc in response.tool_calls
        ]

        # 创建助手消息
        msg: dict[str, Any] = {"role": "assistant", "content": response.content or ""}
        if tool_call_dicts:
            msg["tool_calls"] = tool_call_dicts
        _append_turn_message(messages_yaml, turn_messages, msg)

        # 先记录，再输出；暂停在 yield 时，finally 仍能保存这条消息。
        yield {
            "event": "tool_call",
            "context": json.dumps([
                {"tool_call_id": i.id, "name": i.name, "arguments": i.arguments}
                for i in response.tool_calls
            ]),
        }

        # 执行工具调用
        with_metas = []

        def prepend_text(content: Any, text: str) -> Any:
            if isinstance(content, str):
                return f"{text}\n\n{content}"
            if isinstance(content, list):
                return [{"type": "text", "text": text}, *content]
            return content

        def append_tool_result_messages_yaml(
            tool_call: ToolCallRequest, result_: Any, *, started_at: datetime,
            duration_seconds: float,
        ):
            """将一次工具调用结果转换为对话历史消息。"""
            timing = f"【工具调用】发起时间：{started_at:%H:%M:%S}；耗时：{duration_seconds:.2f} 秒"
            result_ = prepend_text(result_, timing)
            # 创建工具调用结果消息
            if isinstance(result_, str):
                _append_turn_message(
                    messages_yaml, turn_messages,
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result_,
                    }
                )
            elif isinstance(result_, list):
                # 把带_meta属性的字典过滤出来
                others = []
                for i in result_:
                    if isinstance(i, dict) and "_meta" in i:
                        # 提取_meta属性，组装成消息
                        _meta = i.pop("_meta")
                        with_metas.extend([{"type": "text", "text": _meta}, i])
                    else:
                        others.append(i)
                _append_turn_message(
                    messages_yaml, turn_messages,
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": others,
                    }
                )

        # 从下方的 schedule(collect()) 开始读：collect 收集同批工具的返回值，
        # 普通结果和文件发送请求直接入队，需要交互或后台处理的交给独立协程。
        # 这样即使工具 A 在等用户答复，主循环也能先发出工具 B 的结果。

        # /answer 按 (user_id, session_id) 查找唯一的待答请求，同批提问和确认必须排队。
        interaction_lock = asyncio.Lock()
        # 主循环按入队顺序处理三种消息：
        # dict 是要发给用户的提问或确认，元组是 (工具结果, 是否经用户确认后执行)，
        # Task 表示一个收集或处理结果的协程已经结束。
        events = asyncio.Queue[dict[str, str] | tuple[ToolExecutionResult, bool] | asyncio.Task[None]]()
        workers: set[asyncio.Task[None]] = set()
        # 暂存执行器已移交、但处理协程还没来得及接手的工具任务。
        unclaimed: set[asyncio.Task[ToolExecutionResult]] = set()

        def schedule(coro: Coroutine[Any, Any, None]) -> None:
            worker = asyncio.create_task(coro)
            workers.add(worker)
            # 完成通知排在该协程的结果之后。主循环收到通知才移除 worker，
            # 避免最后一个协程结束时，队列里还有结果没发出去。
            worker.add_done_callback(events.put_nowait)

        async def interact(execution: ToolExecutionResult) -> tuple[ToolExecutionResult, float | None]:
            request = execution.value
            tool_call = execution.call
            async with interaction_lock:
                if isinstance(request, ExecutionRequest):
                    confirmation = build_execution_confirmation(tool_call, timeout_seconds=USER_TIMEOUT)
                    event = {"event": "execution_confirmation", "context": confirmation.model_dump_json()}
                elif isinstance(request, QuestionRequest):
                    confirmation = None
                    event = {"event": "question", "context": request.question.model_dump_json()}
                else:
                    raise TypeError(f"未处理的工具请求类型: {type(request).__name__} (tool={tool_call.name})")

                session_key = (user_id, session_id)
                pending = PendingAnswer(event=asyncio.Event())
                # 先登记再发送，确保用户立即回复时，/answer 也能找到并唤醒这里的等待者。
                self.PENDING_ANSWERS[session_key] = pending
                start = time.perf_counter()
                try:
                    events.put_nowait(event)
                    await asyncio.wait_for(pending.event.wait(), timeout=USER_TIMEOUT)
                    answer = pending.answer
                except TimeoutError:
                    logger.warning("User response timed out tool={}", tool_call.name)
                    answer = None
                finally:
                    self.PENDING_ANSWERS.pop(session_key, None)
                elapsed = time.perf_counter() - start

            # 普通提问直接把答复作为工具结果。只有用户确认执行时，才返回等待秒数供后续累加。
            if confirmation is None:
                return replace(
                    execution, value=answer if answer is not None else "User timeout answering the question",
                    succeeded=answer is not None, duration_seconds=elapsed,
                ), None
            if answer != "confirm":
                if answer is None:
                    error = "用户确认超时，工具未执行。"
                elif answer == "cancel":
                    error = "用户取消执行，工具未执行。"
                else:
                    error = "执行确认回复格式异常，工具未执行。"
                return replace(execution, value=error, succeeded=False, duration_seconds=elapsed), None

            # 此时已释放交互锁，执行工具期间可以继续询问下一个问题。
            executed = await self.tool_executor.execute_function(
                tool_call,
                response.tool_call_funcs[tool_call.name].execution_function,
                confirmation.arguments,
                loop_count=loop_count,
                session_metadata=session_metadata,
                user_id=user_id,
                sender_name=sender_name,
                channel=channel,
                session_id=session_id,
            )
            if isinstance(executed.value, PostProcessRequest) and not isinstance(executed.value, YieldRequest):
                raise TypeError(f"确认执行后不允许返回 {type(executed.value).__name__} (tool={tool_call.name})")
            return executed, elapsed

        async def process_background(execution: ToolExecutionResult) -> ToolExecutionResult:
            if isinstance(execution.value, YieldRequest):
                # 首次等待已结束，原工具仍在运行。登记成功后由后台保存最终结果。
                task = execution.value.task
                unclaimed.discard(task)
                try:
                    background_task_id = await save_background_task(user_id, session_id, task)
                except OSError:
                    # 登记失败时只等待这次调用，不阻塞同批其他结果。
                    logger.exception("Cannot create background task file, waiting for tool to finish")
                    return await task
            elif isinstance(execution.value, WaitRequest):
                # wait_tool 只查询已有任务。等待结束时若仍在运行，沿用原任务 ID。
                args = execution.value.args
                execution = await self.tool_executor.run_tool_call(
                    execution.call,
                    lambda: wait_for_task(args, user_id=user_id, session_id=session_id),
                    not_interactive=not_interactive,
                    loop_count=loop_count,
                )
                if not isinstance(execution.value, RunningTask):
                    return execution
                background_task_id = args.task_id
            else:
                raise TypeError(f"未处理的工具请求类型: {type(execution.value).__name__} (tool={execution.call.name})")

            return replace(execution, value=running_receipt(background_task_id), background_task_id=background_task_id)

        async def process_interactive(execution: ToolExecutionResult) -> None:
            started_at = execution.started_at
            execution, confirmation_seconds = await interact(execution)
            # 确认后执行的工具也可能转入后台。登记失败时要检查原工具的最终返回值。
            if isinstance(execution.value, YieldRequest):
                execution = await process_background(execution)
                if isinstance(execution.value, PostProcessRequest):
                    raise TypeError(f"确认执行后不允许返回 {type(execution.value).__name__} (tool={execution.call.name})")
            if confirmation_seconds is not None:
                execution = replace(
                    execution, started_at=started_at, duration_seconds=confirmation_seconds + execution.duration_seconds,
                )
            events.put_nowait((execution, confirmation_seconds is not None))

        async def process_noninteractive(execution: ToolExecutionResult) -> None:
            execution = await process_background(execution)
            events.put_nowait((execution, False))

        async def collect() -> None:
            async with aclosing(self.tool_executor.execute(
                response.tool_calls,
                tool_call_funcs=response.tool_call_funcs,
                allow_background=True,
                not_interactive=not_interactive,
                loop_count=loop_count,
                session_metadata=session_metadata,
                user_id=user_id,
                sender_name=sender_name,
                channel=channel,
                session_id=session_id,
            )) as executions:
                async for execution in executions:
                    request = execution.value
                    if not isinstance(request, PostProcessRequest):
                        events.put_nowait((execution, False))
                        continue

                    if isinstance(request, InteractivePostProcessRequest):
                        schedule(process_interactive(execution))
                    elif isinstance(request, NonInteractivePostProcessRequest):
                        # 发送文件只需主循环写历史并推送事件，无需启动协程。
                        if isinstance(request, SendFileRequest):
                            events.put_nowait((execution, False))
                            continue
                        if isinstance(request, YieldRequest):
                            unclaimed.add(request.task)
                        schedule(process_noninteractive(execution))
                    else:
                        raise TypeError(f"未处理的工具请求类型: {type(request).__name__} (tool={execution.call.name})")

        schedule(collect())
        try:
            while workers:
                item = await events.get()
                if isinstance(item, asyncio.Task):
                    workers.remove(item)
                    # 任务已经结束，直接取结果，让协程中的异常在主循环中抛出。
                    item.result()
                    continue
                if isinstance(item, dict):
                    yield item
                    continue

                # 由事件流按完成顺序统一写历史，交互等待不会暂停其他结果的发送。
                execution, confirmed = item
                tool_call = execution.call
                result = execution.value
                file_source = None
                background_task_id = execution.background_task_id
                if isinstance(result, SendFileRequest):
                    file_source = result.source
                    logger.info("Sending file {}", file_source)
                    result = f"文件已发送：{file_source}"
                elif isinstance(result, PostProcessRequest):
                    raise TypeError(f"未处理的工具请求类型: {type(result).__name__} (tool={tool_call.name})")

                history_result = result
                if confirmed:
                    history_result = prepend_text(result, "【用户确认后执行】用户已同意本次操作，工具随后才开始执行。")
                append_tool_result_messages_yaml(
                    tool_call, history_result, started_at=execution.started_at, duration_seconds=execution.duration_seconds,
                )
                if file_source is not None:
                    yield {"event": "send_file", "context": file_source}

                tool_call_result = {
                    "tool_call_id": tool_call.id,
                    "name": tool_call.name,
                    "result": result if background_task_id else history_result,
                    "duration_seconds": execution.duration_seconds,
                    "success": execution.succeeded,
                }
                if background_task_id:
                    tool_call_result["background_task_id"] = background_task_id
                yield {"event": "tool_call_result", "context": json.dumps(tool_call_result)}
        finally:
            # 事件流提前关闭时，取消收集和处理协程，再清理尚未接手的工具任务。
            # 已成功登记的后台任务继续运行，结果可通过 wait_tool 查询。
            for worker in workers:
                worker.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(*workers, return_exceptions=True)
                await cancel_tool_calls(*unclaimed)

        # 如果包含_meta属性，则把这类消息转成user消息
        if with_metas:
            _append_turn_message(
                messages_yaml, turn_messages,
                {
                    "role": "user",
                    "content": with_metas,
                }
            )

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

        history_messages = (
            []
            if not_interactive
            else await self.history.load(message.user_id, message.session_id, channel=message.channel)
        )
        # 固定系统提示词后按类型插入本轮最新的动态 user 上下文。
        system_prompt = await build_system_prompt(channel=self.channel)
        token_usage = TokenUsage(
            provider=self.provider,
            compression_threshold=self.max_accept_token,
            context_tokens={"系统提示词": await token_counter([system_prompt])},
        )
        context_messages = await build_context_messages(
            workspace=self.workspace,
            user_id=message.user_id,
            channel=self.channel,
            user_organization=self.user_organization,
            not_interactive=not_interactive,
            token_counts=token_usage.context_tokens,
        )
        messages_yaml = set_system_prompt(history_messages, system_prompt, context_messages)
        # 时间戳标记真实用户请求，压缩时按完整回合切分。
        turn_messages: list[dict[str, Any]] = []
        _append_turn_message(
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

                logger.info("Calling provider chat loop_count={}", loop_count)

                try:
                    response = await self.chat(
                        messages=anomaly_guard.prepare_messages(messages_yaml),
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
                    _append_turn_message(
                        messages_yaml, turn_messages,
                        {
                            "role": "user",
                            "content": (
                                f"The previous model call failed with this error: {exc}. "
                                "Please retry the request and adjust your approach if needed."
                            ),
                        }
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
                        _append_turn_message(
                            messages_yaml, turn_messages, {"role": "assistant", "content": final_content},
                        )
                    # 记录待处理消息。
                    for incoming in pending:
                        _append_turn_message(
                            messages_yaml, turn_messages,
                            await build_user_prompt(message=incoming, workspace=self.workspace),
                        )

                # 用户补充引导后，重新跟踪连续重复的工具调用。
                anomaly_guard.observe_tool_calls([] if pending else response.tool_calls)

            if final_content is None:
                final_content = "I've completed processing but have no response to give."
                final_content_error = True
                logger.warning("Agent loop finished without final content")

            # 先记录助手消息，再发送异常兜底内容。
            _append_turn_message(messages_yaml, turn_messages, {"role": "assistant", "content": final_content})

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
                        _append_turn_message(
                            messages_yaml, turn_messages,
                            await build_user_prompt(message=incoming, workspace=self.workspace),
                        )
                await self.history.save(
                    message.user_id,
                    message.session_id,
                    messages_yaml,
                    channel=message.channel,
                )

        # 整个 loop 完成后只记录一次；中途入队的请求不单独创建 record。
        user_question = "\n".join(
            input_content.text for input_content in message.content if isinstance(input_content, InputText)
        )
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
        yield await token_usage.build_event(
            messages_yaml,
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            model_call_count=self._model_call_count,
            duration_s=duration_s,
        )

        logger.info("Agent run completed")

    async def _count_context_tokens(self, messages: list[dict[str, Any]]) -> int:
        """按 vLLM 整包计数判断是否需要压缩，与展示用的分项统计独立。"""
        return await self.provider.chat_count_tokens(messages=strip_internal_message_metadata(messages))

    async def chat(self, messages: list[dict[str, Any]], **kwargs) -> LLMResponse:
        """移除内部元数据后调用模型提供方。"""
        response = await self.provider.chat(messages=strip_internal_message_metadata(messages), **kwargs)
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

"""单次模型响应中的并发工具调用及其后续交互。"""

import asyncio
import time
from collections.abc import AsyncGenerator, Coroutine
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from typing import Any
from uuid import uuid4

import anyio
from loguru import logger

from ..provider.schema import ToolCallRequest, ToolFunc
from ..utils import answer as answer_utils
from .tool_executor import ToolExecutor
from .tools.postprocess import (
    ExecutionRequest,
    PostProcessRequest,
    QuestionRequest,
    SendFileRequest,
    ToolExecutionResult,
    WaitRequest,
    YieldRequest,
)
from .tools.wait_tool import RunningTask, running_receipt, wait_for_task
from .tools.wrappers.background import cancel_tool_calls, save_background_task


@dataclass
class PendingAnswer:
    """供 /answer 唤醒当前会话的等待者。"""

    interaction_type: answer_utils.InteractionType
    interaction_id: str = field(default_factory=lambda: uuid4().hex)
    event: asyncio.Event = field(default_factory=asyncio.Event)
    answer: str = ""


type BatchItem = dict[str, str] | ToolExecutionResult


@dataclass(kw_only=True)
class ToolCallBatch:
    """并发处理一批工具，只有等待用户答复的阶段需要串行。"""

    executor: ToolExecutor
    tool_call_funcs: dict[str, ToolFunc]
    pending_answers: dict[tuple[str, str], PendingAnswer]
    loop_count: int
    user_id: str
    session_id: str
    sender_name: str
    channel: str
    session_metadata: dict[str, str] | None
    not_interactive: bool

    # 一次只能出一个用户问题
    _interaction_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    _events: asyncio.Queue[BatchItem | asyncio.Task[None]] = field(default_factory=asyncio.Queue, init=False)
    _workers: set[asyncio.Task[None]] = field(default_factory=set, init=False)
    # tool_executor 直接返回未运行完成的 Task，暂存在这里
    _unclaimed: set[asyncio.Task[ToolExecutionResult]] = field(default_factory=set, init=False)

    async def stream(self, calls: list[ToolCallRequest]) -> AsyncGenerator[BatchItem, None]:
        """按入队顺序返回交互事件和工具结果，关闭时保留已登记的后台任务。"""
        # 启动异步采集事件，将 Task 放入 _workers / _events，供主循环消费。
        self._schedule(self._collect(calls))
        try:
            while self._workers:
                item = await self._events.get()
                if isinstance(item, asyncio.Task):
                    # Task 是最后插入 remove 完毕代表循环结束
                    self._workers.remove(item)
                    item.result()
                else:
                    # 非 Task 类型的事件，直接 yield 给调用者。
                    yield item
        finally:
            for worker in self._workers:
                worker.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(*self._workers, return_exceptions=True)
                await cancel_tool_calls(*self._unclaimed)

    def _schedule(self, coro: Coroutine[Any, Any, None]) -> None:
        """调度一个协程作为 worker，并将其加入 _workers 和 _events。"""
        worker = asyncio.create_task(coro)
        self._workers.add(worker)
        worker.add_done_callback(self._events.put_nowait)

    async def _collect(self, calls: list[ToolCallRequest]) -> None:
        """异步采集工具执行结果，并将事件放入 _events。"""
        executions = self.executor.execute(
            calls,
            tool_call_funcs=self.tool_call_funcs,
            allow_background=True,
            not_interactive=self.not_interactive,
            loop_count=self.loop_count,
            session_metadata=self.session_metadata,
            user_id=self.user_id,
            sender_name=self.sender_name,
            channel=self.channel,
            session_id=self.session_id,
        )
        async with aclosing(executions):
            async for execution in executions:
                request = execution.value
                if isinstance(request, (QuestionRequest, ExecutionRequest, YieldRequest, WaitRequest)):
                    # 会有等待的行为，需要异步处理。
                    if isinstance(request, YieldRequest):
                        self._unclaimed.add(request.task)
                    self._schedule(self._process(execution))
                elif isinstance(request, SendFileRequest):
                    # 交给 ToolMessages 先记录结果，再推送 send_file 事件。
                    self._events.put_nowait(execution)
                else:
                    # 字符串和列表直接入队，由 stream 原样返回。
                    self._events.put_nowait(execution)

    async def _process(self, execution: ToolExecutionResult) -> None:
        """独立等待每个请求，避免阻塞同批其他工具的结果。"""
        request = execution.value
        if isinstance(request, QuestionRequest):
            answer, elapsed = await self._ask_then_wait(execution.call, request)
            result = replace(
                execution,
                value=answer if answer is not None else "User timeout answering the question",
                succeeded=answer is not None,
                duration_seconds=elapsed,
            )
        elif isinstance(request, ExecutionRequest):
            result = await self._confirm(execution, request)
        elif isinstance(request, YieldRequest):
            result = await self._register_background_task(execution, request)
        elif isinstance(request, WaitRequest):
            result = await self._wait_for_background_task(execution, request)
        else:
            raise TypeError(f"未处理的工具请求类型: {type(request).__name__} (tool={execution.call.name})")
        self._events.put_nowait(result)

    async def _ask_then_wait(
        self, call: ToolCallRequest, request: QuestionRequest | ExecutionRequest,
    ) -> tuple[str | None, float]:
        # 每次等待有独立 ID，同一会话的旧卡片不能回答下一次交互。
        async with self._interaction_lock:
            key = (self.user_id, self.session_id)
            if isinstance(request, QuestionRequest):
                pending = PendingAnswer(interaction_type="question")
                context = answer_utils.QuestionContext(
                    interaction_id=pending.interaction_id, questions=request.question.questions,
                )
            else:
                pending = PendingAnswer(interaction_type="execution_confirmation")
                context = answer_utils.ExecutionConfirmationContext(
                    interaction_id=pending.interaction_id, **request.confirmation.model_dump(),
                )
            self.pending_answers[key] = pending
            start = time.perf_counter()
            try:
                self._events.put_nowait({"event": pending.interaction_type, "context": context.model_dump_json()})
                await asyncio.wait_for(pending.event.wait(), timeout=answer_utils.USER_TIMEOUT)
                answer = pending.answer
            except TimeoutError:
                logger.warning("User response timed out tool={}", call.name)
                answer = None
            finally:
                self.pending_answers.pop(key, None)
            return answer, time.perf_counter() - start

    async def _confirm(self, execution: ToolExecutionResult, request: ExecutionRequest) -> ToolExecutionResult:
        call = execution.call
        answer, elapsed = await self._ask_then_wait(call, request)
        if answer != "confirm":
            if answer is None:
                error = "用户确认超时，工具未执行。"
            elif answer == "cancel":
                error = "用户取消执行，工具未执行。"
            else:
                error = "执行确认回复格式异常，工具未执行。"
            return replace(execution, value=error, succeeded=False, duration_seconds=elapsed)

        result = await self.executor.execute_function(
            call,
            self.tool_call_funcs[call.name].execution_function,
            request.confirmation.arguments,
            loop_count=self.loop_count,
            session_metadata=self.session_metadata,
            user_id=self.user_id,
            sender_name=self.sender_name,
            channel=self.channel,
            session_id=self.session_id,
        )
        if isinstance(result.value, YieldRequest):
            result = await self._register_background_task(result, result.value)
        # 登记失败时也要检查原调用的最终结果。
        if isinstance(result.value, PostProcessRequest):
            raise TypeError(f"确认执行后不允许返回 {type(result.value).__name__} (tool={call.name})")
        return replace(
            result, confirmed=True, started_at=execution.started_at, duration_seconds=elapsed + result.duration_seconds,
        )

    async def _register_background_task(
        self, execution: ToolExecutionResult, request: YieldRequest,
    ) -> ToolExecutionResult:
        self._unclaimed.discard(request.task)
        try:
            task_id = await save_background_task(self.user_id, self.session_id, request.task)
        except OSError:
            logger.exception("Cannot create background task file, waiting for tool to finish")
            return await request.task
        return replace(execution, value=running_receipt(task_id), background_task_id=task_id)

    async def _wait_for_background_task(
        self, execution: ToolExecutionResult, request: WaitRequest,
    ) -> ToolExecutionResult:
        result = await self.executor.run_tool_call(
            execution.call,
            lambda: wait_for_task(request.args, user_id=self.user_id, session_id=self.session_id),
            not_interactive=self.not_interactive,
            loop_count=self.loop_count,
        )
        if not isinstance(result.value, RunningTask):
            return result
        task_id = request.args.task_id
        return replace(result, value=running_receipt(task_id), background_task_id=task_id)

"""Interrupted Agent turns must be durable before their owner task exits."""

import asyncio
import json
from copy import copy, deepcopy
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock

import anyio
import httpx
import pytest
from fastapi import FastAPI, HTTPException

from xpeech.agent import execute
from xpeech.agent import loop as loop_module
from xpeech.agent.history import YamlHistoryRepository
from xpeech.agent.loop import AgentLoop
from xpeech.agent.model_anomaly import ModelAnomalyGuard
from xpeech.agent.prompt.system import ContextMessages
from xpeech.agent.prompt.helper import build_system_reminder, build_user_prompt
from xpeech.agent.runner import AgentRunner
from xpeech.agent.server.auth import require_user_jwt
from xpeech.agent.server.chat_streams import ChatStreams
from xpeech.agent.server.routes.chat import router
from xpeech.agent.server.schema import InboundMessage, InputText
from xpeech.agent.server.session_guard import SessionChatGuard, SessionInbox
from xpeech.agent.tool_executor import ToolExecutor
from xpeech.agent.tools.ask_user_question import ask_user_question
from xpeech.agent.tools.postprocess import ExecutionRequest, SendFileRequest
from xpeech.agent.tools.wait_tool import WaitToolArgs, result_dir, wait_for_task, wait_tool
from xpeech.agent.tools.wrappers import ExecutionConfirmationParam, ExecutionDecision, background, wrap_tool
from xpeech.config.settings import settings
from xpeech.provider.schema import LLMResponse, ToolCallChunk
from xpeech.utils._model_messages import UserMessageType
from xpeech.utils.answer import EXECUTION_DESCRIPTION, QuestionForm, build_execution_confirmation
from xpeech.utils.helper import ensure_async

QUESTION_FORM = QuestionForm.model_validate({"questions": [{
    "question": "是否继续？",
    "header": "选择",
    "options": [{"label": "继续", "description": "继续处理"}, {"label": "暂停", "description": "保持当前进度"}],
}]})


def response(*chunks, tool_call_funcs=None):
    async def stream():
        for chunk in chunks:
            yield chunk

    return LLMResponse(iter_mix_chunks=stream(), tool_call_funcs={} if tool_call_funcs is None else tool_call_funcs)


@pytest.fixture
def turn(monkeypatch, tmp_path):
    monkeypatch.setattr(settings.path, "cache_path", tmp_path / "cache")
    context = ContextMessages(system_message={"role": "system", "content": "sys"}, token_counts={})
    monkeypatch.setattr(loop_module, "build_context_messages", AsyncMock(return_value=context))
    monkeypatch.setattr(loop_module, "get_request_id", lambda: "test-request")
    monkeypatch.setattr(loop_module, "build_user_prompt", AsyncMock(return_value={"role": "user", "content": "hi"}))
    agent = AgentLoop.__new__(AgentLoop)
    agent.provider = SimpleNamespace(
        default_context_token=200_000, default_model="test",
        chat_count_tool_tokens=AsyncMock(return_value={"system_tools": 0, "mcp_tools": 0}),
    )
    agent.workspace = tmp_path
    agent.tool_executor = ToolExecutor(workspace=tmp_path, max_result_chars=1000)
    agent.channel = "test"
    agent.user_organization = None
    agent.history = YamlHistoryRepository(tmp_path / "history")
    agent.history.save = AsyncMock(wraps=agent.history.save)
    agent.compressor = SimpleNamespace(should_compress=AsyncMock(return_value=False))
    agent.chat = AsyncMock(return_value=response(("content", "answer")))
    agent.records = SimpleNamespace(append=AsyncMock())
    agent.max_accept_token = 1000
    agent._input_tokens = agent._output_tokens = agent._model_call_count = 0
    agent._count_context_tokens = AsyncMock(return_value=10)
    message = InboundMessage(
        user_id="user", session_id="018f0000-0000-7000-8000-000000000001", sender_name="Alice",
        channel="test", content=[InputText(text="hi")], session_metadata={}, files=[],
    )
    return agent, message


async def saved_turn(agent, message):
    agent.history.save.assert_awaited_once()
    return await agent.history.load(message.user_id, message.session_id, channel=message.channel)


@pytest.mark.asyncio
@pytest.mark.parametrize("request_kind", ["confirmation", "question", "background_question"])
async def test_noninteractive_turn_rejects_user_input_without_waiting(turn, request_kind):
    agent, message = turn

    async def restricted():
        pytest.fail("unconfirmed tool must not start")

    if request_kind == "confirmation":
        tool = wrap_tool(restricted, background=True, requires_confirmation=ExecutionConfirmationParam())
        arguments = {"execution_description": "测试", "yield_time_ms": 1000}
    else:
        tool = wrap_tool(ask_user_question, background=True) if request_kind == "background_question" else ask_user_question
        arguments = QUESTION_FORM.model_dump()
    agent.chat.side_effect = [
        response(("tool_calls", ToolCallChunk(
            index=0, id="request", name=tool.__name__, arguments=json.dumps(arguments),
        )), tool_call_funcs={tool.__name__: ensure_async(tool)}),
        response(("content", "done")),
    ]

    async with asyncio.timeout(3):
        events = [event async for event in agent.run(message, not_interactive=True)]
    assert not any(event["event"] in {"question", "execution_confirmation"} for event in events)
    assert (message.user_id, message.session_id) not in agent.PENDING_ANSWERS
    [result] = [json.loads(event["context"]) for event in events if event["event"] == "tool_call_result"]
    assert not result["success"] and "非交互模式" in result["result"]
    assert agent.chat.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(("rule_decision", "user_answer"), [
    (ExecutionDecision.ALLOW, None),
    (ExecutionDecision.DENY, None),
    (ExecutionDecision.CONFIRM, "confirm"),
    (ExecutionDecision.CONFIRM, "cancel"),
])
async def test_yield_only_after_approval_and_collect_with_wait_tool(turn, rule_decision, user_answer):
    agent, message = turn
    release = asyncio.Event()
    checks, calls, contexts, results, confirmations = [], [], [], [], []
    should_run = rule_decision is ExecutionDecision.ALLOW or user_answer == "confirm"

    async def check(payload):
        await asyncio.sleep(0)
        checks.append(json.loads(payload))
        return rule_decision

    async def slow():
        calls.append("started")
        await release.wait()
        return "original output"

    tool = wrap_tool(slow, background=True, requires_confirmation=ExecutionConfirmationParam(callback=check))

    async def chat(**kwargs):
        contexts.append(deepcopy(kwargs["messages"]))
        if len(contexts) == 1:
            return response(("tool_calls", ToolCallChunk(
                index=0, id="start", name="slow",
                arguments=json.dumps({"execution_description": "test", "yield_time_ms": 1000}),
            )), tool_call_funcs={"slow": tool})
        if should_run and len(contexts) == 2:
            release.set()
            task_id = json.loads(contexts[-1][-1]["content"].split("\n\n")[-1])["task_id"]
            return response(("tool_calls", ToolCallChunk(
                index=0, id="collect", name="wait_tool", arguments=json.dumps({"task_id": task_id}),
            )), tool_call_funcs={"wait_tool": wait_tool})
        return response(("content", "done"))

    agent.chat = chat
    async with asyncio.timeout(3):
        async for event in agent.run(message, inbox=SessionInbox(message), not_interactive=False):
            if event["event"] == "execution_confirmation":
                assert not calls
                confirmations.append(event)
                pending = agent.PENDING_ANSWERS[message.user_id, message.session_id]
                pending.answer = user_answer
                pending.event.set()
            if event["event"] == "tool_call_result":
                results.append(json.loads(event["context"]))

    saved = await saved_turn(agent, message)
    assert not any("<task-notification>" in str(m) for m in saved)
    assert checks == [{"execution_description": "test", "yield_time_ms": 1000}]
    assert len(confirmations) == (1 if user_answer is not None else 0)
    tool_ids = [m["tool_call_id"] for m in saved if m["role"] == "tool"]
    if should_run:
        assert calls == ["started"] and tool_ids == ["start", "collect"]
        assert results[0]["background_task_id"] == json.loads(results[0]["result"])["task_id"]
        assert ("【用户确认后执行】" in contexts[1][-1]["content"]) is (user_answer == "confirm")
        assert "background_task_id" not in results[-1]
        assert results[-1]["tool_call_id"] == "collect" and results[-1]["result"] == "original output"
        assert contexts[-1][-1]["content"].endswith("original output")
    else:
        assert not calls and tool_ids == ["start"] and not results[0]["success"]


@pytest.mark.asyncio
@pytest.mark.parametrize("not_interactive", [False, True])
@pytest.mark.parametrize("stop", [False, True])
async def test_next_turn_collects_background_task_from_history(turn, stop, not_interactive):
    agent, message = turn
    release = asyncio.Event()
    resumed = asyncio.Event()
    calls = []

    async def slow():
        calls.append("started")
        await release.wait()
        return "finished"

    async def chat(**kwargs):
        if kwargs["messages"][-1]["role"] == "tool":
            resumed.set()
            if stop:
                await asyncio.Event().wait()
            return response(("content", "running"))
        return response(("tool_calls", ToolCallChunk(
            index=0, id="start", name="slow", arguments='{"yield_time_ms":1000}',
        )), tool_call_funcs={"slow": wrap_tool(slow, background=True)})

    async def run_first_turn():
        inbox = None if not_interactive else SessionInbox(message)
        return [event async for event in agent.run(message, not_interactive=not_interactive, inbox=inbox)]

    async def follow_up(**kwargs):
        messages = kwargs["messages"]
        if messages[-1]["role"] == "tool":
            return response(("content", "done"))
        receipt = next(m for m in messages if m.get("tool_call_id") == "start")
        task_id = json.loads(receipt["content"].split("\n\n")[-1])["task_id"]
        release.set()
        return response(("tool_calls", ToolCallChunk(
            index=0, id="collect", name="wait_tool", arguments=json.dumps({"task_id": task_id}),
        )), tool_call_funcs={"wait_tool": wait_tool})

    agent.chat = chat
    key = (message.user_id, message.session_id)
    try:
        async with asyncio.timeout(3):
            owner = asyncio.create_task(run_first_turn())
            await resumed.wait()
            if stop:
                owner.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await owner
            else:
                await owner
            agent.history.save.assert_awaited_once()
            [state] = result_dir(*key).glob("*.json")
            assert json.loads(state.read_text())["status"] == "running"
            next_agent = copy(agent)
            next_agent.chat = follow_up
            events = [event async for event in next_agent.run(
                message, inbox=SessionInbox(message),
                not_interactive=False,
            )]
        [result] = [json.loads(event["context"]) for event in events if event["event"] == "tool_call_result"]
        assert result["success"] and result["result"] == "finished"
        assert calls == ["started"]
    finally:
        release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmation", [False, True])
async def test_pending_answer_does_not_block_parallel_results(turn, confirmation):
    agent, message = turn
    key = message.user_id, message.session_id
    prompted, finish = asyncio.Event(), asyncio.Event()

    async def ask(*, tool_call_request):
        if confirmation:
            return ExecutionRequest(build_execution_confirmation(tool_call_request), AsyncMock())
        return ask_user_question(QUESTION_FORM)

    async def export():
        await prompted.wait()
        return SendFileRequest("report.pdf")

    async def slow():
        await finish.wait()
        return "done"

    agent.chat.side_effect = [
        response(
            ("tool_calls", ToolCallChunk(
                index=0, id="ask", name="ask", arguments=json.dumps({EXECUTION_DESCRIPTION: "确认执行"}),
            )),
            ("tool_calls", ToolCallChunk(index=1, id="file", name="export", arguments="{}")),
            ("tool_calls", ToolCallChunk(index=2, id="slow", name="slow", arguments='{"yield_time_ms":1000}')),
            tool_call_funcs={"ask": ask, "export": export, "slow": wrap_tool(slow, background=True)},
        ),
        response(("content", "finished")),
    ]
    events = agent.run(message, not_interactive=False)
    try:
        async with asyncio.timeout(4):
            assert (await anext(events))["event"] == "tool_call"
            interaction = await anext(events)
            pending = agent.PENDING_ANSWERS[key]
            assert pending.interaction_type == ("execution_confirmation" if confirmation else "question")
            assert interaction["event"] == pending.interaction_type
            assert json.loads(interaction["context"])["interaction_id"] == pending.interaction_id
            prompted.set()
            assert await anext(events) == {"event": "send_file", "context": "report.pdf"}
            file_result = json.loads((await anext(events))["context"])
            assert file_result["tool_call_id"] == "file"
            receipt = json.loads((await anext(events))["context"])
            assert receipt["tool_call_id"] == "slow"
            task_id = receipt["background_task_id"]
            assert agent.PENDING_ANSWERS[key] is pending and not pending.event.is_set()
            finish.set()
            assert await wait_for_task(WaitToolArgs(task_id=task_id), user_id=key[0], session_id=key[1]) == "done"
            pending.answer = "cancel" if confirmation else "answered"
            pending.event.set()
            answer = json.loads((await anext(events))["context"])
            assert answer["tool_call_id"] == "ask" and answer["success"] is not confirmation
            async for _ in events:
                pass
        saved = await saved_turn(agent, message)
        assert [m["tool_call_id"] for m in saved if m["role"] == "tool"] == ["file", "slow", "ask"]
    finally:
        finish.set()
        await events.aclose()


@pytest.mark.asyncio
async def test_stopping_during_parallel_question_preserves_already_read_result(turn, monkeypatch):
    agent, message = turn
    key = message.user_id, message.session_id
    release, read = asyncio.Event(), asyncio.Event()

    async def original():
        await release.wait()
        return SimpleNamespace(succeeded=True, value="saved output")

    async def observe_wait(args: WaitToolArgs, *, user_id, session_id):
        output = await wait_for_task(args, user_id=user_id, session_id=session_id)
        read.set()
        return output

    monkeypatch.setattr("xpeech.agent.tool_batch.wait_for_task", observe_wait)
    task_id = await background.save_background_task(*key, asyncio.create_task(original()))
    agent.chat.return_value = response(
        ("tool_calls", ToolCallChunk(
            index=0, id="ask", name="ask_user_question", arguments=QUESTION_FORM.model_dump_json(),
        )),
        ("tool_calls", ToolCallChunk(
            index=1, id="wait", name="wait_tool", arguments=json.dumps({"task_id": task_id}),
        )),
        tool_call_funcs={"ask_user_question": ensure_async(ask_user_question), "wait_tool": wait_tool},
    )
    events = agent.run(message, not_interactive=False)
    try:
        async with asyncio.timeout(3):
            assert (await anext(events))["event"] == "tool_call"
            assert (await anext(events))["event"] == "question"
            release.set()
            await read.wait()
            await events.aclose()
        assert not any(m.get("tool_call_id") == "wait" for m in await saved_turn(agent, message))
        assert await wait_for_task(
            WaitToolArgs(task_id=task_id), user_id=message.user_id, session_id=message.session_id,
        ) == "saved output"
    finally:
        await events.aclose()
        release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["/clear", "/new"])
async def test_context_reset_preserves_running_and_completed_tools(turn, command):
    agent, message = turn
    agent.memory_consolidator = SimpleNamespace(consolidate=AsyncMock(return_value=SimpleNamespace(message="ok")))
    key = (message.user_id, message.session_id)
    release = asyncio.Event()

    async def run():
        await release.wait()
        return SimpleNamespace(succeeded=True, value="finished")

    async def read(task_id):
        return await wait_for_task(WaitToolArgs(task_id=task_id, yield_time_ms=1000), user_id=key[0], session_id=key[1])

    release.set()
    completed = await background.save_background_task(*key, asyncio.create_task(run()))
    assert await read(completed) == "finished"
    release.clear()
    running = await background.save_background_task(*key, asyncio.create_task(run()))
    message.content = [InputText(text=command)]
    events = [event async for event in agent.run(message, not_interactive=False)]
    assert events[0]["event"] == "command"
    release.set()
    assert await read(completed) == "finished"
    assert await read(running) == "finished"


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmation", [False, True])
@pytest.mark.parametrize("insert_before_question", [False, True])
async def test_inserted_chat_and_interaction_share_one_loop_and_record(
    turn, monkeypatch, confirmation, insert_before_question, make_openai_sdk_client,
):
    interaction_event = "execution_confirmation" if confirmation else "question"
    agent, message = turn
    monkeypatch.setattr(loop_module, "build_user_prompt", build_user_prompt)
    monkeypatch.setattr(execute, "CHAT_GUARD", SessionChatGuard())
    monkeypatch.setattr(execute, "CHAT_STREAMS", ChatStreams())
    runner = SimpleNamespace(workspace=agent.workspace, run=partial(agent.run, not_interactive=False))
    monkeypatch.setattr(AgentRunner, "create", AsyncMock(return_value=runner))
    app = FastAPI()
    app.state.openai_client = make_openai_sdk_client()
    app.include_router(router)
    app.dependency_overrides[require_user_jwt] = lambda: SimpleNamespace(
        user_id=message.user_id, channel=message.channel,
    )
    provider_started, show_question, question_received = (asyncio.Event() for _ in range(3))
    contexts, executions, emitted = [], [], []

    async def ask(*, tool_call_request):
        if confirmation:
            return ExecutionRequest(build_execution_confirmation(tool_call_request), execute_confirmed)
        return ask_user_question(QUESTION_FORM)

    async def execute_confirmed():
        executions.append("executed")
        return "done"

    async def first_response():
        provider_started.set()
        await show_question.wait()
        yield "tool_calls", ToolCallChunk(
            index=0, id="question-1", name="ask", arguments='{"' + EXECUTION_DESCRIPTION + '":"确认执行"}',
        )

    async def model_call(**kwargs):
        contexts.append(deepcopy(kwargs["messages"]))
        if len(contexts) == 1:
            return LLMResponse(iter_mix_chunks=first_response(), tool_call_funcs={"ask": ask})
        return response(("content", "answer"))

    agent.chat = model_call

    async def consume():
        async with execute.execute_chat_stream(
            message.user_id, channel=message.channel, session_id=message.session_id,
            openai_client=app.state.openai_client,
            sender_name=message.sender_name, content=message.content,
        ) as events:
            async for event in events:
                emitted.append(event)
                if event["event"] == interaction_event:
                    question_received.set()

    owner = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(provider_started.wait(), timeout=2)
        if not insert_before_question:
            show_question.set()
            await asyncio.wait_for(question_received.wait(), timeout=2)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            headers = {"x-session-id": message.session_id, "x-sender-name": message.sender_name}
            queued = await asyncio.wait_for(client.post(
                "/chat", headers=headers, data={"content": '[{"text":"follow-up"}]'},
            ), timeout=2)
            assert queued.status_code == 200
            turn_id = emitted[0]["turn_id"]
            user, ack = [json.loads(line[6:]) for line in queued.text.splitlines() if line.startswith("data: ")]
            assert user == {"event": "user", "context": "follow-up", "turn_id": turn_id}
            assert ack["event"] == "command" and ack["turn_id"] == turn_id
            assert json.loads(ack["context"]) == {"type": "raw", "content": "这条消息将用于引导后续回复：「follow-up」"}
            agent.records.append.assert_not_awaited()
            show_question.set()
            await asyncio.wait_for(question_received.wait(), timeout=2)
            answer = await client.post(
                "/answer", headers=headers,
                data={
                    "answer": "confirm" if confirmation else "- 是否继续？ → yes",
                    "interaction_type": interaction_event,
                    "interaction_id": next(
                        json.loads(e["context"])["interaction_id"] for e in emitted if e["event"] == interaction_event
                    ),
                },
            )
            assert answer.json() == {"message": "Answer received"}
        await asyncio.wait_for(owner, timeout=2)
    finally:
        if not owner.done():
            owner.cancel()
        await asyncio.gather(owner, return_exceptions=True)

    assert len(contexts) == 2
    assert [msg["role"] for msg in contexts[1][-3:]] == ["assistant", "tool", "user"]
    assert contexts[1][-1]["content"][1]["text"] == "follow-up"
    if not confirmation:
        timing, answer = contexts[1][-2]["content"].split("\n\n", 1)
        assert timing.startswith("【工具调用】发起时间：")
        assert "；耗时：" in timing
        assert answer == "- 是否继续？ → yes"
    agent.records.append.assert_awaited_once()
    record = agent.records.append.await_args.args[0]
    assert record.user_question == "hi"
    assert record.model_response == "answer"
    assert [event["event"] for event in emitted].count(interaction_event) == 1
    assert [event["event"] for event in emitted].count("tool_call_result") == 1
    assert executions == (["executed"] if confirmation else [])
    assert (message.user_id, message.session_id) not in AgentLoop.PENDING_ANSWERS


@pytest.mark.asyncio
@pytest.mark.parametrize("first_call_uses_tool", [False, True])
async def test_chat_inserts_each_queued_message_before_next_model_call(
    turn, monkeypatch, first_call_uses_tool, make_openai_sdk_client,
):
    agent, message = turn
    app = FastAPI()
    app.state.openai_client = make_openai_sdk_client()
    app.include_router(router)
    auth = SimpleNamespace(user_id=message.user_id, channel=message.channel)
    app.dependency_overrides[require_user_jwt] = lambda: auth
    monkeypatch.setattr(settings.path, "workspace_base_path", agent.workspace)
    runner = AgentRunner(message.user_id, channel="test", config=settings, not_interactive=False)
    agent.workspace = runner.workspace
    runner._agent_loop = agent
    create = AsyncMock(return_value=runner)
    monkeypatch.setattr(AgentRunner, "create", create)
    monkeypatch.setattr(loop_module, "build_user_prompt", build_user_prompt)
    waiting, resume = asyncio.Event(), asyncio.Event()
    calls = []

    async def first_response():
        waiting.set()
        await resume.wait()
        if first_call_uses_tool:
            yield "tool_calls", ToolCallChunk(index=0, id="call-1", name="lookup", arguments="{}")
        else:
            yield "content", "first answer"

    async def lookup():
        return "tool result"

    async def model_call(*, messages, json_output):
        calls.append(deepcopy(messages))
        if len(calls) == 1:
            return LLMResponse(iter_mix_chunks=first_response(), tool_call_funcs={"lookup": lookup})
        return response(("content", "final answer"))

    agent.chat = model_call

    async def consume():
        async with execute.execute_chat_stream(
            message.user_id, channel=message.channel, session_id=message.session_id, sender_name=message.sender_name,
            openai_client=app.state.openai_client,
            content=message.content, session_metadata={}, files=[], json_output=False,
        ) as events:
            return [event async for event in events]

    long_prefix = "补充" * 20
    long_text = f"\n{long_prefix}\n这段正文也应交给模型"
    owner = asyncio.create_task(consume())
    queued_events = []
    try:
        await asyncio.wait_for(waiting.wait(), timeout=2)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            for text, files, acknowledgement in (
                ("follow-up 1", None, "这条消息将用于引导后续回复：「follow-up 1」"),
                (
                    long_text,
                    [("files", ("note.txt", b"attachment"))],
                    f"这条消息将用于引导后续回复：「{long_prefix}…」",
                ),
            ):
                queued = await asyncio.wait_for(client.post(
                    "/chat",
                    headers={"x-session-id": message.session_id, "x-sender-name": message.sender_name},
                    data={"content": json.dumps([{"text": text}])},
                    files=files,
                ), timeout=2)
                assert queued.status_code == 200
                [user, ack] = [json.loads(line[6:]) for line in queued.text.splitlines() if line.startswith("data: ")]
                displayed = f"{text.strip()}\n📎 note.txt" if files else text
                assert user == {"event": "user", "context": displayed, "turn_id": ack["turn_id"]}
                assert ack["event"] == "command"
                assert ack["turn_id"] == user["turn_id"]
                assert json.loads(ack["context"]) == {"type": "raw", "content": acknowledgement}
                queued_events.extend((user, ack))
        resume.set()
        events = await asyncio.wait_for(owner, timeout=2)
    finally:
        if not owner.done():
            owner.cancel()
            await asyncio.gather(owner, return_exceptions=True)

    assert create.await_count == 3
    assert events[0] == {"event": "user", "context": "hi", "turn_id": events[0]["turn_id"]}
    assert sum(event["event"] == "user" for event in events) == 1
    assert {event["turn_id"] for event in events + queued_events} == {events[0]["turn_id"]}
    assert len(calls) == 2
    previous, first, second = calls[1][-3:]
    if first_call_uses_tool:
        assert [msg["role"] for msg in calls[1]] == ["system", "user", "assistant", "tool", "user", "user"]
        assert previous["tool_call_id"] == "call-1"
    else:
        assert previous == {"role": "assistant", "content": "first answer"}
    assert [first["role"], second["role"]] == ["user", "user"]
    assert first["user_message_type"] == second["user_message_type"] == UserMessageType.GUIDANCE
    assert "timestamp" in first and "timestamp" in second
    assert [first["content"][1]["text"], second["content"][1]["text"]] == ["follow-up 1", long_text]
    assert "sender_name: Alice" in second["content"][0]["text"]
    assert "note.txt" in second["content"][2]["text"]
    assert (await saved_turn(agent, message))[-4:-1] == [previous, first, second]
    assert agent.records.append.await_args.kwargs["messages"][-4:-1] == [previous, first, second]


@pytest.mark.asyncio
@pytest.mark.parametrize("json_output", [False, True])
async def test_queued_messages_preserve_tool_context_and_json_output(turn, monkeypatch, json_output):
    agent, message = turn
    monkeypatch.setattr(loop_module, "build_user_prompt", build_user_prompt)
    reminder = build_system_reminder("runtime context", message_type=UserMessageType.RUNTIME_CONTEXT_REMINDER)
    loop_module.build_context_messages.return_value.dynamic_system_message = reminder
    message.session_metadata = {"open_id": "alice-open-id", "initial_only": "value"}
    message.json_output = json_output
    inbox = SessionInbox(message)
    followups = [
        message.model_copy(update={
            "content": [InputText(text=f"Follow-up {index}")],
            "json_output": not json_output,
        })
        for index in (1, 2)
    ]
    tool_contexts = []

    async def capture(sender_name: str | None, session_metadata: dict[str, str] | None) -> str:
        tool_contexts.append((sender_name, deepcopy(session_metadata)))
        return "captured"

    calls = 0

    async def model_call(**kwargs):
        nonlocal calls
        calls += 1
        assert kwargs["json_output"] is json_output
        messages = kwargs["messages"]
        latest_user_index = max(index for index, item in enumerate(messages) if "timestamp" in item)
        assert messages[latest_user_index - 1] == reminder
        assert messages.count(reminder) == 1
        if calls == 1:
            for incoming in followups:
                assert inbox.enqueue(incoming)
        if calls <= 3:
            return response(("tool_calls", ToolCallChunk(
                index=0, id=f"call-{calls}", name="capture", arguments="{}",
            )), tool_call_funcs={"capture": capture})
        return response(("content", "final answer"))

    agent.chat = model_call
    events = [event async for event in agent.run(message, inbox=inbox, not_interactive=False)]

    assert calls == 4
    assert tool_contexts == [("Alice", message.session_metadata)] * 3
    assert not any(event["event"] == "user" for event in events)
    assert agent.records.append.await_args.args[0].sender_name == "Alice"
    assert message.session_metadata == {"open_id": "alice-open-id", "initial_only": "value"}


@pytest.mark.asyncio
@pytest.mark.parametrize("inbox_mode", ["none", "empty", "pending"])
async def test_tool_chain_continues_until_no_tools_and_no_pending_messages(turn, inbox_mode):
    agent, message = turn
    inbox = None if inbox_mode == "none" else SessionInbox(message)
    calls = 0

    async def lookup():
        return "tool result"

    async def model_call(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1 and inbox_mode == "pending":
            assert inbox.enqueue(message)
        # Continue past the previous default of 40, including without an inbox.
        if calls <= 45:
            return response(("tool_calls", ToolCallChunk(
                index=0, id=f"call-{calls}", name="lookup", arguments="{}",
            )), tool_call_funcs={"lookup": lookup})
        return response(("content", f"answer {calls}"))

    agent.chat = model_call
    events = [event async for event in agent.run(message, inbox=inbox, not_interactive=False)]

    assert calls == 46
    assert (await saved_turn(agent, message))[-1] == {
        "role": "assistant", "content": "answer 46",
    }
    answers = [event["context"] for event in events if event["event"] == "assistant"]
    assert answers == ["answer 46"]
    if inbox is not None:
        assert not inbox.enqueue(message)
        assert inbox.drain() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("batches, expected", [
    ([[("lookup", {})]] * 2, []),
    ([[("lookup", {})]] * 5, [("lookup", 3)]),
    ([[("lookup", {})]] * 2 + [[("sleep", {"seconds": 1})]] * 4 + [[("lookup", {})]] * 2, []),
    ([[("lookup", {"x": 1, "y": 2})], [("lookup", {"y": 2, "x": 1})],
      [("lookup", {"x": 1, "y": 2})]], [("lookup", 3)]),
    ([[("lookup", {})]] * 2 + [[("other", {})]] + [[("lookup", {})]] * 3, [("lookup", 3)]),
    ([[("lookup", {})]] * 2 + [[("lookup", {"x": 1})]] * 3, [("lookup", 3)]),
    ([[("lookup", {})] * 3], [("lookup", 3)]),
    ([[("lookup", {})] * 2] * 2, [("lookup", 3)]),
    ([[("lookup", {})]] * 4 + [[("other", {})]] + [[("lookup", {})]] * 4,
     [("lookup", 3), ("lookup", 3)]),
])
async def test_repeated_tool_calls_inject_reminders_without_splitting_results(turn, batches, expected):
    agent, message = turn
    calls = []

    async def lookup():
        return "result"

    async def model_call(**kwargs):
        calls.append(deepcopy(kwargs["messages"]))
        index = len(calls) - 1
        if index == len(batches):
            return response(("content", "done"))
        return response(*[
            ("tool_calls", ToolCallChunk(
                index=offset, id=f"call-{index}-{offset}", name=name, arguments=json.dumps(arguments),
            ))
            for offset, (name, arguments) in enumerate(batches[index])
        ], tool_call_funcs={"lookup": lookup, "other": lookup, "sleep": lookup})

    agent.chat = model_call
    _ = [event async for event in agent.run(message, not_interactive=False)]
    expected_messages = [
        build_system_reminder(
            ModelAnomalyGuard.REPEATED_TOOL_CALL_PROMPT.format(tool_name=name, observed_count=count),
            message_type=UserMessageType.REPEATED_TOOL_CALL_REMINDER,
        )
        for name, count in expected
    ]
    await saved_turn(agent, message)
    saved = agent.history.save.await_args.args[2]

    def reminders(messages):
        return [
            msg for msg in messages
            if msg.get("user_message_type") == UserMessageType.REPEATED_TOOL_CALL_REMINDER
        ]

    assert reminders(calls[-1]) == expected_messages
    assert reminders(saved) == expected_messages
    assert reminders(agent.records.append.await_args.kwargs["messages"]) == expected_messages
    for previous, current in zip(calls, calls[1:]):
        previous_reminders = reminders(previous)
        assert reminders(current)[:len(previous_reminders)] == previous_reminders
    # Reminders must not split tool calls from their results, including parallel batches.
    for context in calls[1:]:
        outstanding = set()
        completed_tools = 0
        for msg in context:
            if msg["role"] == "assistant":
                outstanding.update(call["id"] for call in msg.get("tool_calls", []))
            elif msg["role"] == "tool":
                outstanding.remove(msg["tool_call_id"])
                completed_tools += 1
            elif msg["role"] == "user":
                assert not outstanding
                if msg.get("user_message_type") == UserMessageType.REPEATED_TOOL_CALL_REMINDER:
                    assert completed_tools >= 3


@pytest.mark.asyncio
async def test_anomaly_reminder_is_appended_once_after_compression_and_retained(turn):
    agent, message = turn
    agent.compressor.should_compress.side_effect = [False, False, False, True, False]
    agent.compressor.compress = AsyncMock(return_value=[
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": "compressed history"},
    ])
    agent.memory_consolidator = SimpleNamespace(consolidate=AsyncMock())
    calls = []

    async def lookup():
        return "result"

    async def model_call(**kwargs):
        calls.append(deepcopy(kwargs["messages"]))
        if len(calls) == 5:
            return response(("content", "done"))
        return response(("tool_calls", ToolCallChunk(
            index=0, id=f"call-{len(calls)}", name="lookup", arguments="{}",
        )), tool_call_funcs={"lookup": lookup})

    agent.chat = model_call
    _ = [event async for event in agent.run(message, not_interactive=False)]
    reminder = build_system_reminder(
        ModelAnomalyGuard.REPEATED_TOOL_CALL_PROMPT.format(tool_name="lookup", observed_count=3),
        message_type=UserMessageType.REPEATED_TOOL_CALL_REMINDER,
    )
    assert [messages.count(reminder) for messages in calls] == [0, 0, 0, 1, 1]
    assert calls[3] == [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": "compressed history"},
        reminder,
    ]
    agent.compressor.compress.assert_awaited_once()
    agent.memory_consolidator.consolidate.assert_awaited_once()
    assert reminder not in agent.compressor.compress.await_args.args[0]
    assert reminder not in agent.memory_consolidator.consolidate.await_args.args[0]
    assert agent.history.save.await_args.args[2].count(reminder) == 1
    assert agent.records.append.await_args.kwargs["messages"].count(reminder) == 1


@pytest.mark.asyncio
async def test_inbox_message_resets_repeated_tool_call_count(turn):
    agent, message = turn
    inbox = SessionInbox(message)
    calls = 0
    contexts = []

    async def lookup():
        return "result"


    async def model_call(**kwargs):
        nonlocal calls
        contexts.append(deepcopy(kwargs["messages"]))
        calls += 1
        if calls == 2:
            assert inbox.enqueue(message)
        if calls == 6:
            return response(("content", "done"))
        return response(("tool_calls", ToolCallChunk(
            index=0, id=f"call-{calls}", name="lookup", arguments="{}",
        )), tool_call_funcs={"lookup": lookup})

    agent.chat = model_call
    _ = [event async for event in agent.run(message, inbox=inbox, not_interactive=False)]
    await saved_turn(agent, message)
    saved = agent.history.save.await_args.args[2]
    reminder = build_system_reminder(
        ModelAnomalyGuard.REPEATED_TOOL_CALL_PROMPT.format(tool_name="lookup", observed_count=3),
        message_type=UserMessageType.REPEATED_TOOL_CALL_REMINDER,
    )
    assert saved.count(reminder) == 1
    assert agent.records.append.await_args.kwargs["messages"].count(reminder) == 1
    assert [reminder in context for context in contexts] == [False, False, False, False, False, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("field, value", [
    ("sender_name", "Bob"), ("session_metadata", {"trace": "other"}),
])
async def test_chat_returns_conflict_for_changed_inbox_context(turn, monkeypatch, field, value, make_openai_sdk_client):
    agent, message = turn
    guard = SessionChatGuard()
    inbox, _ = await guard.submit(message)
    monkeypatch.setattr(execute, "CHAT_GUARD", guard)
    monkeypatch.setattr(AgentRunner, "create", AsyncMock(return_value=SimpleNamespace(workspace=agent.workspace)))
    app = FastAPI()
    app.state.openai_client = make_openai_sdk_client()
    app.include_router(router)
    app.dependency_overrides[require_user_jwt] = lambda: SimpleNamespace(
        user_id=message.user_id, channel=message.channel,
    )
    incoming = message.model_copy(update={field: value})
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            result = await asyncio.wait_for(client.post(
                "/chat",
                headers={"x-session-id": message.session_id, "x-sender-name": incoming.sender_name},
                data={
                    "content": json.dumps([{"text": "follow-up"}]),
                    "session_metadata": json.dumps(incoming.session_metadata),
                },
            ), 2)
        assert result.status_code == 409
        assert field in result.json()["detail"]
        assert inbox.drain() == []
    finally:
        await guard.release(message.user_id, message.session_id, inbox)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["compression", "provider", "http"])
async def test_errors_persist_user_input_once(turn, stage):
    agent, message = turn
    if stage == "compression":
        agent.compressor.should_compress.side_effect = ValueError("compression failed")
    elif stage == "provider":
        agent.chat.side_effect = ValueError("provider failed")
    else:
        agent.chat.side_effect = HTTPException(429, "limited")
    with pytest.raises(HTTPException if stage != "compression" else ValueError):
        _ = [event async for event in agent.run(message, not_interactive=False)]
    saved = await saved_turn(agent, message)
    assert saved[0] == {"role": "user", "content": "hi"}
    agent.records.append.assert_not_awaited()


@pytest.mark.asyncio
async def test_closing_at_fallback_yield_saves_the_assistant_message(turn):
    agent, message = turn
    agent.chat.return_value = response()
    events = agent.run(message, not_interactive=False)
    fallback = await anext(events)
    assert fallback["event"] == "assistant"
    await events.aclose()
    saved = await saved_turn(agent, message)
    assert saved[-1] == {"role": "assistant", "content": fallback["context"]}


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_kind", ["close", "cancel", "anyio"])
async def test_interruption_persists_existing_context(turn, exit_kind):
    agent, message = turn
    reading = asyncio.Event()

    async def chunks():
        yield "content", "partial"
        reading.set()
        await anyio.sleep_forever()

    agent.chat.return_value = LLMResponse(tool_call_funcs={}, iter_mix_chunks=chunks())
    if exit_kind == "close":
        events = agent.run(message, not_interactive=False)
        await anext(events)
        await events.aclose()
    elif exit_kind == "anyio":
        with anyio.CancelScope() as scope:
            async for _event in agent.run(message, not_interactive=False):
                scope.cancel()
    else:
        async def consume():
            return [event async for event in agent.run(message, not_interactive=False)]

        task = asyncio.create_task(consume())
        await asyncio.wait_for(reading.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert await saved_turn(agent, message) == [{"role": "user", "content": "hi"}]
    agent.records.append.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmation", [False, True])
@pytest.mark.parametrize("exit_kind", ["close", "cancel"])
async def test_closing_or_cancelling_interaction_clears_waiter_immediately(turn, confirmation, exit_kind):
    interaction_event = "execution_confirmation" if confirmation else "question"
    agent, message = turn
    executions = []
    sibling_started = asyncio.Event()
    sibling_closed = asyncio.Event()

    async def slow():
        sibling_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            sibling_closed.set()

    async def execute():
        executions.append("executed")
        return "done"

    async def ask(*, tool_call_request):
        await sibling_started.wait()
        if confirmation:
            return ExecutionRequest(build_execution_confirmation(tool_call_request), execute)
        return ask_user_question(QUESTION_FORM)

    agent.chat.return_value = response(
        ("tool_calls", ToolCallChunk(
            index=0, id="question-1", name="ask", arguments='{"' + EXECUTION_DESCRIPTION + '":"确认执行"}',
        )),
        ("tool_calls", ToolCallChunk(index=1, id="slow-1", name="slow", arguments="{}")),
        tool_call_funcs={"ask": ask, "slow": slow},
    )
    key = (message.user_id, message.session_id)
    events = agent.run(message, not_interactive=False)
    question_received = asyncio.Event()
    task = None
    other_key = (message.user_id, "018f0000-0000-7000-8000-000000000002")
    other = loop_module.PendingAnswer(interaction_type="question")
    AgentLoop.PENDING_ANSWERS[other_key] = other
    try:
        if exit_kind == "close":
            async for event in events:
                if event["event"] == interaction_event:
                    break
            assert key in AgentLoop.PENDING_ANSWERS
            await events.aclose()
        else:
            async def consume():
                async for event in events:
                    if event["event"] == interaction_event:
                        question_received.set()

            task = asyncio.create_task(consume())
            await asyncio.wait_for(question_received.wait(), timeout=1)
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert key not in AgentLoop.PENDING_ANSWERS
        assert AgentLoop.PENDING_ANSWERS[other_key] is other
        assert executions == []
        assert sibling_closed.is_set()
        assert (await saved_turn(agent, message))[0] == {"role": "user", "content": "hi"}
    finally:
        AgentLoop.PENDING_ANSWERS.pop(key, None)
        AgentLoop.PENDING_ANSWERS.pop(other_key, None)
        if task is not None:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await events.aclose()

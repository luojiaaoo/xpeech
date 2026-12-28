"""Interrupted Agent turns must be durable before their owner task exits."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import anyio
import pytest
from fastapi import HTTPException

from xpeech.agent import loop as loop_module
from xpeech.agent.history import YamlHistoryRepository
from xpeech.agent.loop import AgentLoop
from xpeech.agent.prompt.helper import build_system_reminder
from xpeech.agent.prompt.system import ContextMessages
from xpeech.agent.server.schema import InboundMessage, InputText
from xpeech.agent.tool_executor import ToolExecutor
from xpeech.agent.tools.execution_request import EXECUTION_DESCRIPTION
from xpeech.agent.tools.interactions import ExecutionRequest, QuestionRequest, SendFileRequest
from xpeech.provider.schema import LLMResponse, ToolCallChunk
from xpeech.utils._model_messages import UserMessageType


def response(*chunks, tool_call_funcs=None):
    async def stream():
        for chunk in chunks:
            yield chunk

    return LLMResponse(iter_mix_chunks=stream(), tool_call_funcs=tool_call_funcs or {})


@pytest.fixture
def turn(monkeypatch, tmp_path):
    monkeypatch.setattr(loop_module, "get_request_id", lambda: "test-request")
    monkeypatch.setattr(
        loop_module,
        "build_context_messages",
        AsyncMock(return_value=ContextMessages({"role": "system", "content": "sys"})),
    )
    monkeypatch.setattr(loop_module, "build_user_prompt", AsyncMock(return_value={"role": "user", "content": "hi"}))
    agent = AgentLoop.__new__(AgentLoop)
    agent.workspace = tmp_path
    agent.channel = "test"
    agent.user_organization = None
    agent.profile = None
    agent.history = YamlHistoryRepository(tmp_path / "history")
    agent.history.save = AsyncMock(wraps=agent.history.save)
    agent.compressor = SimpleNamespace(should_compress=AsyncMock(return_value=False))
    agent.chat = AsyncMock(return_value=response(("content", "answer")))
    agent.records = SimpleNamespace(append=AsyncMock())
    agent.tools = []
    agent.max_iterations = 3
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
async def test_repeated_tool_reminder_follows_results_and_replays(turn):
    agent, message = turn
    agent.max_iterations = 10
    agent.tool_executor = ToolExecutor(workspace=agent.workspace, max_result_chars=1000)
    reminder = build_system_reminder("current context", message_type=UserMessageType.RUNTIME_CONTEXT_REMINDER)
    loop_module.build_context_messages.return_value.dynamic_system_message = reminder

    async def lookup():
        return "found"

    model_requests = []

    async def chat(*, messages, **_kwargs):
        model_requests.append(list(messages))
        if len(model_requests) != 1:
            return response(("content", "done"))
        return response(
            *(
                ("tool_calls", ToolCallChunk(index=i, id=f"call-{i}", name="lookup", arguments="{}"))
                for i in range(3)
            ),
            tool_call_funcs={"lookup": lookup},
        )

    agent.chat = chat
    _events = [event async for event in agent.run(message)]

    first_request, second_request = model_requests
    assert first_request.count(reminder) == 1
    assert first_request[-2:] == [reminder, {"role": "user", "content": "hi"}]
    notice = second_request[-1]
    assert notice["user_message_type"] == "repeated_tool_call_reminder"
    assert "same input 3 times" in notice["content"]
    assert [item["tool_call_id"] for item in second_request[-4:-1]] == ["call-0", "call-1", "call-2"]
    loaded = await saved_turn(agent, message)
    assert reminder not in loaded
    assert loaded[-2] == notice
    assert agent.records.append.await_args.kwargs["messages"][-2] == notice

    _events = [event async for event in agent.run(message)]
    replay = model_requests[-1]
    assert replay.count(reminder) == 1
    assert replay[-4:] == [
        notice,
        {"role": "assistant", "content": "done"},
        reminder,
        {"role": "user", "content": "hi"},
    ]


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
        _ = [event async for event in agent.run(message)]
    saved = await saved_turn(agent, message)
    assert saved[0] == {"role": "user", "content": "hi"}
    agent.records.append.assert_not_awaited()


@pytest.mark.asyncio
async def test_closing_at_fallback_yield_saves_the_assistant_message(turn):
    agent, message = turn
    agent.chat.return_value = response()
    events = agent.run(message)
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

    agent.chat.return_value = LLMResponse(iter_mix_chunks=chunks(), tool_call_funcs={})
    if exit_kind == "close":
        events = agent.run(message)
        await anext(events)
        await events.aclose()
    elif exit_kind == "anyio":
        with anyio.CancelScope() as scope:
            async for _event in agent.run(message):
                scope.cancel()
    else:
        async def consume():
            return [event async for event in agent.run(message)]

        task = asyncio.create_task(consume())
        await asyncio.wait_for(reading.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert await saved_turn(agent, message) == [{"role": "user", "content": "hi"}]
    agent.records.append.assert_not_awaited()


@pytest.mark.asyncio
async def test_noninteractive_turn_returns_interaction_errors_and_still_sends_files(turn):
    agent, message = turn
    agent.tool_executor = ToolExecutor(workspace=agent.workspace, max_result_chars=1000)

    async def ask():
        return QuestionRequest(question='{"fields":[]}')

    execute = AsyncMock()

    async def confirm():
        return ExecutionRequest(
            tool_name="confirm", arguments={EXECUTION_DESCRIPTION: "确认执行"}, execution_function=execute,
        )

    async def send():
        return SendFileRequest(source="report.pdf")

    functions = {"ask": ask, "confirm": confirm, "send": send}
    agent.chat.side_effect = [
        response(*(
            ("tool_calls", ToolCallChunk(index=index, id=name, name=name, arguments="{}"))
            for index, name in enumerate(functions)
        ), tool_call_funcs=functions),
        response(("content", "done")),
    ]
    events = []
    async for event in agent.run(message, not_interactive=True):
        assert event["event"] != "question"
        events.append(event)

    results = {
        result["name"]: result["result"]
        for result in (json.loads(event["context"]) for event in events if event["event"] == "tool_call_result")
    }
    assert "非交互模式下无法等待用户回答" in results["ask"]
    assert "非交互模式下无法获取用户确认" in results["confirm"]
    assert any(event["event"] == "send_file" and event["context"] == "report.pdf" for event in events)
    assert any(event["event"] == "assistant" and event["context"] == "done" for event in events)
    execute.assert_not_awaited()
    assert (message.user_id, message.session_id) not in AgentLoop.SESSION_QUESTION_EVENT


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmation", [False, True])
@pytest.mark.parametrize("exit_kind", ["close", "cancel"])
async def test_closing_or_cancelling_question_clears_waiter_immediately(turn, confirmation, exit_kind):
    agent, message = turn
    executions = []

    async def execute():
        executions.append("executed")
        return "done"

    async def ask():
        if confirmation:
            return ExecutionRequest(
                tool_name="ask", arguments={EXECUTION_DESCRIPTION: "确认执行"}, execution_function=execute,
            )
        return QuestionRequest(question='{"fields":[]}')

    agent.tool_executor = ToolExecutor(
        workspace=agent.workspace, max_result_chars=1000,
    )
    agent.chat.return_value = response(("tool_calls", ToolCallChunk(
        index=0, id="question-1", name="ask", arguments='{"' + EXECUTION_DESCRIPTION + '":"确认执行"}',
    )), tool_call_funcs={"ask": ask})
    key = (message.user_id, message.session_id)
    events = agent.run(message)
    question_received = asyncio.Event()
    task = None
    other_key = (message.user_id, "018f0000-0000-7000-8000-000000000002")
    other = loop_module.QuestionEvent(event=asyncio.Event())
    AgentLoop.SESSION_QUESTION_EVENT[other_key] = other
    try:
        if exit_kind == "close":
            async for event in events:
                if event["event"] == "question":
                    break
            assert key in AgentLoop.SESSION_QUESTION_EVENT
            await events.aclose()
        else:
            async def consume():
                async for event in events:
                    if event["event"] == "question":
                        question_received.set()

            task = asyncio.create_task(consume())
            await asyncio.wait_for(question_received.wait(), timeout=1)
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert key not in AgentLoop.SESSION_QUESTION_EVENT
        assert AgentLoop.SESSION_QUESTION_EVENT[other_key] is other
        assert executions == []
        assert (await saved_turn(agent, message))[0] == {"role": "user", "content": "hi"}
    finally:
        AgentLoop.SESSION_QUESTION_EVENT.pop(key, None)
        AgentLoop.SESSION_QUESTION_EVENT.pop(other_key, None)
        if task is not None:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await events.aclose()

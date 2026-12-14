import asyncio
import json
from datetime import datetime
from types import SimpleNamespace

import pytest

from xpeech.agent.loop import AgentLoop
from xpeech.agent.tool_executor import ToolExecutor
from xpeech.agent.tools.postprocess import (
    InteractivePostProcessRequest,
    NonInteractivePostProcessRequest,
    PostProcessRequest,
    SendFileRequest,
)
from xpeech.provider.schema import ToolCallRequest


@pytest.mark.asyncio
@pytest.mark.parametrize("request_type", [
    PostProcessRequest, InteractivePostProcessRequest, NonInteractivePostProcessRequest,
])
async def test_unhandled_postprocess_requests_raise_before_recording_result(tmp_path, request_type):
    async def unknown_tool():
        return request_type()

    agent_loop = AgentLoop.__new__(AgentLoop)
    agent_loop.tool_executor = ToolExecutor(workspace=tmp_path, max_result_chars=10_000)
    response = SimpleNamespace(
        tool_calls=[ToolCallRequest(id="call", name="unknown_tool", arguments={})],
        content="",
        tool_call_funcs={"unknown_tool": unknown_tool},
    )
    history = []
    events = agent_loop.tool_call(
        response, history, 0, "user", "session", "Alice", channel="test", not_interactive=False,
    )
    assert (await anext(events))["event"] == "tool_call"
    with pytest.raises(TypeError, match=rf"未处理的工具请求类型: {request_type.__name__} .*unknown_tool"):
        await anext(events)
    assert [message["role"] for message in history] == ["assistant"]


@pytest.mark.asyncio
@pytest.mark.parametrize("fast_name", ["fast_tool", "missing", "send_file"])
async def test_tool_results_are_sent_individually_as_tools_finish(tmp_path, fast_name, monkeypatch):
    started_at = datetime(2026, 11, 15, 12, 34, 56).astimezone()
    monkeypatch.setattr("xpeech.agent.tool_executor.datetime", SimpleNamespace(now=lambda: started_at))
    release_slow = asyncio.Event()

    async def slow_tool() -> str:
        await release_slow.wait()
        return "slow result"

    async def fast_tool():
        return SendFileRequest(source="fast result") if fast_name == "send_file" else "fast result"

    calls = [
        ToolCallRequest(id="slow", name="slow_tool", arguments={}),
        ToolCallRequest(id="fast", name=fast_name, arguments={}),
    ]
    mapping = {"slow_tool": slow_tool}
    if fast_name != "missing":
        mapping[fast_name] = fast_tool
    response = SimpleNamespace(tool_calls=calls, content="working", tool_call_funcs=mapping)
    agent_loop = AgentLoop.__new__(AgentLoop)
    agent_loop.tool_executor = ToolExecutor(
        workspace=tmp_path, max_result_chars=10_000,
    )
    history = []

    events = []
    results = []
    async with asyncio.timeout(1):
        async for event in agent_loop.tool_call(
            response, history, 0, "user", "session", "Alice", channel="test",
            not_interactive=False,
        ):
            events.append(event)
            if event["event"] == "tool_call":
                assert [call["id"] for call in history[0]["tool_calls"]] == ["slow", "fast"]
                assert [call["tool_call_id"] for call in json.loads(event["context"])] == ["slow", "fast"]
            if event["event"] == "send_file":
                assert history[-1]["content"].endswith("\n\n文件已发送：fast result")
            if event["event"] == "tool_call_result":
                result = json.loads(event["context"])
                assert set(result) == {"tool_call_id", "name", "result", "duration_seconds", "success"}
                assert history[-1]["content"].startswith(
                    f"【工具调用】发起时间：12:34:56；耗时：{result['duration_seconds']:.2f} 秒\n\n"
                )
                results.append(result)
                if result["tool_call_id"] == "fast":
                    assert not release_slow.is_set()
                    assert [message["tool_call_id"] for message in history if message["role"] == "tool"] == ["fast"]
                    release_slow.set()

    assert events[0]["event"] == "tool_call"
    if fast_name == "send_file":
        assert events[1] == {"event": "send_file", "context": "fast result"}
    first_result, second_result = results
    assert (first_result["tool_call_id"], first_result["name"]) == ("fast", fast_name)
    assert first_result["duration_seconds"] >= 0
    if fast_name == "missing":
        assert "not registered" in first_result["result"]
    else:
        assert "fast result" in first_result["result"]
    assert (second_result["tool_call_id"], second_result["name"], second_result["result"]) == (
        "slow", "slow_tool", "slow result"
    )

    assert [message["tool_call_id"] for message in history if message["role"] == "tool"] == ["fast", "slow"]


@pytest.mark.asyncio
async def test_cancelling_tool_events_cancels_pending_tools(tmp_path):
    started = asyncio.Event()
    cancelled = asyncio.Event()
    result_received = asyncio.Event()

    async def slow_tool() -> str:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async def fast_tool() -> str:
        await started.wait()
        return "ready"

    agent_loop = AgentLoop.__new__(AgentLoop)
    agent_loop.tool_executor = ToolExecutor(
        workspace=tmp_path, max_result_chars=10_000,
    )
    response = SimpleNamespace(
        tool_calls=[
            ToolCallRequest(id="slow", name="slow_tool", arguments={}),
            ToolCallRequest(id="fast", name="fast_tool", arguments={}),
        ],
        content="",
        tool_call_funcs={"slow_tool": slow_tool, "fast_tool": fast_tool},
    )

    async def consume():
        async for event in agent_loop.tool_call(
            response, [], 0, "user", "session", "Alice", channel="test",
            not_interactive=False,
        ):
            if event["event"] == "tool_call_result":
                result_received.set()

    consumer = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(result_received.wait(), timeout=1)
    finally:
        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await consumer

    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_shared_multimodal_result_preserves_metadata_across_calls(tmp_path):
    text = {"type": "text", "text": "preview"}
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AQ=="}}
    shared = [text, {**image, "_meta": "report.png"}]

    async def render():
        return shared

    agent = AgentLoop.__new__(AgentLoop)
    agent.tool_executor = ToolExecutor(workspace=tmp_path, max_result_chars=10_000)
    response = SimpleNamespace(
        tool_calls=[ToolCallRequest(id=str(i), name="render", arguments={}) for i in range(2)],
        content="",
        tool_call_funcs={"render": render},
    )
    history, turn = [], []
    events = [
        event async for event in agent.tool_call(
            response, history, 0, "user", "session", "Alice", channel="test",
            turn_messages=turn, not_interactive=False,
        )
    ]

    assert shared[1]["_meta"] == "report.png"
    assert [event["event"] for event in events] == ["tool_call", "tool_call_result", "tool_call_result"]
    for event in events[1:]:
        assert json.loads(event["context"])["result"] == [text, image]
    assert [message["role"] for message in history] == ["assistant", "tool", "tool", "user"]
    for message in history[1:3]:
        assert message["content"][1:] == [text]
    assert history[-1]["content"] == [{"type": "text", "text": "report.png"}, image] * 2
    assert turn == history
    assert turn[-1]["content"] is not history[-1]["content"]

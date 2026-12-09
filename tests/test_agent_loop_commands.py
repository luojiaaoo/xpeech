import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

import xpeech.agent.loop as loop_module
from xpeech.agent.history import SessionHistory
from xpeech.agent.loop import AgentLoop
from xpeech.agent.memory import MemoryConsolidator, MemoryStore
from xpeech.agent.server.schema import InboundMessage, InputText
from xpeech.provider.schema import LLMResponse


@pytest.fixture(autouse=True)
def request_context(monkeypatch):
    monkeypatch.setattr(loop_module, "build_context_messages", AsyncMock(return_value=[]))
    monkeypatch.setattr(loop_module, "get_request_id", lambda: "00000000-0000-4000-8000-000000000001")


def make_response(content: str) -> LLMResponse:
    async def chunks():
        yield "content", content

    return LLMResponse(tool_call_funcs={}, iter_mix_chunks=chunks())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "command_result", "consolidates_memory"),
    [
        ("/new continue this task", "新会话, 未发现需要记忆的内容", True),
        ("/clear continue this task", "上下文已清空", False),
    ],
)
async def test_context_commands_continue_with_trailing_prompt(
    command: str,
    command_result: str,
    consolidates_memory: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    async def build_test_context_messages(
        workspace: Path, *, user_id, channel, user_organization, not_interactive, token_counts
    ):
        assert workspace == tmp_path
        assert user_id == "session-1"
        assert user_organization == "公司/研发/平台"
        assert not_interactive is False
        return []

    monkeypatch.setattr(loop_module, "build_context_messages", build_test_context_messages)
    monkeypatch.setattr(loop_module, "build_system_prompt", AsyncMock(return_value={"role": "system", "content": "system"}))
    monkeypatch.setattr(AgentLoop, "_count_context_tokens", AsyncMock(return_value=10))

    agent_loop = AgentLoop.__new__(AgentLoop)
    agent_loop.provider = SimpleNamespace(
        default_context_token=200_000, default_model="test",
        chat_count_tool_tokens=AsyncMock(return_value={"system_tools": 0, "mcp_tools": 0}),
        active_mcp_tool_names=(),
        set_active_defer_mcp_tools=Mock(),
    )
    agent_loop.workspace = tmp_path
    agent_loop.channel = "test"
    agent_loop.user_organization = "公司/研发/平台"
    old_prompt = {"role": "user", "content": "old context"}
    search_call = {
        "id": "search",
        "type": "function",
        "function": {"name": "activate_defer_mcp_tools", "arguments": "{}"},
    }
    old_history = SessionHistory(messages=[
        old_prompt,
        {"role": "assistant", "content": "", "tool_calls": [search_call]},
        {
            "role": "tool", "tool_call_id": "search",
            "content": '{"activated_tools": ["mcp__crm__export"], "other_matches": [], "connecting_servers": []}',
        },
    ], active_defer_mcp_tools=("mcp__crm__export",))
    load_results = [old_history, SessionHistory()] if consolidates_memory else [SessionHistory()]
    agent_loop.history = SimpleNamespace(
        load=AsyncMock(side_effect=load_results),
        save=AsyncMock(),
        delete=AsyncMock(),
    )
    memory_chat = AsyncMock(return_value=make_response("(nothing)"))
    agent_loop.memory_consolidator = MemoryConsolidator(
        store=MemoryStore(tmp_path), chat=memory_chat, execute_tools=Mock(),
    )
    agent_loop.compressor = SimpleNamespace(
        should_compress=AsyncMock(return_value=False),
    )
    agent_loop.chat = AsyncMock(return_value=make_response("continued result"))
    agent_loop.records = SimpleNamespace(append=AsyncMock())
    agent_loop.max_accept_token = 100_000
    agent_loop._input_tokens = 0
    agent_loop._output_tokens = 0
    agent_loop._model_call_count = 0
    message = InboundMessage(
        user_id="session-1",
        session_id="chat-1",
        sender_name="Alice",
        channel="test",
        session_metadata={},
        content=[InputText(text=command)],
        timestamp="2026-09-06T10:00:00",
        files=[],
    )

    events = [event async for event in agent_loop.run(message)]

    assert events[0]["event"] == "command"
    assert json.loads(events[0]["context"]) == {"type": "raw", "content": command_result}
    assert {"event": "assistant", "context": "continued result"} in events
    agent_loop.history.delete.assert_awaited_once_with("session-1", "chat-1", channel="test")
    if consolidates_memory:
        assert agent_loop.history.load.await_count == 2
        memory_chat.assert_awaited_once()
        assert memory_chat.await_args.kwargs["messages"][2:-1] == old_history.messages
    else:
        agent_loop.history.load.assert_awaited_once_with("session-1", "chat-1", channel="test")
        memory_chat.assert_not_awaited()
    agent_loop.provider.set_active_defer_mcp_tools.assert_called_once_with(())

    model_messages = agent_loop.chat.await_args.kwargs["messages"]
    assert [item["role"] for item in model_messages] == ["system", "user"]
    assert model_messages[0] == {"role": "system", "content": "system"}
    prompt_texts = [part["text"] for part in model_messages[1]["content"]]
    assert "continue this task" in prompt_texts
    assert command not in prompt_texts
    assert all(message.get("content") != "old context" for message in model_messages)
    saved_messages = agent_loop.history.save.await_args.args[2]
    assert saved_messages == [*model_messages, {"role": "assistant", "content": "continued result"}]

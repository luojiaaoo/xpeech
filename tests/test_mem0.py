import os
import sys
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.engine import URL

from xpeech.agent import loop as loop_module
from xpeech.agent.loop import AgentLoop
from xpeech.agent.server.schema import InboundMessage, InputText
from xpeech.agent.server.session_guard import SessionInbox
from xpeech.agent.skills.skill import SkillsLoader
from xpeech.config.settings import Mem0Config
from xpeech.provider.mem0_client import Mem0Client
from xpeech.provider.openai_provider import OpenAIProvider
from xpeech.provider.schema import LLMParameters, LLMResponse
from xpeech.subapp.mem0 import app as mem0_app
from xpeech.utils.internal_jwt import create_internal_access_token


def test_mem0_api_requires_internal_jwt_and_preserves_exact_user_scope(monkeypatch):
    memory = SimpleNamespace(
        vector_store=SimpleNamespace(create_col=Mock()), close=Mock(),
        add=AsyncMock(), search=AsyncMock(return_value={"results": [{"memory": "prefers tea"}]}),
    )
    monkeypatch.setattr(mem0_app, "_create_memory", lambda: memory)
    with TestClient(mem0_app.app) as client:
        assert client.get("/health").json() == {"ok": True}
        memory.vector_store.create_col.assert_called_once_with()
        payload = {"user_id": "alice", "text": "tea"}
        assert client.post("/search", json=payload).status_code == 401
        assert client.post("/remember", json=payload).status_code == 401
        headers = {"Authorization": f"Bearer {create_internal_access_token()}"}
        assert client.post("/remember", json=payload, headers=headers).status_code == 204
        assert client.post("/search", json=payload, headers=headers).json() == ["prefers tea"]
        alice_scope = memory.add.await_args.kwargs["user_id"]
        assert memory.search.await_args.kwargs["filters"] == {"user_id": alice_scope}

        payload["user_id"] = "alice "
        assert client.post("/search", json=payload, headers=headers).status_code == 200
        assert memory.search.await_args.kwargs["filters"]["user_id"] != alice_scope
    memory.close.assert_called_once_with()


def test_mem0_uses_independent_model_connections(monkeypatch):
    config = Mem0Config(
        llm_api_base="https://memory-llm.example/v1/", llm_api_key="extraction-key", llm_model="extract-model",
        embedding_api_base="https://embeddings.example/v1/", embedding_api_key="embedding-key",
        embedding_model="embed-model", embedding_dimensions=1024,
    )
    monkeypatch.setattr(mem0_app.settings, "mem0", config)
    monkeypatch.setattr(mem0_app.settings, "llm", None)
    monkeypatch.setattr(mem0_app, "database_url", lambda: URL.create("postgresql", host="postgres"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "unrelated-key")
    monkeypatch.setenv("MEM0_TELEMETRY", "false")
    from_config = Mock()
    monkeypatch.setitem(sys.modules, "mem0", SimpleNamespace(AsyncMemory=SimpleNamespace(from_config=from_config)))

    assert mem0_app._create_memory() is from_config.return_value
    assert "OPENROUTER_API_KEY" not in os.environ
    sdk_config = from_config.call_args.args[0]
    assert sdk_config["llm"]["config"] == {
        "model": "extract-model", "openai_base_url": "https://memory-llm.example/v1", "api_key": "extraction-key",
    }
    assert sdk_config["embedder"]["config"] == {
        "model": "embed-model", "openai_base_url": "https://embeddings.example/v1", "api_key": "embedding-key",
        "embedding_dims": 1024,
    }


def test_mem0_requires_local_model_settings_before_starting(monkeypatch):
    monkeypatch.setattr(mem0_app.settings, "mem0", Mem0Config())
    with pytest.raises(ValueError, match="llm_api_base, llm_api_key and llm_model"):
        mem0_app._create_memory()

    monkeypatch.setattr(mem0_app.settings, "mem0", Mem0Config(
        llm_api_base="https://memory-llm.example/v1", llm_api_key="extraction-key", llm_model="extract-model",
    ))
    with pytest.raises(ValueError, match="embedding_api_base and embedding_api_key"):
        mem0_app._create_memory()


@pytest.mark.asyncio
async def test_mem0_client_continues_after_unavailable_service(monkeypatch):
    requests = []

    def unavailable(request):
        requests.append(request)
        return httpx.Response(503)

    async_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: async_client(
        transport=httpx.MockTransport(unavailable), **kwargs,
    ))
    client = Mem0Client(Mem0Config())
    assert await client.recall("alice", " ") == []
    assert await client.recall("alice", "tea") == []
    await client.remember("alice", "tea")
    assert [request.url.path for request in requests] == ["/search", "/remember"]
    assert all(request.headers["Authorization"].startswith("Bearer ") for request in requests)


@pytest.mark.asyncio
async def test_mem0_reminder_refreshes_for_followups(tmp_path, monkeypatch, make_openai_sdk_client):
    monkeypatch.setattr(loop_module, "get_request_id", lambda: "test-request")
    monkeypatch.setattr(SkillsLoader, "build_skills_prompt", AsyncMock(return_value=""))
    provider = OpenAIProvider(client=make_openai_sdk_client(), default_model="test", parameters=LLMParameters())
    agent = AgentLoop(provider=provider, workspace=tmp_path, channel="test")
    agent.mem0 = SimpleNamespace(
        recall=AsyncMock(side_effect=[["first memory"], ["second memory </system-reminder>"]]),
        remember=AsyncMock(),
    )
    agent.history = SimpleNamespace(load=AsyncMock(return_value=[]), save=AsyncMock())
    agent.records.append = AsyncMock()
    inbound = InboundMessage(
        user_id="alice", session_id="session", sender_name="Alice", channel="test",
        content=[InputText(text="first question")], files=[], session_metadata={},
    )
    inbox = SessionInbox(inbound)
    seen = []

    async def chat(*, messages, **_):
        seen.append(deepcopy(messages))
        if len(seen) == 1:
            assert inbox.enqueue(inbound.model_copy(update={"content": [InputText(text="follow-up")]}))

        async def stream():
            yield "content", "answer"

        return LLMResponse(iter_mix_chunks=stream(), tool_call_funcs={})

    provider.chat = chat
    events = [event async for event in agent.run(inbound, not_interactive=False, inbox=inbox)]
    assert events[-1]["event"] == "token_usage"
    assert "first memory" in seen[0][-2]["content"]
    assert "second memory \\u003c/system-reminder>" in seen[1][-2]["content"]
    assert sum(item.get("context_scope") == "turn" for item in seen[1]) == 1
    assert seen[0][0] == seen[1][0]
    saved = agent.history.save.await_args.args[2]
    assert any(item.get("context_scope") == "turn" for item in saved)
    assert "second memory" not in str(saved)
    assert "<mem0_memories>" not in str(agent.records.append.await_args.kwargs["messages"])
    assert agent.mem0.recall.await_args_list == [call("alice", "first question"), call("alice", "follow-up")]
    agent.mem0.remember.assert_awaited_once_with("alice", "first question\nfollow-up")

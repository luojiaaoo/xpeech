import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from httpx_sse import aconnect_sse

import xpeech.agent.loop as loop_module
from xpeech.agent.commands.feishu import FEISHU_AUTH_SCOPES
from xpeech.agent.loop import AgentLoop
from xpeech.agent.runner import AgentRunner
from xpeech.agent.server.auth import require_user_jwt
from xpeech.agent.server.routes.chat import router
from xpeech.agent.prompt.system import ContextMessages
from xpeech.agent.server.schema import InboundMessage, InputText
from xpeech.agent.server.server import app as backend_app
from xpeech.config.settings import ToolConfig, settings
from xpeech.provider.schema import LLMResponse
from xpeech.subapp.channel.feishu.formatting import FeishuEventFormatter
from xpeech.subapp.channel.schema import ChatEvent
from xpeech.utils.jwt_auth import SHELL_USER_AUDIENCE, VerifyInternalUserToken, verify_token


@pytest.fixture(autouse=True)
def request_context(monkeypatch):
    monkeypatch.setattr(loop_module, "get_request_id", lambda: "00000000-0000-4000-8000-000000000001")


def make_response(content: str) -> LLMResponse:
    async def chunks():
        yield "content", content

    return LLMResponse(iter_mix_chunks=chunks(), tool_call_funcs={})


@pytest.mark.asyncio
async def test_help_lists_commands_without_running_a_followup(tmp_path):
    loop = AgentLoop.__new__(AgentLoop)
    loop.workspace = tmp_path
    message = InboundMessage(
        user_id="alice", session_id="chat-1", sender_name="Alice", channel="test",
        session_metadata={}, content=[InputText(text="/help trailing text")], files=[],
    )

    [event] = [event async for event in loop.run(message)]
    assert event["event"] == "command"
    assert json.loads(event["context"]) == {
        "type": "raw",
        "content": (
            "/new -> 开始一个新会话\n"
            "/clear -> 清空上下文（不进行记忆总结）\n"
            "/feishu-auth -> 一键申请全部预设飞书权限\n"
            "/mcp-auth -> 查看 MCP 授权状态和链接"
        ),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "command_result", "consolidates_memory"),
    [
        ("/new continue this task", "新会话, memory saved", True),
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
    async def build_test_system_prompt(workspace: Path, *, channel, user_organization, not_interactive, profile):
        assert workspace == tmp_path
        assert user_organization == "公司/研发/平台"
        assert not_interactive is False
        return ContextMessages({"role": "system", "content": "system"})

    monkeypatch.setattr(loop_module, "build_context_messages", build_test_system_prompt)
    monkeypatch.setattr(AgentLoop, "_count_context_tokens", AsyncMock(return_value=10))

    agent_loop = AgentLoop.__new__(AgentLoop)
    agent_loop.workspace = tmp_path
    agent_loop.channel = "test"
    agent_loop.user_organization = "公司/研发/平台"
    agent_loop.profile = None
    load_results = (
        [[{"role": "user", "content": "old context"}], []]
        if consolidates_memory
        else [[]]
    )
    agent_loop.history = SimpleNamespace(
        load=AsyncMock(side_effect=load_results),
        save=AsyncMock(),
        delete=AsyncMock(),
    )
    agent_loop.memory_consolidator = SimpleNamespace(
        consolidate=AsyncMock(return_value=SimpleNamespace(message="memory saved")),
    )
    agent_loop.compressor = SimpleNamespace(
        should_compress=AsyncMock(return_value=False),
    )
    agent_loop.chat = AsyncMock(return_value=make_response("continued result"))
    agent_loop.records = SimpleNamespace(append=AsyncMock())
    agent_loop.tools = []
    agent_loop.max_iterations = 2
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
        agent_loop.memory_consolidator.consolidate.assert_awaited_once_with(
            [{"role": "user", "content": "old context"}],
        )
    else:
        agent_loop.history.load.assert_awaited_once_with("session-1", "chat-1", channel="test")
        agent_loop.memory_consolidator.consolidate.assert_not_awaited()

    model_messages = agent_loop.chat.await_args.kwargs["messages"]
    assert len(model_messages) == 3
    assert model_messages[0] == {"role": "system", "content": "system"}
    prompt_texts = [part["text"] for part in model_messages[1]["content"]]
    assert "continue this task" in prompt_texts
    assert command not in prompt_texts
    assert model_messages[2] == {"role": "assistant", "content": "continued result"}
    assert all(message.get("content") != "old context" for message in model_messages)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("manager_status", "manager_result", "expected_type", "expected_text"),
    [
        (
            200,
            {"status": "pending", "authorization_url": "https://feishu.cn/device", "user_code": "ABCD"},
            "markdown",
            "[打开飞书授权页面](https://feishu.cn/device) 请在授权页面输入用户码 ABCD。",
        ),
        (
            200,
            {"status": "pending", "authorization_url": "https://feishu.cn/device?code=ABCD"},
            "markdown",
            "[打开飞书授权页面](https://feishu.cn/device?code=ABCD)",
        ),
        (200, {"status": "authorized"}, "raw", "已授权全部预设飞书权限。"),
        (503, {}, "raw", "暂时无法发起飞书授权，请稍后重试。"),
        (
            200,
            {"status": "pending", "authorization_url": "http://feishu.cn/device"},
            "raw",
            "暂时无法发起飞书授权，请稍后重试。",
        ),
        (None, {}, "raw", "飞书授权服务未配置，请联系管理员。"),
    ],
)
async def test_feishu_auth_returns_command_reply(
    tmp_path, monkeypatch, manager_status, manager_result, expected_type, expected_text,
):
    manager_url = "http://token-manager/v1/authorization/start"
    if manager_status is None:
        monkeypatch.delenv("XPEECH_TOKEN_MANAGER_URL", raising=False)
        manager_post = AsyncMock()
    else:
        monkeypatch.setenv("XPEECH_TOKEN_MANAGER_URL", "http://token-manager")
        manager_post = AsyncMock(return_value=httpx.Response(
            manager_status, json=manager_result, request=httpx.Request("POST", manager_url),
        ))
    monkeypatch.setattr(httpx.AsyncClient, "post", manager_post)

    agent_loop = AgentLoop.__new__(AgentLoop)
    agent_loop.workspace = tmp_path
    agent_loop.chat = AsyncMock()
    agent_loop.history = SimpleNamespace(load=AsyncMock(), save=AsyncMock())
    config = SimpleNamespace(path=settings.path.model_copy(update={"workspace_base_path": tmp_path}))
    runner = AgentRunner("alice", config=config, channel="test")
    runner._agent_loop = agent_loop
    monkeypatch.setattr(AgentRunner, "create", AsyncMock(return_value=runner))

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[require_user_jwt] = lambda: SimpleNamespace(user_id="alice", channel="test")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        async with aconnect_sse(
            client,
            "POST",
            "/chat",
            headers={"x-session-id": "00000000-0000-7000-8000-000000000000", "x-sender-name": "Alice"},
            data={"content": json.dumps([{"text": "/feishu-auth trailing text"}])},
        ) as source:
            assert source.response.status_code == 200
            frames = [event async for event in source.aiter_sse()]

    [frame] = frames
    assert frame.event == "message"
    payload = frame.json()
    assert payload["event"] == "command"
    assert json.loads(payload["context"]) == {"type": expected_type, "content": expected_text}
    card, _ = FeishuEventFormatter()._format_chat_event(ChatEvent.model_validate(payload))
    [element] = card["card"]["body"]["elements"]
    if expected_type == "markdown":
        assert element["content"] == f"**[命令]**\n\n{expected_text}"
    else:
        assert element["text"]["tag"] == "plain_text"
        assert element["text"]["content"] == f"[命令]\n\n{expected_text}"
    if manager_status is None:
        manager_post.assert_not_awaited()
    else:
        assert len(FEISHU_AUTH_SCOPES) == len(set(FEISHU_AUTH_SCOPES))
        assert "task:comment:read" in FEISHU_AUTH_SCOPES
        assert "vc:meeting.bot.join:write" not in FEISHU_AUTH_SCOPES
        assert "vc:meeting.realtime:read" not in FEISHU_AUTH_SCOPES
        assert "offline_access" not in FEISHU_AUTH_SCOPES
        manager_post.assert_awaited_once()
        assert manager_post.await_args.args == (manager_url,)
        kwargs = manager_post.await_args.kwargs
        assert kwargs["json"] == {"scopes": FEISHU_AUTH_SCOPES}
        scheme, token = kwargs["headers"]["Authorization"].split()
        assert scheme == "Bearer"
        assert verify_token(VerifyInternalUserToken(token, SHELL_USER_AUDIENCE)).user_id == "alice"
    agent_loop.chat.assert_not_awaited()
    agent_loop.history.load.assert_not_awaited()
    agent_loop.history.save.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("callback_public", [False, True])
async def test_mcp_auth_returns_command_table_and_filters_services(tmp_path, monkeypatch, callback_public):
    server = {
        "transport": "streamable-http",
        "url": "https://mcp.example.org/mcp",
        "oauth2": {"client_id": "client"},
    }
    monkeypatch.setattr(settings, "tool", ToolConfig(mcp={
        "token_manager_callback_url": "http://manager:7884/mcp/oauth2/callback",
        "token_manager_callback_public": callback_public,
    }, mcp_servers={
        "account": {**server, "description": "订单" * 35},
        "crm": {**server, "filter": 'profile("sales")', "description": " 客户\n | 联系记录 "},
        "hidden": {**server, "filter": 'profile("other")'},
        "alpha": server,
    }))
    monkeypatch.setattr(backend_app.state, "token_manager_url", "http://manager", raising=False)

    async def resolve(url, *, json, headers):
        assert url == "/v1/token/resolve"
        assert headers["X-Request-ID"]
        assert json["start_authorization"] is True
        if json["mcp_name"] == "account":
            return httpx.Response(200, json={"access_token": "private"})
        if json["mcp_name"] == "alpha":
            return httpx.Response(428, json={"detail": {
                "type": "authorization_required", "grant_type": "device_code",
                "authorization_url": "https://auth.example.org/device", "user_code": "ABCD",
            }})
        assert json["mcp_name"] == "crm"
        return httpx.Response(428, json={"detail": {
            "type": "authorization_required", "grant_type": "authorization_code",
            "authorization_url": "https://auth.example.org/verify?scope=crm|read&state=demo",
        }})

    post = AsyncMock(side_effect=resolve)
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    loop = AgentLoop.__new__(AgentLoop)
    loop.workspace = tmp_path
    loop.user_organization = None
    loop.profile = "sales"
    monkeypatch.setattr(settings.path, "workspace_base_path", tmp_path)
    runner = AgentRunner("alice", config=settings, channel="test")
    runner._agent_loop = loop
    monkeypatch.setattr(AgentRunner, "create", AsyncMock(return_value=runner))
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[require_user_jwt] = lambda: SimpleNamespace(user_id="alice", channel="test")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        async with aconnect_sse(
            client, "POST", "/chat",
            headers={"x-session-id": "00000000-0000-7000-8000-000000000000", "x-sender-name": "Alice"},
            data={"content": json.dumps([{"text": "/mcp-auth"}]), "profile": "sales"},
        ) as source:
            assert source.response.status_code == 200
            frames = [event async for event in source.aiter_sse()]
    assert post.await_count == 3
    [frame] = frames
    payload = frame.json()
    assert payload["event"] == "command"
    checkmark = "" if callback_public else "✓"
    crm_description = r"客户 \| 联系记录"
    ready_description = "订单" * 29 + "订…"
    table = (
        "| MCP 名称 | 授权链接 | 描述 | 需要内网 |\n"
        "| --- | --- | --- | --- |\n"
        "| alpha | [去授权](https://auth.example.org/device) 请在授权页面输入用户码 ABCD。 | — |  |\n"
        "| crm | [去授权](https://auth.example.org/verify?scope=crm%7Cread&state=demo)"
        f" | {crm_description} | {checkmark} |\n"
        f"| account | 已授权 | {ready_description} |  |"
    )
    assert json.loads(payload["context"]) == {"type": "markdown", "content": table}
    card, _ = FeishuEventFormatter()._format_chat_event(ChatEvent.model_validate(payload))
    assert card["card"]["body"]["elements"][0]["content"] == f"**[命令]**\n\n{table}"

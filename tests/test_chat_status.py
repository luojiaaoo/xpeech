"""Session recovery checks the request lease using the authenticated user identity."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from xpeech.agent.server.api import app
from xpeech.agent.server.dependencies import CHAT_GUARD
from xpeech.agent.tools import registry
from xpeech.config.settings import ToolConfig, settings
from xpeech.utils.jwt_auth import ChannelToken, create_token

SESSION_ID = "018f0000-0000-7000-8000-000000000001"
OTHER_SESSION_ID = "018f0000-0000-7000-8000-000000000002"


@pytest.mark.asyncio
async def test_chat_status_tracks_the_lease_and_isolates_users_and_sessions():
    token = create_token(ChannelToken("web_client", user_id="status-user"))
    other_token = create_token(ChannelToken("web_client", user_id="other-user"))
    headers = {"Authorization": f"Bearer {token}", "x-session-id": SESSION_ID}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        idle = await client.get("/chat/status", headers=headers)
        assert idle.status_code == 200
        assert idle.json() == {"active": False}
        assert idle.headers["cache-control"] == "no-store"
        assert await CHAT_GUARD.try_acquire("status-user", SESSION_ID)
        try:
            busy = await client.get("/chat/status", headers=headers)
            assert busy.json() == {"active": True}
            other_user = await client.get("/chat/status", headers={
                **headers, "Authorization": f"Bearer {other_token}", "x-user-id": "status-user",
            })
            assert other_user.json() == {"active": False}
            other_session = await client.get("/chat/status", headers={**headers, "x-session-id": OTHER_SESSION_ID})
            assert other_session.json() == {"active": False}
        finally:
            await CHAT_GUARD.release("status-user", SESSION_ID)
        released = await client.get("/chat/status", headers=headers)
        assert released.json() == {"active": False}


@pytest.mark.parametrize("session_id", [None, "", "not-a-uuid"])
def test_chat_status_requires_a_valid_session_id(session_id):
    token = create_token(ChannelToken("web_client", user_id="status-user"))
    headers = {"Authorization": f"Bearer {token}"}
    if session_id is not None:
        headers["x-session-id"] = session_id
    assert TestClient(app).get("/chat/status", headers=headers).status_code == 422


def test_chat_status_requires_authentication():
    assert TestClient(app).get("/chat/status", headers={"x-session-id": SESSION_ID}).status_code == 401


def test_mcp_warmup_uses_authenticated_user_and_visible_servers(tmp_path, monkeypatch):
    monkeypatch.setattr(settings.path, "workspace_base_path", tmp_path)
    monkeypatch.setattr(settings, "tool", ToolConfig(mcp={"token_manager_callback_url": "http://manager:7884/mcp/oauth2/callback"}, mcp_servers={
        "sales": {"transport": "streamable-http", "url": "https://example.test", "filter": 'profile("sales") and channel("web_client")'},
        "private": {"transport": "streamable-http", "url": "https://example.test", "filter": 'channel("feishu")'},
    }))
    start = Mock()
    register = AsyncMock(return_value=SimpleNamespace(start_tool_discovery=start))
    monkeypatch.setattr(registry, "get_session_mcp_registration_from_config", register)
    client = TestClient(app)
    assert client.post("/mcp/warmup").status_code == 401
    token = create_token(ChannelToken("web_client", user_id="alice"))
    response = client.post(
        "/mcp/warmup", headers={"Authorization": f"Bearer {token}", "x-user-id": "bob"}, data={"profile": "sales"},
    )
    assert response.status_code == 204 and response.content == b""
    assert register.await_count == 1
    assert register.await_args.args[:2] == ("alice", "sales")
    assert register.await_args.kwargs["workspace"] == tmp_path / "alice"
    start.assert_called_once_with()

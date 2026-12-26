import asyncio
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import parse_qs

import httpx
import httpx2
import pytest
import pytest_asyncio
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, create_engine, select

from xpeech.config.settings import ToolConfig, settings
from xpeech.subapp.mcp_token_manager import app, dao, manager, oauth
from xpeech.subapp.mcp_token_manager.oauth import common
from xpeech.utils.database import get_database_engine
from xpeech.utils.jwt_auth import InternalToken, InternalUserToken, MCP_TOKEN_MANAGER_AUDIENCE, create_token


@pytest_asyncio.fixture
async def service(monkeypatch):
    config = {
        "url": "https://mcp.example.org/mcp",
        "oauth2": {
            "client_id": "client",
            "token_auth_method": "none",
            "token_url": "https://auth.example.org/token",
            "device_code": {"device_authorization_url": "https://auth.example.org/device"},
            "scopes": ["read"],
        },
    }
    tool = ToolConfig(mcpServers={"crm": config, "orders": config})
    assert tool.mcp_servers["crm"].user_scoped
    monkeypatch.setattr(settings, "tool", tool)
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    monkeypatch.setattr(app, "get_database_engine", lambda: engine)
    monkeypatch.setattr(dao, "create_tables", lambda engine, metadata: metadata.create_all(engine))
    clock = SimpleNamespace(now=1000)
    for module in (manager, oauth.device_code):
        monkeypatch.setattr(module, "time", SimpleNamespace(time=lambda: clock.now))
    async with app.app.router.lifespan_context(app.app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app.app), base_url="http://manager",
        ) as client:
            yield client, app.app.state.manager, clock


def auth(user="alice"):
    return {"Authorization": "Bearer " + create_token(InternalUserToken(user, MCP_TOKEN_MANAGER_AUDIENCE))}


def test_postgres_restart_removes_only_unconfigured_servers(postgres_database):
    store = dao.TokenStore(get_database_engine())
    store.initialize({"crm", "orders"})
    pending = oauth.Pending(device_code="private", link={}, expires_at=1200, interval=5)
    store.save(("crm", "alice"), pending, 1005)
    store.save(("orders", "alice"), pending, 1005)
    restarted = dao.TokenStore(get_database_engine())
    restarted.initialize({"orders"})
    assert restarted.load(("crm", "alice")) is None
    assert restarted.load(("orders", "alice")) == (pending, 1005)
    assert restarted.due(1005) == ([("orders", "alice")], None)
    restarted.initialize(set())
    assert restarted.due(1005) == ([], None)


@pytest.mark.asyncio
async def test_save_resolve_and_cleanup(service):
    client, service_manager, clock = service
    payload = {"mcp_name": "crm", "access_token": "secret-access", "refresh_token": "secret-refresh", "expires_in": 3600}
    for headers in ({}, {"Authorization": "Bearer " + create_token(InternalToken())}):
        response = await client.post("/v1/token/save", headers=headers, json=payload)
        assert response.status_code == 401
    response = await client.post("/v1/token/save", headers=auth(), json={**payload, "user_id": "bob"})
    assert response.status_code == 422
    assert "secret" not in response.text
    for name, user in (("crm", "alice"), ("crm", "bob"), ("orders", "alice")):
        saved = await client.post(
            "/v1/token/save", headers=auth(user), json={**payload, "mcp_name": name, "access_token": f"{name}-{user}"},
        )
        assert saved.json() == {"saved": True, "expires_at": clock.now + 3600}
        response = await client.post(
            "/v1/token/resolve", headers=auth(user), json={"mcp_name": name, "start_authorization": False},
        )
        assert response.json() == {"access_token": f"{name}-{user}", "expires_at": clock.now + 3600, "scope": "read"}
    store = service_manager.store
    with Session(store.engine) as session:
        rows = session.exec(select(dao.Credential)).all()
        assert len(rows) == 3
        for row in rows:
            assert row.access_token == f"{row.mcp_name}-{row.user_id}"
            assert row.refresh_token == "secret-refresh"
    store.initialize({"orders"})
    assert store.load(("crm", "alice")) is None
    assert store.load(("crm", "bob")) is None
    assert store.load(("orders", "alice")) is not None
    store.initialize(set())
    assert store.load(("orders", "alice")) is None


@pytest.mark.asyncio
async def test_device_poll_and_rotation(service, monkeypatch):
    client, service_manager, clock = service
    calls = []
    responses = iter([
        (200, {"device_code": "private", "user_code": "ABCD", "verification_uri": "https://auth.example.org/verify",
               "expires_in": 120, "interval": 5}),
        (400, {"error": "slow_down"}),
        (200, {"access_token": "first", "refresh_token": "old", "expires_in": 120}),
        (200, {"access_token": "second", "refresh_token": "new", "expires_in": 120}),
        (200, {"access_token": "third", "expires_in": 120}),
    ])

    def provider(request):
        calls.append(parse_qs(request.content.decode()))
        status, body = next(responses)
        return httpx2.Response(status, json=body)

    monkeypatch.setattr(
        common, "AsyncOAuth2Client", partial(common.AsyncOAuth2Client, transport=httpx2.MockTransport(provider)),
    )
    key = ("crm", "alice")
    lookup = {"mcp_name": key[0], "start_authorization": False}
    response = await client.post("/v1/token/resolve", headers=auth(), json=lookup)
    assert response.status_code == 428
    assert response.json() == {"detail": {"type": "authorization_required"}}
    assert not calls
    assert service_manager.store.load(key) is None
    start = {"mcp_name": key[0], "start_authorization": True}
    requests = [client.post("/v1/token/resolve", headers=auth(), json=start) for _ in range(2)]
    for response in await asyncio.gather(*requests):
        assert response.status_code == 428
        assert response.json()["detail"]["user_code"] == "ABCD"
        assert "private" not in response.text
    response = await client.post("/v1/token/resolve", headers=auth(), json=lookup)
    assert response.status_code == 428
    assert response.json() == {"detail": {"type": "authorization_required"}}
    assert calls == [{"client_id": ["client"], "scope": ["read"]}]
    clock.now += 5
    await service_manager.process_due(key)
    assert service_manager.store.load(key)[1] == clock.now + 10
    clock.now += 10
    await service_manager.process_due(key)
    assert calls[2]["device_code"] == ["private"]
    response = await client.post("/v1/token/resolve", headers=auth(), json=lookup)
    assert response.json()["access_token"] == "first"
    clock.now += 60
    await asyncio.gather(service_manager.process_due(key), service_manager.resolve(key, start_authorization=False))
    assert calls[3]["refresh_token"] == ["old"]
    assert len(calls) == 4
    clock.now += 60
    await service_manager.process_due(key)
    assert calls[4]["refresh_token"] == ["new"]
    token = await service_manager.resolve(key, start_authorization=False)
    assert token.access_token == "third"
    assert token.refresh_token == "new"


@pytest.mark.asyncio
async def test_renew_pending_link_when_only_one_minute_remains(service, monkeypatch):
    client, service_manager, clock = service
    key = ("crm", "alice")
    old = oauth.Pending(
        device_code="old", link={"authorization_url": "https://auth.example.org/old"},
        expires_at=clock.now + 61, interval=5,
    )
    service_manager.store.save(key, old, clock.now + 5)
    new = oauth.Pending(
        device_code="new", link={"authorization_url": "https://auth.example.org/new"},
        expires_at=clock.now + 300, interval=5,
    )
    start = AsyncMock(return_value=new)
    monkeypatch.setattr(oauth.device_code, "start", start)
    payload = {"mcp_name": "crm", "start_authorization": True}
    response = await client.post("/v1/token/resolve", headers=auth(), json=payload)
    assert response.json()["detail"]["authorization_url"] == old.link["authorization_url"]
    start.assert_not_awaited()

    clock.now += 1
    response = await client.post("/v1/token/resolve", headers=auth(), json={**payload, "start_authorization": False})
    assert response.json() == {"detail": {"type": "authorization_required"}}
    start.assert_not_awaited()
    requests = [client.post("/v1/token/resolve", headers=auth(), json=payload) for _ in range(2)]
    for response in await asyncio.gather(*requests):
        assert response.status_code == 428
        assert response.json()["detail"]["authorization_url"] == new.link["authorization_url"]
    start.assert_awaited_once_with(service_manager.servers["crm"])
    assert service_manager.store.load(key) == (new, clock.now + new.interval)


@pytest.mark.asyncio
async def test_external_save_replaces_pending_device_authorization(service):
    client, service_manager, clock = service
    key = ("crm", "alice")
    pending = oauth.Pending(device_code="private", link={}, expires_at=clock.now + 60, interval=5)
    service_manager.store.save(key, pending, clock.now)
    response = await client.post(
        "/v1/token/save", headers=auth(), json={"mcp_name": "crm", "access_token": "external", "expires_in": 30},
    )
    assert response.status_code == 200
    await service_manager.process_due(key)
    assert (await service_manager.resolve(key, start_authorization=False)).access_token == "external"
    clock.now += 30
    await service_manager.process_due(key)
    assert service_manager.store.load(key) is None

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio
from authlib.oauth2.rfc7636 import create_s256_code_challenge
from loguru import logger
from pydantic import SecretStr, ValidationError
from sqlalchemy import inspect
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, create_engine, select

from xpeech.agent.commands import mcp
from xpeech.agent.server.context import request_id_var
from xpeech.agent.server.schema import InboundMessage
from xpeech.agent.skills.skill import SkillsLoader
from xpeech.agent.tools import mcp_client
from xpeech.config.settings import MCPServerSettings, ToolConfig, settings
from xpeech.subapp.mcp_token_manager import app, dao, manager, oauth
from xpeech.subapp.mcp_token_manager.oauth import common, discovery
from xpeech.utils.database import get_database_engine
from xpeech.utils.jwt_auth import MCP_TOKEN_MANAGER_AUDIENCE, InternalToken, InternalUserToken, create_token


@pytest.fixture
def origin():
    return "https://tokens.example.org"


@pytest.fixture
def crm_transport():
    return "streamable-http"


@pytest_asyncio.fixture
async def service(monkeypatch, origin, crm_transport):
    config = {
        "transport": "streamable-http", "url": "https://mcp.example.org/device",
        "oauth2": {"client_id": "client", "scopes": ["read"]},
    }
    callback_url = origin + settings.tool.mcp.token_manager_callback_url.path
    tool = ToolConfig(mcp={"token_manager_callback_url": callback_url}, mcp_servers={
        "crm": config, "orders": config,
        "auto_crm": {
            "transport": crm_transport, "url": "https://mcp.example.org/protected",
            "oauth2": {"client_id": "configured-id", "client_secret": "configured-secret", "scopes": ["read", "configured"]},
        },
        "auto_only": {"transport": "streamable-http", "url": "https://mcp.example.org/protected", "oauth2": {}},
        "fixed": {
            "transport": "streamable-http", "url": "https://mcp.example.org/fixed",
            "oauth2": {"client_id": "fixed-id", "client_secret": "configured-secret"},
        },
        "public": {"transport": "streamable-http", "url": "https://mcp.example.org/public"},
    })
    assert tool.mcp_servers["crm"].user_scoped
    monkeypatch.setattr(settings, "tool", tool)
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    monkeypatch.setattr(app, "get_database_engine", lambda: engine)
    monkeypatch.setattr(dao, "create_tables", lambda engine, metadata: metadata.create_all(engine))
    clock = SimpleNamespace(now=int(time.time()))
    for module in (manager, oauth.device_code):
        monkeypatch.setattr(module, "time", SimpleNamespace(time=lambda: clock.now))
    async with app.app.router.lifespan_context(app.app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app.app), base_url="http://manager",
    ) as client:
        yield client, app.app.state.manager, clock


def auth(user="alice"):
    return {"Authorization": "Bearer " + create_token(InternalUserToken(user, MCP_TOKEN_MANAGER_AUDIENCE))}


@pytest.mark.asyncio
async def test_public_mcp_port_restricts_paths_but_leaves_methods_to_the_callback(service):
    client, _, _ = service
    headers = {"X-Xpeech-Callback-Only": "1"}
    path = settings.tool.mcp.token_manager_callback_url.path

    assert (await client.get(path, headers=headers)).status_code == 400
    assert (await client.post(path, headers=headers)).status_code == 405
    assert (await client.get("/health", headers=headers)).status_code == 404
    assert (await client.post("/v1/token/resolve", headers=headers)).status_code == 404
    assert (await client.get("/health")).status_code == 200


@pytest.mark.parametrize(("option", "value"), [
    ("transport", "stdio"), ("command", "node"), ("command_authorization_token_template", ""),
    ("headers", {}), ("headers", {"X-Workspace": "crm"}),
])
def test_explicit_oauth2_rejects_conflicting_mcp_config(option, value):
    with pytest.raises(ValidationError, match="stdio" if option in {"transport", "command"} else option):
        MCPServerSettings.model_validate({"transport": "streamable-http", "url": "https://mcp.example.org/mcp", "oauth2": {}, option: value})


def test_discovery_oauth2_fields_belong_to_the_oauth2_subtable():
    url = "https://mcp.example.org/mcp"
    public = MCPServerSettings(transport="streamable-http", url=url)
    assert public.oauth2 is None and not public.user_scoped
    protected = MCPServerSettings(transport="streamable-http", url=url, oauth2={})
    assert protected.oauth2 is not None and protected.user_scoped
    secret_only = MCPServerSettings(transport="streamable-http", url=url, oauth2={"client_secret": "secret"})
    assert secret_only.oauth2.client_id is None
    with pytest.raises(ValidationError, match="client_secret cannot be blank"):
        MCPServerSettings(transport="streamable-http", url=url, oauth2={"client_secret": " "})
    with pytest.raises(ValidationError, match="enabled"):
        MCPServerSettings(transport="streamable-http", url=url, oauth2={"enabled": False})
    headers = {"X-Workspace": "crm"}
    ordinary = MCPServerSettings(transport="streamable-http", url=url, headers=headers)
    assert ordinary.headers == headers and ordinary.oauth2 is None
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        MCPServerSettings.model_validate({"transport": "streamable-http", "url": url, "client_id": "misplaced", "scopes": ["read"]})


@pytest.mark.parametrize("config", [
    {"mcp_servers": {"crm": {"transport": "streamable-http", "url": "https://mcp.example.org", "oauth2": {"token_url": "https://auth.example.org"}}}},
    {"mcp_servers": {"crm": {"transport": "streamable-http", "url": "https://mcp.example.org", "oauth2": {"device_code": {}}}}},
    {"mcpServers": {"crm": {}}},
    {"mcp_servers": {"crm": {"transport": "streamable-http", "url": "https://mcp.example.org", "oauth2": {"client-id": "client"}}}},
    {"mcp_servers": {"crm": {"transport": "streamable-http", "url": "https://mcp.example.org", "oauth2": {"client-secret": "secret"}}}},
])
def test_mcp_config_rejects_legacy_keys(config):
    with pytest.raises(ValidationError):
        ToolConfig.model_validate({"mcp": {"token_manager_callback_url": "http://manager:7884/mcp/oauth2/callback"}, **config})


@pytest.fixture
def sse_auth_on_post():
    return False


@pytest_asyncio.fixture
async def discovered_provider(monkeypatch, request, sse_auth_on_post):
    events = []
    issuer = "https://auth.example.org/tenant"
    token_url = "https://token.example.org/exchange"
    metadata = getattr(request, "param", {"code_challenge_methods_supported": ["S256"]})
    messages = asyncio.Queue()

    class EventStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"event: endpoint\ndata: /messages\n\n"
            while True:
                yield b"event: message\ndata: " + await messages.get() + b"\n\n"

    def respond(request):
        host, path = request.url.host, request.url.path
        authorization = request.headers.get("authorization")
        payload = json.loads(request.content) if request.headers.get("content-type") == "application/json" else None
        events.append((request.method, host, path, authorization, payload))
        if host == "mcp.example.org" and path in {"/protected", "/fixed", "/public", "/device", "/messages"}:
            if request.method == "GET" and (authorization or sse_auth_on_post):
                return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=EventStream())
            if path != "/public" and not authorization:
                challenge = 'Bearer resource_metadata="https://mcp.example.org/metadata", scope="read challenge"'
                return httpx.Response(401, headers={"WWW-Authenticate": challenge if path in {"/protected", "/messages"} else "Bearer"})
            if payload["method"] == "initialize":
                result = {"protocolVersion": payload["params"]["protocolVersion"], "capabilities": {"tools": {}},
                          "serverInfo": {"name": "example", "version": "1"}}
            elif payload["method"] == "tools/list":
                result = {"tools": [{"name": "echo", "description": "Echo", "inputSchema": {"type": "object"}}]}
            else:
                return httpx.Response(202)
            reply = {"jsonrpc": "2.0", "id": payload["id"], "result": result}
            if path == "/messages":
                messages.put_nowait(json.dumps(reply).encode())
                return httpx.Response(202)
            return httpx.Response(200, json=reply)
        if host == "mcp.example.org" and path in {
            "/metadata", "/.well-known/oauth-protected-resource/fixed", "/.well-known/oauth-protected-resource/protected",
        }:
            resource = "fixed" if path.endswith("/fixed") else "protected"
            return httpx.Response(200, json={
                "resource": f"https://mcp.example.org/{resource}", "authorization_servers": [issuer],
                "scopes_supported": ["fallback-scope"] if resource == "fixed" else ["read", "write"],
            })
        if host == "mcp.example.org" and path == "/.well-known/oauth-protected-resource/device":
            return httpx.Response(200, json={
                "resource": "https://mcp.example.org/device", "authorization_servers": ["https://device.example.org"],
            })
        if host == "device.example.org" and path == "/.well-known/oauth-authorization-server":
            return httpx.Response(200, json={
                "issuer": "https://device.example.org", "device_authorization_endpoint": "https://device.example.org/authorize",
                "token_endpoint": "https://device.example.org/token", "grant_types_supported": [discovery.DEVICE_GRANT, "refresh_token"],
                "token_endpoint_auth_methods_supported": ["none"], "scopes_supported": ["read", "offline_access"],
            })
        if host == "auth.example.org" and path == "/tenant/.well-known/openid-configuration":
            return httpx.Response(200, json={
                "issuer": issuer, "authorization_endpoint": "https://auth.example.org/authorize",
                "token_endpoint": token_url, "registration_endpoint": "https://auth.example.org/register",
                "authorization_response_iss_parameter_supported": True,
                "device_authorization_endpoint": "https://auth.example.org/device",
                "grant_types_supported": ["authorization_code", discovery.DEVICE_GRANT, "refresh_token"],
                "token_endpoint_auth_methods_supported": ["none", "client_secret_basic"],
                **metadata,
            })
        if host == "auth.example.org" and path == "/register":
            assert payload["token_endpoint_auth_method"] == "none"
            assert "client_secret" not in payload
            return httpx.Response(201, json={"client_id": "dynamic-id"})
        if str(request.url) == token_url:
            form = parse_qs(request.content.decode())
            events.append(("form", host, path, authorization, form))
            if form["grant_type"] == ["refresh_token"]:
                if form["refresh_token"] == ["expired-refresh"]:
                    return httpx.Response(400, json={"error": "invalid_grant"})
                return httpx.Response(200, json={"access_token": "new-access", "refresh_token": "expired-refresh", "expires_in": 3600})
            code = form["code"][0]
            return httpx.Response(200, json={"access_token": f"access-{code}", "refresh_token": f"refresh-{code}", "expires_in": 3600})
        return httpx.Response(404)

    transport = httpx.MockTransport(respond)
    dns = AsyncMock(return_value=[(None, None, None, None, ("93.184.216.34", 443))])
    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", dns)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", lambda self, request: transport.handle_async_request(request))
    return transport, events, issuer


@pytest.mark.asyncio
@pytest.mark.parametrize(("crm_transport", "sse_auth_on_post"), [
    ("streamable-http", False), ("sse", False), ("sse", True),
])
@pytest.mark.parametrize("origin", ["https://tokens.example.org", "http://tokens.example.org:18884"])
async def test_agent_connects_anonymously_or_authorizes_from_chat_link(
    service, discovered_provider, monkeypatch, tmp_path, origin, crm_transport, sse_auth_on_post,
):
    client, service_manager, clock = service
    _, events, issuer = discovered_provider
    callback_url = origin + settings.tool.mcp.token_manager_callback_url.path

    def manager_client(user):
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app.app), base_url="http://manager", headers=auth(user))

    monkeypatch.setattr(mcp_client, "mcp_token_client", manager_client)
    monkeypatch.setattr(mcp, "mcp_token_client", manager_client)

    async def get_registration(name, user="alice"):
        workspace = tmp_path / user
        workspace.mkdir(exist_ok=True)
        return await mcp_client.get_session_mcp_registration_from_config(
            user, name, settings.tool.mcp_servers[name], workspace,
            skills_loader=SkillsLoader(workspace, channel="web_client", user_id=user),
        )

    public = await get_registration("public")
    protected = await get_registration("auto_crm")
    bob = await get_registration("auto_crm", "bob")
    try:
        assert "public" not in service_manager.servers
        assert len(await public.start_tool_discovery()) == 1
        assert not await protected.start_tool_discovery()
        assert protected.get_status()["status"] == "authorization_required"
        events.clear()
        start = {"mcp_name": "auto_crm", "start_authorization": True}
        message = InboundMessage(
            user_id="alice", channel="web_client", session_id="session", sender_name="Alice",
            content=[{"text": "/mcp-auth"}], files=[], session_metadata={},
        )
        reply = await mcp.authorize_mcp(SimpleNamespace(user_organization=None), message)
        assert all(event[0] == "GET" for event in events if event[1] == "mcp.example.org")
        assert any(event[2] == "/.well-known/oauth-protected-resource/protected" for event in events) == sse_auth_on_post
        assert reply.type == "markdown"
        assert reply.content.count("此连接仅支持内网授权") == 3
        link = next(line for line in reply.content.splitlines() if line.startswith("[授权 auto_crm]("))
        link = link.removesuffix(" 此连接仅支持内网授权，请连接内网后打开链接。")
        query = parse_qs(urlsplit(link.removeprefix("[授权 auto_crm](").removesuffix(")")).query)
        assert query["client_id"] == ["configured-id"]
        assert query["scope"] == ["read configured"]
        assert query["resource"] == ["https://mcp.example.org/protected"]
        assert query["code_challenge_method"] == ["S256"]
        assert query["redirect_uri"] == [callback_url]
        callback = query["redirect_uri"][0]
        registrations = [event[4] for event in events if event[2] == "/register"]
        assert len(registrations) == 1
        assert registrations[0]["scope"] == ("read write" if sse_auth_on_post else "read challenge")
        assert registrations[0]["redirect_uris"] == [callback]
        good = {"state": query["state"][0], "code": "alice", "iss": issuer}
        invalid = [{**good, "state": "wrong"}, {**good, "iss": "https://wrong.example.org"}, {**good, "iss": ""}]
        for params in invalid:
            assert (await client.get(urlsplit(callback).path, params=params)).status_code == 400
        assert not any(event[0] == "form" for event in events)
        response = await client.get(urlsplit(callback).path, params=good)
        assert response.status_code == 200
        assert "<title>授权成功</title>" in response.text
        assert "<h1>授权成功</h1>" in response.text
        assert "<p>请返回原页面。</p>" in response.text
        assert good["state"] not in response.text
        exchange = next(event[4] for event in events if event[0] == "form")
        assert exchange["resource"] == query["resource"]
        assert exchange["redirect_uri"] == query["redirect_uri"]
        assert "client_secret" not in exchange
        assert create_s256_code_challenge(exchange["code_verifier"][0]) == query["code_challenge"][0]
        assert not any(event[3] == "Bearer access-alice" for event in events)
        assert all(event[0] == "GET" for event in events if event[1] == "mcp.example.org")
        assert len(await protected.start_tool_discovery()) == 1
        assert any(event[3] == "Bearer access-alice" and event[4]["method"] == "tools/list" for event in events if event[4])
        if crm_transport == "sse":
            assert sum(event[:4] == ("GET", "mcp.example.org", "/protected", "Bearer access-alice")
                       for event in events) == 1
            assert all(event[3] == "Bearer access-alice" for event in events if event[2] == "/messages" and event[3])
        assert not await bob.start_tool_discovery()
        assert bob.get_status()["status"] == "authorization_required"
        key = ("auto_crm", "alice")
        token, next_action = service_manager.store.load_token(key)
        assert token.scope == "read configured"
        clock.now = next_action
        await asyncio.gather(service_manager.process_due(key), service_manager.process_due(key))
        refreshes = [event[4] for event in events if event[0] == "form" and event[4]["grant_type"] == ["refresh_token"]]
        assert len(refreshes) == 1
        assert refreshes[0]["resource"] == query["resource"]
        token, _ = service_manager.store.load_token(key)
        assert token.refresh_token == "expired-refresh"
        await service_manager.reject(key, "new-access")
        await service_manager.process_due(key)
        assert service_manager.store.load_token(key) is None
        assert (await client.post("/v1/token/resolve", headers=auth(), json=start)).status_code == 428
        assert sum(event[2] == "/register" for event in events) == 1
    finally:
        await asyncio.gather(public.aclose(), protected.aclose(), bob.aclose())


@pytest.mark.asyncio
async def test_mcp_auth_reports_registration_failure_without_logging_credentials(service, discovered_provider, monkeypatch):
    client, _, _ = service
    transport, _, _ = discovered_provider
    warning = Mock()
    monkeypatch.setattr(mcp.logger, "warning", warning)
    monkeypatch.setattr(mcp.logger, "info", warning)

    async def register(request):
        if request.url.path == "/register":
            return httpx.Response(400, json={"error_description": "private-registration-response"})
        return await transport.handle_async_request(request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", lambda self, request: register(request))
    client.headers.update(auth())
    reply = await mcp._resolve(client, "auto_only")
    assert "暂时无法获取授权链接" in reply
    logs = [call.args[0].format(*call.args[1:]) for call in warning.call_args_list]
    assert any("registration" in line and "HTTP 400" in line for line in logs)
    assert any("auto_only" in line and "registration_failed" in line for line in logs)
    assert any("auto_only" in line and "HTTP 502" in line for line in logs)
    assert "private-registration-response" not in str(logs)


@pytest.mark.asyncio
async def test_mcp_auth_reports_rejected_callback(service, discovered_provider, monkeypatch):
    client, _, _ = service
    transport, _, _ = discovered_provider

    async def register(request):
        if request.url.path == "/register":
            return httpx.Response(400, json={"error": "invalid_redirect_uri", "error_description": "private detail"})
        return await transport.handle_async_request(request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", lambda self, request: register(request))
    client.headers.update(auth())
    reply = await mcp._resolve(client, "auto_only")
    assert reply == "auto_only 的回调地址被拒绝。"


@pytest.mark.asyncio
async def test_mcp_auth_reports_missing_server_in_token_manager(service):
    client, _, _ = service
    client.headers.update(auth())
    request_id = str(uuid4())
    records = []
    sink = logger.add(lambda message: records.append(message.record))
    token = request_id_var.set(request_id)
    try:
        assert "暂时无法获取授权链接" in await mcp._resolve(client, "missing")
    finally:
        request_id_var.reset(token)
        logger.remove(sink)
    assert any(record["extra"].get("mcp_name") == "missing" and record["extra"]["request_id"] == request_id
               for record in records)
    assert any("HTTP 404" in record["message"] and request_id in record["message"] for record in records)


@pytest.mark.asyncio
async def test_oauth_logs_discovery_without_dynamic_credentials(service, discovered_provider, monkeypatch):
    _, service_manager, _ = service
    transport, _, _ = discovered_provider
    info = Mock()
    monkeypatch.setattr(discovery.logger, "info", info)
    issued = {
        "client_id": "issued-id", "client_secret": "issued-secret",
        "token_endpoint_auth_method": "client_secret_basic", "custom_field": "原始值",
    }

    async def register(request):
        if request.url.path == "/register":
            return httpx.Response(201, json=issued)
        return await transport.handle_async_request(request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", lambda self, request: register(request))
    key = ("auto_only", "alice")
    attempt = await service_manager.resolve(key, start_authorization=True)
    assert await service_manager.resolve(key, start_authorization=True) is attempt
    logs = "\n".join(call.args[0].format(*call.args[1:]) for call in info.call_args_list)
    assert "resource metadata accepted" in logs
    assert "issuer metadata accepted" in logs
    assert "dynamic registration succeeded client_secret_present=True" in logs
    assert "issued-secret" not in logs
    assert "issued-id" not in logs
    assert attempt.state not in logs


@pytest.mark.asyncio
async def test_configured_client_skips_registration_and_uses_well_known_metadata(service, discovered_provider, monkeypatch):
    client, _, _ = service
    _, events, issuer = discovered_provider
    warning = Mock()
    info = Mock()
    monkeypatch.setattr(manager.logger, "warning", warning)
    monkeypatch.setattr(discovery.logger, "info", info)
    response = await client.post("/v1/token/resolve", headers=auth(), json={"mcp_name": "fixed", "start_authorization": True})
    assert response.status_code == 428
    query = parse_qs(urlsplit(response.json()["detail"]["authorization_url"]).query)
    assert query["client_id"] == ["fixed-id"]
    assert not any(event[2] == "/register" for event in events)
    warning.assert_called_once()
    message = warning.call_args.args[0].format(*warning.call_args.args[1:])
    assert "fixed" in message and "client_id, client_secret" in message
    assert "configured-secret" not in message and "fixed-id" not in message
    assert "dynamic registration succeeded" not in str(info.call_args_list)
    assert "dynamic-id" not in str(info.call_args_list)
    assert "configured-secret" not in str(info.call_args_list)
    assert query["scope"] == ["fallback-scope"]
    assert "configured-secret" not in response.text
    callback = urlsplit(query["redirect_uri"][0]).path
    assert (await client.get(callback, params={"state": query["state"][0], "code": "fixed", "iss": issuer})).status_code == 200
    assert any(event[2] == "/.well-known/oauth-protected-resource/fixed" for event in events)
    assert any(event[2] == "/.well-known/oauth-authorization-server/tenant" for event in events)
    assert any(event[2] == "/.well-known/openid-configuration/tenant" for event in events)
    exchange = next(event for event in events if event[0] == "form")
    assert exchange[3] == "Basic Zml4ZWQtaWQ6Y29uZmlndXJlZC1zZWNyZXQ="
    response = await client.post("/v1/token/reject", headers=auth(), json={
        "mcp_name": "fixed", "access_token": "access-fixed", "scope": "extra fallback-scope",
    })
    assert response.status_code == 204
    response = await client.post("/v1/token/resolve", headers=auth(), json={"mcp_name": "fixed", "start_authorization": True})
    query = parse_qs(urlsplit(response.json()["detail"]["authorization_url"]).query)
    assert query["scope"] == ["fallback-scope extra"]


@pytest.mark.asyncio
@pytest.mark.parametrize("discovered_provider", [
    {"scopes_supported": ["read", "offline_access"], "authorization_endpoint": "https://auth.example.org/authorize?prompt=none"},
], indirect=True)
@pytest.mark.parametrize("configured_scopes", [None, ["read", "offline_access"]])
async def test_advertised_offline_access_is_requested_once(service, discovered_provider, configured_scopes):
    client, service_manager, _ = service
    _, events, issuer = discovered_provider
    service_manager.servers["auto_only"].oauth2.scopes = configured_scopes
    response = await client.post("/v1/token/resolve", headers=auth(), json={
        "mcp_name": "auto_only", "start_authorization": True,
    })
    query = parse_qs(urlsplit(response.json()["detail"]["authorization_url"]).query)
    expected = "read offline_access" if configured_scopes is not None else "read challenge offline_access"
    assert query["scope"] == [expected]
    assert query["prompt"] == ["consent"]
    registration = next(event[4] for event in events if event[2] == "/register")
    assert registration["scope"] == expected
    assert registration["grant_types"] == ["authorization_code", "refresh_token"]
    callback = await client.get(urlsplit(query["redirect_uri"][0]).path, params={
        "state": query["state"][0], "code": "browser", "iss": issuer,
    })
    assert callback.status_code == 200
    exchange = next(event[4] for event in events if event[0] == "form")
    assert exchange["scope"] == [expected]
    token, _ = service_manager.store.load_token(("auto_only", "alice"))
    assert token.refresh_token == "refresh-browser"


@pytest.mark.asyncio
@pytest.mark.parametrize("discovered_provider", [{"scopes_supported": ["read", "offline_access"]}], indirect=True)
@pytest.mark.parametrize("scopes", [[], ["read"]])
async def test_explicit_scopes_override_discovery_and_offline_access(service, discovered_provider, monkeypatch, scopes):
    client, service_manager, _ = service
    _, events, _ = discovered_provider
    service_manager.servers["auto_only"].oauth2.scopes = scopes
    warning = Mock()
    monkeypatch.setattr(manager.logger, "warning", warning)
    payload = {"mcp_name": "auto_only", "start_authorization": True}
    response = await client.post("/v1/token/resolve", headers=auth(), json=payload)
    query = parse_qs(urlsplit(response.json()["detail"]["authorization_url"]).query)
    assert query.get("scope", []) == scopes
    assert "prompt" not in query
    registration = next(event[4] for event in events if event[2] == "/register")
    assert registration.get("scope") == (" ".join(scopes) or None)
    assert registration["redirect_uris"] == query["redirect_uri"]
    await client.post("/v1/token/resolve", headers=auth(), json=payload)
    warning.assert_called_once()
    assert warning.call_args.args[1:] == ("auto_only", "scopes")


@pytest.mark.asyncio
@pytest.mark.parametrize("discovered_provider", [
    {"scopes_supported": ["read", "offline_access"], "grant_types_supported": ["authorization_code"]},
    {"scopes_supported": ["read"], "grant_types_supported": ["authorization_code", "refresh_token"]},
], indirect=True)
async def test_no_offline_access_without_refresh_and_scope_support(service, discovered_provider):
    client, _, _ = service
    response = await client.post("/v1/token/resolve", headers=auth(), json={
        "mcp_name": "auto_only", "start_authorization": True,
    })
    query = parse_qs(urlsplit(response.json()["detail"]["authorization_url"]).query)
    assert query["scope"] == ["read challenge"]
    assert "prompt" not in query


@pytest.mark.asyncio
@pytest.mark.parametrize(("discovered_provider", "use_pkce"), [
    ({"code_challenge_methods_supported": ["S256"]}, True), ({}, False),
], indirect=["discovered_provider"], ids=["s256", "no-pkce-declaration"])
async def test_empty_oauth2_dynamic_registration_and_one_time_browser_callback(service, discovered_provider, use_pkce):
    client, _, _ = service
    _, events, issuer = discovered_provider
    response = await client.post("/v1/token/resolve", headers=auth(), json={
        "mcp_name": "auto_only", "start_authorization": True,
    })
    assert response.status_code == 428
    query = parse_qs(urlsplit(response.json()["detail"]["authorization_url"]).query)
    assert query["client_id"] == ["dynamic-id"]
    assert query["scope"] == ["read challenge"]
    params = {"code": "browser", "state": query["state"][0], "iss": issuer}
    callback = urlsplit(query["redirect_uri"][0]).path
    assert (await client.get(callback, params={**params, "state": "unknown"})).status_code == 400
    responses = await asyncio.gather(*(client.get(callback, params=params) for _ in range(2)))
    assert sorted(result.status_code for result in responses) == [200, 400]
    assert all("access-browser" not in result.text for result in responses)
    assert sum(event[0] == "form" for event in events) == 1
    form = next(event[4] for event in events if event[0] == "form")
    assert form["client_id"] == ["dynamic-id"]
    assert "client_secret" not in form
    assert ("code_challenge" in query) == use_pkce
    assert ("code_challenge_method" in query) == use_pkce
    assert ("code_verifier" in form) == use_pkce
    assert "code_verifier" not in query


@pytest.mark.asyncio
async def test_dynamic_registration_runs_for_each_new_authorization(service, discovered_provider):
    _, service_manager, clock = service
    _, events, _ = discovered_provider
    key = ("auto_only", "alice")
    attempt = await service_manager.resolve(key, start_authorization=True)
    clock.now = attempt.expires_at
    await service_manager.resolve(key, start_authorization=True)
    assert sum(event[2] == "/register" for event in events) == 2


@pytest.mark.asyncio
async def test_configured_public_client_keeps_existing_token_until_reauthorization(service, discovered_provider):
    _, service_manager, _ = service
    _, events, issuer = discovered_provider
    key = ("auto_only", "alice")
    attempt = await service_manager.resolve(key, start_authorization=True)
    assert await service_manager.complete_authorization(attempt.state, "dynamic", issuer=issuer)
    config = service_manager.servers[key[0]].oauth2
    config.client_id = "public-client"
    events.clear()
    token = await service_manager.resolve(key, start_authorization=True)
    assert token.access_token == "access-dynamic"
    await service_manager.reject(key, token.access_token, scope="read")
    attempt = await service_manager.resolve(key, start_authorization=True)
    assert attempt.registration.client_id == "public-client"
    assert attempt.registration.token_auth_method == "none"
    assert not any(event[2] == "/register" for event in events)
    assert await service_manager.complete_authorization(attempt.state, "public", issuer=issuer)
    exchange = next(event[4] for event in events if event[0] == "form")
    assert exchange["client_id"] == ["public-client"]
    assert "client_secret" not in exchange
    config.scopes = ["read"]
    assert await service_manager.resolve(key, start_authorization=False) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("discovered_provider", [
    {"token_endpoint_auth_methods_supported": ["none", "client_secret_post"]},
], indirect=True)
async def test_manual_secret_with_dynamic_id_survives_restart(service, discovered_provider, monkeypatch):
    _, service_manager, clock = service
    _, events, issuer = discovered_provider
    key = ("auto_only", "alice")
    config = service_manager.servers[key[0]].oauth2
    config.client_secret = SecretStr("manual-secret")
    warning = Mock()
    monkeypatch.setattr(manager.logger, "warning", warning)
    attempt = await service_manager.resolve(key, start_authorization=True)
    assert attempt.registration.client_id == "dynamic-id"
    assert attempt.registration.token_auth_method == "client_secret_post"
    assert warning.call_args.args[1:] == ("auto_only", "client_secret")
    assert await service_manager.complete_authorization(attempt.state, "mixed", issuer=issuer)
    token, next_action = service_manager.store.load_token(key)
    assert token.refresh_client.client_id == "dynamic-id"
    assert token.refresh_client.client_secret is None
    with Session(service_manager.store.engine) as session:
        assert "client_secret" not in session.get_one(dao.StoredToken, key).refresh_client
    restarted = manager.TokenManager(dao.TokenStore(service_manager.store.engine), service_manager.servers)
    clock.now = next_action
    await restarted.process_due(key)
    forms = [event[4] for event in events if event[0] == "form"]
    assert [form["grant_type"] for form in forms] == [["authorization_code"], ["refresh_token"]]
    for form in forms:
        assert form["client_id"] == ["dynamic-id"]
        assert form["client_secret"] == ["manual-secret"]


@pytest.mark.asyncio
async def test_private_mcp_and_separate_sso(service, discovered_provider, monkeypatch):
    client, service_manager, _ = service
    _, events, issuer = discovered_provider

    async def resolve(host, port, **kwargs):
        ip = "10.0.0.5" if host == "mcp.example.org" else "192.168.1.8"
        return [(None, None, None, None, (ip, port))]

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", resolve)
    response = await client.post("/v1/token/resolve", headers=auth(), json={
        "mcp_name": "auto_only", "start_authorization": True,
    })
    query = parse_qs(urlsplit(response.json()["detail"]["authorization_url"]).query)
    assert query["client_id"] == ["dynamic-id"]
    callback = await client.get(urlsplit(query["redirect_uri"][0]).path, params={
        "state": query["state"][0], "code": "private", "iss": issuer,
    })
    assert callback.status_code == 200
    assert not any(event[3] == "Bearer access-private" for event in events)
    assert service_manager.store.load_token(("auto_only", "alice"))[0].access_token == "access-private"


@pytest.mark.asyncio
async def test_public_mcp_blocks_private_metadata_redirect(monkeypatch):
    async def resolve(host, port, **kwargs):
        ip = "93.184.216.34" if host == "mcp.example.org" else "192.168.1.5"
        return [(None, None, None, None, (ip, port))]

    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", resolve)
    send = AsyncMock(return_value=httpx.Response(302, headers={"Location": "https://sso.lan:9443/metadata"}))
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    async with common.http_client("https://mcp.example.org/mcp") as client:
        with pytest.raises(httpx.ConnectError, match="HTTPS destination unavailable"):
            await client.get("https://mcp.example.org/metadata", follow_redirects=True)
    send.assert_awaited_once()


@pytest.mark.asyncio
async def test_oauth_outbound_transport_blocks_any_private_dns_result(monkeypatch):
    loop = asyncio.get_running_loop()
    dns = AsyncMock(return_value=[(None, None, None, None, (host, 443)) for host in ("93.184.216.34", "127.0.0.1")])
    monkeypatch.setattr(loop, "getaddrinfo", dns)
    async with common.http_client("https://mcp.example.org/mcp") as client:
        with pytest.raises(httpx.ConnectError, match="HTTPS destination unavailable"):
            await client.get("https://metadata.example.org")
    assert dns.await_count == 2


def test_postgres_restart_removes_only_unconfigured_servers(postgres_database):
    store = dao.TokenStore(get_database_engine())
    store.initialize({"crm", "orders"})
    assert inspect(store.engine).get_table_names() == ["mcp_oauth_tokens"]
    token = oauth.Token(
        resource="https://mcp.example.org/mcp",
        access_token="access", refresh_token=None, expires_at=1300, refresh_expires_at=None, scope="read",
    )
    store.save_token(("crm", "alice"), token, 1300)
    store.save_token(("orders", "alice"), token, 1300)
    restarted = dao.TokenStore(get_database_engine())
    restarted.initialize({"orders"})
    assert restarted.load_token(("crm", "alice")) is None
    assert restarted.load_token(("orders", "alice")) == (token, 1300)
    assert restarted.due(1300) == ([("orders", "alice")], None)
    restarted.initialize(set())
    assert restarted.due(1300) == ([], None)


@pytest.mark.asyncio
async def test_restart_restores_only_issued_tokens_and_refresh_credentials(service):
    _, service_manager, _ = service
    store = service_manager.store
    key = ("crm", "alice")
    client = common.TokenClient(
        client_id="app", resource="https://mcp.example.org/mcp", token_url="https://auth.example.org/token",
        token_auth_method="client_secret_basic", client_secret=SecretStr("private-secret"),
    )
    token = oauth.Token(
        resource=client.resource, refresh_client=client,
        access_token="access", refresh_token="refresh", expires_at=1300, refresh_expires_at=2000, scope="read",
    )
    store.save_token(key, token, 1200)
    with Session(store.engine) as session:
        row = session.get_one(dao.StoredToken, key)
        assert row.refresh_client["client_secret"] == "private-secret"
        assert "private-secret" not in repr(row)
    restarted = dao.TokenStore(store.engine)
    assert restarted.load_token(key) == (token, 1200)
    assert restarted.due(1100) == ([], 1200)
    access_only = token.model_copy(update={"refresh_token": None, "refresh_client": None, "refresh_expires_at": None})
    restarted.save_token(key, access_only, 1300)
    assert restarted.load_token(key) == (access_only, 1300)


@pytest.mark.asyncio
async def test_pending_login_is_memory_only(service, discovered_provider, monkeypatch):
    _, service_manager, clock = service
    pending = oauth.Pending(
        device_code="private", link={"authorization_url": "https://auth.example.org/device"},
        expires_at=clock.now + 300, interval=5,
    )
    monkeypatch.setattr(oauth.device_code, "start", AsyncMock(return_value=pending))
    attempt = await service_manager.resolve(("auto_crm", "alice"), start_authorization=True)
    await service_manager.resolve(("crm", "alice"), start_authorization=True)
    await service_manager.resolve(("fixed", "alice"), start_authorization=True)
    assert "fixed" in service_manager.confidential_endpoints
    store = service_manager.store
    assert inspect(store.engine).get_table_names() == ["mcp_oauth_tokens"]
    assert store.due(clock.now + 3600) == ([], None)
    restarted = manager.TokenManager(dao.TokenStore(store.engine), service_manager.servers)
    assert not await restarted.complete_authorization(attempt.state, "code")
    assert not restarted.device_grants
    assert not restarted.attempts
    assert not restarted.confidential_endpoints


@pytest.mark.asyncio
async def test_failed_link_renewal_preserves_original_callback(service, discovered_provider, monkeypatch):
    _, service_manager, clock = service
    key = ("auto_crm", "alice")
    attempt = await service_manager.resolve(key, start_authorization=True)
    clock.now = attempt.expires_at - 60
    monkeypatch.setattr(discovery, "register", AsyncMock(side_effect=oauth.OAuthError("temporary_failure")))
    with pytest.raises(oauth.OAuthError, match="temporary_failure"):
        await service_manager.resolve(key, start_authorization=True)

    assert await service_manager.complete_authorization(
        attempt.state, "alice", issuer=attempt.registration.issuer,
    )
    assert attempt.state not in service_manager.states


@pytest.mark.asyncio
async def test_failed_device_renewal_preserves_polling(service, discovered_provider, monkeypatch):
    _, service_manager, clock = service
    key = ("crm", "alice")
    pending = oauth.Pending(
        device_code="original", link={"authorization_url": "https://auth.example.org/device"},
        expires_at=clock.now + 60, interval=5,
    )
    start = AsyncMock(side_effect=[pending, oauth.OAuthError("temporary_failure")])
    poll = AsyncMock(side_effect=oauth.OAuthError("authorization_pending"))
    monkeypatch.setattr(oauth.device_code, "start", start)
    monkeypatch.setattr(oauth.device_code, "poll", poll)
    await service_manager.resolve(key, start_authorization=True)
    grant = service_manager.device_grants[key]
    with pytest.raises(oauth.OAuthError, match="temporary_failure"):
        await service_manager.resolve(key, start_authorization=True)

    clock.now += pending.interval
    await service_manager.process_due(key)
    poll.assert_awaited_once_with(grant.registration, None, pending.device_code)
    assert service_manager.device_grants[key].next_poll_at == clock.now + pending.interval


@pytest.mark.asyncio
@pytest.mark.parametrize("discard", ["expired", "denied", "replaced", "exchange_failed"])
async def test_authorization_code_rejects_unusable_state(service, discovered_provider, monkeypatch, discard):
    client, service_manager, clock = service
    exchange = AsyncMock(side_effect=oauth.OAuthError("invalid_grant"))
    monkeypatch.setattr(oauth.authorization_code, "request_token", exchange)
    _, _, issuer = discovered_provider
    payload = {"mcp_name": "auto_crm", "start_authorization": True}
    response = await client.post("/v1/token/resolve", headers=auth(), json=payload)
    detail = response.json()["detail"]
    callback = settings.tool.mcp.token_manager_callback_url.path
    params = {"state": parse_qs(urlsplit(detail["authorization_url"]).query)["state"][0], "iss": issuer}
    if discard == "expired":
        clock.now = detail["expires_at"]
    elif discard == "denied":
        response = await client.get(callback, params={**params, "error": "access_denied", "error_description": "private"})
        assert response.status_code == 400
        assert "private" not in response.text
    elif discard == "replaced":
        clock.now = detail["expires_at"] - 60
        replacement = await client.post("/v1/token/resolve", headers=auth(), json=payload)
        assert replacement.json()["detail"]["authorization_url"] != detail["authorization_url"]
    else:
        response = await client.get(callback, params={**params, "code": "invalid"})
        assert response.status_code == 400
        exchange.assert_awaited_once()
        exchange.reset_mock()
    response = await client.get(callback, params={**params, "code": "provider-code"})
    assert response.status_code == 400
    assert "<title>授权未完成</title>" in response.text
    assert "<h1>授权未完成</h1>" in response.text
    assert "<p>请返回原页面。</p>" in response.text
    exchange.assert_not_awaited()
    assert service_manager.store.load_token(("auto_crm", "alice")) is None


@pytest.mark.asyncio
async def test_resolve_isolates_users_and_services(service, discovered_provider):
    client, service_manager, clock = service
    _, _, issuer = discovered_provider
    payload = {"mcp_name": "auto_crm", "start_authorization": True}
    for headers in ({}, {"Authorization": "Bearer " + create_token(InternalToken())}):
        response = await client.post("/v1/token/resolve", headers=headers, json=payload)
        assert response.status_code == 401
    response = await client.post("/v1/token/resolve", headers=auth(), json={**payload, "user_id": "bob"})
    assert response.status_code == 422
    for name, user in (("auto_crm", "alice"), ("auto_crm", "bob"), ("auto_only", "alice")):
        start = await client.post("/v1/token/resolve", headers=auth(user), json={**payload, "mcp_name": name})
        query = parse_qs(urlsplit(start.json()["detail"]["authorization_url"]).query)
        callback = await client.get(urlsplit(query["redirect_uri"][0]).path, params={
            "state": query["state"][0], "code": f"{name}-{user}", "iss": issuer,
        })
        assert callback.status_code == 200
        response = await client.post(
            "/v1/token/resolve", headers=auth(user), json={"mcp_name": name, "start_authorization": False},
        )
        assert response.json()["access_token"] == f"access-{name}-{user}"
    store = dao.TokenStore(service_manager.store.engine)
    with Session(store.engine) as session:
        rows = session.exec(select(dao.StoredToken)).all()
        assert len(rows) == 3
        for row in rows:
            assert row.access_token == f"access-{row.mcp_name}-{row.user_id}"
            assert row.refresh_token == f"refresh-{row.mcp_name}-{row.user_id}"
            assert row.access_token not in repr(row)
            assert row.refresh_token not in repr(row)
            assert set(row.refresh_client) == {"token_url", "client_id", "token_auth_method"}
            token, _ = store.load_token((row.mcp_name, row.user_id))
            assert token.access_token == row.access_token
            assert token.refresh_token == row.refresh_token
    due, next_action = store.due(clock.now + 3600)
    assert set(due) == {("auto_crm", "alice"), ("auto_crm", "bob"), ("auto_only", "alice")}
    assert all(isinstance(key, tuple) and store.load_token(key) is not None for key in due)
    assert next_action is None
    store.initialize({"auto_only"})
    assert store.load_token(("auto_crm", "alice")) is None
    assert store.load_token(("auto_crm", "bob")) is None
    assert store.load_token(("auto_only", "alice")) is not None
    store.initialize(set())
    assert store.load_token(("auto_only", "alice")) is None


@pytest.mark.asyncio
async def test_device_poll_and_rotation(service, discovered_provider, monkeypatch):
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

    transport, events, _ = discovered_provider

    async def provider(request):
        if request.url.host != "device.example.org" or request.method != "POST":
            return await transport.handle_async_request(request)
        calls.append(parse_qs(request.content.decode()))
        status, body = next(responses)
        return httpx.Response(status, json=body)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", lambda self, request: provider(request))
    key = ("crm", "alice")
    lookup = {"mcp_name": key[0], "start_authorization": False}
    response = await client.post("/v1/token/resolve", headers=auth(), json=lookup)
    assert response.status_code == 428
    assert response.json() == {"detail": {"type": "authorization_required"}}
    assert not calls
    assert key not in service_manager.device_grants
    start = {"mcp_name": key[0], "start_authorization": True}
    requests = [client.post("/v1/token/resolve", headers=auth(), json=start) for _ in range(2)]
    for response in await asyncio.gather(*requests):
        assert response.status_code == 428
        assert response.json()["detail"]["grant_type"] == "device_code"
        assert response.json()["detail"]["user_code"] == "ABCD"
        assert "private" not in response.text
    response = await client.post("/v1/token/resolve", headers=auth(), json=lookup)
    assert response.status_code == 428
    assert response.json() == {"detail": {"type": "authorization_required"}}
    assert calls == [{"client_id": ["client"], "scope": ["read"], "resource": ["https://mcp.example.org/device"]}]
    clock.now += 5
    await service_manager.process_due(key)
    assert service_manager.device_grants[key].next_poll_at == clock.now + 10
    clock.now += 10
    await service_manager.process_due(key)
    assert calls[2]["device_code"] == ["private"]
    assert "scope" not in calls[2]
    response = await client.post("/v1/token/resolve", headers=auth(), json=lookup)
    assert response.json()["access_token"] == "first"
    assert not any(event[3] == "Bearer first" for event in events)
    service_manager = manager.TokenManager(dao.TokenStore(service_manager.store.engine), service_manager.servers)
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
async def test_renew_pending_link_when_only_one_minute_remains(service, discovered_provider, monkeypatch):
    client, service_manager, clock = service
    key = ("crm", "alice")
    old = oauth.Pending(
        device_code="old", link={"authorization_url": "https://auth.example.org/old"},
        expires_at=clock.now + 61, interval=5,
    )
    new = oauth.Pending(
        device_code="new", link={"authorization_url": "https://auth.example.org/new"},
        expires_at=clock.now + 300, interval=5,
    )
    start = AsyncMock(return_value=old)
    monkeypatch.setattr(oauth.device_code, "start", start)
    payload = {"mcp_name": "crm", "start_authorization": True}
    response = await client.post("/v1/token/resolve", headers=auth(), json=payload)
    assert response.json()["detail"]["authorization_url"] == old.link["authorization_url"]
    start.reset_mock()
    start.return_value = new

    clock.now += 1
    response = await client.post("/v1/token/resolve", headers=auth(), json={**payload, "start_authorization": False})
    assert response.json() == {"detail": {"type": "authorization_required"}}
    start.assert_not_awaited()
    requests = [client.post("/v1/token/resolve", headers=auth(), json=payload) for _ in range(2)]
    for response in await asyncio.gather(*requests):
        assert response.status_code == 428
        assert response.json()["detail"]["authorization_url"] == new.link["authorization_url"]
    grant = service_manager.device_grants[key]
    start.assert_awaited_once_with(grant.registration, None)
    assert grant.pending == new
    assert grant.next_poll_at == clock.now + new.interval

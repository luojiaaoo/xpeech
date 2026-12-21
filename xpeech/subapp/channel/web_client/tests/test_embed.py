import base64
import json
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock
from urllib.parse import quote, unquote

import httpx
import jwt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import inspect
from sqlmodel import Session, func, select

from xpeech.config.settings import JWTChannelConfig, settings
from xpeech.subapp.channel.helper import BackendJWTParams
from xpeech.subapp.channel.web_client.dao import AuthenticationSession, User, WebClientDAO
from xpeech.utils.database import get_async_database_engine, get_database_engine
from xpeech.utils.ids import validate_session_id

pytestmark = pytest.mark.usefixtures("postgres_database")

web = import_module("xpeech.subapp.channel.web_client.app")
proxy = import_module("xpeech.subapp.channel.web_client.routes.proxy")
ORIGIN = "https://portal.example.test"
SESSION_ID = "018f0000-0000-7000-8000-000000000001"
NEXT_SESSION_ID = "018f0000-0000-7000-8000-000000000002"
EMBED_PATHS = [
    "/api/auth/embed", "/api/chat_sync", "/api/answer", "/api/files",
    "/api/history/sessions", f"/api/history/sessions/{SESSION_ID}",
]


@pytest.fixture
def client(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(web, "PBKDF2_ITERATIONS", 1)
    monkeypatch.setattr(settings.jwt, "channels", {
        "crm": JWTChannelConfig(secret_key="crm-test-channel-key-at-least-64-characters-for-sha512-signing-tests"),
    })
    app = web.create_app(web.WebConfig(
        backend_url="http://backend.test",
        static_dir=tmp_path / "missing", system_name="Assistant",
    ))
    with TestClient(app) as client:
        yield client


def signed_identity(user_id="alice", channel_name="crm", *, secret=None, claims=None, algorithm=None):
    if secret is None:
        channel = settings.jwt.channels.get(channel_name)
        secret = channel.secret_key if channel is not None else "unconfigured-channel-key-at-least-32-characters"
    payload = claims if claims is not None else {
        "sub": user_id, "exp": int((datetime.now(UTC) + timedelta(seconds=60)).timestamp()),
    }
    headers = {"kid": channel_name} if channel_name is not None else {}
    return jwt.encode(payload, secret, algorithm=algorithm or settings.jwt.algorithm, headers=headers)


def bearer(token=None, **extra):
    return {
        "Authorization": f"Bearer {token if token is not None else signed_identity()}",
        "x-session-id": SESSION_ID, "x-sender-name": quote("张三", safe=""), **extra,
    }


def send(client, path, headers):
    if path == "/api/chat_sync":
        return client.post(path, headers=headers, data={"content": "[]"})
    if path == "/api/answer":
        return client.post(path, headers=headers, data={
            "answer": "yes", "interaction_id": "form-1", "interaction_type": "question",
        })
    return client.get(path, headers=headers, params={"path": "report.txt"} if path == "/api/files" else {})


def stream_mock(monkeypatch):
    events = MagicMock()
    events.__aiter__.return_value = [{"event": "assistant_end", "context": "", "turn_id": SESSION_ID}]
    chat = MagicMock(return_value=nullcontext((httpx.Response(200), events)))
    sync = AsyncMock(return_value=httpx.Response(200, json=[{"event": "assistant", "context": "hello"}]))
    monkeypatch.setattr(proxy, "open_chat_stream", chat)
    monkeypatch.setattr(proxy, "open_chat_sync", sync)
    return SimpleNamespace(chat=chat, sync=sync)


def test_embed_validation_is_stateless_and_does_not_create_users_or_sessions(client, tmp_path, monkeypatch):
    for method in ("get_user_by_user_id", "create_user", "get_user_for_session", "create_session", "delete_session"):
        monkeypatch.setattr(WebClientDAO, method, AsyncMock(side_effect=AssertionError("Must not access local auth data")))
    stream = stream_mock(monkeypatch)
    answer = AsyncMock(return_value=httpx.Response(200, content=b"ok"))
    file = AsyncMock(return_value=httpx.Response(200, content=b"file"))
    monkeypatch.setattr(proxy, "submit_answer", answer)
    monkeypatch.setattr(proxy, "fetch_file", file)
    token = signed_identity("external_visitor")
    headers = bearer(token)
    identity = client.get("/api/auth/embed", headers=headers)
    assert identity.status_code == 200
    assert identity.json()["user_id"] == "external_visitor"
    assert 0 < identity.json()["expires_in"] <= 60
    assert set(identity.json()) == {"user_id", "expires_in"}
    assert identity.headers["cache-control"] == "no-store"
    assert "set-cookie" not in identity.headers
    for sender in ("张三", "李四"):
        assert send(client, "/api/chat_sync", {**headers, "x-sender-name": quote(sender, safe="")}).status_code == 200
        assert stream.sync.await_args.args[:2] == (BackendJWTParams(token), sender)
    assert send(client, "/api/answer", headers).status_code == 200
    assert send(client, "/api/files", headers).status_code == 200
    for mocked in (answer, file):
        assert mocked.await_args.args[0] == BackendJWTParams(token)
    assert client.post("/api/auth/logout", headers=headers).status_code == 204
    assert client.get("/api/auth/embed", headers=headers).status_code == 200
    engine = get_database_engine()
    try:
        with Session(engine) as database:
            assert database.exec(select(User.user_id)).all() == ["admin"]
            assert database.exec(select(func.count()).select_from(AuthenticationSession)).one() == 0
        assert "embedded_sessions" not in inspect(engine).get_table_names()
    finally:
        engine.dispose()
    assert "/api/auth/embed/session" not in client.app.openapi()["paths"]
    for method in (client.post, client.delete):
        assert method("/api/auth/embed/session").status_code == 404


def test_explicit_jwt_does_not_reuse_local_account_or_admin_cookie(client):
    assert client.post("/api/auth/login", json={"user_id": "admin", "password": "admin123456"}).status_code == 200
    local = client.post("/api/admin/users", json={
        "user_id": "alice", "username": "LocalAlice", "password": "alice-password", "is_admin": True,
    }).json()
    headers = bearer()
    assert client.get("/api/auth/embed", headers=headers).json()["user_id"] == "alice"
    for path in ("/api/auth/me", "/api/admin/users", "/api/statistics"):
        assert client.get(path, headers=headers).status_code == 403
    assert client.patch("/api/auth/password", headers=headers, json={"new_password": "new-password"}).status_code == 403
    assert client.get("/api/auth/me", headers={"Authorization": "Bearer invalid"}).status_code == 401
    assert client.patch(f"/api/admin/users/{local['id']}", json={"is_active": False}).status_code == 200
    assert client.get("/api/auth/embed", headers=headers).status_code == 200
    assert client.delete(f"/api/admin/users/{local['id']}").status_code == 204
    assert client.get("/api/auth/embed", headers=headers).status_code == 200
    assert client.post("/api/auth/logout", headers=headers).status_code == 204
    assert client.get("/api/auth/me").json()["user_id"] == "admin"
    assert client.get("/api/auth/embed", headers=bearer(signed_identity("admin"))).status_code == 200
    assert client.get("/api/admin/users", headers=bearer(signed_identity("admin"))).status_code == 403


@pytest.mark.parametrize("origin", [ORIGIN, "https://other.test", "https://unconfigured.test", "http://localhost:3000"])
def test_cors_and_embedding_work_without_origin_configuration(client, origin):
    for path, method in (("/api/auth/embed", "GET"), ("/api/chat_sync", "POST"), ("/api/admin/users/1", "PATCH")):
        response = client.options(path, headers={
            "Origin": origin, "Access-Control-Request-Method": method,
            "Access-Control-Request-Headers": "content-type,authorization,x-session-id,x-sender-name",
        })
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == "*"
        assert "x-sender-name" in response.headers["access-control-allow-headers"]
        assert "access-control-allow-credentials" not in response.headers
    headers = {**bearer(), "Origin": origin}
    assert client.get("/api/auth/embed", headers=headers).status_code == 200
    invalid = client.get("/api/auth/embed", headers={"Authorization": "Bearer invalid", "Origin": origin})
    assert invalid.status_code == 401
    assert invalid.headers["access-control-allow-origin"] == "*"
    assert client.get("/?embed=1").headers["content-security-policy"] == "frame-ancestors *"
    sdk = client.get("/embed.js", headers={"Origin": origin})
    assert sdk.status_code == 200
    assert sdk.headers["access-control-allow-origin"] == "*"


@pytest.mark.parametrize("user_id", ["", "  ", "x" * 129, "a\nb", "../admin", "user/name", "alice@example.test", "用户"])
def test_invalid_subjects_are_rejected(client, user_id):
    assert client.get("/api/auth/embed", headers=bearer(signed_identity(user_id))).status_code == 401


@pytest.mark.parametrize("user_id", ["alice", "admin", "Alice Smith", "0"])
def test_business_jwt_is_forwarded_unchanged_for_chat_answers_and_files(client, monkeypatch, user_id):
    name = "crm.portal-v2"
    secret = "custom-crm-portal-key-at-least-64-characters-for-sha512-signing-tests"
    monkeypatch.setattr(settings.jwt, "channels", {name: JWTChannelConfig(secret_key=secret)})
    token = signed_identity(user_id, name, claims={
        "sub": user_id, "exp": int((datetime.now(UTC) + timedelta(seconds=10)).timestamp()), "source": "portal",
    })
    headers = bearer(token, **{"x-user-id": "spoofed-user", "x-channel-name": "web_client"})
    calls = []

    def backend(request):
        calls.append(request)
        backend_token = request.headers["authorization"].removeprefix("Bearer ")
        assert backend_token == token
        assert "x-channel-name" not in request.headers
        claims = jwt.decode(backend_token, secret, algorithms=[settings.jwt.algorithm])
        assert claims["sub"] == user_id
        assert jwt.get_unverified_header(backend_token)["kid"] == name
        if request.url.path == "/chat_sync":
            assert request.headers["accept"] == "application/json"
            assert unquote(request.headers["x-sender-name"]) == "张三"
            assert validate_session_id(request.headers["x-session-id"]) != SESSION_ID
            return httpx.Response(200, json=[{"event": "assistant", "context": "hello"}])
        return httpx.Response(200, content=b'data: {"event":"assistant_end","context":""}\n\n')

    async_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: async_client(**kwargs, transport=httpx.MockTransport(backend)))
    for path in EMBED_PATHS[1:]:
        assert send(client, path, headers).status_code == 200
    assert [request.url.path for request in calls] == ["/chat_sync", "/answer", "/files"]
    assert unquote(calls[0].headers["x-sender-name"]) == "张三"
    assert calls[1].content == b"answer=yes&interaction_id=form-1&interaction_type=question"


@pytest.mark.parametrize("path", ["/api/chat_sync", "/api/answer"])
@pytest.mark.parametrize("session_id", [None, "", "default", "invalid", "018f0000-0000-4000-8000-000000000001", SESSION_ID.upper()])
def test_embedded_requests_require_canonical_uuidv7(client, monkeypatch, path, session_id):
    monkeypatch.setattr(httpx, "AsyncClient", Mock(side_effect=AssertionError("Must not contact backend")))
    headers = bearer()
    if session_id is None:
        headers.pop("x-session-id")
    else:
        headers["x-session-id"] = session_id
    assert send(client, path, headers).status_code == 422


def test_two_embedded_conversations_keep_distinct_ids(client, monkeypatch):
    stream = stream_mock(monkeypatch)
    headers = bearer()
    for session_id in (SESSION_ID, SESSION_ID, NEXT_SESSION_ID):
        with client.websocket_connect("/api/chat/ws") as socket:
            socket.send_json({
                "type": "start", "session_id": session_id, "content": "[]",
                "token": headers["Authorization"].removeprefix("Bearer "),
                "sender_name": headers["x-sender-name"],
            })
            assert socket.receive_json()["type"] == "event"
            assert socket.receive_json()["type"] == "done"
    assert [call.kwargs["session_id"] for call in stream.chat.call_args_list] == [SESSION_ID, SESSION_ID, NEXT_SESSION_ID]


def test_embedded_sender_name_is_required(client, monkeypatch):
    stream = stream_mock(monkeypatch)
    headers = bearer()
    headers.pop("x-sender-name")
    assert send(client, "/api/chat_sync", headers).status_code == 422
    stream.chat.assert_not_called()
    stream.sync.assert_not_awaited()


@pytest.mark.parametrize("sender", ["", "%20", "%FF"])
def test_embedded_sender_name_is_validated(client, monkeypatch, sender):
    stream = stream_mock(monkeypatch)
    headers = bearer()
    headers["x-sender-name"] = sender
    assert send(client, "/api/chat_sync", headers).status_code == 422
    stream.chat.assert_not_called()
    stream.sync.assert_not_awaited()


@pytest.mark.parametrize("channel", [None, "unknown", "internal", "feishu", "web_client", "", "bad name"])
def test_jwt_must_use_a_configured_custom_channel(client, channel):
    assert client.get("/api/auth/embed", headers=bearer(signed_identity(channel_name=channel))).status_code == 401


@pytest.mark.parametrize("path", EMBED_PATHS)
@pytest.mark.parametrize("claims", [
    {"sub": "alice"}, {"exp": 9999999999}, {"sub": 0, "exp": 9999999999},
    {"sub": "alice", "exp": 1}, {"sub": "alice", "exp": True},
    {"sub": "alice", "exp": "9999999999"}, {"sub": "alice", "exp": float("inf")},
    {"sub": "alice", "exp": float("nan")}, {"sub": "alice", "exp": 1e100},
    {"sub": "alice", "exp": 9999999999, "nbf": 9999999998},
])
def test_invalid_claims_are_rejected_on_every_request(client, monkeypatch, path, claims):
    monkeypatch.setattr(httpx, "AsyncClient", Mock(side_effect=AssertionError("Must not contact backend")))
    assert send(client, path, bearer(signed_identity(claims=claims))).status_code == 401


def test_signature_tampering_wrong_keys_and_algorithm_substitution_are_rejected(client):
    valid = signed_identity()
    parts = valid.split(".")
    claims = json.loads(base64.urlsafe_b64decode(parts[1] + "=="))
    claims["sub"] = "admin"
    parts[1] = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()
    for token in (
        ".".join(parts), signed_identity("admin", secret="wrong-signing-key-at-least-32-characters"),
        signed_identity("admin", algorithm="HS512"),
        jwt.encode({"sub": "admin", "exp": 9999999999}, "", algorithm="none", headers={"kid": "crm"}),
        "not.a.jwt", "embed_legacy-token", "x" * 16385,
    ):
        assert client.get("/api/auth/embed", headers=bearer(token)).status_code == 401


def test_jwt_expiration_is_checked_again_for_each_request(client, monkeypatch):
    stream = stream_mock(monkeypatch)
    expires_at = int((datetime.now(UTC) + timedelta(seconds=60)).timestamp())
    headers = bearer(signed_identity(claims={"sub": "alice", "exp": expires_at}))
    assert client.get("/api/auth/embed", headers=headers).status_code == 200
    assert send(client, "/api/chat_sync", headers).status_code == 200
    after_expiration = datetime.fromtimestamp(expires_at + 1, UTC)
    monkeypatch.setattr(jwt.api_jwt, "datetime", SimpleNamespace(now=lambda tz: after_expiration))
    for path in EMBED_PATHS:
        assert send(client, path, headers).status_code == 401
    stream.chat.assert_not_called()
    assert stream.sync.await_count == 1


def test_global_algorithm_is_used_but_no_new_lifetime_or_token_is_issued(client, monkeypatch):
    monkeypatch.setattr(settings.jwt, "algorithm", "HS512")
    monkeypatch.setattr(settings.jwt, "access_token_expire_seconds", 45)
    headers = bearer(signed_identity(claims={"sub": "alice", "exp": 9999999999, "aud": "business", "is_admin": True}))
    response = client.get("/api/auth/embed", headers=headers)
    assert response.status_code == 200
    assert response.json()["user_id"] == "alice"
    assert response.json()["expires_in"] > 45
    assert client.get("/api/admin/users", headers=headers).status_code == 403


def test_embedded_jwt_cannot_authenticate_through_cookies(client):
    headers = bearer()
    client.cookies.set("xpeech_session", headers["Authorization"].removeprefix("Bearer "))
    for path in EMBED_PATHS:
        assert send(client, path, {}).status_code == 401
    assert client.get("/api/auth/embed", headers=headers).status_code == 200


@pytest.mark.parametrize("session_id", [SESSION_ID, NEXT_SESSION_ID])
def test_local_cookie_login_signs_backend_jwt_with_explicit_session(client, monkeypatch, session_id):
    secret = "web-client-test-key-at-least-64-characters-for-sha512-signing-tests"
    monkeypatch.setitem(settings.jwt.channels, "web_client", JWTChannelConfig(secret_key=secret))
    assert client.post("/api/auth/login", json={"user_id": "admin", "password": "admin123456"}).status_code == 200
    calls = []

    def backend(request):
        calls.append(request)
        token = request.headers["authorization"].removeprefix("Bearer ")
        assert jwt.get_unverified_header(token)["kid"] == "web_client"
        assert jwt.decode(token, secret, algorithms=[settings.jwt.algorithm])["sub"] == "admin"
        if request.url.path == "/chat_sync":
            assert validate_session_id(request.headers["x-session-id"]) != session_id
        else:
            assert request.headers["x-session-id"] == session_id
        return httpx.Response(200, content=b'data: {"event":"assistant_end","context":""}\n\n')

    async_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: async_client(**kwargs, transport=httpx.MockTransport(backend)))
    headers = {"x-channel-name": "crm", "x-session-id": session_id}
    for path in ("/api/chat_sync", "/api/chat_sync", "/api/answer"):
        assert send(client, path, headers).status_code == 200
    assert len(calls) == 3
    assert calls[0].headers["x-session-id"] != calls[1].headers["x-session-id"]
    assert client.post("/api/auth/logout").status_code == 204
    assert client.get("/api/auth/me").status_code == 401


@pytest.mark.parametrize("path", ["/api/chat_sync", "/api/answer"])
@pytest.mark.parametrize("session_id", [SESSION_ID, None, "", "not-a-uuid"])
def test_local_cookie_requests_accept_uuidv7_sessions(client, monkeypatch, path, session_id):
    monkeypatch.setitem(
        settings.jwt.channels,
        "web_client",
        JWTChannelConfig(secret_key="web-client-test-key-at-least-64-characters-for-sha512-signing-tests"),
    )
    stream_mock(monkeypatch)
    monkeypatch.setattr(proxy, "submit_answer", AsyncMock(return_value=httpx.Response(200, content=b"ok")))
    assert client.post("/api/auth/login", json={"user_id": "admin", "password": "admin123456"}).status_code == 200
    expected_status = 200 if session_id == SESSION_ID else 422
    headers = {"x-session-id": session_id} if session_id is not None else {}
    assert send(client, path, headers).status_code == expected_status


@pytest.mark.asyncio
async def test_local_sessions_survive_reinitialization():
    dao = WebClientDAO(get_async_database_engine())
    try:
        await dao.initialize(lambda: "admin-hash")
        admin = await dao.get_user_by_user_id("admin")
        await dao.create_session(
            token_hash="old-session", user_id=admin.id,
            expires_at=datetime(2999, 1, 1, tzinfo=UTC),
        )
        await dao.initialize(lambda: "unused")
        assert (await dao.get_user_for_session("old-session")).user_id == "admin"
        async with dao.engine.connect() as connection:
            tables = await connection.run_sync(lambda sync: inspect(sync).get_table_names())
            assert "embedded_sessions" not in tables
    finally:
        await dao.close()

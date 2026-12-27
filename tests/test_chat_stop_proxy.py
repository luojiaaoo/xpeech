"""Stop forwarding preserves the existing cookie/JWT user and session contract."""

import json
from urllib.parse import parse_qs

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from xpeech.subapp.channel.web_client import backend
from xpeech.subapp.channel.web_client.dao import User
from xpeech.subapp.channel.web_client.history import JsonlEventHistoryRepository
from xpeech.subapp.channel.web_client.routes.proxy import create_proxy_router
from xpeech.utils.jwt_auth import ChannelToken, VerifyChannelToken, create_token, verify_token

SESSION_ID = "018f0000-0000-7000-8000-000000000001"


@pytest.mark.parametrize("identity", ["cookie", "jwt"])
def test_mcp_warmup_proxy_forwards_user_without_session(tmp_path, monkeypatch, identity):
    token = create_token(ChannelToken("web_client", user_id="alice"))
    user = (
        verify_token(VerifyChannelToken(token)) if identity == "jwt"
        else User(user_id="alice", username="Alice", password_hash="unused")
    )

    def current_user():
        return user

    app = FastAPI()
    app.include_router(create_proxy_router(
        "http://backend.test", current_user, current_user,
        JsonlEventHistoryRepository(tmp_path), "test_cookie",
    ))

    def respond(request):
        assert request.method == "POST"
        assert request.url.path == "/mcp/warmup"
        assert "x-session-id" not in request.headers
        forwarded = request.headers["authorization"].removeprefix("Bearer ")
        assert verify_token(VerifyChannelToken(forwarded)).user_id == "alice"
        if identity == "jwt":
            assert forwarded == token
        return httpx.Response(204)

    client_class = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client_class(
        transport=httpx.MockTransport(respond), **kwargs,
    ))
    response = TestClient(app).post("/api/mcp/warmup", headers={"x-user-id": "bob"})
    assert response.status_code == 204
    assert response.content == b""


@pytest.mark.parametrize("extra_data", [None, {}, {"details": ["补充", 42]}])
def test_answer_proxy_requires_and_forwards_interaction_id_and_type(tmp_path, monkeypatch, extra_data):
    def current_user():
        return User(user_id="alice", username="Alice", password_hash="unused")

    app = FastAPI()
    app.include_router(create_proxy_router(
        "http://backend.test", current_user, current_user,
        JsonlEventHistoryRepository(tmp_path), "test_cookie",
    ))

    def respond(request):
        assert request.url.path == "/answer"
        assert request.headers["x-session-id"] == SESSION_ID
        form = parse_qs(request.content.decode())
        if extra_data is not None:
            assert json.loads(form.pop("extra_data")[0]) == extra_data
        assert form == {
            "answer": ["confirm"], "interaction_id": ["form-1"], "interaction_type": ["execution_confirmation"],
        }
        return httpx.Response(409, json={"detail": "expired"})

    client_class = httpx.AsyncClient
    monkeypatch.setattr(backend.httpx, "AsyncClient", lambda **kwargs: client_class(
        transport=httpx.MockTransport(respond), **kwargs,
    ))
    client = TestClient(app, headers={"x-session-id": SESSION_ID})
    data = {"answer": "confirm", "interaction_id": "form-1"}
    assert client.post("/api/answer", data=data).status_code == 422
    assert client.post("/api/answer", data={**data, "interaction_type": "unknown"}).status_code == 422
    assert client.post(
        "/api/answer", data={"answer": "confirm", "interaction_type": "execution_confirmation"},
    ).status_code == 422
    data["interaction_type"] = "execution_confirmation"
    assert client.post("/api/answer", data={**data, "extra_data": "[]"}).status_code == 422
    if extra_data is not None:
        data["extra_data"] = json.dumps(extra_data)
    response = client.post("/api/answer", data=data)
    assert response.status_code == 409
    assert response.json() == {"detail": "expired"}


@pytest.mark.parametrize("identity", ["cookie", "jwt"])
@pytest.mark.parametrize("upstream_status", [200, 401])
@pytest.mark.parametrize("action", ["stop", "status"])
def test_chat_control_proxy_forwards_verified_identity_session_and_response(
    tmp_path, monkeypatch, identity, upstream_status, action,
):
    token = create_token(ChannelToken("web_client", user_id="alice"))
    user = (
        verify_token(VerifyChannelToken(token)) if identity == "jwt"
        else User(user_id="alice", username="Alice", password_hash="unused")
    )

    def current_user():
        return user

    app = FastAPI()
    app.include_router(create_proxy_router(
        "http://backend.test", current_user, current_user,
        JsonlEventHistoryRepository(tmp_path), "test_cookie",
    ))
    assert "/api/chat" not in app.openapi()["paths"]
    assert TestClient(app).post("/api/chat").status_code == 404
    requests = []
    method = "POST" if action == "stop" else "GET"
    payload = {"stopped" if action == "stop" else "active": True} if upstream_status == 200 else {"detail": "Expired token"}

    def respond(request):
        requests.append(request)
        assert request.url.path == f"/chat/{action}"
        assert request.method == method
        assert request.headers["x-session-id"] == SESSION_ID
        assert "x-user-id" not in request.headers
        assert "x-sender-name" not in request.headers
        forwarded_token = request.headers["authorization"].removeprefix("Bearer ")
        assert verify_token(VerifyChannelToken(forwarded_token)).user_id == "alice"
        if identity == "jwt":
            assert forwarded_token == token
        return httpx.Response(upstream_status, json=payload)

    client_class = httpx.AsyncClient
    monkeypatch.setattr(backend.httpx, "AsyncClient", lambda **kwargs: client_class(
        transport=httpx.MockTransport(respond), **kwargs,
    ))
    client = TestClient(app)
    response = client.request(method, f"/api/chat/{action}", headers={"x-session-id": SESSION_ID, "x-user-id": "bob"})
    assert response.status_code == upstream_status
    assert response.json() == payload
    if action == "status":
        assert response.headers["cache-control"] == "no-store"
        for invalid_id in (None, "", "not-a-uuid"):
            invalid_headers = {} if invalid_id is None else {"x-session-id": invalid_id}
            assert client.get("/api/chat/status", headers=invalid_headers).status_code == 422
    assert len(requests) == 1
    for path in ("/api/chat_sync", "/api/chat/stop", "/api/answer"):
        parameters = app.openapi()["paths"][path]["post"]["parameters"]
        session_header = next(parameter for parameter in parameters if parameter["name"] == "x-session-id")
        assert session_header["required"] is True
        for invalid_id in (None, "", "default", "not-a-uuid", SESSION_ID.upper()):
            headers = {} if invalid_id is None else {"x-session-id": invalid_id}
            invalid = client.post(path, headers=headers, data={
                "content": "[]", "answer": "yes", "interaction_id": "form-1", "interaction_type": "question",
            })
            assert invalid.status_code == 422
        assert len(requests) == 1

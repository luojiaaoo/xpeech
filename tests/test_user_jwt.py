"""External user identity and trusted internal request parameters."""

from unittest.mock import Mock

import jwt
import pytest
from fastapi.testclient import TestClient

from xpeech.agent.loop import AgentLoop, PendingAnswer
from xpeech.agent.server.api import app
from xpeech.config.settings import settings
from xpeech.utils.jwt_auth import (
    FEISHU_SCHEDULE_AUDIENCE,
    ChannelToken,
    InternalUserToken,
    VerifyChannelToken,
    create_token,
    verify_token,
)


def user_headers(user_id="alice"):
    token = create_token(ChannelToken("web_client", user_id=user_id))
    return {"Authorization": f"Bearer {token}", "x-session-id": "00000000-0000-7000-8000-000000000000"}


def test_user_identity_is_validated_once_and_read_only(monkeypatch):
    token = create_token(ChannelToken("web_client", user_id="alice"))
    decode = Mock(wraps=jwt.decode)
    monkeypatch.setattr(jwt, "decode", decode)
    auth = verify_token(VerifyChannelToken(token))
    assert auth.user_id == "alice"
    assert auth.claims["sub"] == "alice"
    with pytest.raises(AttributeError):
        auth.user_id = "bob"
    assert auth.user_id == "alice"
    assert decode.call_count == 1


@pytest.mark.parametrize("subject", [None, "", 123, False, [], {}, "../bob", "a/b", "x" * 129])
def test_user_auth_rejects_missing_or_invalid_subject(subject):
    claims = {"exp": 9999999999}
    if subject is not None:
        claims["sub"] = subject
    token = jwt.encode(
        claims, settings.jwt.channels["web_client"].secret_key,
        algorithm=settings.jwt.algorithm, headers={"kid": "web_client"},
    )
    if subject is None:
        assert verify_token(VerifyChannelToken(token)).user_id is None
    else:
        with pytest.raises(jwt.InvalidTokenError):
            verify_token(VerifyChannelToken(token))
    response = TestClient(app).post(
        "/answer", data={"answer": "yes"},
        headers={"Authorization": f"Bearer {token}", "x-user-id": "alice", "x-session-id": "00000000-0000-7000-8000-000000000000"},
    )
    assert response.status_code == 401


@pytest.mark.parametrize("user_id", ["", "../bob", "x" * 129])
def test_signer_rejects_invalid_user_id(user_id):
    with pytest.raises(ValueError):
        create_token(ChannelToken("web_client", user_id=user_id))


@pytest.mark.parametrize("method, path", [
    ("POST", "/chat"), ("POST", "/chat/stop"), ("POST", "/chat_sync"), ("POST", "/answer"),
    ("GET", "/files?path=report.txt"), ("GET", "/skills"), ("POST", "/skills/import"),
])
@pytest.mark.parametrize("user_id", [None, "alice"])
def test_user_endpoints_reject_channel_only_tokens(method, path, user_id):
    token = create_token(ChannelToken("web_client"))
    headers = {"Authorization": f"Bearer {token}"}
    if user_id is not None:
        headers["x-user-id"] = user_id
    response = TestClient(app).request(method, path, headers=headers)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize(("interaction_type", "wrong_type"), [
    ("question", "execution_confirmation"),
    ("execution_confirmation", "question"),
])
def test_answer_requires_matching_id_and_type_and_accepts_only_once(monkeypatch, interaction_type, wrong_type):
    headers = user_headers()
    pending = PendingAnswer(interaction_type=interaction_type)
    monkeypatch.setattr(AgentLoop, "PENDING_ANSWERS", {("alice", headers["x-session-id"]): pending})
    client = TestClient(app, headers=headers)
    data = {"answer": "cancel", "interaction_id": pending.interaction_id, "interaction_type": interaction_type}
    for field in ("interaction_id", "interaction_type"):
        missing = data.copy()
        del missing[field]
        assert client.post("/answer", data=missing).status_code == 422
        assert client.post("/answer", data={**data, field: ""}).status_code == 422
    assert client.post("/answer", data={**data, "interaction_type": "unknown"}).status_code == 422
    assert client.post("/answer", data={**data, "interaction_id": "expired"}).status_code == 409
    assert client.post("/answer", data={**data, "interaction_type": wrong_type}).status_code == 409
    assert not pending.event.is_set() and pending.answer == ""
    assert client.post("/answer", data=data).status_code == 200
    assert client.post("/answer", data={**data, "answer": "confirm"}).status_code == 409
    assert pending.event.is_set() and pending.answer == "cancel"


def test_answer_validates_channel_extra_data_without_passing_it_to_waiter(monkeypatch):
    headers = user_headers()
    pending = PendingAnswer(interaction_type="execution_confirmation")
    monkeypatch.setattr(AgentLoop, "PENDING_ANSWERS", {("alice", headers["x-session-id"]): pending})
    client = TestClient(app, headers=headers)
    data = {"answer": "cancel", "interaction_id": pending.interaction_id, "interaction_type": pending.interaction_type}
    for invalid in ("{", "[]", "null", '"text"'):
        assert client.post("/answer", data={**data, "extra_data": invalid}).status_code == 422
    assert not pending.event.is_set()
    data["extra_data"] = '{"answer":"confirm","details":{"ids":[1,"甲"]}}'
    response = client.post("/answer", data=data)
    assert response.json() == {"message": "Answer received"}
    assert pending.event.is_set() and pending.answer == "cancel"
    assert not hasattr(pending, "extra_data")


def test_answer_uses_and_returns_jwt_identity(monkeypatch):
    decode = Mock(wraps=jwt.decode)
    monkeypatch.setattr(jwt, "decode", decode)
    alice = PendingAnswer(interaction_type="question")
    bob = PendingAnswer(interaction_type="question")
    monkeypatch.setattr(AgentLoop, "PENDING_ANSWERS", {("alice", "00000000-0000-7000-8000-000000000000"): alice, ("bob", "00000000-0000-7000-8000-000000000000"): bob})
    response = TestClient(app).post(
        "/answer?user_id=bob",
        data={
            "answer": "yes", "user_id": "bob", "interaction_id": alice.interaction_id, "interaction_type": "question",
        },
        headers={**user_headers(), "x-user-id": "bob"},
    )
    assert response.status_code == 200
    assert alice.answer == "yes"
    assert alice.event.is_set()
    assert not bob.event.is_set()
    assert response.headers["x-user-id"] == "alice"
    assert response.headers["x-channel"] == "web_client"
    decode.assert_called_once()


def test_file_download_is_bound_to_subject(tmp_path, monkeypatch):
    monkeypatch.setattr(settings.path, "workspace_base_path", tmp_path)
    for user_id in ("alice", "bob"):
        (tmp_path / user_id).mkdir()
        (tmp_path / user_id / "report.txt").write_text(user_id)
    client = TestClient(app)
    headers = {**user_headers(), "x-user-id": "bob"}
    response = client.get("/files?user_id=bob", params={"path": "report.txt"}, headers=headers)
    assert response.status_code == 200
    assert response.text == "alice"
    # /tmp 开头的绝对路径映射到当前用户的沙盒临时目录，不会落到其他用户的工作区
    assert client.get("/files", params={"path": str(tmp_path / "bob/report.txt")}, headers=headers).status_code == 404
    # 工作区之外的绝对路径直接拒绝
    assert client.get("/files", params={"path": "/etc/passwd"}, headers=headers).status_code == 403
    assert client.get("/sessions/bob/files", params={"path": "report.txt"}, headers=headers).status_code == 404


def test_external_openapi_has_no_user_identity_parameters():
    schema = app.openapi()
    for path, method in (("/chat", "post"), ("/chat_sync", "post"), ("/answer", "post"),
                         ("/files", "get"), ("/skills", "get"), ("/skills/import", "post")):
        names = {parameter["name"] for parameter in schema["paths"][path][method].get("parameters", [])}
        assert names.isdisjoint({"user_id", "x-user-id"})


def test_feishu_schedule_uses_only_signed_subject(monkeypatch):
    from xpeech.subapp.channel.feishu import app as feishu_service

    observed = []

    def list_tasks(user_id):
        observed.append(user_id)
        return []

    monkeypatch.setattr(feishu_service, "list_scheduled_tasks", list_tasks)
    token = create_token(InternalUserToken("alice", FEISHU_SCHEDULE_AUDIENCE))
    response = TestClient(feishu_service.app).get(
        "/schedules?user_id=bob", headers={"Authorization": f"Bearer {token}", "x-user-id": "bob"},
    )
    assert response.status_code == 200
    assert observed == ["alice"]

import hashlib
import time
from datetime import timedelta
from unittest.mock import Mock

import jwt
import pytest
from fastapi.testclient import TestClient
from sqlmodel import create_engine

from xpeech.config.settings import settings
from xpeech.subapp.lark_token_manager import app as manager
from xpeech.utils.channel_jwt import UserTokenParams, create_token
from xpeech.utils.internal_jwt import create_internal_access_token
from xpeech.utils.security.sandbox.shell_command_env import create_shell_user_token


@pytest.mark.parametrize(("path", "extra"), [
    ("authorization/start", {}),
    ("token/resolve", {}),
    ("token/resolve", {"token_type": "tenant"}),
    ("token/invalidate", {"token_hash": "0" * 64}),
    ("status", {}),
    ("logout", {}),
    ("migrate", {"app_id": "test", "access_token": "test"}),
])
def test_manager_rejects_untrusted_requests(monkeypatch, path, extra):
    store = Mock()
    monkeypatch.setattr(manager, "store", store)
    client = TestClient(manager.app)
    method = "GET" if path == "status" else "POST"
    args = {} if path in {"status", "logout"} else {"json": extra}

    def request(token=None):
        headers = {"x-user-id": "bob"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return client.request(method, f"/v1/{path}", headers=headers, **args)

    expired = jwt.encode(
        {"aud": "xpeech:shell-user", "sub": "bob", "exp": 1},
        settings.jwt.secret_key, algorithm=settings.jwt.algorithm,
    )
    for invalid in (
        None, "broken", expired, create_internal_access_token(), create_token(UserTokenParams("feishu", user_id="bob")),
    ):
        assert request(invalid).status_code == 401
    assert not store.mock_calls


def test_manager_uses_only_signed_subject(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'manager.db'}")
    try:
        manager.DeviceAuthorization.metadata.create_all(engine)
        store = manager.TokenStore(engine)
        monkeypatch.setattr(manager, "store", store)
        client = TestClient(manager.app)
        assert client.get("/health").status_code == 200
        token = create_shell_user_token("alice", lifetime=timedelta(seconds=60))
        client.headers.update({"Authorization": f"Bearer {token}", "x-user-id": "bob"})
        assert client.post("/v1/migrate", json={
            "app_id": settings.feishu.app_id, "access_token": "alice-access",
            "expires_at": int(time.time()) + 3600, "user_id": "bob",
        }).status_code == 200
        assert client.get("/v1/status?user_id=bob").json()["status"] == "authorized"
        assert client.post("/v1/authorization/start", json={}).json()["status"] == "authorized"
        resolved = client.post("/v1/token/resolve", json={"user_id": "bob"})
        assert resolved.json()["access_token"] == "alice-access"
        invalidated = client.post("/v1/token/invalidate", json={
            "token_hash": hashlib.sha256(b"alice-access").hexdigest(),
        })
        assert invalidated.json() == {"invalidated": True}
        assert client.post("/v1/logout").status_code == 200
        assert store.row("alice").status == "unauthorized"
        assert store.row("bob") is None
    finally:
        engine.dispose()

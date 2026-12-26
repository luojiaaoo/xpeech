import asyncio
import hashlib
import time
import uuid
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from sqlalchemy import inspect
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import SQLModel

from xpeech.utils.database import get_database_engine
from xpeech.utils.jwt_auth import InternalUserToken, SHELL_USER_AUDIENCE, create_token

pytestmark = pytest.mark.usefixtures("postgres_database")


def manager_client(manager, user_id):
    token = create_token(InternalUserToken(user_id, SHELL_USER_AUDIENCE, lifetime=timedelta(seconds=60)))
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=manager.app), base_url="http://manager",
        headers={"Authorization": f"Bearer {token}"},
    )


@pytest_asyncio.fixture(autouse=True)
async def isolated_token_manager(postgres_database, monkeypatch):
    import xpeech.subapp.lark_token_manager.app as manager

    store = manager.TokenStore(get_database_engine())
    store.initialize()
    monkeypatch.setattr(manager, "store", store)
    monkeypatch.setattr(manager, "_poll_tasks", {})
    try:
        yield manager
    finally:
        tasks = list(manager._poll_tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        store.close()

@pytest.mark.asyncio
@pytest.mark.parametrize("open_id", ["ou_123", None])
async def test_authorization_status_and_logout_use_open_id(tmp_path, monkeypatch, open_id):
    import xpeech.subapp.lark_token_manager.app as manager

    store = manager.TokenStore(get_database_engine())
    store.initialize()
    monkeypatch.setattr(manager, "store", store)
    try:
        store.ensure("employee-1")
        manager._save_authorized(
            "employee-1",
            "offline_access",
            {"access_token": "access", "refresh_token": "refresh"},
            {"open_id": open_id, "union_id": "on_other", "user_id": "other", "name": "Alice"},
        )
        async with manager_client(manager, "employee-1") as client:
            response = await client.get("/v1/status")
            assert response.status_code == 200
            assert response.json()["open_id"] == open_id
            assert store.row("employee-1").user_id == "employee-1"

            response = await client.post("/v1/logout")
            assert response.status_code == 200
            assert store.row("employee-1").open_id is None
            assert store.row("employee-1").access_token is None
    finally:
        store.close()


@pytest.mark.asyncio
async def test_token_manager_uses_device_flow_and_returns_nonblocking_url(monkeypatch):
    import xpeech.subapp.lark_token_manager.app as manager
    requested_scopes = []

    async def request_device_code(scopes):
        requested_scopes.append(scopes)
        return {
            "device_code": "device-" + uuid.uuid4().hex,
            "user_code": "ABCD-EFGH",
            "verification_uri": "https://feishu.cn/device",
            "verification_uri_complete": "https://feishu.cn/device?code=ABCD-EFGH",
            "expires_in": 120,
            "interval": 30,
        }

    monkeypatch.setattr(manager, "_request_device_code", request_device_code)
    monkeypatch.setattr(manager, "_poll_device_token", lambda code: manager.asyncio.sleep(999))

    session = "test-" + uuid.uuid4().hex
    async with manager_client(manager, session) as client:
        status = await client.get("/v1/status")
        assert status.status_code == 200
        assert status.json()["status"] == "unauthorized"

        started = await client.post(
            "/v1/authorization/start",
            json={"scopes": ["docs:doc:readonly"]},
        )
        assert started.status_code == 200
        body = started.json()
        assert body["status"] == "pending"
        assert body["authorization_url"] == "https://feishu.cn/device?code=ABCD-EFGH"
        assert "user_code" not in body
        assert "verification_uri" not in body
        pending = (await client.get("/v1/status")).json()
        assert pending["authorization_url"] == body["authorization_url"]
        assert "user_code" not in pending
        assert "verification_uri" not in pending
        assert "access_token" not in body
        assert "redirect_uri" not in body

        repeated = await client.post(
            "/v1/authorization/start",
            json={"scopes": ["docs:doc:readonly"]},
        )
        assert repeated.json()["authorization_url"] == body["authorization_url"]
        assert requested_scopes[-1] == ["docs:doc:readonly", "offline_access"]

        next_started = await client.post(
            "/v1/authorization/start",
            json={"scopes": ["drive:drive:readonly"]},
        )
        assert next_started.status_code == 200
        assert requested_scopes[-1] == ["drive:drive:readonly", "offline_access"]


def _insert_authorized_session(manager, user_id: str, *, access_token: str, refresh_token: str, access_expires_at: int, refresh_expires_at: int) -> None:
    manager.store.ensure(user_id)
    manager.store.update_session(user_id, {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "scope": "offline_access",
        "access_expires_at": access_expires_at,
        "refresh_expires_at": refresh_expires_at,
        "status": "authorized",
    })


@pytest.mark.asyncio
async def test_token_resolve_returns_device_link_when_refresh_fails(isolated_token_manager, monkeypatch):
    manager = isolated_token_manager
    now = int(time.time())
    _insert_authorized_session(
        manager, "employee-1", access_token="expired", refresh_token="refresh",
        access_expires_at=now - 60, refresh_expires_at=now + 3600,
    )
    refresh = AsyncMock(return_value=False)
    monkeypatch.setattr(manager, "_refresh", refresh)
    url = "https://feishu.cn/device?code=ABCD"
    device_code = AsyncMock(return_value={"device_code": "device", "verification_uri_complete": url})
    monkeypatch.setattr(manager, "_request_device_code", device_code)

    async with manager_client(manager, "employee-1") as client:
        response = await client.post("/v1/token/resolve", json={})

    assert response.status_code == 428
    assert response.json()["detail"]["authorization_url"] == url
    refresh.assert_awaited_once()
    device_code.assert_awaited_once_with(["offline_access"])


@pytest.mark.asyncio
@pytest.mark.parametrize("access_seconds_remaining", [3600, -60])
async def test_forced_authorization_returns_link_with_cached_grant(
    isolated_token_manager, monkeypatch, access_seconds_remaining,
):
    manager = isolated_token_manager
    now = int(time.time())
    _insert_authorized_session(
        manager, "employee", access_token="cached-access", refresh_token="refresh",
        access_expires_at=now + access_seconds_remaining, refresh_expires_at=now + 3600,
    )
    refresh = AsyncMock()
    monkeypatch.setattr(manager, "_refresh", refresh)
    url = "https://feishu.cn/device?code=ABCD"
    device_code = AsyncMock(return_value={"device_code": "device", "verification_uri_complete": url})
    monkeypatch.setattr(manager, "_request_device_code", device_code)

    request = {"scopes": ["offline_access"], "force": True}
    async with manager_client(manager, "employee") as client:
        started = await client.post("/v1/authorization/start", json=request)
        assert started.status_code == 200
        assert started.json()["status"] == "pending"
        assert started.json()["authorization_url"] == url

        repeated = await client.post("/v1/authorization/start", json=request)
        assert repeated.json() == started.json()

    refresh.assert_not_awaited()
    device_code.assert_awaited_once_with(["offline_access"])
    assert manager.store.row("employee").access_token == "cached-access"


@pytest.mark.asyncio
@pytest.mark.parametrize("seconds_remaining", [5, 0])
async def test_short_authorization_reuses_access_token_until_near_expiry(
    isolated_token_manager, monkeypatch, seconds_remaining,
):
    manager = isolated_token_manager
    issued_at = int(time.time())
    now = issued_at
    monkeypatch.setattr(manager, "time", SimpleNamespace(time=lambda: now))
    monkeypatch.setattr(manager, "_json_get", AsyncMock(return_value={"data": {"open_id": "ou_employee"}}))
    refresh = AsyncMock(side_effect=AssertionError("A short authorization cannot refresh"))
    monkeypatch.setattr(manager, "_form_post", refresh)
    url = "https://feishu.cn/device?code=ABCD"
    device_code = AsyncMock(return_value={"device_code": "device", "verification_uri_complete": url})
    monkeypatch.setattr(manager, "_request_device_code", device_code)

    await manager._complete_device("employee", "docs:doc:readonly offline_access", {
        "data": {"access_token": "short-access", "expires_in": 7200},
    })
    row = manager.store.row("employee")
    assert row.refresh_token is None
    assert row.refresh_expires_at == 0
    assert row.scope == "docs:doc:readonly"
    assert row.access_expires_at == issued_at + 7200

    request = {"scopes": ["docs:doc:readonly"]}
    async with manager_client(manager, "employee") as client:
        now = row.access_expires_at - 6
        await manager.refresh_due()
        login = await client.post("/v1/authorization/start", json=request)
        assert login.json() == {"status": "authorized", "scopes": ["docs:doc:readonly"]}
        resolved = await client.post("/v1/token/resolve", json=request)
        assert resolved.status_code == 200
        assert resolved.json()["access_token"] == "short-access"
        device_code.assert_not_awaited()

        now = row.access_expires_at - seconds_remaining
        await manager.refresh_due()
        status = await client.get("/v1/status")
        assert status.json()["status"] == "reauthorization_required"
        resolved = await client.post("/v1/token/resolve", json=request)
        assert resolved.status_code == 428
        assert resolved.json()["detail"]["authorization_url"] == url
        login = await client.post("/v1/authorization/start", json=request)
        assert login.json()["authorization_url"] == url

    refresh.assert_not_awaited()
    device_code.assert_awaited_once_with(["docs:doc:readonly", "offline_access"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("access_seconds_remaining", "expected_access_token", "expected_status"),
    [(-1, None, "reauthorization_required"), (60, "old-access", "authorized")],
)
async def test_refresh_clears_expired_refresh_token_without_calling_feishu(
    monkeypatch, access_seconds_remaining, expected_access_token, expected_status,
):
    import xpeech.subapp.lark_token_manager.app as manager

    session = "expired-refresh-" + uuid.uuid4().hex
    now = int(time.time())
    _insert_authorized_session(
        manager,
        session,
        access_token="old-access",
        refresh_token="expired-refresh",
        access_expires_at=now + access_seconds_remaining,
        refresh_expires_at=now - 1,
    )

    async def fail_if_called(*args, **kwargs):
        raise AssertionError("expired refresh token must not be sent to Feishu")

    monkeypatch.setattr(manager, "_form_post", fail_if_called)
    assert await manager._refresh(manager.store.row(session)) is False
    row = manager.store.row(session)
    assert row.status == expected_status
    assert row.access_token == expected_access_token
    assert row.refresh_token is None
    assert row.refresh_expires_at == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("http_status", "code", "access_seconds_remaining", "expected_access_token"),
    [
        (200, 20037, -1, None),
        (200, 20037, 20, "old-access"),
        (400, 20037, 20, "old-access"),
        (400, 20064, 20, None),
    ],
)
async def test_refresh_handles_feishu_error_codes(
    isolated_token_manager, monkeypatch, http_status, code,
    access_seconds_remaining, expected_access_token,
):
    manager = isolated_token_manager
    now = int(time.time())
    monkeypatch.setattr(manager, "time", SimpleNamespace(time=lambda: now))
    session = "refresh-error"
    _insert_authorized_session(
        manager,
        session,
        access_token="old-access",
        refresh_token="refresh-token",
        access_expires_at=now + access_seconds_remaining,
        refresh_expires_at=now + 3600,
    )

    post = AsyncMock(return_value=httpx.Response(http_status, json={"code": code}))
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    if expected_access_token:
        resolved = await manager.token_resolve(manager.ResolveRequest(), user_id=session)
        assert resolved["access_token"] == expected_access_token
        assert resolved["expires_at"] == now + access_seconds_remaining
    else:
        assert await manager._refresh(manager.store.row(session)) is False

    post.assert_awaited_once()
    row = manager.store.row(session)
    assert row.status == ("authorized" if expected_access_token else "reauthorization_required")
    assert row.access_token == expected_access_token
    assert row.refresh_token is None
    assert row.refresh_expires_at == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("refresh_expiry_fields", "expected_refresh_days"),
    [
        ({"refresh_token_expires_in": 30 * 86400}, 30),
        ({"refresh_expires_in": 14 * 86400}, 14),
        ({}, 7),
    ],
)
async def test_refresh_rotates_both_tokens_and_updates_expiry(monkeypatch, refresh_expiry_fields, expected_refresh_days):
    import xpeech.subapp.lark_token_manager.app as manager

    session = "refresh-success-" + uuid.uuid4().hex
    _insert_authorized_session(
        manager,
        session,
        access_token="old-access",
        refresh_token="old-refresh",
        access_expires_at=int(time.time()) - 1,
        refresh_expires_at=int(time.time()) + 3600,
    )

    async def return_rotated_tokens(*args, **kwargs):
        assert args[1]["refresh_token"] == "old-refresh"
        return {
            "access_token": "new-access",
            "refresh_token": "new-refresh",
            "expires_in": 7200,
            **refresh_expiry_fields,
        }

    monkeypatch.setattr(manager, "_form_post", return_rotated_tokens)
    before = int(time.time())
    assert await manager._refresh(manager.store.row(session)) is True
    row = manager.store.row(session)
    assert row.access_token == "new-access"
    assert row.refresh_token == "new-refresh"
    assert before + 7200 <= row.access_expires_at <= int(time.time()) + 7200
    expected_refresh_ttl = expected_refresh_days * 86400
    assert before + expected_refresh_ttl <= row.refresh_expires_at <= int(time.time()) + expected_refresh_ttl


@pytest.mark.asyncio
async def test_token_invalidate_only_invalidates_matching_current_token():
    import xpeech.subapp.lark_token_manager.app as manager

    session = "invalidate-" + uuid.uuid4().hex
    access_token = "access-to-invalidate"
    _insert_authorized_session(
        manager,
        session,
        access_token=access_token,
        refresh_token="refresh-token",
        access_expires_at=int(time.time()) + 3600,
        refresh_expires_at=int(time.time()) + 7200,
    )
    async with manager_client(manager, session) as client:
        wrong = await client.post(
            "/v1/token/invalidate",
            json={"token_type": "user", "token_hash": hashlib.sha256(b"other").hexdigest()},
        )
        assert wrong.status_code == 200
        assert wrong.json() == {"invalidated": False}
        assert manager.store.row(session).access_token == access_token

        invalidated = await client.post(
            "/v1/token/invalidate",
            json={"token_type": "user", "token_hash": hashlib.sha256(access_token.encode()).hexdigest()},
        )
        assert invalidated.status_code == 200
        assert invalidated.json() == {"invalidated": True}
        row = manager.store.row(session)
        assert row.access_token is None
        assert row.status == "authorized"


@pytest.mark.asyncio
async def test_refresh_scan_refreshes_only_due_sessions(isolated_token_manager, monkeypatch):
    manager = isolated_token_manager
    now = int(time.time())
    monkeypatch.setattr(manager.time, "time", lambda: now)
    for user_id, access_expiry, refresh_expiry in (
        ("expired", now - 10, now - 1),
        ("access-valid", now + 120, now - 1),
        ("due", now + 900, now + 7200),
        ("fresh", now + 901, now + 7200),
    ):
        _insert_authorized_session(
            manager, user_id, access_token=f"{user_id}-access", refresh_token=f"{user_id}-refresh",
            access_expires_at=access_expiry, refresh_expires_at=refresh_expiry,
        )
    calls = []

    async def rotate(_url, payload):
        calls.append(payload["refresh_token"])
        return {"access_token": "rotated-access", "refresh_token": "rotated-refresh"}

    monkeypatch.setattr(manager, "_form_post", rotate)
    await manager.refresh_due()
    assert calls == ["due-refresh"]
    assert manager.store.row("expired").status == "reauthorization_required"
    row = manager.store.row("access-valid")
    assert row.status == "authorized"
    assert row.access_token == "access-valid-access"
    assert row.access_expires_at == now + 120
    assert row.refresh_token is None
    assert row.refresh_expires_at == 0
    resolved = await manager.token_resolve(manager.ResolveRequest(), user_id=row.user_id)
    assert resolved["access_token"] == row.access_token
    assert manager.store.row("due").access_token == "rotated-access"
    assert manager.store.row("fresh").access_token == "fresh-access"


@pytest.mark.asyncio
async def test_refresh_loop_retries_failed_cleanup_without_skipping_due_refresh(isolated_token_manager, monkeypatch):
    manager = isolated_token_manager
    now = int(time.time())
    monkeypatch.setattr(manager, "time", SimpleNamespace(time=lambda: now))
    _insert_authorized_session(
        manager, "expired", access_token="old-access", refresh_token="",
        access_expires_at=now - 1, refresh_expires_at=0,
    )
    _insert_authorized_session(
        manager, "due", access_token="due-access", refresh_token="due-refresh",
        access_expires_at=now + 60, refresh_expires_at=now + 3600,
    )
    rotate = AsyncMock(return_value={"access_token": "rotated-access", "refresh_token": "rotated-refresh"})
    monkeypatch.setattr(manager, "_form_post", rotate)
    clear_expired = manager.store.clear_expired_access_tokens
    cleanup_attempts = []

    def fail_once(cutoff):
        cleanup_attempts.append(cutoff)
        if len(cleanup_attempts) == 1:
            raise SQLAlchemyError("cleanup write unavailable")
        clear_expired(cutoff)

    async def check_scan(_interval):
        if len(cleanup_attempts) == 1:
            assert manager.store.row("due").access_token == "rotated-access"
            assert manager.store.row("expired").access_token == "old-access"
            return
        raise asyncio.CancelledError

    monkeypatch.setattr(manager.store, "clear_expired_access_tokens", fail_once)
    monkeypatch.setattr(manager, "asyncio", SimpleNamespace(sleep=check_scan))
    with pytest.raises(asyncio.CancelledError):
        await manager.refresh_loop()

    rotate.assert_awaited_once()
    assert cleanup_attempts == [now, now]
    assert manager.store.row("expired").access_token is None


@pytest.mark.asyncio
async def test_refresh_loop_retries_after_scan_database_error(isolated_token_manager, monkeypatch):
    manager = isolated_token_manager
    scan = AsyncMock(side_effect=[SQLAlchemyError("database unavailable"), None])
    sleep = AsyncMock(side_effect=[None, asyncio.CancelledError()])
    monkeypatch.setattr(manager, "refresh_due", scan)
    monkeypatch.setattr(manager, "asyncio", SimpleNamespace(sleep=sleep))

    with pytest.raises(asyncio.CancelledError):
        await manager.refresh_loop()

    assert scan.await_count == 2
    assert [call.args for call in sleep.await_args_list] == [(manager.REFRESH_SCAN_INTERVAL_SECONDS,)] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize("pending", [False, True])
async def test_refresh_scan_clears_access_token_after_refresh_expires(
    isolated_token_manager, monkeypatch, pending,
):
    manager = isolated_token_manager
    now = int(time.time())
    access_expires_at = now + 60
    monkeypatch.setattr(manager, "time", SimpleNamespace(time=lambda: now))
    _insert_authorized_session(
        manager, "employee", access_token="old-access", refresh_token="old-refresh",
        access_expires_at=access_expires_at, refresh_expires_at=now - 1,
    )
    if pending:
        manager.store.save_authorization(manager.DeviceAuthorization(
            user_id="employee", device_code="device", verification_uri="https://example.com/device",
            scope="offline_access", expires_at=now + 120, updated_at=now,
        ))

    await manager.refresh_due()
    row = manager.store.row("employee")
    assert row.refresh_token is None
    assert row.access_token == "old-access"

    now = access_expires_at
    await manager.refresh_due()
    row = manager.store.row("employee")
    assert row.access_token is None
    assert row.access_expires_at == 0
    assert row.status == ("pending" if pending else "reauthorization_required")
    assert (manager.store.authorization("employee") is not None) == pending


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["expired", "denied", "success"])
async def test_device_poll_persists_completion_and_cleans_pending_authorization(
    isolated_token_manager, monkeypatch, outcome,
):
    manager = isolated_token_manager
    store = manager.store
    now = int(time.time())
    store.ensure("employee")
    store.save_authorization(manager.DeviceAuthorization(
        user_id="employee", device_code="device", verification_uri="https://example.com/device",
        scope="offline_access", expires_at=now - 1 if outcome == "expired" else now + 3600, updated_at=now,
    ))

    async def skip_sleep(_seconds):
        pass

    async def poll(_device_code):
        return {"access_token": "access", "refresh_token": "refresh"} if outcome == "success" else {"error": "access_denied"}

    async def user_info(_url, _headers):
        return {"open_id": "ou_employee", "name": "Employee"}

    monkeypatch.setattr(manager.asyncio, "sleep", skip_sleep)
    monkeypatch.setattr(manager, "_poll_device_token", poll)
    monkeypatch.setattr(manager, "_json_get", user_info)
    await manager._device_poll("employee")
    assert store.authorization("employee") is None
    row = store.row("employee")
    if outcome == "success":
        assert row.status == "authorized"
        assert row.open_id == "ou_employee"
        assert row.access_token == "access"
    else:
        assert row.status == "authorization_required"


def test_token_store_reopens_current_schema_and_keeps_metadata_isolated(tmp_path):
    from xpeech.subapp.lark_token_manager.dao import DeviceAuthorization, TokenSession, TokenStore

    store = TokenStore(get_database_engine())
    store.initialize()
    store.ensure("employee")
    store.update_session("employee", {"open_id": "ou_employee", "access_token": "existing"})
    store.save_authorization(DeviceAuthorization(
        user_id="employee", device_code="device", verification_uri="https://example.com/device",
        scope="offline_access", expires_at=100, updated_at=1,
    ))
    store.close()

    store = TokenStore(get_database_engine())
    store.initialize()
    try:
        assert store.row("employee").access_token == "existing"
        assert store.row("employee").open_id == "ou_employee"
        assert store.authorization("employee").device_code == "device"
        assert store.pending_user_ids(99) == ["employee"]
        assert store.pending_user_ids(100) == []
        assert set(inspect(store.engine).get_table_names()) == {"lark_token_sessions", "lark_device_authorizations"}
        assert TokenSession.metadata is DeviceAuthorization.metadata
        assert TokenSession.metadata is not SQLModel.metadata
    finally:
        store.close()

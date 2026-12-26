"""Feishu device-authorisation and token refresh service.

The service owns long-lived credentials. ``lark-cli`` only receives a
short-lived access token, while device-code polling continues in this process.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import time
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Annotated, Any

import httpx
import jwt
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from loguru import logger
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError

from ...config.settings import settings
from ...utils.database import get_database_engine
from ...utils.device_authorization import device_authorization_link
from ...utils.jwt_auth import SHELL_USER_AUDIENCE, VerifyInternalUserToken, verify_token
from .dao import DeviceAuthorization, TokenSession, TokenStore

DEVICE_AUTH_URL = "https://accounts.feishu.cn/oauth/v1/device_authorization"
TOKEN_URL = "https://open.feishu.cn/open-apis/authen/v2/oauth/token"
USERINFO_URL = "https://open.feishu.cn/open-apis/authen/v1/user_info"
TENANT_URL = "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal"
# Feishu user tokens are short-lived; keep refresh behaviour predictable and
# independent of deployment configuration.
DEFAULT_ACCESS_TOKEN_TTL_SECONDS = 2 * 60 * 60
DEFAULT_REFRESH_TOKEN_TTL_SECONDS = 7 * 24 * 60 * 60
REFRESH_SKEW_SECONDS = 15 * 60
REFRESH_SCAN_INTERVAL_SECONDS = 60
SHORT_ACCESS_TOKEN_MIN_VALIDITY_SECONDS = 5


class StartRequest(BaseModel):
    scopes: list[str] = Field(default_factory=list)
    force: bool = False


class ResolveRequest(BaseModel):
    token_type: str = "user"
    scopes: list[str] = Field(default_factory=list)


class InvalidateRequest(BaseModel):
    token_hash: str = Field(min_length=64, max_length=64)
    token_type: str = "user"


class MigrateRequest(BaseModel):
    app_id: str
    access_token: str
    refresh_token: str = ""
    scope: str = ""
    expires_at: int = 0
    refresh_token_expires_at: int = 0


store = TokenStore(get_database_engine())
_poll_tasks: dict[str, asyncio.Task[None]] = {}


class _FeishuFormError(RuntimeError):
    def __init__(self, body: Any, message: str = "") -> None:
        super().__init__(message or str(body))
        self.code = ""
        if isinstance(body, dict):
            self.code = str(body.get("code") or _token_data(body).get("code") or _error_code(body))


async def _form_post(url: str, payload: dict[str, Any], *, headers: dict[str, str] | None = None, allow_error: bool = False) -> dict[str, Any]:
    request_headers = {"Content-Type": "application/x-www-form-urlencoded", **(headers or {})}
    async with httpx.AsyncClient(timeout=15) as client:
        response = await client.post(url, data=payload, headers=request_headers)
    try:
        body = response.json()
    except ValueError as exc:
        raise RuntimeError(f"Feishu returned non-JSON response ({response.status_code})") from exc
    if response.status_code >= 400 and not allow_error:
        raise _FeishuFormError(body)
    return body if isinstance(body, dict) else {}


async def _json_post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=15) as client:
        response = await client.post(url, json=payload)
    try:
        body = response.json()
    except ValueError as exc:
        raise RuntimeError(f"Feishu returned non-JSON response ({response.status_code})") from exc
    if response.status_code >= 400 or (isinstance(body, dict) and body.get("code", 0) not in (0, None)):
        raise RuntimeError(str(body))
    return body if isinstance(body, dict) else {}


async def _json_get(url: str, headers: dict[str, str]) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=15) as client:
        response = await client.get(url, headers=headers)
    body = response.json()
    if response.status_code >= 400 or body.get("code", 0) not in (0, None):
        raise RuntimeError(str(body))
    return body


async def _request_device_code(scopes: list[str]) -> dict[str, Any]:
    basic = base64.b64encode(f"{settings.feishu.app_id}:{settings.feishu.app_secret}".encode()).decode()
    body = await _form_post(DEVICE_AUTH_URL, {"client_id": settings.feishu.app_id, "scope": " ".join(scopes)}, headers={"Authorization": f"Basic {basic}"})
    data = body.get("data", body)
    if not isinstance(data, dict) or not data.get("device_code"):
        raise RuntimeError("device authorization response did not contain device_code")
    return data


async def _poll_device_token(device_code: str) -> dict[str, Any]:
    return await _form_post(TOKEN_URL, {"grant_type": "urn:ietf:params:oauth:grant-type:device_code", "device_code": device_code, "client_id": settings.feishu.app_id, "client_secret": settings.feishu.app_secret}, allow_error=True)


def _token_data(body: dict[str, Any]) -> dict[str, Any]:
    data = body.get("data", body)
    return data if isinstance(data, dict) else {}


def _error_code(body: dict[str, Any]) -> str:
    data = _token_data(body)
    return str(body.get("error") or body.get("code") or data.get("error") or data.get("code") or "")


def _positive_ttl(data: dict[str, Any], keys: tuple[str, ...], default: int) -> int:
    """Read a provider TTL while tolerating absent/null/malformed responses."""
    for key in keys:
        value = data.get(key)
        try:
            ttl = int(value)
        except (TypeError, ValueError):
            continue
        if ttl > 0:
            return ttl
    return default


def _token_expiry(data: dict[str, Any], now: int) -> tuple[int, int]:
    access_ttl = _positive_ttl(data, ("expires_in", "expire_in"), DEFAULT_ACCESS_TOKEN_TTL_SECONDS)
    if not data.get("refresh_token"):
        return now + access_ttl, 0
    refresh_ttl = _positive_ttl(
        data,
        ("refresh_token_expires_in", "refresh_expires_in"),
        DEFAULT_REFRESH_TOKEN_TTL_SECONDS,
    )
    return now + access_ttl, now + refresh_ttl


def _can_refresh(row: TokenSession, now: int) -> bool:
    return bool(row.refresh_token) and row.refresh_expires_at > now


def _can_use_access_token(row: TokenSession, now: int) -> bool:
    minimum_validity = 30 if _can_refresh(row, now) else SHORT_ACCESS_TOKEN_MIN_VALIDITY_SECONDS
    return bool(row.access_token) and row.access_expires_at > now + minimum_validity


def _granted_scopes(row: TokenSession, now: int) -> set[str]:
    granted = set(row.scope.split()) - {"offline_access"}
    if _can_refresh(row, now):
        granted.add("offline_access")
    return granted


def _mark_reauthorization_required(user_id: str) -> None:
    # Clear both credentials after a terminal refresh failure.  This prevents
    # a background scan from retrying a rotated/expired refresh token forever.
    store.update_session(user_id, {
        "access_token": None,
        "refresh_token": None,
        "access_expires_at": 0,
        "refresh_expires_at": 0,
        "status": "reauthorization_required",
        "updated_at": int(time.time()),
    })


def _expire_refresh_token(row: TokenSession, now: int) -> None:
    if not row.access_token or row.access_expires_at <= now:
        _mark_reauthorization_required(row.user_id)
        return

    store.update_session(row.user_id, {
        "refresh_token": None,
        "refresh_expires_at": 0,
        "updated_at": now,
    })


def _save_authorized(user_id: str, scope: str, data: dict[str, Any], user: dict[str, Any]) -> None:
    now = int(time.time())
    refresh_token = data.get("refresh_token") or None
    granted = set(str(data.get("scope") or scope).split())
    if refresh_token is None:
        granted.discard("offline_access")
    access_expires_at, refresh_expires_at = _token_expiry(data, now)
    store.update_session(user_id, {
        "open_id": user.get("open_id"),
        "user_name": user.get("name", ""),
        "access_token": data.get("access_token", ""),
        "refresh_token": refresh_token,
        "scope": " ".join(sorted(granted)),
        "access_expires_at": access_expires_at,
        "refresh_expires_at": refresh_expires_at,
        "status": "authorized",
        "updated_at": now,
    }, clear_authorization=True)


def _end_device_authorization(user_id: str) -> None:
    store.update_session(user_id, {
        "status": "authorization_required",
        "updated_at": int(time.time()),
    }, clear_authorization=True)


async def _complete_device(user_id: str, scope: str, body: dict[str, Any]) -> None:
    data = _token_data(body)
    access = data.get("access_token", "")
    if not access:
        raise RuntimeError("device token response did not contain access_token")
    info = await _json_get(USERINFO_URL, {"Authorization": f"Bearer {access}"})
    user = info.get("data", info)
    async with store.lock(user_id):
        store.ensure(user_id)
        _save_authorized(user_id, scope, data, user if isinstance(user, dict) else {})


async def _device_poll(user_id: str) -> None:
    interval = 5
    try:
        while True:
            row = store.authorization(user_id)
            if not row:
                return
            now = int(time.time())
            if row.expires_at <= now:
                _end_device_authorization(user_id)
                return
            interval = max(1, int(row.interval_seconds or interval))
            await asyncio.sleep(min(interval, max(1, row.expires_at - now)))
            try:
                body = await _poll_device_token(row.device_code)
            except (RuntimeError, httpx.HTTPError) as exc:
                store.update_authorization(user_id, {
                    "last_error": str(exc)[:200],
                    "updated_at": int(time.time()),
                })
                interval = min(interval + 5, 60)
                continue
            error = _error_code(body)
            if body.get("access_token") or _token_data(body).get("access_token"):
                try:
                    await _complete_device(user_id, row.scope, body)
                except (RuntimeError, ValueError, KeyError, httpx.HTTPError, SQLAlchemyError):
                    _end_device_authorization(user_id)
                return
            if error == "authorization_pending":
                continue
            if error == "slow_down":
                interval = min(interval + 5, 60)
                continue
            _end_device_authorization(user_id)
            return
    finally:
        _poll_tasks.pop(user_id, None)


def _schedule_poll(user_id: str) -> None:
    task = _poll_tasks.get(user_id)
    if task is None or task.done():
        _poll_tasks[user_id] = asyncio.create_task(_device_poll(user_id))


async def _refresh(row: TokenSession) -> bool:
    now = int(time.time())
    if not row.refresh_token:
        return False
    if row.refresh_expires_at <= now:
        _expire_refresh_token(row, now)
        return False
    try:
        body = await _form_post(TOKEN_URL, {"grant_type": "refresh_token", "refresh_token": row.refresh_token, "client_id": settings.feishu.app_id, "client_secret": settings.feishu.app_secret})
        error = _error_code(body)
        if error and error not in {"0", "none"}:
            raise _FeishuFormError(body, f"refresh failed with Feishu error {error}: {body.get('msg') or body.get('message') or ''}")
        data = _token_data(body)
        access, refresh = data.get("access_token", ""), data.get("refresh_token", "")
        if not access or not refresh:
            raise RuntimeError("refresh response did not rotate both tokens")
        access_expires_at, refresh_expires_at = _token_expiry(data, now)
        store.update_session(row.user_id, {
            "access_token": access,
            "refresh_token": refresh,
            "scope": data.get("scope") or row.scope,
            "access_expires_at": access_expires_at,
            "refresh_expires_at": refresh_expires_at,
            "status": "authorized",
            "updated_at": now,
        })
        return True
    except (RuntimeError, ValueError, KeyError, httpx.HTTPError, SQLAlchemyError) as exc:
        if isinstance(exc, _FeishuFormError) and exc.code == "20037":
            latest = store.row(row.user_id)
            if latest and latest.refresh_token == row.refresh_token:
                _expire_refresh_token(latest, int(time.time()))
        elif any(word in str(exc).lower() for word in ("invalid_grant", "invalid refresh", "expired", "revoked", "already used", "20026", "20064", "20073")):
            _mark_reauthorization_required(row.user_id)
        return False


async def _resolve_access(
    row: TokenSession, requested: set[str], now: int,
) -> tuple[TokenSession, set[str]] | None:
    granted = _granted_scopes(row, now)
    if not requested <= granted:
        return None
    if _can_use_access_token(row, now):
        return row, granted
    if not _can_refresh(row, now):
        return None

    # Refreshing can change which credentials and scopes are usable.
    await _refresh(row)
    row = store.ensure(row.user_id)
    now = int(time.time())
    granted = _granted_scopes(row, now)
    if _can_use_access_token(row, now) and requested <= granted:
        return row, granted
    return None


async def refresh_due() -> None:
    current = int(time.time())
    now = current + REFRESH_SKEW_SECONDS
    expired_rows = store.expired_refresh_sessions(current)
    for expired in expired_rows:
        async with store.lock(expired.user_id):
            latest = store.row(expired.user_id)
            if latest and latest.refresh_token and latest.refresh_expires_at <= current:
                _expire_refresh_token(latest, int(time.time()))
    try:
        store.clear_expired_access_tokens(int(time.time()))
    except SQLAlchemyError as exc:
        logger.warning("Failed to clear expired Feishu access tokens ({})", type(exc).__name__)

    rows = store.due_refresh_sessions(current, now)
    for row in rows:
        async with store.lock(row.user_id):
            latest = store.row(row.user_id)
            if latest and latest.refresh_expires_at > current and latest.access_expires_at <= now:
                await _refresh(latest)


async def refresh_loop() -> None:
    while True:
        try:
            await refresh_due()
        except SQLAlchemyError as exc:
            logger.warning("Failed to scan Feishu tokens for refresh ({})", type(exc).__name__)
        await asyncio.sleep(REFRESH_SCAN_INTERVAL_SECONDS)


@asynccontextmanager
async def lifespan(_: FastAPI):
    async with AsyncExitStack() as cleanup:
        store.initialize()
        cleanup.callback(store.close)
        refresh_task = asyncio.create_task(refresh_loop())

        async def stop_background_tasks() -> None:
            tasks = [refresh_task, *_poll_tasks.values()]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        cleanup.push_async_callback(stop_background_tasks)
        for user_id in store.pending_user_ids(int(time.time())):
            _schedule_poll(user_id)
        yield


app = FastAPI(title="Xpeech Feishu token manager", lifespan=lifespan)


async def manager_user(
    credentials: Annotated[HTTPAuthorizationCredentials, Depends(HTTPBearer())],
) -> str:
    try:
        return verify_token(VerifyInternalUserToken(credentials.credentials, SHELL_USER_AUDIENCE)).user_id
    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=401, detail="Invalid or expired token manager credential",
            headers={"WWW-Authenticate": "Bearer"},
        ) from None


ManagerUser = Annotated[str, Depends(manager_user)]


@app.get("/health")
async def health() -> dict[str, bool]:
    return {"ok": True}


async def _start_device_authorization(user_id: str, scopes: list[str]) -> dict[str, Any]:
    """Create or reuse a device code while the caller holds the user's lock."""
    existing = store.authorization(user_id, pending_only=True, valid_at=int(time.time()))
    if existing and set(existing.scope.split()) == set(scopes) and (link := existing.authorization_link):
        authorization = existing
    else:
        data = await _request_device_code(scopes)
        string_fields = {key: value for key, value in data.items() if isinstance(value, str)}
        link = device_authorization_link(
            string_fields.get("verification_uri_complete", ""),
            string_fields.get("verification_uri", ""),
            string_fields.get("user_code", ""),
        )
        if not link:
            raise HTTPException(status_code=502, detail="飞书未返回可用的授权链接或用户码。")
        now = int(time.time())
        user_code = link.get("user_code", "")
        authorization = DeviceAuthorization(
            user_id=user_id,
            device_code=data["device_code"],
            user_code=user_code,
            verification_uri=link["authorization_url"] if user_code else "",
            verification_uri_complete="" if user_code else link["authorization_url"],
            scope=" ".join(scopes),
            interval_seconds=max(1, int(data.get("interval", 5))),
            expires_at=now + max(1, int(data.get("expires_in", data.get("expire_in", 240)))),
            updated_at=now,
        )
        store.save_authorization(authorization)
    _schedule_poll(user_id)
    return {
        "status": "pending",
        **link,
        "expires_at": authorization.expires_at,
        "scopes": scopes,
    }


@app.post("/v1/authorization/start")
async def authorization_start(payload: StartRequest, user_id: ManagerUser) -> dict[str, Any]:
    async with store.lock(user_id):
        if not payload.force:
            row = store.row(user_id)
            if row:
                requested = {scope.strip() for scope in payload.scopes if scope.strip()}
                resolved = await _resolve_access(row, requested, int(time.time()))
                if resolved:
                    _, granted = resolved
                    return {"status": "authorized", "scopes": sorted(granted)}
        return await _start_device_authorization(user_id, store.scopes(user_id, payload.scopes))


@app.post("/v1/token/resolve")
async def token_resolve(payload: ResolveRequest, user_id: ManagerUser) -> dict[str, Any]:
    async with store.lock(user_id):
        row = store.ensure(user_id)
        now = int(time.time())
        if payload.token_type == "tenant":
            data = _token_data(await _json_post(TENANT_URL, {"app_id": settings.feishu.app_id, "app_secret": settings.feishu.app_secret}))
            return {"access_token": data["tenant_access_token"], "expires_at": now + int(data.get("expire", 7200)), "scope": ""}
        # Credential Provider requests do not carry endpoint-specific scopes;
        # a valid user token is therefore usable until the upstream command
        # reports a missing scope and the user explicitly authorizes it.
        requested = {scope.strip() for scope in payload.scopes if scope.strip()}
        resolved = await _resolve_access(row, requested, now)
        if resolved:
            row, granted = resolved
            return {"access_token": row.access_token, "expires_at": row.access_expires_at, "scope": " ".join(sorted(granted))}
        start = await _start_device_authorization(user_id, store.scopes(user_id, payload.scopes))
    raise HTTPException(status_code=428, detail={"type": "authorization_required", **start})


@app.post("/v1/token/invalidate")
async def token_invalidate(payload: InvalidateRequest, user_id: ManagerUser) -> dict[str, bool]:
    """Forget a token that the upstream API rejected before local expiry."""
    if payload.token_type != "user":
        return {"invalidated": False}

    async with store.lock(user_id):
        row = store.row(user_id)
        if not row or not row.access_token:
            return {"invalidated": False}
        current_hash = hashlib.sha256(row.access_token.encode()).hexdigest()
        if not hmac.compare_digest(current_hash, payload.token_hash):
            return {"invalidated": False}

        now = int(time.time())
        has_refresh = _can_refresh(row, now)
        values = {
            "access_token": None,
            "access_expires_at": 0,
            "status": "authorized" if has_refresh else "reauthorization_required",
            "updated_at": now,
        }
        if not has_refresh:
            values.update(refresh_token=None, refresh_expires_at=0)
        store.update_session(user_id, values)
        return {"invalidated": True}


@app.get("/v1/status")
async def status(user_id: ManagerUser) -> dict[str, Any]:
    row = store.row(user_id)
    if not row:
        return {"status": "unauthorized", "scopes": []}
    now = int(time.time())
    pending = store.authorization(user_id, pending_only=True)
    current_status = row.status
    if current_status == "authorized" and not (_can_use_access_token(row, now) or _can_refresh(row, now)):
        current_status = "reauthorization_required"
    result: dict[str, Any] = {
        "status": current_status,
        "open_id": row.open_id,
        "user_name": row.user_name,
        "scopes": sorted(_granted_scopes(row, now)),
        "access_expires_at": row.access_expires_at,
        "refresh_expires_at": row.refresh_expires_at,
    }
    if pending and (link := pending.authorization_link):
        result.update({
            "status": "pending",
            **link,
            "authorization_expires_at": pending.expires_at,
            "requested_scopes": pending.scope.split(),
        })
    return result


@app.post("/v1/logout")
async def logout(user_id: ManagerUser) -> dict[str, str]:
    task = _poll_tasks.pop(user_id, None)
    if task:
        task.cancel()
    store.update_session(user_id, {
        "open_id": None,
        "user_name": None,
        "access_token": None,
        "refresh_token": None,
        "scope": "",
        "access_expires_at": 0,
        "refresh_expires_at": 0,
        "status": "unauthorized",
        "updated_at": int(time.time()),
    }, clear_authorization=True)
    return {"status": "logged_out"}


@app.post("/v1/migrate")
async def migrate(payload: MigrateRequest, user_id: ManagerUser) -> dict[str, str]:
    if payload.app_id != settings.feishu.app_id or not payload.access_token:
        raise HTTPException(status_code=400, detail="invalid legacy token")
    now = int(time.time())
    store.update_session(user_id, {
        "access_token": payload.access_token,
        "refresh_token": payload.refresh_token or None,
        "scope": payload.scope,
        "access_expires_at": payload.expires_at,
        "refresh_expires_at": payload.refresh_token_expires_at if payload.refresh_token else 0,
        "status": "authorized",
        "updated_at": now,
    }, clear_authorization=True, create=True)
    return {"status": "migrated"}


def run(host: str = "0.0.0.0", port: int = 7883) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port, workers=1)

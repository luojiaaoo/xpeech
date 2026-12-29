import hashlib
import hmac
import secrets
from datetime import UTC, datetime
from functools import partial

from fastapi import APIRouter, HTTPException, Request, Response, status
from fastapi.responses import RedirectResponse

from ......config.settings import OAuth2AuthorizationCodeConfig, OAuth2DeviceCodeConfig
from ...dao import WebClientDAO
from ...models import OAuth2CreateBody, OAuth2PollBody, WebConfig, public_user
from ...session import web_channel
from .authorization_code import (
    AuthorizationCodeLoginAttempt,
    CreateLoginSession,
    authorization_result_page,
)
from .common import PasswordHash, load_oauth2_user
from .device_code import DEVICE_CODE_EXPIRED, DeviceLoginAttempt

OAUTH2_MAX_ATTEMPTS = 1_000


def create_oauth2_router(
    config: WebConfig,
    dao: WebClientDAO,
    password_hash: PasswordHash,
    create_login_session: CreateLoginSession,
) -> APIRouter:
    router = APIRouter(prefix="/oauth2")
    attempts: dict[str, AuthorizationCodeLoginAttempt | DeviceLoginAttempt] = {}
    authorization_states: dict[str, str] = {}
    callback_enabled = any(
        isinstance(provider.flow, OAuth2AuthorizationCodeConfig) for provider in config.oauth2.values()
    )
    load_user = partial(load_oauth2_user, dao=dao, password_hash=password_hash)

    def discard_attempt(login_id: str) -> None:
        attempt = attempts.pop(login_id, None)
        if isinstance(attempt, AuthorizationCodeLoginAttempt):
            authorization_states.pop(attempt.state, None)

    def prune_attempts() -> None:
        now = datetime.now(UTC)
        for login_id, attempt in list(attempts.items()):
            if attempt.expires_at <= now:
                discard_attempt(login_id)

    @router.post("/qr")
    async def create_oauth2_qr(request: Request, body: OAuth2CreateBody, response: Response):
        channel = web_channel(body.channel)
        if not config.oauth2:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "OAuth2 登录未启用")
        provider = config.oauth2.get(body.provider_key)
        if provider is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "OAuth2 登录服务商不存在")

        if body.state is not None and not config.inject_prompt.enabled:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "提示词注入未启用")

        login_id = secrets.token_urlsafe(24)
        poll_token = secrets.token_urlsafe(32)
        poll_token_hash = hashlib.sha256(poll_token.encode()).hexdigest()
        attempt: AuthorizationCodeLoginAttempt | DeviceLoginAttempt
        flow = provider.flow
        if isinstance(flow, OAuth2DeviceCodeConfig):
            attempt, login_details = await DeviceLoginAttempt.start(
                provider, flow, channel=channel, poll_token_hash=poll_token_hash,
            )
        else:
            attempt, login_details = await AuthorizationCodeLoginAttempt.start(
                provider,
                flow,
                channel=channel,
                poll_token_hash=poll_token_hash,
                redirect_uri=flow.redirect_uri or str(request.url_for("oauth2_callback")),
                inject_prompt_state=body.state,
                direct_login=body.direct_login or provider.display_type == "link",
            )

        prune_attempts()
        if len(attempts) >= OAUTH2_MAX_ATTEMPTS:
            discard_attempt(min(attempts, key=lambda key: attempts[key].expires_at))
        attempts[login_id] = attempt
        if isinstance(attempt, AuthorizationCodeLoginAttempt):
            authorization_states[attempt.state] = login_id

        response.headers["Cache-Control"] = "no-store"
        return {"login_id": login_id, "poll_token": poll_token, **login_details}

    @router.get("/callback", name="oauth2_callback")
    async def oauth2_callback(
        request: Request,
        state: str | None = None,
        code: str | None = None,
        error: str | None = None,
        error_description: str | None = None,
    ):
        if not callback_enabled:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "OAuth2 授权码登录未启用")

        prune_attempts()
        login_id = authorization_states.get(state or "", "")
        attempt = attempts.get(login_id)
        if not isinstance(attempt, AuthorizationCodeLoginAttempt):
            return authorization_result_page(False, "登录请求已失效，请返回登录页重试。")
        result = await attempt.complete_callback(
            request=request,
            code=code,
            error=error,
            error_description=error_description,
            load_oauth2_user=load_user,
            create_login_session=create_login_session,
        )
        if isinstance(result, RedirectResponse):
            discard_attempt(login_id)
        return result

    @router.post("/poll")
    async def poll_oauth2_login(body: OAuth2PollBody, request: Request, response: Response):
        if not config.oauth2:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "OAuth2 登录未启用")

        prune_attempts()
        attempt = attempts.get(body.login_id)
        supplied_poll_token_hash = hashlib.sha256(body.poll_token.encode()).hexdigest()
        if attempt is None or not hmac.compare_digest(supplied_poll_token_hash, attempt.poll_token_hash):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "登录请求已失效，请重新发起授权。")

        response.headers["Cache-Control"] = "no-store"
        if isinstance(attempt, DeviceLoginAttempt):
            try:
                user = await attempt.poll(load_user)
                if attempt.expires_at <= datetime.now(UTC) or body.login_id not in attempts:
                    raise HTTPException(status.HTTP_400_BAD_REQUEST, DEVICE_CODE_EXPIRED)
            except Exception:
                discard_attempt(body.login_id)
                raise
            if user is None:
                return {"status": "pending"}
            discard_attempt(body.login_id)
        else:
            if attempt.error is not None:
                discard_attempt(body.login_id)
                raise HTTPException(status.HTTP_400_BAD_REQUEST, attempt.error)
            if attempt.user_id is None:
                return {"status": "pending"}
            # Consume approval before yielding to the database lookup.
            discard_attempt(body.login_id)
            user = await dao.get_user_by_user_id(attempt.user_id)
            if user is None:
                raise HTTPException(status.HTTP_401_UNAUTHORIZED, "OAuth2 account no longer exists")

        await create_login_session(request, user, response, attempt.channel)
        return {"status": "approved", "user": public_user(user)}

    return router

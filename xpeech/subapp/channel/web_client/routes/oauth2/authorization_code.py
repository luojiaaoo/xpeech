import html
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Self

import httpx2
from authlib.integrations.httpx_client import OAuthError
from fastapi import HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse, RedirectResponse
from yarl import URL

from ......config.settings import OAuth2AuthorizationCodeConfig
from ...dao import User
from ...models import OAuth2WebConfig
from ...session import authorize_web_channel
from .common import (
    OAUTH2_REQUEST_ERROR,
    LoadOAuth2User,
    OAuth2LoginAttempt,
    OAuth2LoginError,
    oauth2_client,
)

OAUTH2_LOGIN_MINUTES = 5

CreateLoginSession = Callable[[Request, User, Response, str], Awaitable[None]]


@dataclass(kw_only=True)
class AuthorizationCodeLoginAttempt(OAuth2LoginAttempt):
    state: str
    redirect_uri: str
    code_verifier: str | None
    direct_login: bool
    inject_prompt_state: str | None = None
    user_id: str | None = None
    error: str | None = None

    @classmethod
    async def start(
        cls,
        oauth2: OAuth2WebConfig,
        flow: OAuth2AuthorizationCodeConfig,
        *,
        channel: str,
        poll_token_hash: str,
        redirect_uri: str,
        inject_prompt_state: str | None,
        direct_login: bool,
    ) -> tuple[Self, dict[str, object]]:
        code_verifier = secrets.token_urlsafe(64) if flow.use_pkce else None
        params = dict(flow.extra_authorization_params)
        for key in ("response_type", "client_id", "redirect_uri", "state", "code_verifier"):
            params.pop(key, None)
        if oauth2.scopes:
            params["scope"] = " ".join(oauth2.scopes)
        # Authlib appends query parameters. Merge them once so configured values take precedence.
        endpoint = URL(flow.authorization_url)
        async with oauth2_client(oauth2) as client:
            client.redirect_uri = redirect_uri
            client.code_challenge_method = "S256" if flow.use_pkce else None
            authorization_url, state = client.create_authorization_url(
                str(endpoint.with_query(None)), state=secrets.token_urlsafe(32), code_verifier=code_verifier, **params,
            )
        attempt = cls(
            oauth2=oauth2,
            state=state,
            poll_token_hash=poll_token_hash,
            redirect_uri=redirect_uri,
            code_verifier=code_verifier,
            expires_at=datetime.now(UTC) + timedelta(minutes=OAUTH2_LOGIN_MINUTES),
            inject_prompt_state=inject_prompt_state,
            direct_login=direct_login,
            channel=channel,
        )
        login_details = {
            "authorization_url": str(endpoint.update_query(URL(authorization_url).query)),
            "expires_in": OAUTH2_LOGIN_MINUTES * 60,
        }
        return attempt, login_details

    async def complete_callback(
        self,
        *,
        request: Request,
        code: str | None,
        error: str | None,
        error_description: str | None,
        load_oauth2_user: LoadOAuth2User,
        create_login_session: CreateLoginSession,
    ) -> HTMLResponse | RedirectResponse:
        oauth2 = self.oauth2
        if self.error is not None:
            return authorization_result_page(False, self.error)
        if self.user_id is not None:
            return authorization_result_page(True, "授权已完成，请返回原设备。")
        if error or not code:
            self.error = error_description or error or "OAuth2 授权未完成"
            return authorization_result_page(False, self.error)

        try:
            async with oauth2_client(oauth2) as client:
                await client.fetch_token(
                    oauth2.token_url,
                    grant_type="authorization_code",
                    code=code,
                    redirect_uri=self.redirect_uri,
                    code_verifier=self.code_verifier,
                )
                user = await load_oauth2_user(client, oauth2)
        except OAuth2LoginError as login_error:
            self.error = str(login_error)
            return authorization_result_page(False, self.error)
        except (OAuthError, httpx2.HTTPError, TypeError, ValueError):
            self.error = OAUTH2_REQUEST_ERROR
            return authorization_result_page(False, self.error)

        if self.direct_login:
            target_url = URL("/")
            if self.channel != "web_client":
                target_url = target_url.update_query(channel=self.channel)
            if self.inject_prompt_state:
                target_url = target_url.update_query(state=self.inject_prompt_state)
            callback_response = RedirectResponse(
                url=str(target_url),
                status_code=status.HTTP_303_SEE_OTHER,
            )
            try:
                await create_login_session(request, user, callback_response, self.channel)
            except HTTPException as login_error:
                self.error = str(login_error.detail)
                return authorization_result_page(False, self.error)
            return callback_response

        try:
            await authorize_web_channel(self.channel, user.user_id)
        except HTTPException as error:
            self.error = str(error.detail)
            return authorization_result_page(False, self.error)
        self.user_id = user.user_id
        return authorization_result_page(True, "请返回原设备，登录页将自动进入系统。")


def authorization_result_page(success: bool, detail: str) -> HTMLResponse:
    title = "授权成功" if success else "授权失败"
    safe_title = html.escape(title)
    safe_detail = html.escape(detail)
    close_script = ""
    countdown = ""
    content_security_policy = "default-src 'none'; style-src 'unsafe-inline'"
    if success:
        script_nonce = secrets.token_urlsafe(16)
        countdown = '<p id="close-countdown" aria-live="polite">3 秒后自动关闭</p>'
        close_script = (
            f'<script nonce="{script_nonce}">'
            "let seconds=3;"
            "const countdown=document.getElementById('close-countdown');"
            "const timer=window.setInterval(()=>{"
            "seconds-=1;"
            "if(seconds>0){countdown.textContent=`${seconds} 秒后自动关闭`;return;}"
            "window.clearInterval(timer);window.close();"
            "},1000);"
            "</script>"
        )
        content_security_policy += f"; script-src 'nonce-{script_nonce}'"
    content = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{safe_title}</title><style>
body{{margin:0;min-height:100vh;display:grid;place-items:center;font-family:system-ui,sans-serif;background:#f5f7ff;color:#18213d}}
main{{width:min(420px,calc(100% - 40px));padding:36px;text-align:center;border:1px solid #e1e6f5;border-radius:20px;background:#fff;box-shadow:0 18px 60px #30456f1a}}
h1{{font-size:24px;margin:0 0 12px}}p{{margin:0;color:#646b78;line-height:1.7}}#close-countdown{{margin-top:12px;font-variant-numeric:tabular-nums}}
</style></head><body><main><h1>{safe_title}</h1><p>{safe_detail}</p>{countdown}</main>{close_script}</body></html>"""
    return HTMLResponse(
        content,
        status_code=status.HTTP_200_OK if success else status.HTTP_400_BAD_REQUEST,
        headers={
            "Cache-Control": "no-store",
            "Content-Security-Policy": content_security_policy,
        },
    )

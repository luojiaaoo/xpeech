import json
import re
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import quote_plus

import httpx
from loguru import logger

from ......config.settings import extract_string_claim, settings
from ......utils.command_template import CommandTemplateError
from ...dao import User, WebClientDAO
from ...models import USER_ID_PATTERN, OAuth2WebConfig

OAUTH2_REQUEST_ERROR = "OAuth2 服务请求失败，请返回登录页重试。"

PasswordHash = Callable[[str], str]
LoadOAuth2User = Callable[[httpx.AsyncClient, OAuth2WebConfig, dict[str, object]], Awaitable[User]]


@dataclass(kw_only=True)
class OAuth2LoginAttempt:
    oauth2: OAuth2WebConfig
    poll_token_hash: str
    expires_at: datetime
    channel: str = "web_client"


class OAuth2LoginError(ValueError):
    """An OAuth2 login error that can be shown on the login page."""


async def post_oauth2_form(
    client: httpx.AsyncClient,
    oauth2: OAuth2WebConfig,
    url: str,
    data: dict[str, str],
    *,
    encode_basic_credentials: bool = False,
) -> httpx.Response:
    auth = None
    if oauth2.token_auth_method == "client_secret_basic":
        auth = (oauth2.client_id, oauth2.client_secret)
        if encode_basic_credentials:
            auth = (quote_plus(oauth2.client_id), quote_plus(oauth2.client_secret))
    else:
        data["client_id"] = oauth2.client_id
        if oauth2.token_auth_method == "client_secret_post":
            data["client_secret"] = oauth2.client_secret
    return await client.post(url, data=data, headers={"Accept": "application/json"}, auth=auth)


def oauth2_payload(response: httpx.Response) -> dict[str, object]:
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("OAuth2 response must be a JSON object")
    return payload


async def load_oauth2_user(
    client: httpx.AsyncClient,
    oauth2: OAuth2WebConfig,
    token_payload: dict[str, object],
    *,
    dao: WebClientDAO,
    password_hash: PasswordHash,
    fallback_username: str | None,
) -> User:
    access_token = token_payload.get("access_token")
    if not isinstance(access_token, str) or not access_token:
        raise ValueError("OAuth2 token response is missing access_token")
    userinfo_response = await client.get(
        oauth2.userinfo_url,
        headers={"Accept": "application/json", "Authorization": f"Bearer {access_token}"},
    )
    if not 200 <= userinfo_response.status_code < 300:
        raise ValueError("OAuth2 userinfo endpoint rejected the request")
    userinfo = oauth2_payload(userinfo_response)
    logger.info(
        "OAuth2 userinfo received provider={} userinfo={}",
        oauth2.provider_name,
        json.dumps(userinfo, ensure_ascii=False),
    )

    try:
        user_id = extract_string_claim(userinfo, oauth2.user_id_claim)
    except ValueError as error:
        raise OAuth2LoginError("OAuth2 user ID lookup failed") from error
    if re.fullmatch(USER_ID_PATTERN, user_id) is None:
        raise OAuth2LoginError(f"OAuth2 用户信息缺少有效的 {oauth2.user_id_claim}")

    username = None
    try:
        if oauth2.username_source == "extra_user_info":
            username = await settings.extra_user_info.resolve_sender_name(user_id)
        elif oauth2.username_claim is not None:
            username = extract_string_claim(userinfo, oauth2.username_claim).strip()
    except (CommandTemplateError, ValueError):
        pass
    username = username or fallback_username
    if not username:
        raise OAuth2LoginError("Sender name lookup failed")
    return await dao.create_user(
        username=username[:64],
        user_id=user_id,
        password_hash=password_hash(secrets.token_urlsafe(32)),
        is_admin=False,
        overwrite_username=True,
    )

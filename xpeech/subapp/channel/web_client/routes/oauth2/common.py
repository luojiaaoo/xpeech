import json
import re
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime

import httpx2
from authlib.integrations.httpx_client import AsyncOAuth2Client
from loguru import logger

from ......config.settings import OAuth2DeviceCodeConfig, extract_string_claim, settings
from ......utils.command_template import CommandTemplateError
from ...dao import User, WebClientDAO
from ...models import USER_ID_PATTERN, OAuth2WebConfig

OAUTH2_REQUEST_ERROR = "OAuth2 服务请求失败，请返回登录页重试。"

PasswordHash = Callable[[str], str]
LoadOAuth2User = Callable[[AsyncOAuth2Client, OAuth2WebConfig], Awaitable[User]]


@dataclass(kw_only=True)
class OAuth2LoginAttempt:
    oauth2: OAuth2WebConfig
    poll_token_hash: str
    expires_at: datetime
    channel: str = "web_client"


class OAuth2LoginError(ValueError):
    """An OAuth2 login error that can be shown on the login page."""


def check_token_response(response: httpx2.Response) -> httpx2.Response:
    # RFC 8628 reports pending and slow_down as OAuth errors in HTTP 400 responses.
    if response.status_code == 400:
        payload = response.json()
        if isinstance(payload, dict) and payload.get("error"):
            return response
    return response.raise_for_status()


def oauth2_client(oauth2: OAuth2WebConfig) -> AsyncOAuth2Client:
    client = AsyncOAuth2Client(
        client_id=oauth2.client_id,
        client_secret=oauth2.client_secret,
        token_endpoint_auth_method=oauth2.token_auth_method,
        encode_client_credentials=isinstance(oauth2.flow, OAuth2DeviceCodeConfig),
        headers={"Accept": "application/json"},
        timeout=15,
        leeway=0,
    )
    client.register_compliance_hook("access_token_response", check_token_response)
    return client


async def load_oauth2_user(
    client: AsyncOAuth2Client,
    oauth2: OAuth2WebConfig,
    *,
    dao: WebClientDAO,
    password_hash: PasswordHash,
    fallback_username: str | None,
) -> User:
    access_token = (client.token or {}).get("access_token")
    if not isinstance(access_token, str) or not access_token:
        raise ValueError("OAuth2 token response is missing access_token")
    response = await client.get(oauth2.userinfo_url)
    response.raise_for_status()
    userinfo = response.json()
    if not isinstance(userinfo, dict):
        raise ValueError("OAuth2 userinfo must be a JSON object")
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

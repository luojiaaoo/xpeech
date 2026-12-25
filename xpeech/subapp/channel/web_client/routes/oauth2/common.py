import json
import re
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime

import httpx2
import jq
from authlib.integrations.httpx_client import AsyncOAuth2Client
from loguru import logger

from ......config.settings import OAuth2DeviceCodeConfig
from ...dao import DuplicateUserIdError, User, WebClientDAO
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


class OAuth2ClaimError(OAuth2LoginError):
    """Raised when an OAuth2 claim jq query is invalid or does not resolve to a string."""


def oauth2_claim(payload: dict[str, object], path: str) -> str:
    """Resolve an OAuth2 claim with a jq query such as ``.data.employee_no``."""
    try:
        outputs = jq.compile(path).input_value(payload).all()
    except ValueError as error:
        raise OAuth2ClaimError(f"OAuth2 claim jq 表达式无效: {path}") from error
    if len(outputs) != 1 or not isinstance(outputs[0], str):
        raise OAuth2ClaimError(f"OAuth2 claim jq 表达式未解析到唯一的字符串: {path}")
    return outputs[0]


def oauth2_filter(payload: dict[str, object], query: str) -> bool:
    """Evaluate an OAuth2 login filter; any jq output allows login, none denies."""
    try:
        outputs = jq.compile(query).input_value(payload).all()
    except ValueError as error:
        raise OAuth2ClaimError(f"OAuth2 userinfo_filter jq 表达式无效: {query}") from error
    return bool(outputs)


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

    if oauth2.userinfo_filter and not oauth2_filter(userinfo, oauth2.userinfo_filter):
        raise OAuth2LoginError("OAuth2 用户信息未通过登录校验")
    user_id = oauth2_claim(userinfo, oauth2.user_id_claim)
    if re.fullmatch(USER_ID_PATTERN, user_id) is None:
        raise OAuth2LoginError(f"OAuth2 用户信息缺少有效的 {oauth2.user_id_claim}")

    user = await dao.get_user_by_user_id(user_id)
    if user is None and oauth2.auto_create_users:
        username = oauth2_claim(userinfo, oauth2.username_claim)[:64]
        try:
            user = await dao.create_user(
                username=username,
                user_id=user_id,
                password_hash=password_hash(secrets.token_urlsafe(32)),
                is_admin=False,
            )
        except DuplicateUserIdError:
            user = await dao.get_user_by_user_id(user_id)
    if user is None:
        raise OAuth2LoginError("OAuth2 账号未绑定本地账号")
    if not user.is_active:
        raise OAuth2LoginError("账号已停用")
    return user

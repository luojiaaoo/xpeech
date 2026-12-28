"""Xpeech JWTs. A channel uses kid, an internal user token uses aud."""

import re
import secrets
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from types import MappingProxyType
from typing import Any
from uuid import uuid4

import jwt

from ..config.settings import JWT_CHANNEL_NAME_PATTERN, settings
from .ids import validate_user_id

SHELL_USER_AUDIENCE = "xpeech:shell-user"
MCP_TOKEN_MANAGER_AUDIENCE = "xpeech:mcp-token-manager"
FEISHU_SCHEDULE_AUDIENCE = "xpeech:feishu-schedule"


@dataclass(frozen=True)
class ChannelToken:
    channel: str
    user_id: str | None = None
    verify_secret: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class InternalToken:
    """Service-to-service access with the configured lifetime."""


@dataclass(frozen=True)
class InternalUserToken:
    user_id: str
    audience: str
    lifetime: timedelta | None = None


@dataclass(frozen=True)
class VerifyChannelToken:
    token: str = field(repr=False)


@dataclass(frozen=True)
class VerifyInternalToken:
    token: str = field(repr=False)


@dataclass(frozen=True)
class VerifyInternalUserToken:
    token: str = field(repr=False)
    audience: str


@dataclass(frozen=True)
class JWTAuth:
    channel: str | None
    user_id: str | None
    token: str = field(repr=False)
    claims: Mapping[str, Any] = field(repr=False)
    secret_key: str | None = field(repr=False)

    @property
    def exp(self) -> int:
        return int(self.claims["exp"])


def _channel_key(channel: str) -> str:
    if not isinstance(channel, str) or not re.fullmatch(JWT_CHANNEL_NAME_PATTERN, channel):
        raise jwt.InvalidTokenError("Invalid channel JWT key ID")
    config = settings.jwt.channels.get(channel)
    if config is None:
        raise jwt.InvalidTokenError("Unknown channel JWT key ID")
    return config.secret_key


def create_token(params: ChannelToken | InternalToken | InternalUserToken) -> str:
    key = settings.jwt.secret_key
    headers = None
    claims: dict[str, Any] = {}
    lifetime = timedelta(seconds=settings.jwt.access_token_expire_seconds)

    if isinstance(params, ChannelToken):
        key = _channel_key(params.channel)
        if params.verify_secret is not None and not secrets.compare_digest(params.verify_secret.encode(), key.encode()):
            raise jwt.InvalidTokenError("Incorrect JWT secret")
        headers = {"kid": params.channel}
        if params.user_id is not None:
            claims["sub"] = validate_user_id(params.user_id)
    elif isinstance(params, InternalUserToken):
        if not params.audience:
            raise ValueError("Internal user tokens require an audience")
        claims.update(sub=validate_user_id(params.user_id), aud=params.audience, jti=uuid4().hex)
        if params.lifetime is not None:
            lifetime = params.lifetime
    elif not isinstance(params, InternalToken):
        raise TypeError("Unsupported JWT parameters")

    claims["exp"] = datetime.now(UTC) + lifetime
    return jwt.encode(claims, key, algorithm=settings.jwt.algorithm, headers=headers)


def verify_token(params: VerifyChannelToken | VerifyInternalToken | VerifyInternalUserToken) -> JWTAuth:
    header = jwt.get_unverified_header(params.token)
    channel = None
    key = settings.jwt.secret_key
    audience = None
    required = ["exp"]
    if isinstance(params, VerifyChannelToken):
        channel = header.get("kid")
        key = _channel_key(channel)
    elif "kid" in header:
        raise jwt.InvalidTokenError("Internal tokens cannot contain kid")
    elif isinstance(params, VerifyInternalUserToken):
        audience = params.audience
        if not audience:
            raise jwt.InvalidAudienceError("Missing internal audience")
        required.extend(["aud", "sub"])
    elif not isinstance(params, VerifyInternalToken):
        raise TypeError("Unsupported JWT verification parameters")

    try:
        claims = jwt.decode(
            params.token, key, algorithms=[settings.jwt.algorithm], audience=audience,
            options={"require": required, "verify_aud": channel is None},
        )
        user_id = validate_user_id(claims["sub"]) if "sub" in claims else None
    except (ValueError, TypeError, OverflowError):
        raise jwt.InvalidTokenError("Invalid JWT claims") from None
    return JWTAuth(
        channel=channel, user_id=user_id, token=params.token, claims=MappingProxyType(claims),
        secret_key=key if channel is not None else None,
    )

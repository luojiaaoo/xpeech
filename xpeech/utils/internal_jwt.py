from datetime import UTC, datetime, timedelta
from typing import Any, ClassVar
from uuid import uuid4

import jwt

from ..config.settings import settings
from ..exceptions import PathProtectionError
from .ids import validate_user_id


def _encode(claims: dict[str, Any], lifetime: timedelta | None = None) -> str:
    if lifetime is None:
        lifetime = timedelta(seconds=settings.jwt.access_token_expire_seconds)
    return jwt.encode(
        {**claims, "exp": datetime.now(UTC) + lifetime},
        settings.jwt.secret_key,
        algorithm=settings.jwt.algorithm,
    )


class InternalJWT:
    """服务间互信令牌，仅包含有效期。"""

    @staticmethod
    def create() -> str:
        return _encode({})

    @staticmethod
    def decode(token: str) -> dict[str, Any]:
        return jwt.decode(
            token,
            settings.jwt.secret_key,
            algorithms=[settings.jwt.algorithm],
            options={"require": ["exp"]},
        )


class _InternalUserJWT:
    audience: ClassVar[str]

    @classmethod
    def create(cls, user_id: str, *, lifetime: timedelta | None = None) -> str:
        # 需要区分同一用户的多次签发时可用 jti，目前没有业务逻辑读取它。
        return _encode(
            {"sub": validate_user_id(user_id), "aud": cls.audience, "jti": uuid4().hex},
            lifetime,
        )

    @classmethod
    def decode(cls, token: str) -> str:
        claims = jwt.decode(
            token,
            settings.jwt.secret_key,
            algorithms=[settings.jwt.algorithm],
            audience=cls.audience,
            options={"require": ["exp", "aud", "sub"]},
        )
        try:
            return validate_user_id(claims["sub"])
        except PathProtectionError:
            raise jwt.InvalidTokenError("Invalid internal user token subject") from None


class ShellUserJWT(_InternalUserJWT):
    """Shell 命令和飞书授权使用的用户令牌。"""

    audience = "xpeech:shell-user"


class MCPTokenManagerJWT(_InternalUserJWT):
    """访问 MCP 令牌管理服务的用户令牌。"""

    audience = "xpeech:mcp-token-manager"

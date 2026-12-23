"""Per-command Shell environment variables and their user credentials."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import jwt

from ....agent.server.context import get_lark_user_access_token
from ....config.settings import settings
from ....exceptions import PathProtectionError
from ...ids import validate_user_id

_AUDIENCE = "xpeech:shell-user"


def build_shell_command_env(user_id: str) -> dict[str, str | None]:
    # JWT 固定有效 2 小时，供继承它的后台进程在沙盒存活期间调用飞书。
    return {
        "LARKSUITE_CLI_USER_ACCESS_TOKEN": get_lark_user_access_token(),
        "SHELL_USER_JWT": create_shell_user_token(user_id, lifetime=timedelta(hours=2)),
    }


def create_shell_user_token(user_id: str, *, lifetime: timedelta) -> str:
    return jwt.encode(
        {
            "sub": validate_user_id(user_id),
            "aud": _AUDIENCE,
            "exp": datetime.now(UTC) + lifetime,
            "jti": uuid4().hex,
        },
        settings.jwt.secret_key,
        algorithm=settings.jwt.algorithm,
    )


def decode_shell_user_token(token: str) -> str:
    claims = jwt.decode(
        token,
        settings.jwt.secret_key,
        algorithms=[settings.jwt.algorithm],
        audience=_AUDIENCE,
        options={"require": ["sub", "aud", "exp"]},
    )
    try:
        return validate_user_id(claims["sub"])
    except PathProtectionError:
        raise jwt.InvalidTokenError("Invalid Shell user token") from None

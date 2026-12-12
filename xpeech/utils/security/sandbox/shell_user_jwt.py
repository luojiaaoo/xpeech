"""Signed user credentials scoped to managed Shell commands and Feishu."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import jwt

from ....config.settings import settings
from ....exceptions import PathProtectionError
from ...ids import validate_user_id

_AUDIENCE = "xpeech:shell-user"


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

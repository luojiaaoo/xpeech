"""HTTP token issuance and FastAPI access requirements."""

from typing import Annotated

import jwt
from fastapi import APIRouter, Depends, Form, HTTPException, Request, Response, status
from fastapi.security import HTTPBasic, HTTPBasicCredentials, OAuth2PasswordBearer
from pydantic import BaseModel
from starlette.types import Scope

from ...config.settings import settings
from ...utils.jwt_auth import (
    FEISHU_SCHEDULE_AUDIENCE,
    ChannelToken,
    JWTAuth,
    VerifyChannelToken,
    VerifyInternalToken,
    VerifyInternalUserToken,
    create_token,
    verify_token,
)

router = APIRouter(tags=["auth"])
oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="token",
    description=(
        "Swagger UI 的 client_id 填写 channel，client_secret 填写对应的 secret_key，"
        "Client credentials location 选择 Authorization header。username 填写用户 ID，password 留空。"
        "换取的访问令牌有效期为 "
        f"{settings.jwt.access_token_expire_seconds} 秒。"
    ),
)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str


@router.post("/token", response_model=TokenResponse, include_in_schema=False)
async def issue_access_token(
    response: Response,
    credentials: Annotated[HTTPBasicCredentials, Depends(HTTPBasic())],
    username: Annotated[str, Form(description="用户 ID；留空时只签发 channel JWT")] = "",
) -> TokenResponse:
    """Validate a channel key and optionally bind the issued token to a user."""

    try:
        token = create_token(ChannelToken(
            channel=credentials.username, user_id=username or None, verify_secret=credentials.password,
        ))
    except (jwt.InvalidTokenError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect JWT secret",
            headers={"WWW-Authenticate": "Basic"},
        ) from None

    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    return TokenResponse(
        access_token=token,
        token_type="bearer",
    )


BearerToken = Annotated[str, Depends(oauth2_scheme)]


def request_bearer(scope: Scope, token: str) -> JWTAuth | None:
    """Share verification within this request, including failed attempts."""
    cached = scope.get("xpeech.bearer")
    if cached is not None and cached[0] == token:
        return cached[1]
    try:
        params = VerifyChannelToken(token) if "kid" in jwt.get_unverified_header(token) else VerifyInternalToken(token)
        identity = verify_token(params)
    except jwt.InvalidTokenError:
        identity = None
    scope["xpeech.bearer"] = (token, identity)
    return identity


def _unauthorized(token: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired bearer token" if token else "Missing bearer token",
        headers={"WWW-Authenticate": "Bearer"},
    )


async def require_channel_jwt(request: Request, token: BearerToken) -> JWTAuth:
    """Authenticate business API callers using a channel JWT with kid."""
    identity = request_bearer(request.scope, token)
    if identity is None or identity.channel is None:
        raise _unauthorized(token)
    return identity


async def require_user_jwt(request: Request, token: BearerToken) -> JWTAuth:
    """Authenticate an external user exclusively through the signed subject."""
    identity = await require_channel_jwt(request, token)
    if identity.user_id is None:
        raise _unauthorized(token)
    return identity


async def require_internal_jwt(request: Request, token: BearerToken) -> JWTAuth:
    """Authenticate calls made by trusted Xpeech services only."""
    identity = request_bearer(request.scope, token)
    if identity is None or identity.channel is not None:
        raise _unauthorized(token)
    return identity


async def require_feishu_schedule_user(token: BearerToken) -> str:
    """Use the signed subject of a token issued for Feishu task management."""
    try:
        return verify_token(VerifyInternalUserToken(token, FEISHU_SCHEDULE_AUDIENCE)).user_id
    except jwt.InvalidTokenError:
        raise _unauthorized(token) from None

import hashlib
import secrets
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, Cookie, Depends, Header, HTTPException, Query, Request, Response, status

from .....utils.command_template import CommandTemplateError, execute_command_template
from ..dao import User, WebClientDAO
from ..models import (
    INJECT_PROMPT_STATE_MAX_LENGTH,
    INJECT_PROMPT_STATE_MIN_LENGTH,
    INJECT_PROMPT_STATE_PATTERN,
    InjectPromptWebConfig,
    LoginBody,
    PasswordChangeBody,
    WebConfig,
    public_user,
)
from ..session import authorize_web_channel, session_token, web_channel
from .oauth2.common import PasswordHash
from .oauth2.router import create_oauth2_router

SESSION_DAYS = 7

PasswordMatches = Callable[[str, str], bool]
CurrentUserDependency = Callable[..., Awaitable[User] | User]


async def resolve_injected_prompt(
    config: InjectPromptWebConfig,
    state: str,
) -> str:
    try:
        prompt = await execute_command_template(
            config.command_template,
            {"state": state},
            operation="inject_prompt.command_template",
            timeout=10,
            required_variables=("state",),
        )
    except CommandTemplateError as error:
        if error.reason == "invalid":
            detail = "inject_prompt.command_template 格式无效"
            status_code = status.HTTP_502_BAD_GATEWAY
        elif error.reason == "empty":
            detail = "inject_prompt.command_template 不能为空"
            status_code = status.HTTP_502_BAD_GATEWAY
        elif error.reason == "missing_variable":
            detail = "inject_prompt.command_template 缺少 ${state} 或 $state"
            status_code = status.HTTP_502_BAD_GATEWAY
        elif error.reason == "start":
            detail = "提示词命令无法启动"
            status_code = status.HTTP_502_BAD_GATEWAY
        elif error.reason == "timeout":
            detail = "提示词命令执行超时"
            status_code = status.HTTP_504_GATEWAY_TIMEOUT
        elif error.reason == "failed":
            detail = "提示词命令执行失败"
            status_code = status.HTTP_502_BAD_GATEWAY
        elif error.reason == "non_utf8":
            detail = "提示词命令必须输出 UTF-8 文本"
            status_code = status.HTTP_502_BAD_GATEWAY
        else:
            raise
        raise HTTPException(status_code, detail) from error
    if not prompt:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            "未找到对应的提示词",
        )
    return prompt


def create_auth_router(
    config: WebConfig,
    dao: WebClientDAO,
    current_user_dependency: CurrentUserDependency,
    password_hash: PasswordHash,
    password_matches: PasswordMatches,
) -> APIRouter:
    router = APIRouter(prefix="/api/auth")
    CurrentUser = Annotated[User, Depends(current_user_dependency)]

    async def create_login_session(request: Request, user: User, response: Response, channel: str) -> None:
        if not user.is_active:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "账号已停用")
        channel = await authorize_web_channel(channel, user.user_id)
        if user.id is None:
            raise RuntimeError("数据库用户缺少主键")
        token = secrets.token_urlsafe(32)
        await dao.create_session(
            token_hash=hashlib.sha256(token.encode()).hexdigest(),
            user_id=user.id,
            expires_at=datetime.now(UTC) + timedelta(days=SESSION_DAYS),
            channel=channel,
        )
        user._channel = channel
        response.set_cookie(
            config.cookie_name,
            token,
            max_age=SESSION_DAYS * 86400,
            httponly=True,
            secure=request.url.scheme == "https",
            samesite="lax",
            path="/",
        )

    @router.post("/login")
    async def login(body: LoginBody, request: Request, response: Response):
        channel = web_channel(body.channel)
        user = await dao.get_user_by_user_id(body.user_id)
        if user is None or not user.is_active or not password_matches(body.password, user.password_hash):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "用户 ID 或密码错误")
        await create_login_session(request, user, response, channel)
        return public_user(user)

    @router.get("/inject-prompt")
    async def inject_prompt(
        state_value: Annotated[
            str,
            Query(
                alias="state",
                min_length=INJECT_PROMPT_STATE_MIN_LENGTH,
                max_length=INJECT_PROMPT_STATE_MAX_LENGTH,
                pattern=INJECT_PROMPT_STATE_PATTERN,
            ),
        ],
        response: Response,
        user: CurrentUser,
    ):
        del user
        if not config.inject_prompt.enabled:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "提示词注入未启用")
        response.headers["Cache-Control"] = "no-store"
        return {
            "user_prefix": await resolve_injected_prompt(
                config.inject_prompt,
                state_value,
            )
        }

    @router.post("/logout", status_code=204)
    async def logout(
        request: Request,
        response: Response,
        token: Annotated[str | None, Cookie(alias=config.cookie_name)] = None,
        authorization: Annotated[str | None, Header()] = None,
    ):
        token = session_token(token, authorization)
        if token and authorization is None:
            token_hash = hashlib.sha256(token.encode()).hexdigest()
            await dao.delete_session(token_hash)
        if authorization is None:
            response.delete_cookie(config.cookie_name, path="/", secure=request.url.scheme == "https")

    @router.get("/me")
    async def me(user: CurrentUser):
        return public_user(user)

    @router.patch("/password", status_code=204)
    async def change_password(
        body: PasswordChangeBody,
        user: CurrentUser,
        token: Annotated[str | None, Cookie(alias=config.cookie_name)] = None,
        authorization: Annotated[str | None, Header()] = None,
    ):
        token = session_token(token, authorization)
        if user.id is None or token is None:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "登录已失效")
        changed = await dao.change_password(
            user.id,
            password_hash=password_hash(body.new_password),
            keep_token_hash=hashlib.sha256(token.encode()).hexdigest(),
        )
        if not changed:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "用户不存在")

    router.include_router(create_oauth2_router(config, dao, password_hash, create_login_session))
    return router

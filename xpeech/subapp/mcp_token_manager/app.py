"""MCP OAuth2 token service. Run one instance for the shared database."""

import asyncio
import sys
import time
from contextlib import asynccontextmanager, suppress
from typing import Annotated
from uuid import UUID, uuid4

import jwt
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from starlette.datastructures import QueryParams

from ...config.settings import settings
from ...utils.database import get_database_engine
from ...utils.jwt_auth import MCP_TOKEN_MANAGER_AUDIENCE, VerifyInternalUserToken, verify_token
from .dao import Key, TokenStore
from .manager import AuthorizationAttempt, TokenManager
from .oauth import OAuthError, Pending


@asynccontextmanager
async def lifespan(app: FastAPI):
    """加载启用 OAuth2 的 MCP 服务，启动后台维护任务，退出时关闭数据库连接池。"""
    servers = {
        name: config for name, config in settings.tool.mcp_servers.items()
        if config.oauth2 is not None
    }
    store = TokenStore(get_database_engine())
    store.initialize(set(servers))
    manager = TokenManager(store, servers)
    logger.info("MCP OAuth2 servers loaded: {} callback_url={}", sorted(servers), settings.tool.mcp.token_manager_callback_url)
    app.state.manager = manager
    maintenance = asyncio.create_task(manager.run())
    try:
        yield
    finally:
        maintenance.cancel()
        with suppress(asyncio.CancelledError):
            await maintenance
        store.engine.dispose()


app = FastAPI(title="Xpeech MCP token manager", lifespan=lifespan)
callback_path = settings.tool.mcp.token_manager_callback_url.path


@app.middleware("http")
async def restrict_public_routes(request: Request, call_next):
    """Nginx 标记的外部请求只允许访问配置的回调路径，HTTP 方法由路由处理。"""
    if request.headers.get("X-Xpeech-Callback-Only") == "1" and request.scope["path"] != callback_path:
        return Response(status_code=404)
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def invalid_request(_: Request, _error: RequestValidationError) -> JSONResponse:
    # FastAPI's default validation response echoes the submitted token values.
    """统一返回参数错误，避免 FastAPI 将提交的令牌或回调地址写入响应。"""
    return JSONResponse(status_code=422, content={"detail": "Invalid MCP token request"})


async def manager_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))],
) -> str:
    """校验内部 JWT 的签名、有效期和受众，仅从已验签的 sub 读取用户 ID。"""
    if credentials is not None:
        try:
            return verify_token(VerifyInternalUserToken(credentials.credentials, MCP_TOKEN_MANAGER_AUDIENCE)).user_id
        except jwt.InvalidTokenError:
            pass
    raise HTTPException(401, "Invalid MCP token manager credential", headers={"WWW-Authenticate": "Bearer"})


ManagerUser = Annotated[str, Depends(manager_user)]


class ResolveRequest(BaseModel):
    """查询当前用户的令牌。只有主动发起授权时才允许生成新链接。"""

    model_config = ConfigDict(extra="forbid")
    mcp_name: str = Field(min_length=1)
    start_authorization: bool


class RejectRequest(BaseModel):
    """连接失败时上报被拒绝的令牌，以及服务要求追加的权限。"""

    model_config = ConfigDict(extra="forbid")
    mcp_name: str = Field(min_length=1)
    access_token: SecretStr
    scope: str = Field(default="", max_length=4096)


def _key(manager: TokenManager, name: str, user_id: str) -> Key:
    """确认服务已经启用 OAuth2，再用可信用户 ID 组成数据库主键。"""
    if name not in manager.servers:
        logger.warning("Unknown MCP OAuth2 server: {}", name)
        raise HTTPException(404, "Unknown MCP OAuth2 server")
    return name, user_id


@app.get("/health")
async def health() -> dict[str, bool]:
    """供容器检查令牌服务是否已启动。"""
    return {"ok": True}


@app.post("/v1/token/resolve")
async def token_resolve(payload: ResolveRequest, user_id: ManagerUser, request: Request, response: Response):
    """返回可用令牌。需要用户授权时返回 HTTP 428 和可用的授权信息。"""
    try:
        request_id = str(UUID(request.headers.get("x-request-id", "")))
    except ValueError:
        request_id = str(uuid4())
    with logger.contextualize(request_id=request_id, mcp_name=payload.mcp_name):
        return await _resolve_token(request.app.state.manager, payload, user_id, response)


async def _resolve_token(manager: TokenManager, payload: ResolveRequest, user_id: str, response: Response):
    """在当前请求的日志上下文中查询令牌或发起授权。"""
    key = _key(manager, payload.mcp_name, user_id)
    started = time.monotonic()
    if payload.start_authorization:
        logger.info("MCP authorization requested")
    try:
        state = await manager.resolve(key, start_authorization=payload.start_authorization)
    except OAuthError as error:
        if error.code in {
            "client_registration_required", "client_auth_unsupported", "client_issuer_changed", "invalid_redirect_uri",
        }:
            logger.warning("MCP OAuth2 authorization blocked ({})", error.code)
            raise HTTPException(428, detail={"type": "authorization_required", "reason": error.code},
                                headers={"Cache-Control": "no-store"}) from None
        # 设备授权和刷新可能带回任意上游错误文本，只记录本地定义的错误码。
        reason = error.code if error.code in (
            "invalid_metadata", "registration_failed", "temporary_failure", "invalid_response",
        ) else "provider_error"
        logger.warning("MCP OAuth2 resolve failed for {} ({})", payload.mcp_name, reason)
        raise HTTPException(502, "MCP OAuth2 provider request failed") from None
    if payload.start_authorization:
        logger.info(
            "MCP authorization result={} elapsed_ms={}", type(state).__name__, round((time.monotonic() - started) * 1000),
        )
    response.headers["Cache-Control"] = "no-store"
    if state is None or isinstance(state, (Pending, AuthorizationAttempt)):
        detail = {"type": "authorization_required"}
        if state is not None:
            detail.update(state.link, expires_at=state.expires_at)
            detail["grant_type"] = "device_code" if isinstance(state, Pending) else "authorization_code"
        raise HTTPException(
            428, detail=detail,
            headers={"Cache-Control": "no-store"},
        )
    return {"access_token": state.access_token, "expires_at": state.expires_at, "scope": state.scope}


@app.post("/v1/token/reject", status_code=204)
async def token_reject(payload: RejectRequest, user_id: ManagerUser, request: Request) -> None:
    """通知管理器处理远端服务拒绝的令牌。旧请求不能撤销已经轮换的令牌。"""
    manager: TokenManager = request.app.state.manager
    key = _key(manager, payload.mcp_name, user_id)
    await manager.reject(key, payload.access_token.get_secret_value(), payload.scope)


async def _finish_callback(manager: TokenManager, params: QueryParams) -> bool:
    """处理浏览器回调，拒绝重复参数，并将授权失败转换为固定结果。"""
    state = params.get("state", "")
    code = params.get("code")
    error = params.get("error")
    if not (0 < len(state) <= 128 and (code or error)) or any(
        len(params.getlist(key)) > 1 for key in ("state", "code", "error", "iss")
    ):
        return False
    try:
        return await manager.complete_authorization(
            state, code if error is None else None, issuer=params.get("iss"),
        )
    except OAuthError:
        return False


@app.get(callback_path, response_class=HTMLResponse, include_in_schema=False)
async def oauth2_callback(request: Request) -> HTMLResponse:
    """浏览器直接回调。通过 state 识别发起人，页面仅显示授权结果。"""
    manager: TokenManager = request.app.state.manager
    success = await _finish_callback(manager, request.query_params)
    if success:
        title = "MCP 授权成功"
        detail = "请返回原对话并重新发送消息。"
    else:
        title = "MCP 授权未完成"
        detail = "请返回原对话，发送 /mcp-auth 重新获取授权链接。"
    return HTMLResponse(
        f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>{title}</title>'
        f"<h1>{title}</h1><p>{detail}</p></html>",
        status_code=200 if success else 400,
        headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer", "Content-Security-Policy": "default-src 'none'"},
    )


def run(host: str = "0.0.0.0", port: int = 7884) -> None:
    """启动单实例服务。回调参数含授权码，因此关闭访问日志。"""
    import uvicorn

    logger.remove()
    logger.configure(extra={"request_id": "-", "mcp_name": "-"})
    logger.add(
        sys.stderr, diagnose=False,
        format=(
            "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | "
            "request_id={extra[request_id]} mcp={extra[mcp_name]} | {message}"
        ),
    )
    # OAuth callbacks carry authorization codes in the URL query.
    uvicorn.run(app, host=host, port=port, access_log=False)

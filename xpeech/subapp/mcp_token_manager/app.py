"""Internal MCP OAuth2 token service. Run one instance for the shared database."""

import asyncio
from contextlib import asynccontextmanager, suppress
from typing import Annotated

import jwt
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

from ...config.settings import settings
from ...utils.database import get_database_engine
from ...utils.jwt_auth import MCP_TOKEN_MANAGER_AUDIENCE, VerifyInternalUserToken, verify_token
from .dao import Key, TokenStore
from .manager import TokenManager
from .oauth import OAuthError, Pending, TokenResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    servers = {
        name: config.oauth2 for name, config in settings.tool.mcp_servers.items()
        if config.oauth2 is not None
    }
    store = TokenStore(get_database_engine())
    store.initialize(set(servers))
    manager = TokenManager(store, servers)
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


@app.exception_handler(RequestValidationError)
async def invalid_request(_: Request, _error: RequestValidationError) -> JSONResponse:
    # FastAPI's default validation response echoes the submitted token values.
    return JSONResponse(status_code=422, content={"detail": "Invalid MCP token request"})


async def manager_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))],
) -> str:
    if credentials is not None:
        try:
            return verify_token(VerifyInternalUserToken(credentials.credentials, MCP_TOKEN_MANAGER_AUDIENCE)).user_id
        except jwt.InvalidTokenError:
            pass
    raise HTTPException(401, "Invalid MCP token manager credential", headers={"WWW-Authenticate": "Bearer"})


ManagerUser = Annotated[str, Depends(manager_user)]


class ResolveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mcp_name: str = Field(min_length=1)
    start_authorization: bool


class SaveRequest(TokenResponse):
    model_config = ConfigDict(extra="forbid")
    mcp_name: str = Field(min_length=1)


def _key(manager: TokenManager, name: str, user_id: str) -> Key:
    if name not in manager.servers:
        raise HTTPException(404, "Unknown MCP OAuth2 server")
    return name, user_id


@app.get("/health")
async def health() -> dict[str, bool]:
    return {"ok": True}


@app.post("/v1/token/resolve")
async def token_resolve(payload: ResolveRequest, user_id: ManagerUser, request: Request, response: Response):
    manager: TokenManager = request.app.state.manager
    key = _key(manager, payload.mcp_name, user_id)
    try:
        state = await manager.resolve(key, start_authorization=payload.start_authorization)
    except OAuthError:
        raise HTTPException(502, "MCP OAuth2 provider request failed") from None
    response.headers["Cache-Control"] = "no-store"
    if state is None or isinstance(state, Pending):
        detail = {"type": "authorization_required"}
        if isinstance(state, Pending):
            detail.update(state.link, expires_at=state.expires_at)
        raise HTTPException(
            428, detail=detail,
            headers={"Cache-Control": "no-store"},
        )
    return {"access_token": state.access_token, "expires_at": state.expires_at, "scope": state.scope}


@app.post("/v1/token/save")
async def token_save(payload: SaveRequest, user_id: ManagerUser, request: Request):
    manager: TokenManager = request.app.state.manager
    key = _key(manager, payload.mcp_name, user_id)
    token = await manager.save(key, payload)
    return {"saved": True, "expires_at": token.expires_at}


def run(host: str = "0.0.0.0", port: int = 7884) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port)

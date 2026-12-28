"""MCP 两种授权方式共用的 OAuth 客户端与令牌模型。"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager

import httpx
import httpx2
from authlib.integrations.httpx_client import AsyncOAuth2Client
from authlib.integrations.httpx_client import OAuthError as AuthlibOAuthError
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from pydantic import BaseModel, Field, SecretStr, ValidationError, field_validator

from ....utils.security.network import check_oauth_target

MAX_JSON_BYTES = 128 * 1024


class OAuthError(Exception):
    """供管理器判断是否需要重试的 OAuth 错误，仅传递错误码。"""

    def __init__(self, code: str):
        """保留错误码供轮询和刷新逻辑判断是否重试。"""
        self.code = code


class TokenResponse(BaseModel):
    """服务商返回的令牌及相对有效期。"""

    access_token: str = Field(min_length=1, repr=False)
    expires_in: int = Field(gt=0, strict=True)
    refresh_token: str | None = Field(default=None, min_length=1, repr=False)
    refresh_token_expires_in: int | None = Field(default=None, gt=0, strict=True)
    scope: str | None = None
    token_type: str = "Bearer"

    @field_validator("access_token", "refresh_token")
    @classmethod
    def validate_token(cls, value: str | None) -> str | None:
        """限制令牌为可见 ASCII 字符，避免控制字符进入请求头。"""
        if value is not None and any(not 33 <= ord(c) <= 126 for c in value):
            raise ValueError("Invalid OAuth token")
        return value

    @field_validator("token_type")
    @classmethod
    def validate_type(cls, value: str) -> str:
        """MCP 连接只接受 Bearer 令牌。"""
        if value.lower() != "bearer":
            raise ValueError("MCP requires a Bearer token")
        return value


class TokenClient(BaseModel):
    """兑换和刷新令牌所需的客户端凭据。预注册密钥从配置读取。"""

    resource: str
    token_url: str
    client_id: str
    dynamic: bool
    token_auth_method: str
    client_secret: SecretStr | None = None
    client_secret_expires_at: int | None = None


class Token(BaseModel):
    """管理器使用的令牌和绝对过期时间，时间单位为 Unix 秒。"""

    access_token: str = Field(repr=False)
    expires_at: int
    refresh_token: str | None = Field(repr=False)
    refresh_expires_at: int | None
    scope: str
    resource: str
    configured_client_id: str | None
    refresh_client: TokenClient | None = Field(default=None, repr=False)


def parse_token_response(status: int, body: dict | None, *, default_ttl: int | None = None) -> TokenResponse:
    """统一校验令牌响应。只有调用方显式提供默认有效期时才补齐缺失的 expires_in。"""
    if status == 429 or status >= 500:
        raise OAuthError("temporary_failure")
    if body and isinstance(body.get("error"), str):
        raise OAuthError(body["error"])
    if not 200 <= status < 300 or body is None:
        raise OAuthError("invalid_response")
    if default_ttl is not None and "expires_in" not in body:
        body = {**body, "expires_in": default_ttl}
    try:
        return TokenResponse.model_validate(body)
    except ValidationError:
        raise OAuthError("invalid_response") from None


def http_client(resource: str) -> httpx.AsyncClient:
    """创建按服务校验目标地址的客户端。只有元数据请求显式允许重定向。"""
    async def check(request: httpx.Request) -> None:
        """每次请求和重定向都使用原始 MCP 地址判断网络范围。"""
        try:
            await check_oauth_target(resource, str(request.url))
        except (ValueError, OSError) as error:
            raise httpx.ConnectError("HTTPS destination unavailable", request=request) from error

    return httpx.AsyncClient(event_hooks={"request": [check]}, trust_env=False, timeout=5, max_redirects=3)


async def request_json(
    client: httpx.AsyncClient, request: httpx.Request, *, allow_redirects: bool = False,
) -> tuple[int, dict | None]:
    """限制响应体大小，保留 OAuth POST 错误正文供调用方识别错误码。"""
    try:
        response = await client.send(request, stream=True, follow_redirects=allow_redirects)
        async with aclosing(response):
            read_body = response.is_success or request.method == "POST"
            return response.status_code, await _read_json(response) if read_body else None
    except (httpx.HTTPError, httpx.InvalidURL, ValueError):
        raise OAuthError("temporary_failure") from None


async def _read_json(response: httpx.Response) -> dict | None:
    """分块读取 JSON 对象，超过大小限制时终止请求。"""
    data = bytearray()
    async for chunk in response.aiter_bytes():
        data.extend(chunk)
        if len(data) > MAX_JSON_BYTES:
            raise OAuthError("invalid_metadata")
    try:
        body = json.loads(data)
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


class _GuardedTokenTransport(httpx2.AsyncBaseTransport):
    """将 Authlib 的 HTTPX2 请求交给项目的 HTTPS 出站校验，保留认证头和表单。"""

    def __init__(self, resource: str):
        """保留当前服务的访问范围，换取和刷新令牌时使用相同的校验。"""
        self.resource = resource

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        """向令牌端点发起一次请求，禁止重定向，并将响应转换为 Authlib 可读取的格式。"""
        async with http_client(self.resource) as client:
            status, body = await request_json(client, client.build_request(
                request.method, str(request.url), headers=request.headers.multi_items(), content=await request.aread(),
            ))
        if status == 429 or status >= 500:
            raise OAuthError("temporary_failure")
        if body is None or ("error" in body and not isinstance(body["error"], str)) or (
            not 200 <= status < 300 and "error" not in body
        ):
            raise OAuthError("invalid_response")
        return httpx2.Response(status, json=body)


@asynccontextmanager
async def oauth_client(
    registration: TokenClient, configured_secret: SecretStr | None,
    *, redirect_uri: str | None = None,
) -> AsyncIterator[AsyncOAuth2Client]:
    """动态注册使用服务商签发的密钥，预注册使用配置密钥。统一转换 Authlib 异常。"""
    secret = registration.client_secret if registration.dynamic else configured_secret
    if registration.token_auth_method != "none" and (
        not secret or registration.client_secret_expires_at and registration.client_secret_expires_at <= time.time()
    ):
        raise OAuthError("invalid_grant")
    try:
        async with AsyncOAuth2Client(
            client_id=registration.client_id, client_secret=secret.get_secret_value() if secret else None,
            token_endpoint_auth_method=registration.token_auth_method, redirect_uri=redirect_uri,
            transport=_GuardedTokenTransport(registration.resource), trust_env=False,
        ) as client:
            yield client
    except AuthlibOAuthError as error:
        raise OAuthError(error.error) from None
    except (httpx2.HTTPError, ValueError, TypeError):
        raise OAuthError("invalid_response") from None


async def refresh_token(registration: TokenClient, configured_secret: SecretStr | None, token: str) -> TokenResponse:
    """为同一 MCP 资源刷新令牌，交由管理器持久化轮换结果。"""
    async with oauth_client(registration, configured_secret) as client:
        response = await client.refresh_token(registration.token_url, refresh_token=token, resource=registration.resource)
    return parse_token_response(200, response, default_ttl=3600)


async def verify_connection(url: str, token: str) -> None:
    """保存令牌前用它执行 MCP 初始化和 tools/list，确认用户可以发现工具。"""
    try:
        async with asyncio.timeout(12), http_client(url) as client:
            client.headers["Authorization"] = f"Bearer {token}"
            async with (
                streamable_http_client(url, http_client=client) as (read, write, _),
                ClientSession(read, write) as session,
            ):
                await session.initialize()
                await session.list_tools()
    except Exception:  # noqa: BLE001 - MCP SDK errors may contain upstream response text.
        raise OAuthError("mcp_verification_failed") from None

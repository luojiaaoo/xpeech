"""MCP protected resource discovery and OAuth client registration."""

import time
from contextlib import suppress
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx
from mcp.client.auth.utils import (
    build_oauth_authorization_server_metadata_discovery_urls,
    build_protected_resource_metadata_discovery_urls,
    create_client_registration_request,
    create_oauth_metadata_request,
    extract_resource_metadata_from_www_auth,
    extract_scope_from_www_auth,
    get_client_metadata_scopes,
)
from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthMetadata, ProtectedResourceMetadata
from mcp.types import LATEST_PROTOCOL_VERSION
from pydantic import AnyHttpUrl, BaseModel, Field, SecretStr, ValidationError

from ....config.settings import MCPOAuth2Config
from ....utils.security.network import check_oauth_target, https_url
from . import common
from .common import OAuthError

DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"


class ServerMetadata(OAuthMetadata):
    """设备授权服务可以只提供设备端点，授权码端点由 MCP SDK 的模型扩展为可选。"""

    authorization_endpoint: AnyHttpUrl | None = None
    device_authorization_endpoint: AnyHttpUrl | None = None


@dataclass(frozen=True)
class Provider:
    """从受保护资源及授权服务元数据得到的本次授权参数。"""

    resource: str
    issuer: str
    metadata: ServerMetadata
    scopes: list[str]
    require_issuer: bool
    device_url: str | None


class ClientRegistration(BaseModel):
    """可跨重启复用的客户端身份和资源绑定。额外权限来自服务端的权限不足提示。"""

    client_id: str
    resource: str
    issuer: str
    token_url: str
    redirect_uri: str | None
    device_url: str | None = None
    scopes: list[str]
    registration_url: str | None
    require_issuer: bool
    token_auth_method: str
    client_secret: SecretStr | None = None
    client_secret_expires_at: int | None = None
    additional_scopes: list[str] = Field(default_factory=list)


async def _initialize(client: httpx.AsyncClient, url: str) -> httpx.Response:
    """匿名发送 MCP 初始化请求以获取授权挑战，成功建立的临时会话会立即关闭。"""
    request_headers = {"Accept": "application/json, text/event-stream"}
    async with client.stream("POST", url, headers=request_headers, follow_redirects=False, json={
        "jsonrpc": "2.0", "method": "initialize", "id": 1,
        "params": {"protocolVersion": LATEST_PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": "Xpeech", "version": "1"}},
    }) as response:
        session_id = response.headers.get("Mcp-Session-Id") if response.is_success else None
    if session_id:
        with suppress(httpx.HTTPError):
            async with client.stream("DELETE", url, headers={
                **request_headers, "Mcp-Session-Id": session_id, "MCP-Protocol-Version": LATEST_PROTOCOL_VERSION,
            }, follow_redirects=False):
                pass
    return response


async def discover(url: str, *, scopes: list[str] | None = None) -> Provider | None:
    """匿名访问成功时返回 None。收到 401 后发现授权服务，合并挑战范围和配置范围。"""
    try:
        resource = str(https_url(url))
        async with common.http_client(resource) as client:
            challenge = await _initialize(client, resource)
            if challenge.status_code == 200 and challenge.headers.get("content-type", "").split(";", 1)[0] in {
                "application/json", "text/event-stream",
            }:
                return None
            if challenge.status_code != 401:
                raise OAuthError("invalid_mcp_response")
            prm_urls = build_protected_resource_metadata_discovery_urls(
                extract_resource_metadata_from_www_auth(challenge), resource,
            )
            prm, raw = await _discover_document(client, prm_urls, ProtectedResourceMetadata, "resource", resource)
            scope = get_client_metadata_scopes(extract_scope_from_www_auth(challenge), prm)
            scopes = list(dict.fromkeys([*(scope or "").split(), *(scopes or [])]))
            for issuer in raw["authorization_servers"]:
                provider = await _discover_provider(client, resource, issuer, scopes)
                if provider is not None:
                    return provider
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, OSError, TimeoutError):
        raise OAuthError("temporary_failure") from None
    raise OAuthError("invalid_metadata")


async def _discover_document[Metadata: (ServerMetadata, ProtectedResourceMetadata)](
    client: httpx.AsyncClient, urls: list[str], model: type[Metadata], field: str, expected: str,
) -> tuple[Metadata, dict]:
    """依次尝试候选地址，只有资源或颁发者与预期完全一致时才接受元数据。"""
    for url in dict.fromkeys(urls):
        try:
            _, body = await common.request_json(client, create_oauth_metadata_request(url), allow_redirects=True)
            if body is not None and body.get(field) == expected:
                return model.model_validate(body), body
        except (OAuthError, ValidationError, httpx.InvalidURL):
            continue
    raise OAuthError("invalid_metadata")


async def _discover_provider(
    client: httpx.AsyncClient, resource: str, issuer: str, scopes: list[str],
) -> Provider | None:
    """优先使用授权码流程。仅在服务明确支持设备授权时使用设备端点。"""
    try:
        https_url(issuer)
        if urlsplit(issuer).query:
            return None
        urls = build_oauth_authorization_server_metadata_discovery_urls(issuer, resource)
        metadata, raw = await _discover_document(client, urls, ServerMetadata, "issuer", issuer)
        await check_oauth_target(resource, str(metadata.token_endpoint))
    except (OAuthError, ValueError, OSError, TimeoutError):
        return None
    grants = metadata.grant_types_supported
    supports_code = (
        metadata.authorization_endpoint is not None and "code" in metadata.response_types_supported
        and (grants is None or "authorization_code" in grants)
    )
    device_url = None
    try:
        if supports_code:
            await check_oauth_target(resource, str(metadata.authorization_endpoint))
        elif metadata.device_authorization_endpoint and DEVICE_GRANT in (grants or []):
            device_url = str(https_url(str(metadata.device_authorization_endpoint)))
        else:
            return None
    except (ValueError, OSError, TimeoutError):
        return None
    return Provider(
        resource, issuer, metadata, scopes, raw.get("authorization_response_iss_parameter_supported") is True, device_url,
    )


async def register(
    provider: Provider, config: MCPOAuth2Config, redirect_uri: str | None, previous: ClientRegistration | None,
) -> ClientRegistration:
    """优先复用匹配的动态注册，其次申请新客户端，无法动态注册时使用配置中的客户端。"""
    metadata = provider.metadata
    registration_url = str(metadata.registration_endpoint) if metadata.registration_endpoint else None
    methods = metadata.token_endpoint_auth_methods_supported
    common = {
        "resource": provider.resource, "issuer": provider.issuer, "token_url": str(metadata.token_endpoint),
        "redirect_uri": redirect_uri, "device_url": provider.device_url, "scopes": provider.scopes,
        "require_issuer": provider.require_issuer,
    }
    if registration_url:
        try:
            if previous and previous.registration_url == registration_url and previous.issuer == provider.issuer and (
                previous.resource == provider.resource and previous.redirect_uri == redirect_uri
                and previous.token_url == common["token_url"] and set(provider.scopes).issubset(previous.scopes)
                and (methods is None or previous.token_auth_method in methods)
                and (not previous.client_secret_expires_at or previous.client_secret_expires_at > time.time())
            ):
                return previous.model_copy(update=common)
            credentials = await _register_client(provider, redirect_uri)
        except OAuthError:
            if not config.client_id:
                raise
        else:
            return ClientRegistration(**common, registration_url=registration_url, **credentials)

    if not config.client_id:
        raise OAuthError("client_registration_required")
    method = _auth_method(methods, confidential=config.client_secret is not None)
    if config.client_secret and previous and not previous.registration_url and (
        previous.issuer != provider.issuer or previous.token_url != common["token_url"]
    ):
        raise OAuthError("client_issuer_changed")
    return ClientRegistration(**common, registration_url=None, client_id=config.client_id, token_auth_method=method)


def _auth_method(methods: list[str] | None, *, confidential: bool) -> str:
    """按客户端类型选择服务端支持的认证方式。公共客户端只使用 none。"""
    options = ("client_secret_basic", "client_secret_post") if confidential else ("none",)
    for method in options:
        if methods is None or method in methods:
            return method
    raise OAuthError("client_auth_unsupported")


async def _register_client(provider: Provider, redirect_uri: str | None) -> dict:
    """提交动态注册请求，核对返回的客户端 ID、回调地址和密钥要求。"""
    metadata = provider.metadata
    methods = metadata.token_endpoint_auth_methods_supported
    method = _auth_method(methods, confidential=methods is not None and "none" not in methods)
    grants = [DEVICE_GRANT] if provider.device_url else ["authorization_code"]
    if metadata.grant_types_supported is None or "refresh_token" in metadata.grant_types_supported:
        grants.append("refresh_token")
    client_metadata = OAuthClientMetadata(
        client_name="Xpeech", redirect_uris=[redirect_uri] if redirect_uri else None, token_endpoint_auth_method=method,
        response_types=["code"] if redirect_uri else [],
        grant_types=grants, scope=" ".join(provider.scopes) or None,
    )
    request = create_client_registration_request(metadata, client_metadata, provider.issuer)
    async with common.http_client(provider.resource) as client:
        status, body = await common.request_json(client, request)
    if status in {401, 403}:
        raise OAuthError("client_registration_required")
    if status not in {200, 201} or not body:
        raise OAuthError("registration_failed")
    try:
        registered = OAuthClientInformationFull.model_validate({**client_metadata.model_dump(), **body})
    except ValidationError:
        raise OAuthError("registration_failed") from None
    if not registered.client_id:
        raise OAuthError("client_registration_required")
    if redirect_uri and redirect_uri not in [str(uri) for uri in registered.redirect_uris or []]:
        raise OAuthError("registration_failed")
    method = registered.token_endpoint_auth_method
    if method not in {"none", "client_secret_basic", "client_secret_post"} or (
        methods is not None and method not in methods
    ):
        raise OAuthError("client_auth_unsupported")
    secret = registered.client_secret if method != "none" else None
    if method != "none" and not secret:
        raise OAuthError("registration_failed")
    return {
        "client_id": registered.client_id, "token_auth_method": method, "client_secret": secret,
        "client_secret_expires_at": registered.client_secret_expires_at if secret else None,
    }

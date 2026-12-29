"""MCP protected resource discovery and OAuth client registration."""

import time
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import httpx
from loguru import logger
from mcp.client.auth.utils import (
    build_oauth_authorization_server_metadata_discovery_urls,
    build_protected_resource_metadata_discovery_urls,
    create_client_registration_request,
    create_oauth_metadata_request,
    extract_resource_metadata_from_www_auth,
    extract_scope_from_www_auth,
)
from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthMetadata, ProtectedResourceMetadata
from pydantic import AnyHttpUrl, ValidationError

from ....config.settings import MCPOAuth2Config
from ....utils.security.network import check_oauth_target, https_url
from . import common
from .common import OAuthError

DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"
OFFLINE_ACCESS = "offline_access"


class ServerMetadata(OAuthMetadata):
    """设备授权服务可以只提供设备端点，授权码端点由 MCP SDK 的模型扩展为可选。"""

    authorization_endpoint: AnyHttpUrl | None = None
    device_authorization_endpoint: AnyHttpUrl | None = None

    @property
    def supports_refresh(self) -> bool:
        """保留未公布授权类型时的动态注册行为。"""
        return self.grant_types_supported is None or "refresh_token" in self.grant_types_supported


@dataclass(frozen=True)
class Provider:
    """从受保护资源及授权服务元数据得到的本次授权参数。"""

    resource: str
    issuer: str
    metadata: ServerMetadata
    scopes: list[str]
    require_issuer: bool
    device_url: str | None


class ClientRegistration(common.TokenClient):
    """本次授权发现的端点和用户确认授权所需的参数。"""

    issuer: str
    redirect_uri: str | None
    device_url: str | None
    scopes: list[str]
    require_issuer: bool

    @property
    def token_request_scope(self) -> str | None:
        """申请离线访问时，兑换令牌沿用本次授权的完整权限范围。"""
        return " ".join(self.scopes) if OFFLINE_ACCESS in self.scopes else None


async def _resource_metadata(
    client: httpx.AsyncClient, resource: str,
) -> tuple[list[str], list[str]]:
    """读取 GET 挑战头，优先使用同源的资源元数据地址，再尝试 well-known 路径。"""
    async with client.stream("GET", resource, headers={"MCP-Protocol-Version": "2024-11-05"}) as response:
        pointer = extract_resource_metadata_from_www_auth(response)
        scope = extract_scope_from_www_auth(response) if response.status_code == 401 else None
        logger.info(
            "MCP resource GET HTTP {} metadata_hint={} scope_hint={}", response.status_code, bool(pointer), bool(scope),
        )
        metadata_url = None
        if pointer:
            target = response.url.join(pointer)
            if (target.scheme, target.host, target.port) == (response.url.scheme, response.url.host, response.url.port):
                metadata_url = str(target)
            else:
                logger.warning("MCP ignoring cross-origin resource metadata hint")
    urls = build_protected_resource_metadata_discovery_urls(metadata_url, resource)
    path = urlsplit(resource).path.rstrip("/")
    if path:
        urls.insert(-1, urljoin(resource, f"{path}/.well-known/oauth-protected-resource"))
    try:
        prm, raw = await _discover_document(client, urls, ProtectedResourceMetadata, "resource", resource)
    except OAuthError as error:
        if error.code != "invalid_metadata":
            raise
        logger.info("MCP resource metadata unavailable, trying resource as issuer")
        return [resource], (scope or "").split()
    return raw["authorization_servers"], (scope or "").split() or prm.scopes_supported or []


async def discover(url: str, *, scopes: list[str] | None = None) -> Provider:
    """优先发现受保护资源声明的授权服务，未发布资源元数据时尝试直接发现授权服务。"""
    try:
        resource = str(https_url(url))
        async with common.http_client(resource) as client:
            issuers, discovered_scopes = await _resource_metadata(client, resource)
            scopes = list(dict.fromkeys(scopes or discovered_scopes))
            for issuer in issuers:
                provider = await _discover_provider(client, resource, issuer, scopes)
                if provider is not None:
                    return provider
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, OSError, TimeoutError) as error:
        logger.warning("MCP OAuth2 discovery failed ({})", type(error).__name__)
        raise OAuthError("temporary_failure") from None
    raise OAuthError("invalid_metadata")


async def _discover_document[Metadata: (ServerMetadata, ProtectedResourceMetadata)](
    client: httpx.AsyncClient, urls: list[str], model: type[Metadata], field: str, expected: str,
) -> tuple[Metadata, dict]:
    """依次尝试候选地址，只有资源或颁发者与预期完全一致时才接受元数据。"""
    for url in dict.fromkeys(urls):
        started = time.monotonic()
        try:
            status, body = await common.request_json(client, create_oauth_metadata_request(url), allow_redirects=True)
            logger.info(
                "MCP {} metadata host={} HTTP {} elapsed_ms={} json_object={}",
                field, urlsplit(url).hostname, status, round((time.monotonic() - started) * 1000), body is not None,
            )
            if body is None:
                continue
            if body.get(field) != expected:
                logger.warning("MCP metadata rejected: {} mismatch", field)
                continue
            document = model.model_validate(body)
            logger.info("MCP {} metadata accepted", field)
            return document, body
        except OAuthError as error:
            if error.code == "temporary_failure":
                logger.warning("MCP OAuth2 {} metadata request failed", field)
            continue
        except ValidationError as error:
            logger.warning("MCP {} metadata validation failed types={}", field, [item["type"] for item in error.errors()])
            continue
        except httpx.InvalidURL:
            logger.warning("MCP {} metadata URL invalid", field)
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
    except (OAuthError, ValueError, OSError, TimeoutError) as error:
        logger.warning("MCP issuer discovery failed ({})", type(error).__name__)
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
            logger.warning("MCP issuer offers no supported authorization flow")
            return None
    except (ValueError, OSError, TimeoutError) as error:
        logger.warning("MCP authorization endpoint check failed ({})", type(error).__name__)
        return None
    if metadata.supports_refresh and OFFLINE_ACCESS in (metadata.scopes_supported or []) and OFFLINE_ACCESS not in scopes:
        scopes = [*scopes, OFFLINE_ACCESS]
    return Provider(
        resource, issuer, metadata, scopes, raw.get("authorization_response_iss_parameter_supported") is True, device_url,
    )


async def register(
    provider: Provider, config: MCPOAuth2Config, redirect_uri: str | None,
) -> ClientRegistration:
    """先获取动态注册结果，再逐项应用配置中的客户端凭据和权限。"""
    metadata = provider.metadata
    methods = metadata.token_endpoint_auth_methods_supported
    scopes = list(dict.fromkeys(config.scopes)) if config.scopes is not None else provider.scopes
    registered = None
    if metadata.registration_endpoint:
        try:
            registered = await _register_client(provider, redirect_uri, scopes)
        except OAuthError:
            if config.client_id is None:
                raise

    client_id = config.client_id or (registered.client_id if registered else None)
    if not client_id:
        raise OAuthError("client_registration_required")

    method = registered.token_endpoint_auth_method if registered else None
    if method is None or (method == "none" and config.client_secret is not None):
        method = _auth_method(methods, confidential=config.client_secret is not None)
    if method not in {"none", "client_secret_basic", "client_secret_post"} or (
        methods is not None and method not in methods
    ):
        raise OAuthError("client_auth_unsupported")

    # 手动密钥从配置读取，刷新记录只保存实际使用的动态密钥。
    secret = None
    if method != "none" and config.client_secret is None:
        if not registered or not registered.client_secret:
            raise OAuthError("registration_failed")
        secret = registered.client_secret
    return ClientRegistration(
        resource=provider.resource, issuer=provider.issuer, token_url=str(metadata.token_endpoint),
        redirect_uri=redirect_uri, device_url=provider.device_url, scopes=scopes,
        require_issuer=provider.require_issuer, client_id=client_id, dynamic=config.client_id is None,
        token_auth_method=method, client_secret=secret,
        client_secret_expires_at=registered.client_secret_expires_at if registered and secret else None,
    )


def _auth_method(methods: list[str] | None, *, confidential: bool) -> str:
    """按客户端类型选择服务端支持的认证方式。公共客户端只使用 none。"""
    options = ("client_secret_basic", "client_secret_post") if confidential else ("none",)
    for method in options:
        if methods is None or method in methods:
            return method
    raise OAuthError("client_auth_unsupported")


async def _register_client(
    provider: Provider, redirect_uri: str | None, scopes: list[str],
) -> OAuthClientInformationFull:
    """提交动态注册请求并核对回调地址，凭据在覆盖配置后统一校验。"""
    metadata = provider.metadata
    methods = metadata.token_endpoint_auth_methods_supported
    method = _auth_method(methods, confidential=methods is not None and "none" not in methods)
    grants = [DEVICE_GRANT] if provider.device_url else ["authorization_code"]
    if metadata.supports_refresh:
        grants.append("refresh_token")
    client_metadata = OAuthClientMetadata(
        client_name="Xpeech", redirect_uris=[redirect_uri] if redirect_uri else None, token_endpoint_auth_method=method,
        response_types=["code"] if redirect_uri else [],
        grant_types=grants, scope=" ".join(scopes) or None,
    )
    request = create_client_registration_request(metadata, client_metadata, provider.issuer)
    logger.info("MCP dynamic registration POST host={} auth_method={} grants={}", request.url.host, method, grants)
    started = time.monotonic()
    async with common.http_client(provider.resource) as client:
        status, body = await common.request_json(client, request)
    logger.info(
        "MCP dynamic registration HTTP {} elapsed_ms={} json_object={}",
        status, round((time.monotonic() - started) * 1000), body is not None,
    )
    if body and body.get("error") in (
        "invalid_redirect_uri", "invalid_client_metadata", "invalid_scope", "invalid_client", "unauthorized_client",
    ):
        logger.warning("MCP dynamic registration rejected ({})", body["error"])
        if redirect_uri and body["error"] == "invalid_redirect_uri":
            raise OAuthError("invalid_redirect_uri")
    if status in {401, 403}:
        raise OAuthError("client_registration_required")
    if status not in {200, 201} or not body:
        raise OAuthError("registration_failed")
    try:
        registered = OAuthClientInformationFull.model_validate({**client_metadata.model_dump(), **body})
    except ValidationError as error:
        logger.warning("MCP dynamic registration validation failed types={}", [item["type"] for item in error.errors()])
        raise OAuthError("registration_failed") from None
    if redirect_uri and redirect_uri not in [str(uri) for uri in registered.redirect_uris or []]:
        logger.warning("MCP dynamic registration returned mismatched redirect_uri")
        raise OAuthError("registration_failed")
    logger.info("MCP dynamic registration succeeded client_secret_present={}", bool(registered.client_secret))
    return registered

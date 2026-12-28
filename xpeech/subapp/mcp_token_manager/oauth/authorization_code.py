"""通过 Authlib 生成授权链接并交换授权码。"""

from urllib.parse import parse_qsl, urlencode, urlsplit

from authlib.oauth2 import OAuth2Client
from pydantic import SecretStr

from . import common
from .common import TokenResponse, parse_token_response
from .discovery import OFFLINE_ACCESS, ClientRegistration

_MANAGED_PARAMS = {
    "client_id", "client_secret", "response_type", "response_mode", "redirect_uri", "scope", "state",
    "code_challenge", "code_challenge_method", "code_verifier", "resource",
}


def authorization_url(
    endpoint_url: str, *, client_id: str, redirect_uri: str, resource: str,
    code_verifier: str | None, scopes: list[str],
) -> tuple[str, str]:
    """通过 Authlib 生成授权链接和 state，仅在提供 verifier 时附带 S256 挑战。"""
    endpoint = urlsplit(endpoint_url)
    params = [
        (key, value) for key, value in parse_qsl(endpoint.query, keep_blank_values=True)
        if key not in _MANAGED_PARAMS
    ]
    if OFFLINE_ACCESS in scopes:
        params = [(key, value) for key, value in params if key != "prompt"]
        params.append(("prompt", "consent"))
    client = OAuth2Client(
        session=None, client_id=client_id, redirect_uri=redirect_uri, scope=scopes,
        code_challenge_method="S256" if code_verifier else None,
    )
    return client.create_authorization_url(
        endpoint._replace(query=urlencode(params)).geturl(), code_verifier=code_verifier, resource=resource,
    )


async def request_token(
    registration: ClientRegistration, configured_secret: SecretStr | None, *, code: str, code_verifier: str | None,
) -> TokenResponse:
    """凭授权码换取令牌。仅在发起授权时使用了 PKCE 的情况下提交验证值。"""
    async with common.oauth_client(registration, configured_secret, redirect_uri=registration.redirect_uri) as client:
        response = await client.fetch_token(
            registration.token_url, grant_type="authorization_code", code=code,
            code_verifier=code_verifier, resource=registration.resource, scope=registration.token_request_scope,
        )
    return parse_token_response(200, response, default_ttl=3600)

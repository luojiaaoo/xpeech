"""Start a device authorization and poll the token endpoint once per attempt."""

import time

from pydantic import BaseModel, Field, SecretStr, ValidationError

from ....utils.device_authorization import device_authorization_link
from .common import OAuthError, TokenResponse, oauth_client, parse_token_response
from .discovery import DEVICE_GRANT, ClientRegistration


class DeviceResponse(BaseModel):
    """设备授权端点的响应。设备码用于后台轮询，用户码用于浏览器确认。"""

    device_code: str = Field(min_length=1, repr=False)
    verification_uri: str = ""
    verification_uri_complete: str = ""
    user_code: str = Field(default="", repr=False)
    expires_in: int = Field(gt=0, strict=True)
    interval: int = Field(default=5, ge=1, strict=True)


class Pending(BaseModel):
    """等待确认的设备授权状态，包含用户可见的链接和后台轮询参数。"""

    device_code: str = Field(repr=False)
    link: dict[str, str] = Field(repr=False)
    expires_at: int
    interval: int


async def start(registration: ClientRegistration, configured_secret: SecretStr | None) -> Pending:
    """申请设备码，优先使用服务商提供的完整链接，并将有效期换算为过期时间。"""
    if not registration.device_url:
        raise OAuthError("invalid_metadata")
    data = {"resource": registration.resource}
    if registration.scopes:
        data["scope"] = " ".join(registration.scopes)
    async with oauth_client(registration, configured_secret) as client:
        response = await client.post(registration.device_url, data=data, auth=client.client_auth(registration.token_auth_method))
    body = response.json()
    if "error" in body:
        raise OAuthError(body["error"])
    try:
        device = DeviceResponse.model_validate(body)
    except ValidationError:
        raise OAuthError("invalid_response") from None
    link = device_authorization_link(device.verification_uri_complete, device.verification_uri, device.user_code)
    if not link:
        raise OAuthError("invalid_response")
    return Pending(
        device_code=device.device_code, link=link,
        expires_at=int(time.time()) + device.expires_in, interval=device.interval,
    )


async def poll(registration: ClientRegistration, configured_secret: SecretStr | None, device_code: str) -> TokenResponse:
    """凭设备码请求一次令牌，重试间隔由管理器决定。"""
    async with oauth_client(registration, configured_secret) as client:
        response = await client.fetch_token(
            registration.token_url, grant_type=DEVICE_GRANT, device_code=device_code, resource=registration.resource,
            scope=registration.token_request_scope,
        )
    return parse_token_response(200, response, default_ttl=3600)

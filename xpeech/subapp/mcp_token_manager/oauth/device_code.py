"""Start a device authorization and poll the token endpoint once per attempt."""

import time

from pydantic import BaseModel, Field, ValidationError

from ....config.settings import MCPOAuth2Config
from ....utils.device_authorization import device_authorization_link
from .common import OAuthError, TokenResponse, post_form, request_token

DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"


class DeviceResponse(BaseModel):
    device_code: str = Field(min_length=1, repr=False)
    verification_uri: str = ""
    verification_uri_complete: str = ""
    user_code: str = Field(default="", repr=False)
    expires_in: int = Field(gt=0, strict=True)
    interval: int = Field(default=5, ge=1, strict=True)


class Pending(BaseModel):
    device_code: str = Field(repr=False)
    link: dict[str, str] = Field(repr=False)
    expires_at: int
    interval: int


async def start(config: MCPOAuth2Config) -> Pending:
    data = {"scope": " ".join(config.scopes)} if config.scopes else {}
    body = await post_form(config, config.device_code.device_authorization_url, data)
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


async def poll(config: MCPOAuth2Config, device_code: str) -> TokenResponse:
    return await request_token(config, {"grant_type": DEVICE_GRANT, "device_code": device_code})

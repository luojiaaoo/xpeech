"""Shared OAuth 2.0 requests and token models for remote MCP servers."""

import httpx2
from authlib.integrations.httpx_client import AsyncOAuth2Client
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ....config.settings import MCPOAuth2Config


class OAuthError(Exception):
    def __init__(self, code: str):
        self.code = code


class TokenResponse(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    access_token: str = Field(min_length=1, repr=False)
    expires_in: int = Field(gt=0, strict=True)
    refresh_token: str | None = Field(default=None, min_length=1, repr=False)
    refresh_token_expires_in: int | None = Field(default=None, gt=0, strict=True)
    scope: str | None = None
    token_type: str = "Bearer"

    @field_validator("access_token", "refresh_token")
    @classmethod
    def validate_token(cls, value: str | None) -> str | None:
        if value is not None and any(not 33 <= ord(c) <= 126 for c in value):
            raise ValueError("Invalid OAuth token")
        return value

    @field_validator("token_type")
    @classmethod
    def validate_type(cls, value: str) -> str:
        if value.lower() != "bearer":
            raise ValueError("MCP requires a Bearer token")
        return value


class Token(BaseModel):
    access_token: str = Field(repr=False)
    expires_at: int
    refresh_token: str | None = Field(repr=False)
    refresh_expires_at: int | None
    scope: str


async def post_form(config: MCPOAuth2Config, url: str, data: dict[str, str]) -> dict:
    secret = config.client_secret
    async with AsyncOAuth2Client(
        client_id=config.client_id,
        client_secret=secret.get_secret_value() if secret else None,
        token_endpoint_auth_method=config.token_auth_method,
        headers={"Accept": "application/json"},
        timeout=15,
    ) as client:
        try:
            response = await client.post(url, data=data, auth=client.client_auth(config.token_auth_method))
            if response.status_code == 429 or response.status_code >= 500:
                raise OAuthError("temporary_failure")
            body = response.json()
        except httpx2.RequestError:
            raise OAuthError("temporary_failure") from None
        except ValueError:
            raise OAuthError("invalid_response") from None
    if not isinstance(body, dict):
        raise OAuthError("invalid_response")
    if isinstance(body.get("error"), str):
        raise OAuthError(body["error"])
    if not response.is_success:
        raise OAuthError("invalid_response")
    return body


async def request_token(config: MCPOAuth2Config, data: dict[str, str]) -> TokenResponse:
    body = await post_form(config, config.token_url, data)
    try:
        return TokenResponse.model_validate(body)
    except ValidationError:
        raise OAuthError("invalid_response") from None


async def refresh_token(config: MCPOAuth2Config, refresh_token: str) -> TokenResponse:
    return await request_token(config, {"grant_type": "refresh_token", "refresh_token": refresh_token})

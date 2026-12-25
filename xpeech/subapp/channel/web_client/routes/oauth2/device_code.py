from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from time import monotonic
from typing import Self

import httpx
from fastapi import HTTPException, status
from pydantic import BaseModel, Field, field_validator
from yarl import URL

from ......config.settings import OAuth2DeviceCodeConfig
from ...dao import User
from ...models import OAuth2WebConfig
from .common import (
    OAUTH2_REQUEST_ERROR,
    LoadOAuth2User,
    OAuth2LoginAttempt,
    OAuth2LoginError,
    oauth2_payload,
    post_oauth2_form,
)

DEVICE_CODE_GRANT_TYPE = "urn:ietf:params:oauth:grant-type:device_code"
DEVICE_CODE_EXPIRED = "设备授权已过期，请重新发起授权。"


class DeviceAuthorization(BaseModel):
    device_code: str = Field(min_length=1, repr=False)
    user_code: str = Field(min_length=1)
    verification_uri: str
    verification_uri_complete: str | None = None
    expires_in: int = Field(gt=0, strict=True)
    interval: float = Field(default=5, ge=0, strict=True, allow_inf_nan=False)

    @field_validator("verification_uri", "verification_uri_complete")
    @classmethod
    def validate_verification_uri(cls, value: str | None) -> str | None:
        if value is not None:
            url = URL(value)
            if url.scheme != "https" or not url.host or url.user is not None:
                raise ValueError("OAuth2 verification URIs must be absolute HTTPS URLs")
        return value


@dataclass(kw_only=True)
class DeviceLoginAttempt(OAuth2LoginAttempt):
    device_code: str = field(repr=False)
    interval: float
    next_poll_at: float
    polling: bool = False

    @classmethod
    async def start(
        cls, oauth2: OAuth2WebConfig, flow: OAuth2DeviceCodeConfig, *, channel: str, poll_token_hash: str,
    ) -> tuple[Self, dict[str, object]]:
        device_data = {"scope": " ".join(oauth2.scopes)} if oauth2.scopes else {}
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                upstream = await post_oauth2_form(
                    client, oauth2, flow.device_authorization_url, device_data,
                    encode_basic_credentials=True,
                )
                if not 200 <= upstream.status_code < 300:
                    raise ValueError("OAuth2 device authorization request was rejected")
                device = DeviceAuthorization.model_validate(upstream.json())
            expires_at = datetime.now(UTC) + timedelta(seconds=device.expires_in)
        except (httpx.HTTPError, ValueError, OverflowError) as error:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, OAUTH2_REQUEST_ERROR) from error

        interval = max(1, device.interval)
        attempt = cls(
            oauth2=oauth2,
            poll_token_hash=poll_token_hash,
            expires_at=expires_at,
            channel=channel,
            device_code=device.device_code,
            interval=interval,
            next_poll_at=monotonic() + interval,
        )
        login_details = {
            "authorization_url": device.verification_uri_complete or device.verification_uri,
            "verification_uri": device.verification_uri,
            "user_code": device.user_code,
            "expires_in": device.expires_in,
        }
        return attempt, login_details

    async def poll(self, load_oauth2_user: LoadOAuth2User) -> User | None:
        if self.polling or monotonic() < self.next_poll_at:
            return None

        self.polling = True
        try:
            return await self._exchange_token(load_oauth2_user)
        finally:
            self.next_poll_at = monotonic() + self.interval
            self.polling = False

    async def _exchange_token(self, load_oauth2_user: LoadOAuth2User) -> User | None:
        oauth2 = self.oauth2
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                try:
                    token_response = await post_oauth2_form(
                        client, oauth2, oauth2.token_url,
                        {"grant_type": DEVICE_CODE_GRANT_TYPE, "device_code": self.device_code},
                        encode_basic_credentials=True,
                    )
                except httpx.TimeoutException:
                    self.interval *= 2
                    return None

                token_payload = oauth2_payload(token_response)
                match token_payload.get("error"):
                    case "authorization_pending":
                        return None
                    case "slow_down":
                        self.interval += 5
                        return None
                    case "access_denied":
                        raise OAuth2LoginError("设备授权已被拒绝。")
                    case "expired_token":
                        raise OAuth2LoginError(DEVICE_CODE_EXPIRED)
                    case None if 200 <= token_response.status_code < 300:
                        return await load_oauth2_user(client, oauth2, token_payload)
                    case _:
                        raise ValueError("OAuth2 device token request was rejected")
        except OAuth2LoginError as error:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(error)) from error
        except (httpx.HTTPError, TypeError, ValueError) as error:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, OAUTH2_REQUEST_ERROR) from error

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from ....config.settings import OAuth2ProviderKey, RedisConfig

from .dao import User

USER_ID_PATTERN = r"^[\w@+-][\w.@+-]*$"
INJECT_PROMPT_STATE_MAX_LENGTH = 128
INJECT_PROMPT_STATE_MIN_LENGTH = 16
INJECT_PROMPT_STATE_PATTERN = r"^[A-Za-z0-9._~-]+$"
INJECT_PROMPT_KEY_PREFIX = "xpeech:inject_prompt:"
INJECT_PROMPT_EXPIRES_IN = 60


@dataclass(frozen=True)
class OAuth2WebConfig:
    provider_name: str
    client_id: str
    client_secret: str
    authorization_url: str
    token_url: str
    userinfo_url: str
    redirect_uri: str | None
    scopes: tuple[str, ...]
    user_id_claim: str
    use_pkce: bool
    token_auth_method: str
    extra_authorization_params: dict[str, str]
    username_claim: str | None = None
    username_source: Literal["oauth2", "extra_user_info"] = "oauth2"
    display_type: str = "qrcode"


@dataclass(frozen=True)
class WebConfig:
    backend_url: str
    static_dir: Path
    system_name: str
    session_history_path: Path | None = None
    max_history_days: int = 30
    cookie_name: str = "xpeech_session"
    oauth2: dict[str, OAuth2WebConfig] = field(default_factory=dict)
    redis: RedisConfig = field(default_factory=RedisConfig)
    fallback_username: str | None = None
    copyright_text: str = ""


class LoginBody(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1, max_length=256)
    channel: str | None = None


class PasswordChangeBody(BaseModel):
    new_password: str = Field(min_length=8, max_length=256)


class InjectPromptCreateBody(BaseModel):
    user_prefix: str = Field(min_length=1)

    @field_validator("user_prefix")
    @classmethod
    def validate_user_prefix(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("user_prefix cannot be blank")
        return value


class OAuth2CreateBody(BaseModel):
    provider_key: OAuth2ProviderKey
    channel: str | None = None
    state: str | None = Field(
        default=None,
        min_length=INJECT_PROMPT_STATE_MIN_LENGTH,
        max_length=INJECT_PROMPT_STATE_MAX_LENGTH,
        pattern=INJECT_PROMPT_STATE_PATTERN,
    )


class OAuth2PollBody(BaseModel):
    login_id: str = Field(min_length=1, max_length=128)
    poll_token: str = Field(min_length=1, max_length=256)


class UserBody(BaseModel):
    user_id: str = Field(
        min_length=1,
        max_length=128,
        pattern=USER_ID_PATTERN,
    )
    username: str = Field(min_length=1, max_length=64, pattern=r"^[\w.@+-]+$")
    password: str = Field(min_length=8, max_length=256)
    is_admin: bool = False


class UserUpdateBody(BaseModel):
    username: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=r"^[\w.@+-]+$",
    )
    user_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=USER_ID_PATTERN,
    )
    password: str | None = Field(default=None, min_length=8, max_length=256)
    is_admin: bool | None = None
    is_active: bool | None = None


def public_user(user: User) -> dict[str, object]:
    return {
        "id": user.id,
        "user_id": user.user_id,
        "username": user.username,
        "is_admin": user.is_admin,
        "is_active": user.is_active,
        "created_at": user.created_at.isoformat(),
        "channel": user.channel,
    }

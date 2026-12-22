import json
import re
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

import jq
from loguru import logger
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

from ..agent.prompt.consolidation import SUMMARY_TOKENS
from ..exceptions import PathProtectionError
from ..provider.schema import LLMParameters
from ..utils.command_template import CommandTemplateError, execute_command_template
from ..utils.file_io import ensure_path
from ..utils.filter_expr import validate_filter_source
from ..utils.ids import validate_user_id
from ..utils.redis_state import redis_alru_cache

conf_toml_path = "conf.toml"  # Configuration TOML file path


def _resolve_config_path(path: Path) -> Path:
    return path.expanduser().resolve()


ConfigPath = Annotated[Path, AfterValidator(_resolve_config_path)]


class PathConfig(BaseModel):
    """Path configuration settings."""

    session_path: ConfigPath
    session_history_path: ConfigPath
    workspace_base_path: ConfigPath
    sandbox_home_path: ConfigPath
    cache_path: ConfigPath
    log_path: ConfigPath
    session_record_yaml_path: ConfigPath = Field(
        default=Path("data/session/record"), validate_default=True,
    )

    def resolve_user_workspace(self, user_id: str) -> Path:
        """Create a missing workspace or validate the existing directory."""
        workspace = self.workspace_base_path.resolve() / validate_user_id(user_id)
        if workspace.is_symlink() or workspace.resolve() != workspace:
            raise PathProtectionError("User workspace must not redirect to another directory")
        if not workspace.exists():
            return ensure_path(workspace)
        if not workspace.is_dir():
            raise PathProtectionError("User workspace must be a directory")
        return workspace


class DatabaseConfig(BaseModel):
    """PostgreSQL connection shared by all application services."""

    host: str = Field(default="postgres", min_length=1)
    port: int = Field(default=5432, ge=1, le=65535)
    name: str = Field(default="xpeech", min_length=1)
    username: str = Field(default="xpeech", min_length=1)
    password: SecretStr = SecretStr("")
    sslmode: Literal["disable", "allow", "prefer", "require", "verify-ca", "verify-full"] = "prefer"
    connect_timeout: int = Field(default=10, ge=1)
    pool_size: int = Field(default=5, ge=1)
    max_overflow: int = Field(default=5, ge=0)


class RedisConfig(BaseModel):
    """Redis connection and credentials loaded from conf.toml."""

    host: str = Field(default="redis", min_length=1)
    port: int = Field(default=6379, ge=1, le=65535)
    db: int = Field(default=0, ge=0)
    username: str | None = "xpeech"
    password: SecretStr = SecretStr("")
    ssl: bool = False
    timeout: float = Field(default=10.0, gt=0, allow_inf_nan=False)


class Mem0Config(BaseModel):
    """Semantic memory service and embedding provider settings."""

    model_config = ConfigDict(str_strip_whitespace=True)

    api_base: str = "http://mem0:8092"
    search_timeout: float = Field(default=3.0, gt=0, allow_inf_nan=False)
    write_timeout: float = Field(default=20.0, gt=0, allow_inf_nan=False)
    llm_model: str | None = Field(default=None, min_length=1)
    embedding_model: str = Field(default="text-embedding-3-small", min_length=1)
    embedding_dimensions: int = Field(default=1536, ge=1, le=2000)
    embedding_api_base: str | None = None
    embedding_api_key: SecretStr | None = None

    @field_validator("api_base", "embedding_api_base")
    @classmethod
    def validate_api_base(cls, value: str | None) -> str | None:
        if value is None:
            return None
        url = urlsplit(value)
        if url.scheme not in {"http", "https"} or not url.hostname or url.query or url.fragment:
            raise ValueError("Mem0 API addresses must be HTTP(S) URLs without a query or fragment")
        return value.rstrip("/")

    @model_validator(mode="after")
    def validate_embedding_credentials(self) -> "Mem0Config":
        if self.embedding_api_base is not None and self.embedding_api_key is None:
            raise ValueError("embedding_api_base requires an explicit embedding_api_key")
        return self


class BrowserPreviewConfig(BaseModel):
    """Browser preview URL and file storage settings."""

    browser_preview_base_url: str = "http://127.0.0.1:7878/browser_preview"
    browser_preview_path: ConfigPath = Field(default=Path("data/browser_preview"), validate_default=True)

    @field_validator("browser_preview_base_url")
    @classmethod
    def validate_browser_preview_base_url(cls, value: str) -> str:
        value = value.rstrip("/")
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("browser_preview_base_url must be an absolute HTTP(S) URL")
        if parsed.query or parsed.fragment:
            raise ValueError("browser_preview_base_url cannot contain a query or fragment")
        if not parsed.path or parsed.path == "/":
            raise ValueError("browser_preview_base_url must contain a route path")
        return value

    @property
    def route_path(self) -> str:
        return urlsplit(self.browser_preview_base_url).path.rstrip("/")


class ShellConfig(BaseModel):
    """Shell sandbox lifecycle settings."""

    sandbox_idle_timeout_seconds: float = Field(default=600.0, gt=0, allow_inf_nan=False)


def normalize_mcp_server_name(name: str) -> str:
    name = name.replace("_", "-").strip("-")
    if not re.fullmatch(r"[A-Za-z0-9-]{1,32}", name):
        raise ValueError("MCP server name must contain 1-32 ASCII letters, digits or '-' after normalization")
    return name


class ToolConfig(BaseModel):
    """Tool safety configuration settings."""

    model_config = ConfigDict(validate_by_name=True)

    max_result_chars: int = Field(default=10_000, ge=1_000)
    max_tool_timeout: float = Field(default=300.0, gt=0)
    browser_preview: BrowserPreviewConfig = Field(default_factory=BrowserPreviewConfig)
    shell: ShellConfig = Field(default_factory=ShellConfig)
    mcp_servers: dict[str, "MCPServerSettings"] = Field(default_factory=dict, validation_alias="mcpServers")

    @field_validator("mcp_servers")
    @classmethod
    def validate_mcp_server_names(cls, servers: dict[str, "MCPServerSettings"]) -> dict[str, "MCPServerSettings"]:
        seen: dict[str, str] = {}
        for name in servers:
            normalized = normalize_mcp_server_name(name)
            if normalized in seen:
                raise ValueError(f"MCP server names {seen[normalized]!r} and {name!r} both normalize to {normalized!r}")
            seen[normalized] = name
        return servers


class MCPServerSettings(BaseModel):
    """MCP server configuration."""

    model_config = ConfigDict(extra="forbid")

    description: str = Field(default="", description="服务用途，供模型在连接完成前判断是否需要等待")
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] | None = Field(default=None, description="stdio MCP 环境变量；PATH 和 HOME 由沙盒管理，不允许配置")
    url: str | None = None
    transport: Literal["stdio", "sse", "streamable-http"] | None = None
    command_authorization_token_template: str | None = None
    user_scoped: bool = Field(default=False, description="按用户隔离远程 MCP 连接；stdio 或配置 command_authorization_token_template 时强制隔离")
    headers: dict[str, str] | None = None
    verify_tls: bool = True
    enabled_tools: list[str] = Field(default_factory=lambda: ["*"])
    defer_loading: bool = Field(default=False, description="通过 activate_defer_mcp_tools 按需向模型披露工具定义")
    execution_request_tools: list[str] = Field(default_factory=list)
    execution_request_tool_prompts: dict[str, str] = Field(
        default_factory=dict, description="需要执行确认的工具名或通配模式到模型判断提示词的映射",
    )
    tool_timeout: float = 30.0
    connect_timeout: float = Field(default=30.0, gt=0)
    filter: str | None = Field(default=None, description="资源过滤表达式；省略表示公共 MCP")

    @field_validator("filter")
    @classmethod
    def validate_filter(cls, value: str | None) -> str | None:
        return validate_filter_source(value)

    @model_validator(mode="after")
    def validate_stdio_env(self) -> "MCPServerSettings":
        if self.env is not None:
            if not self.command or self.transport not in (None, "stdio"):
                raise ValueError("MCP env is only supported for stdio servers")
            for name in ("PATH", "HOME"):
                if name in self.env:
                    raise ValueError(f"MCP env cannot configure {name}; it is managed by the sandbox")
        return self


class TokenizerConfig(BaseModel):
    """vLLM render service configuration."""

    model_config = ConfigDict(extra="forbid")

    api_base: str = "http://vllm-tokenizer:8000"
    model: str = Field(default="Qwen/Qwen3.8-27B", min_length=1)
    timeout: float = Field(default=120.0, gt=0, allow_inf_nan=False)

    @field_validator("api_base")
    @classmethod
    def validate_api_base(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("tokenizer api_base must be an absolute HTTP(S) URL")
        if parsed.query or parsed.fragment:
            raise ValueError("tokenizer api_base cannot contain a query or fragment")
        return value

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("tokenizer model cannot be empty")
        return value


class LLMConfig(BaseModel):
    """LLM provider configuration settings."""

    model_config = ConfigDict(extra="forbid")

    api_key: str = Field(exclude=True, repr=False)

    api_base: str
    default_model: str
    tokenizer: TokenizerConfig = Field(default_factory=TokenizerConfig)
    parameters: LLMParameters
    system_name: str = ""
    system_identity_prompt: str = ""
    custom_system_prompt: str = ""
    support_image: bool = False
    support_video: bool = False
    support_json_output: bool = False
    parallel: int = Field(default=4, ge=1)
    max_history_days: int = Field(default=30, ge=1)

    @field_validator("parameters")
    @classmethod
    def validate_parameters(cls, value: LLMParameters) -> LLMParameters:
        if value.max_tokens <= SUMMARY_TOKENS:
            raise ValueError(f"max_tokens must be greater than the summary budget ({SUMMARY_TOKENS})")
        return value

    @field_validator("api_key")
    @classmethod
    def validate_api_key(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("LLM api_key cannot be empty")
        if "," in value:
            raise ValueError("LLM api_key must contain a single key; key rotation is no longer supported")
        return value


class WebExtraChannelConfig(BaseModel):
    """A custom channel available through the web login page."""

    model_config = ConfigDict(extra="forbid")

    channel: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
    system_name: str = Field(min_length=1, pattern=r"\S")
    recommended_questions: list[str] = Field(default_factory=list)
    organization_filter: list[Annotated[str, Field(min_length=1, pattern=r"\S")]] = Field(default_factory=list)


class JWTChannelConfig(BaseModel):
    """A JWT channel identified by its name (the JWT header kid)."""

    model_config = ConfigDict(extra="forbid")

    secret_key: str = Field(min_length=32, repr=False)
    system_identity_prompt: str = ""
    custom_system_prompt: str = ""
    allow_extra_channels: list[WebExtraChannelConfig] = Field(default_factory=list)


class JWTConfig(BaseModel):
    """Separate signing keys for internal services and each channel."""

    secret_key: str = Field(min_length=32, repr=False)
    channels: dict[str, JWTChannelConfig] = Field(default_factory=dict)
    algorithm: Literal["HS256", "HS384", "HS512"] = "HS256"
    access_token_expire_seconds: int = Field(default=60, ge=1, le=60)

    @model_validator(mode="after")
    def validate_distinct_secrets(self) -> "JWTConfig":
        names = set(self.channels)
        reserved_names = {"internal"}
        invalid_names: list[str] = []
        for name in names:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,63}", name) or name in reserved_names:
                invalid_names.append(name)
        if invalid_names:
            raise ValueError(
                "JWT channel names must be 1-64 characters using letters, numbers, '.', '_', ':', '-' "
                "and cannot use reserved names: " + ", ".join(sorted(invalid_names))
            )

        all_secrets = [
            self.secret_key,
            *(channel.secret_key for channel in self.channels.values()),
        ]
        if len(set(all_secrets)) != len(all_secrets):
            raise ValueError("JWT internal and channel keys must use distinct values")
        for name, channel in self.channels.items():
            if name != "web_client" and channel.allow_extra_channels:
                raise ValueError("allow_extra_channels can only be configured on jwt.channels.web_client")
            extra_names = [extra.channel for extra in channel.allow_extra_channels]
            if len(extra_names) != len(set(extra_names)):
                raise ValueError("allow_extra_channels contains duplicate channels")
            for extra_name in extra_names:
                if extra_name in {"web_client", "feishu", "internal"} or extra_name not in names:
                    raise ValueError("allow_extra_channels must reference configured custom JWT channels")
        return self


class FeishuConfig(BaseModel):
    """Feishu channel configuration settings."""

    app_id: str
    app_secret: str
    output_mode: Literal["detailed", "brief"] = "detailed"


class LoggingConfig(BaseModel):
    """Runtime log file settings."""

    retention_days: int = Field(default=7, ge=1)
    max_file_size_mb: int = Field(default=10, ge=1)


class ClaimExtractionError(ValueError):
    """A jq claim query is invalid or does not resolve to one string."""


def extract_string_claim(payload: object, expression: str) -> str:
    """Extract one string from JSON using a configured jq expression."""
    try:
        outputs = jq.compile(expression).input_value(payload).all()
    except ValueError as error:
        raise ClaimExtractionError(f"claim jq 表达式无效: {expression}") from error
    if len(outputs) != 1 or not isinstance(outputs[0], str):
        raise ClaimExtractionError(f"claim jq 表达式未解析到唯一的字符串: {expression}")
    return outputs[0]


OAuth2ProviderKey = Annotated[str, Field(min_length=1)]


class OAuth2Config(BaseModel):
    """Optional OAuth2 authorization-code login settings for the web client."""

    enabled: bool = False
    provider_name: str = Field(default="OAuth2", min_length=1, max_length=32)
    display_type: Literal["qrcode", "link"] = "qrcode"
    client_id: str = ""
    client_secret: str = Field(default="", repr=False)
    authorization_url: str = ""
    token_url: str = ""
    userinfo_url: str = ""
    redirect_uri: str | None = None
    scopes: list[str] = Field(default_factory=lambda: ["openid", "profile"])
    user_id_claim: str = Field(default=".sub", min_length=1)
    username_claim: str | None = Field(default=None, min_length=1)
    username_source: Literal["oauth2", "extra_user_info"] = "oauth2"
    use_pkce: bool = True
    token_auth_method: Literal["client_secret_post", "client_secret_basic"] = (
        "client_secret_post"
    )
    extra_authorization_params: dict[str, str] = Field(default_factory=dict)

    @field_validator("user_id_claim", "username_claim")
    @classmethod
    def validate_jq_expressions(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            jq.compile(value)
        except ValueError as error:
            raise ValueError(f"不是有效的 jq 表达式 {value!r}: {error}") from error
        return value

    @field_validator("provider_name")
    @classmethod
    def validate_provider_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("OAuth2 provider_name cannot be empty")
        return value

    @field_validator(
        "authorization_url",
        "token_url",
        "userinfo_url",
        "redirect_uri",
    )
    @classmethod
    def validate_http_url(cls, value: str | None) -> str | None:
        if not value:
            return value
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("OAuth2 endpoints must be absolute HTTP(S) URLs")
        return value

    @model_validator(mode="after")
    def validate_settings(self) -> "OAuth2Config":
        if self.username_source == "oauth2" and self.username_claim is None:
            raise ValueError("OAuth2 username_source='oauth2' requires username_claim")
        if self.enabled:
            required = {
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "authorization_url": self.authorization_url,
                "token_url": self.token_url,
                "userinfo_url": self.userinfo_url,
            }
            missing = [name for name, value in required.items() if not value]
            if missing:
                raise ValueError(
                    f"enabled OAuth2 login requires: {', '.join(missing)}"
                )
        return self


class WebClientConfig(BaseModel):
    """Web client display, storage, and login settings."""

    session_history_path: ConfigPath = Field(
        default=Path("data/web_client/session_history"),
        validate_default=True,
    )
    max_history_days: int = Field(default=30, ge=1)
    cookie_name: str = Field(
        default="xpeech_session",
        min_length=1,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    oauth2: dict[OAuth2ProviderKey, OAuth2Config] = Field(default_factory=dict)
    fallback_username: str | None = None
    copyright_text: Annotated[str, AfterValidator(str.strip)] = ""

    @field_validator("fallback_username")
    @classmethod
    def validate_fallback_username(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("web_client.fallback_username cannot be empty")
        return value


class ExtraUserInfoConfig(BaseModel):
    """Query shared user information and extract global claims with jq."""

    model_config = ConfigDict(extra="forbid")

    command_extra_user_info_template: str | None = None
    user_organization_claim: str | None = Field(default=None, min_length=1)
    username_claim: str | None = Field(default=None, min_length=1)
    session_metadata_claims: dict[str, str] = Field(default_factory=dict)
    timeout: float = Field(default=10.0, gt=0, allow_inf_nan=False)

    @field_validator("command_extra_user_info_template")
    @classmethod
    def validate_command_template(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("extra_user_info.command_extra_user_info_template cannot be empty")
        return value

    @field_validator("user_organization_claim", "username_claim")
    @classmethod
    def validate_claim(cls, value: str | None) -> str | None:
        return OAuth2Config.validate_jq_expressions(value)

    @field_validator("session_metadata_claims")
    @classmethod
    def validate_session_metadata_claims(cls, value: dict[str, str]) -> dict[str, str]:
        for claim in value.values():
            OAuth2Config.validate_jq_expressions(claim)
        return value

    @model_validator(mode="after")
    def validate_claim_command(self) -> "ExtraUserInfoConfig":
        if self.command_extra_user_info_template is None and (
            self.user_organization_claim or self.username_claim or self.session_metadata_claims
        ):
            raise ValueError("global claims require extra_user_info.command_extra_user_info_template")
        return self

    @redis_alru_cache(ttl=3600, scope=lambda config: config.model_dump(mode="json"), cache_none=False)
    async def _query_user_info(self, user_id: str) -> tuple[object] | None:
        if self.command_extra_user_info_template is None:
            raise ValueError("extra_user_info.command_extra_user_info_template is not configured")
        try:
            result = await execute_command_template(
                self.command_extra_user_info_template,
                {"user_id": user_id},
                operation="extra_user_info.command_extra_user_info_template",
                timeout=self.timeout,
                required_variables=("user_id",),
            )
        except CommandTemplateError as error:
            if error.reason != "failed":
                raise
            logger.warning("Extra user info lookup failed user_id={!r}: {}", user_id, error)
            return None
        payload = json.loads(result)
        logger.info(
            "Extra user info lookup succeeded user_id={!r} result={}",
            user_id,
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        )
        return (payload,)

    async def _resolve_claim(self, user_id: str, claim: str) -> str | None:
        result = await self._query_user_info(user_id)
        if result is None:
            return None
        (payload,) = result
        return extract_string_claim(payload, claim)

    async def resolve_user_organization(self, user_id: str) -> str | None:
        if self.user_organization_claim is None:
            return None
        try:
            value = await self._resolve_claim(user_id, self.user_organization_claim)
            return (value or "").strip() or None
        except (CommandTemplateError, ValueError):
            logger.warning("Extra user info organization lookup failed")
            return None

    async def resolve_sender_name(self, user_id: str) -> str | None:
        if self.username_claim is None:
            return None
        value = await self._resolve_claim(user_id, self.username_claim)
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("Extra user info claim must resolve to one non-empty string")
        return value

    async def resolve_session_metadata(self, user_id: str) -> dict[str, str]:
        metadata: dict[str, str] = {}
        for name, claim in self.session_metadata_claims.items():
            value = await self._resolve_claim(user_id, claim)
            if value is None:
                return {}
            metadata[name] = value
        return metadata

    async def merge_session_metadata(self, user_id: str, metadata: dict[str, str | int]) -> None:
        claims = await self.resolve_session_metadata(user_id)
        for name in self.session_metadata_claims.keys() - claims.keys():
            metadata.pop(name, None)
        metadata.update(claims)


class Settings(BaseSettings):
    """Application configuration loaded only from conf.toml."""

    path: PathConfig
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    redis: RedisConfig = Field(default_factory=RedisConfig)
    mem0: Mem0Config = Field(default_factory=Mem0Config)
    tool: ToolConfig = ToolConfig()
    llm: LLMConfig
    feishu: FeishuConfig
    logging: LoggingConfig = LoggingConfig()
    jwt: JWTConfig
    extra_user_info: ExtraUserInfoConfig = Field(default_factory=ExtraUserInfoConfig)
    web_client: WebClientConfig = Field(default_factory=WebClientConfig)

    @model_validator(mode="after")
    def validate_username_source(self) -> "Settings":
        if self.extra_user_info.username_claim is None and any(
            oauth.enabled and oauth.username_source == "extra_user_info"
            for oauth in self.web_client.oauth2.values()
        ):
            raise ValueError("OAuth2 username_source='extra_user_info' requires extra_user_info.username_claim")
        return self

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            TomlConfigSettingsSource(
                settings_cls,
                toml_file=conf_toml_path,
            ),
        )

    model_config = SettingsConfigDict(
        extra="ignore",
    )


settings = Settings()
ensure_path(settings.path.session_path)
ensure_path(settings.path.session_history_path)
ensure_path(settings.path.session_record_yaml_path)
ensure_path(settings.path.workspace_base_path)
ensure_path(settings.path.cache_path)
ensure_path(settings.path.log_path)
ensure_path(settings.tool.browser_preview.browser_preview_path)

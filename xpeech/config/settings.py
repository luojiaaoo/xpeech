import re
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal
from urllib.parse import urlsplit

import jq
from loguru import logger
from pydantic import (
    AfterValidator,
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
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

from ..exceptions import PathProtectionError
from ..provider.schema import LLMParameters
from ..utils.command_template import CommandTemplateError, execute_command_template
from ..utils.file_io import ensure_path
from ..utils.filter_expr import validate_filter_source
from ..utils.ids import validate_user_id
from ..utils.security.network import https_url

conf_toml_path = "conf.toml"  # Configuration TOML file path


def _resolve_config_path(path: Path) -> Path:
    return path.expanduser().resolve()


ConfigPath = Annotated[Path, AfterValidator(_resolve_config_path)]


class _RoundRobinApiKeySelector:
    """Select LLM API keys in round-robin order within this server process."""

    def __init__(self) -> None:
        self._index = 0
        self._lock = Lock()

    def next(self, api_keys: list[str]) -> str:
        if len(api_keys) == 1:
            return api_keys[0]

        with self._lock:
            api_key = api_keys[self._index % len(api_keys)]
            self._index += 1
            return api_key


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


class MCPConfig(BaseModel):
    """MCP 授权码回调配置。"""

    model_config = ConfigDict(extra="forbid")

    token_manager_callback_url: AnyHttpUrl
    token_manager_callback_public: bool = False

    @field_validator("token_manager_callback_url")
    @classmethod
    def validate_token_manager_callback_url(cls, url: AnyHttpUrl) -> AnyHttpUrl:
        if url.username is not None or url.path in (None, "/") or url.query is not None or url.fragment is not None:
            raise ValueError("MCP callback URL must include a path and omit credentials, query and fragment")
        return url


class ToolConfig(BaseModel):
    """Tool safety configuration settings."""

    model_config = ConfigDict(extra="forbid")

    max_result_chars: int = Field(default=10_000, ge=1_000)
    max_tool_timeout: float = Field(default=300.0, gt=0)
    browser_preview: BrowserPreviewConfig = Field(default_factory=BrowserPreviewConfig)
    shell: ShellConfig = Field(default_factory=ShellConfig)
    mcp: MCPConfig
    mcp_servers: dict[str, "MCPServerSettings"] = Field(default_factory=dict)

    @field_validator("mcp_servers")
    @classmethod
    def validate_mcp_server_names(cls, servers: dict[str, "MCPServerSettings"]) -> dict[str, "MCPServerSettings"]:
        """保留配置原名，同时检查工具名使用的规范化名称是否冲突。"""
        seen: dict[str, str] = {}
        for name in servers:
            normalized = normalize_mcp_server_name(name)
            if normalized in seen:
                raise ValueError(f"MCP server names {seen[normalized]!r} and {name!r} both normalize to {normalized!r}")
            seen[normalized] = name
        return servers


MCPTransport = Literal["stdio", "sse", "streamable-http"]


class MCPServerSettings(BaseModel):
    """MCP 服务的连接、授权和工具注册设置。"""

    model_config = ConfigDict(extra="forbid")

    description: str = Field(default="", description="服务用途，供模型在连接完成前判断是否需要等待")
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] | None = Field(default=None, description="stdio MCP 环境变量；PATH 和 HOME 由沙盒管理，不允许配置")
    url: str | None = None
    transport: MCPTransport
    command_authorization_token_template: str | None = None
    oauth2: "MCPOAuth2Config | None" = None
    user_scoped: bool = Field(default=False, description="按用户隔离远程 MCP 连接；stdio、OAuth2 或令牌命令强制隔离")
    headers: dict[str, str] | None = None
    verify_tls: bool = Field(default=True, validation_alias="verify_tls")
    enabled_tools: list[str] = Field(default_factory=lambda: ["*"], validation_alias="enabled_tools")
    defer_loading: bool = Field(default=False, description="通过 tool_search 查询工具定义，通过 tool_call 调用")
    execution_request_tools: list[str] = Field(default_factory=list)
    tool_timeout: float = Field(default=30.0, validation_alias="tool_timeout")
    connect_timeout: float = Field(default=30.0, gt=0, validation_alias="connect_timeout")
    filter: str | None = Field(default=None, description="资源过滤表达式；省略表示公共 MCP")

    @field_validator("filter")
    @classmethod
    def validate_filter(cls, value: str | None) -> str | None:
        return validate_filter_source(value)

    @model_validator(mode="after")
    def validate_transport_settings(self) -> "MCPServerSettings":
        """检查传输方式与认证配置，为显式启用 OAuth2 的服务启用用户隔离。"""
        if self.oauth2 is not None:
            if self.command is not None or self.transport == "stdio" or not self.url:
                raise ValueError("MCP oauth2 requires a remote HTTP server and cannot use stdio")
            if self.command_authorization_token_template is not None:
                raise ValueError("MCP oauth2 cannot be combined with command_authorization_token_template")
            if self.headers is not None:
                raise ValueError("MCP oauth2 cannot be combined with headers")

            if not self.verify_tls:
                raise ValueError("MCP OAuth2 requires TLS certificate verification")
            https_url(self.url)
            self.user_scoped = True
        if self.transport == "stdio":
            if not self.command or self.url is not None:
                raise ValueError("MCP stdio requires command and cannot use url")
        elif not self.url or self.command is not None:
            raise ValueError("MCP sse and streamable-http require url and cannot use command")
        if self.env is not None:
            if self.transport != "stdio":
                raise ValueError("MCP env is only supported for stdio servers")
            for name in ("PATH", "HOME"):
                if name in self.env:
                    raise ValueError(f"MCP env cannot configure {name}; it is managed by the sandbox")
        return self


class LLMConfig(BaseModel):
    """LLM provider configuration settings."""

    model_config = ConfigDict(extra="forbid")

    _api_key_selector: _RoundRobinApiKeySelector = PrivateAttr(default_factory=_RoundRobinApiKeySelector)
    _api_keys: list[str] = PrivateAttr(default_factory=list)
    api_key_config: str = Field(validation_alias="api_key", exclude=True, repr=False)

    api_base: str
    default_model: str
    parameters: LLMParameters
    tools_python_package: str
    default_tools: list[str]
    system_name: str = ""
    system_identity_prompt: str = ""
    custom_system_prompt: str = ""
    support_image: bool = False
    support_video: bool = False
    support_json_output: bool = False
    parallel: int = Field(default=4)
    summary_tokens: int = Field(default=8192, gt=0)
    max_iterations: int = Field(default=40, ge=1)
    max_history_days: int = Field(default=30, ge=1)

    @field_validator("api_key_config")
    @classmethod
    def validate_api_key(cls, value: str) -> str:
        api_keys = [key.strip() for key in value.split(",") if key.strip()]
        if not api_keys:
            raise ValueError("LLM api_key cannot be empty")
        return value.strip()

    def model_post_init(self, __context: object) -> None:
        self._api_keys = [key.strip() for key in self.api_key_config.split(",") if key.strip()]

    @property
    def api_key(self) -> str:
        """Return the next API key for an LLM request."""

        return self._api_key_selector.next(self._api_keys)

JWT_CHANNEL_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$"


class WebExtraChannelConfig(BaseModel):
    """A custom channel available through the web login page."""

    model_config = ConfigDict(extra="forbid")

    channel: str = Field(pattern=JWT_CHANNEL_NAME_PATTERN)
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
            if not re.fullmatch(JWT_CHANNEL_NAME_PATTERN, name) or name in reserved_names:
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


OAuth2ProviderKey = Annotated[str, Field(min_length=1)]
OAuth2DisplayType = Literal["link", "qrcode"]


def _validate_oauth2_endpoint(value: str) -> str:
    if value:
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("OAuth2 endpoints must be absolute HTTP(S) URLs")
    return value


OAuth2Endpoint = Annotated[str, AfterValidator(_validate_oauth2_endpoint)]


class OAuth2AuthorizationCodeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    authorization_url: OAuth2Endpoint = ""
    redirect_uri: OAuth2Endpoint | None = None
    use_pkce: bool = True
    extra_authorization_params: dict[str, str] = Field(default_factory=dict)


class OAuth2DeviceCodeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    device_authorization_url: OAuth2Endpoint = ""


class MCPOAuth2Config(BaseModel):
    """显式配置的客户端凭据和权限范围优先于动态注册和自动发现。"""

    model_config = ConfigDict(extra="forbid")

    client_id: str | None = Field(default=None, min_length=1)
    client_secret: SecretStr | None = None
    scopes: list[str] | None = None

    @model_validator(mode="after")
    def validate_client_settings(self) -> "MCPOAuth2Config":
        """客户端 ID、密钥和权限可独立覆盖自动发现的值。"""
        if self.client_id is not None and not self.client_id.strip():
            raise ValueError("MCP OAuth2 client_id cannot be blank")
        if self.client_secret is not None and not self.client_secret.get_secret_value().strip():
            raise ValueError("MCP OAuth2 client_secret cannot be blank")
        if any(not scope or any(char.isspace() for char in scope) for scope in self.scopes or []):
            raise ValueError("MCP OAuth2 scopes must be nonempty individual values")
        return self


OAuth2FlowConfig = OAuth2AuthorizationCodeConfig | OAuth2DeviceCodeConfig


class OAuth2Config(BaseModel):
    """OAuth2 login settings for a web client provider."""

    model_config = ConfigDict(extra="forbid")

    provider_name: str = Field(default="OAuth2", min_length=1, max_length=32)
    client_id: str = ""
    client_secret: str = Field(default="", repr=False)
    token_url: OAuth2Endpoint = ""
    userinfo_url: OAuth2Endpoint = ""
    scopes: list[str] = Field(default_factory=lambda: ["openid", "profile"])
    user_id_claim: str = Field(default=".sub", min_length=1)
    username_claim: str = Field(default=".name", min_length=1)
    userinfo_filter: str | None = Field(default=None, min_length=1)
    auto_create_users: bool = False
    token_auth_method: Literal["client_secret_post", "client_secret_basic", "none"] = (
        "client_secret_post"
    )
    authorization_code: OAuth2AuthorizationCodeConfig | None = None
    device_code: OAuth2DeviceCodeConfig | None = None
    display_type: OAuth2DisplayType = Field(
        default_factory=lambda fields: "qrcode" if fields["device_code"] is not None else "link",
    )

    @field_validator("user_id_claim", "username_claim", "userinfo_filter")
    @classmethod
    def validate_jq_expressions(cls, value: str | None) -> str | None:
        if value is None:
            return value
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

    @model_validator(mode="after")
    def validate_settings(self) -> "OAuth2Config":
        if (self.authorization_code is None) == (self.device_code is None):
            raise ValueError("Configure exactly one OAuth2 subtable: authorization_code or device_code")
        if self.authorization_code is not None and self.token_auth_method == "none":
            raise ValueError("OAuth2 authorization_code requires client authentication")
        self._validate_provider()
        return self

    @property
    def flow(self) -> OAuth2FlowConfig:
        if self.authorization_code is not None:
            return self.authorization_code
        assert self.device_code is not None
        return self.device_code

    def _validate_provider(self) -> None:
        required = {"client_id": self.client_id, "token_url": self.token_url, "userinfo_url": self.userinfo_url}
        if self.token_auth_method != "none":
            required["client_secret"] = self.client_secret
        flow = self.flow
        if isinstance(flow, OAuth2AuthorizationCodeConfig):
            required["authorization_code.authorization_url"] = flow.authorization_url
        else:
            required["device_code.device_authorization_url"] = flow.device_authorization_url
        missing = [name for name, value in required.items() if not value.strip()]
        if missing:
            raise ValueError(f"OAuth2 login requires: {', '.join(missing)}")
        if isinstance(flow, OAuth2DeviceCodeConfig):
            for name in ("device_code.device_authorization_url", "token_url", "userinfo_url"):
                if urlsplit(required[name]).scheme != "https":
                    raise ValueError(f"OAuth2 device_code requires HTTPS for {name}")


class InjectPromptConfig(BaseModel):
    """Resolve a one-shot user-message prefix by invoking a configured command."""

    enabled: bool = False
    command_template: str = ""

    @model_validator(mode="after")
    def validate_enabled_settings(self) -> "InjectPromptConfig":
        self.command_template = self.command_template.strip()
        if self.enabled and not self.command_template:
            raise ValueError("enabled inject_prompt requires command_template")
        if (
            self.enabled
            and "${state}" not in self.command_template
            and "$state" not in self.command_template
        ):
            raise ValueError(
                "inject_prompt.command_template requires ${state} or $state"
            )
        return self


class WebClientConfig(BaseModel):
    """Web client storage settings."""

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
    inject_prompt: InjectPromptConfig = Field(default_factory=InjectPromptConfig)


class OrganizationConfig(BaseModel):
    """查询用户所属组织，用于技能、MCP 服务筛选和 Web 通道权限校验。"""

    model_config = ConfigDict(extra="forbid")

    command_template: str | None = None
    timeout: float = Field(default=10.0, gt=0, allow_inf_nan=False)

    @field_validator("command_template")
    @classmethod
    def validate_command_template(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("organization.command_template cannot be empty")
        return value

    async def resolve_user_organization(self, user_id: str) -> str | None:
        """通过服务端命令查询用户组织；查询失败返回 None，对应 org() 不匹配任何前缀。"""
        if self.command_template is None:
            return None
        try:
            organization = await execute_command_template(
                self.command_template,
                {"user_id": user_id},
                operation="organization.command_template",
                timeout=self.timeout,
                required_variables=("user_id",),
            )
        except CommandTemplateError as exc:
            logger.warning("Organization lookup failed: {}", exc)
            return None
        return organization or None


class Settings(BaseSettings):
    """Application configuration loaded only from conf.toml."""

    path: PathConfig
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    tool: ToolConfig
    llm: LLMConfig
    feishu: FeishuConfig
    logging: LoggingConfig = LoggingConfig()
    jwt: JWTConfig
    organization: OrganizationConfig = Field(default_factory=OrganizationConfig)
    web_client: WebClientConfig = Field(default_factory=WebClientConfig)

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

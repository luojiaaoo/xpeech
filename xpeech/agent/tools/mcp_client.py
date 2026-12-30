"""MCP client integration for xpeech tools.

Default MCP servers are configured in ``conf.toml``:

    [tool.mcp_servers.filesystem]
    transport = "stdio"
    command = "npx"
    args = ["-y", "@modelcontextprotocol/server-filesystem", "."]
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import platform
import re
import shutil
import time
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import AsyncExitStack, suppress
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from fnmatch import fnmatchcase
from functools import partial
from pathlib import Path
from time import monotonic
from typing import Any
from uuid import uuid4
from weakref import WeakValueDictionary

import httpx
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, create_model

from ...config.settings import MCPServerSettings, MCPTransport, ToolConfig, normalize_mcp_server_name, settings
from ...utils.command_template import execute_command_template
from ...utils.filter_expr import FilterContext, filter_allows_access, parse_filter
from ...utils.jwt_auth import MCP_TOKEN_MANAGER_AUDIENCE, InternalUserToken, create_token
from ...utils.security.sandbox.isolation import SANDBOX_EXECUTABLES, build_sandbox_command
from ..server.context import get_request_id
from ..skills.skill import SkillsLoader
from .wrappers import ExecutionConfirmationParam, register_tool

_TRANSIENT_EXC_NAMES: frozenset[str] = frozenset(
    (
        "ClosedResourceError",
        "BrokenResourceError",
        "EndOfStream",
        "BrokenPipeError",
        "ConnectionResetError",
        "ConnectionRefusedError",
        "ConnectionAbortedError",
        "ConnectionError",
    )
)
_INVALID_NAME_CHARS = re.compile(r"[^a-zA-Z0-9_-]")
_MAX_TOOL_NAME_LENGTH = 64
_HASH_LENGTH = 12
MCP_CONNECTION_TTL_SECONDS = 20 * 60
MCP_CONNECT_TIMEOUT_SECONDS = 30
MCP_AUTHORIZATION_TOKEN_TIMEOUT_SECONDS = 10
MCPConnectionScope = tuple[str | None, Path]
# None identifies shared connections; user-scoped connections also include their workspace.
MCP_CONNECTIONS: dict[MCPConnectionScope, dict[tuple[Any, ...], MCPServerRegistration]] = {}
# A running agent may still hold tool functions after the transport expires.
# Keep them discoverable for reuse and explicit shutdown without retaining the agent.
_IDLE_REGISTRATIONS: WeakValueDictionary[
    tuple[MCPConnectionScope, tuple[Any, ...]], MCPServerRegistration
] = WeakValueDictionary()

_SESSION_EXPIRY_HANDLES: dict[MCPConnectionScope, asyncio.TimerHandle] = {}
_MCP_CONNECTIONS_LOCK: asyncio.Lock | None = None

_USER_ID_PLACEHOLDER_RE = re.compile(r"\$(?:\{user_id\}|user_id(?![a-zA-Z0-9_]))")
_AUTHORIZATION_TOKEN_PLACEHOLDER_RE = re.compile(
    r"\$(?:\{authorization_token\}|authorization_token(?![a-zA-Z0-9_]))"
)


class _MCPRegistrationRetiredError(RuntimeError):
    pass


class MCPToolError(RuntimeError):
    """MCP 调用失败，供统一执行器记录失败状态。"""


class MCPAuthorizationRequired(MCPToolError):
    """The user needs to authorize this server before it can connect."""


class MCPTokenResponseError(ValueError):
    """令牌服务响应异常，仅保留 HTTP 状态码，避免记录响应中的凭据。"""

    def __init__(self, status_code: int):
        self.status_code = status_code
        super().__init__(f"Invalid MCP token response (HTTP {status_code})")


def mcp_token_client(user_id: str) -> httpx.AsyncClient:
    """使用部署提供的令牌服务地址，为当前用户签发内部 JWT。"""
    from ..server.server import app

    token = create_token(InternalUserToken(user_id, MCP_TOKEN_MANAGER_AUDIENCE))
    return httpx.AsyncClient(
        base_url=app.state.token_manager_url,
        timeout=35,
        trust_env=False,
        headers={"Authorization": f"Bearer {token}"},
    )


async def resolve_mcp_token(
    client: httpx.AsyncClient, name: str, *, start_authorization: bool,
) -> dict[str, Any]:
    """获取令牌或待授权信息。只有主动执行授权命令时才请求生成链接。"""
    request_id = get_request_id() or str(uuid4())
    started = monotonic()
    if start_authorization:
        logger.info("MCP authorization started for {} request_id={} manager={}", name, request_id, client.base_url.host)
    try:
        response = await client.post(
            "/v1/token/resolve", json={"mcp_name": name, "start_authorization": start_authorization},
            headers={"X-Request-ID": request_id},
        )
    except httpx.HTTPError as error:
        logger.warning(
            "MCP token request failed for {} request_id={} elapsed_ms={} error={}",
            name, request_id, round((monotonic() - started) * 1000), type(error).__name__,
        )
        raise
    if start_authorization or response.status_code not in (200, 428):
        logger.info(
            "MCP token response for {} request_id={} HTTP {} elapsed_ms={}",
            name, request_id, response.status_code, round((monotonic() - started) * 1000),
        )
    if response.status_code not in (200, 428):
        raise MCPTokenResponseError(response.status_code)
    try:
        body = response.json()
    except ValueError:
        raise MCPTokenResponseError(response.status_code) from None
    if not isinstance(body, dict):
        raise MCPTokenResponseError(response.status_code)
    if response.status_code == 428:
        detail = body.get("detail")
        if isinstance(detail, dict) and detail.get("type") == "authorization_required":
            return detail
        raise MCPTokenResponseError(response.status_code)
    if not isinstance(body.get("access_token"), str) or not body["access_token"]:
        raise MCPTokenResponseError(response.status_code)
    return body


def _mcp_tool_name(server_name: str, tool_name: str) -> str:
    """预处理服务名后，按 DSH 的 publicToolName 规则生成注册名。"""
    server_name = normalize_mcp_server_name(server_name)
    name = f"mcp__{server_name}__{tool_name}"
    # DSH 的 JavaScript 正则按 UTF-16 码元替换，补充平面字符占两个码元。
    normalized = _INVALID_NAME_CHARS.sub(lambda m: "__" if ord(m[0]) > 0xFFFF else "_", name)
    if normalized == name and len(name) <= _MAX_TOOL_NAME_LENGTH:
        return name

    identity = f"{server_name}\0{tool_name}".encode()
    digest = hashlib.sha256(identity).hexdigest()[:_HASH_LENGTH]
    return f"{normalized[:_MAX_TOOL_NAME_LENGTH - _HASH_LENGTH - 1]}_{digest}"


def iter_visible_mcp_servers(config: ToolConfig, context: FilterContext) -> Iterator[tuple[str, MCPServerSettings]]:
    for server_name, server_config in config.mcp_servers.items():
        if filter_allows_access(server_config.filter, context):
            yield server_name, server_config


def _is_transient(exc: BaseException) -> bool:
    return type(exc).__name__ in _TRANSIENT_EXC_NAMES


def _is_session_terminated(exc: BaseException) -> bool:
    if _is_transient(exc):
        return True
    messages = [str(exc)]
    error = getattr(exc, "error", None)
    if error is not None:
        messages.append(str(getattr(error, "message", "")))
    return any(
        marker in message.lower()
        for marker in ("session terminated", "connection closed")
        for message in messages
    )


def _mcp_connections_lock() -> asyncio.Lock:
    global _MCP_CONNECTIONS_LOCK
    if _MCP_CONNECTIONS_LOCK is None:
        _MCP_CONNECTIONS_LOCK = asyncio.Lock()
    return _MCP_CONNECTIONS_LOCK


async def _resolve_http_headers(
    headers: Mapping[str, str] | None,
    command_authorization_token_template: str | None,
    user_id: str | None,
) -> dict[str, str]:
    def replace_placeholder(
        value: str,
        pattern: re.Pattern[str],
        replacement: str,
    ) -> str:
        return pattern.sub(lambda _match: replacement, value)

    async def resolve_authorization_token(command_template: str, current_user_id: str) -> str:
        token = await execute_command_template(
            command_template,
            {"user_id": current_user_id},
            operation="MCP command_authorization_token_template",
            timeout=MCP_AUTHORIZATION_TOKEN_TIMEOUT_SECONDS,
        )
        if not token:
            raise RuntimeError("MCP authorization token command returned an empty token")
        return token

    resolved = dict(headers or {})
    if user_id is None and any(
        _USER_ID_PLACEHOLDER_RE.search(value) for value in resolved.values()
    ):
        raise ValueError("MCP header user_id placeholders require a user-scoped registration")
    if user_id is not None:
        resolved = {
            name: replace_placeholder(value, _USER_ID_PLACEHOLDER_RE, user_id)
            for name, value in resolved.items()
        }

    has_authorization_token_placeholder = any(
        _AUTHORIZATION_TOKEN_PLACEHOLDER_RE.search(value) for value in resolved.values()
    )
    if has_authorization_token_placeholder:
        if command_authorization_token_template is None:
            raise ValueError(
                "MCP header authorization_token placeholders require command_authorization_token_template"
            )
        if user_id is None:
            raise ValueError(
                "MCP command_authorization_token_template requires a user-scoped registration"
            )
        authorization_token = await resolve_authorization_token(
            command_authorization_token_template,
            user_id,
        )
        resolved = {
            name: replace_placeholder(
                value,
                _AUTHORIZATION_TOKEN_PLACEHOLDER_RE,
                authorization_token,
            )
            for name, value in resolved.items()
        }
    return resolved


def _extract_nullable_branch(options: Any) -> tuple[dict[str, Any], bool] | None:
    if not isinstance(options, list):
        return None

    non_null: list[dict[str, Any]] = []
    saw_null = False
    for option in options:
        if not isinstance(option, dict):
            return None
        if option.get("type") == "null":
            saw_null = True
            continue
        non_null.append(option)

    if saw_null and len(non_null) == 1:
        return non_null[0], True
    return None


def _normalize_schema_for_openai(schema: Any) -> dict[str, Any]:
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}

    normalized = dict(schema)
    raw_type = normalized.get("type")
    if isinstance(raw_type, list):
        non_null = [item for item in raw_type if item != "null"]
        if "null" in raw_type and len(non_null) == 1:
            normalized["type"] = non_null[0]
            normalized["nullable"] = True

    for key in ("oneOf", "anyOf"):
        nullable_branch = _extract_nullable_branch(normalized.get(key))
        if nullable_branch is not None:
            branch, _ = nullable_branch
            merged = {k: v for k, v in normalized.items() if k != key}
            merged.update(branch)
            normalized = merged
            normalized["nullable"] = True
            break

    if "properties" in normalized and isinstance(normalized["properties"], dict):
        normalized["properties"] = {
            name: _normalize_schema_for_openai(prop) if isinstance(prop, dict) else prop
            for name, prop in normalized["properties"].items()
        }

    if "items" in normalized and isinstance(normalized["items"], dict):
        normalized["items"] = _normalize_schema_for_openai(normalized["items"])

    if normalized.get("type") != "object":
        return normalized

    normalized.setdefault("properties", {})
    normalized.setdefault("required", [])
    return normalized


def _schema_to_model(tool_name: str, schema: dict[str, Any]) -> type[BaseModel]:
    """Create a permissive pydantic model used only for loop argument binding."""
    properties = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    required = set(schema.get("required") or [])
    fields: dict[str, tuple[Any, Any]] = {}

    for name, prop_schema in properties.items():
        if not isinstance(name, str) or not name.isidentifier():
            continue
        description = prop_schema.get("description") if isinstance(prop_schema, dict) else None
        default = ... if name in required else None
        fields[name] = (Any, Field(default, description=description))

    model_name = re.sub(r"[^a-zA-Z0-9_]", "_", tool_name).title().replace("_", "")
    if not model_name or not re.match(r"^[a-zA-Z_]", model_name):
        model_name = f"MCP{model_name}"

    return create_model(
        f"{model_name}Args",
        __config__=ConfigDict(extra="allow"),
        **fields,
    )


def _iter_tools(list_tools_result: Any) -> list[Any]:
    tools = getattr(list_tools_result, "tools", None)
    if isinstance(tools, list):
        return tools

    found: list[Any] = []
    try:
        for item in list_tools_result:
            if isinstance(item, tuple) and len(item) == 2 and item[0] == "tools":
                found.extend(item[1])
    except TypeError:
        pass
    return found


def _get_attr_or_key(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _content_block_to_message(block: Any) -> dict[str, Any] | None:
    block_type = _get_attr_or_key(block, "type")
    if block_type == "text":
        text = _get_attr_or_key(block, "text", "")
        return {"type": "text", "text": str(text)}
    if block_type == "image":
        data = _get_attr_or_key(block, "data")
        mime = _get_attr_or_key(block, "mimeType") or _get_attr_or_key(block, "mime_type") or "image/png"
        if data:
            return {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{data}"},
                "_meta": "The MCP tool returned this image.",
            }
    return None


def _render_mcp_result(result: Any) -> str | list[dict[str, Any]]:
    content = _get_attr_or_key(result, "content", None)
    structured = _get_attr_or_key(result, "structuredContent", None)
    if structured is None:
        structured = _get_attr_or_key(result, "structured_content", None)
    is_error = bool(_get_attr_or_key(result, "isError", False) or _get_attr_or_key(result, "is_error", False))

    messages: list[dict[str, Any]] = []
    if isinstance(content, list):
        for block in content:
            message = _content_block_to_message(block)
            if message is not None:
                messages.append(message)
            else:
                messages.append({"type": "text", "text": json.dumps(block, ensure_ascii=False, default=str)})
    elif content is not None:
        messages.append({"type": "text", "text": str(content)})

    if structured is not None:
        messages.append(
            {
                "type": "text",
                "text": "Structured content:\n" + json.dumps(structured, ensure_ascii=False, default=str),
            }
        )

    if not messages:
        messages.append({"type": "text", "text": "(MCP tool returned no content)"})

    if is_error:
        messages.insert(0, {"type": "text", "text": "(MCP tool returned an error)"})
        raise MCPToolError("\n".join(message["text"] for message in messages if message["type"] == "text"))

    if all(message["type"] == "text" for message in messages):
        return "\n".join(message["text"] for message in messages)
    return messages


@dataclass(frozen=True)
class MCPServerConfig:
    server_name: str
    workspace: Path
    skills_loader: SkillsLoader
    transport: MCPTransport
    command: str | None = None
    args: tuple[str, ...] = ()
    env: Mapping[str, str] | None = None
    url: str | None = None
    command_authorization_token_template: str | None = None
    oauth2: bool = False
    user_scoped: bool = False
    headers: Mapping[str, str] | None = None
    verify_tls: bool = True
    enabled_tools: tuple[str, ...] = ("*",)
    tool_timeout: float = 30.0
    connect_timeout: float = MCP_CONNECT_TIMEOUT_SECONDS
    filter: str | None = None
    description: str = ""

    def __post_init__(self) -> None:
        normalize_mcp_server_name(self.server_name)
        if not self.command and not self.url:
            raise ValueError("MCP server must define either command or url")
        if self.command and self.url:
            raise ValueError("MCP server cannot define both command and url")
        if self.transport not in {"stdio", "sse", "streamable-http"}:
            raise ValueError(f"Unsupported MCP transport: {self.transport}")
        if self.command and self.transport != "stdio":
            raise ValueError("An MCP command requires the stdio transport")
        if self.url and self.transport == "stdio":
            raise ValueError("An MCP URL requires the sse or streamable-http transport")
        if self.env is not None:
            if not self.command or self.transport != "stdio":
                raise ValueError("MCP env is only supported for stdio servers")
            for name in ("PATH", "HOME"):
                if name in self.env:
                    raise ValueError(f"MCP env cannot configure {name}; it is managed by the sandbox")
        if self.command_authorization_token_template is not None and not self.url:
            raise ValueError("MCP command_authorization_token_template requires a remote URL")
        if self.command_authorization_token_template is not None and not self.command_authorization_token_template.strip():
            raise ValueError("MCP command_authorization_token_template cannot be empty")
        if self.oauth2:
            if self.transport == "stdio" or not self.url:
                raise ValueError("MCP OAuth2 requires a remote server")
            if self.command_authorization_token_template is not None or self.headers is not None:
                raise ValueError("MCP OAuth2 cannot be combined with a token command or headers")
        if self.filter is not None:
            parse_filter(self.filter)


@dataclass
class MCPToolBinding:
    schema: dict[str, Any]
    func: Callable[[BaseModel], Any]


@dataclass
class MCPServerRegistration:
    config: MCPServerConfig
    user_id: str | None = None
    defer_loading: bool = False
    _session: Any | None = dataclass_field(default=None, init=False, repr=False)
    _server_purpose: str = dataclass_field(default="", init=False, repr=False)
    _bindings: list[MCPToolBinding] | None = dataclass_field(default=None, init=False, repr=False)
    _lock: asyncio.Lock = dataclass_field(default_factory=asyncio.Lock, init=False, repr=False)
    _owner_task: asyncio.Task[None] | None = dataclass_field(default=None, init=False, repr=False)
    _close_event: asyncio.Event | None = dataclass_field(default=None, init=False, repr=False)
    _discovery_task: asyncio.Task[list[MCPToolBinding]] | None = dataclass_field(
        default=None, init=False, repr=False
    )
    _last_error: str | None = dataclass_field(default=None, init=False, repr=False)
    _authorization_required: bool = dataclass_field(default=False, init=False, repr=False)
    _token_expires_at: int | None = dataclass_field(default=None, init=False, repr=False)
    _retired: bool = dataclass_field(default=False, init=False, repr=False)
    _has_bound_tools: bool = dataclass_field(default=False, init=False, repr=False)
    _sandbox_fingerprint: str | None = dataclass_field(default=None, init=False, repr=False)
    _active_calls: int = dataclass_field(default=0, init=False, repr=False)
    _drained: asyncio.Condition = dataclass_field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._drained = asyncio.Condition(self._lock)

    @property
    def connection_scope(self) -> MCPConnectionScope:
        return self.user_id, self.config.workspace

    @property
    def tools_ready(self) -> bool:
        return not self._retired and self._session is not None and self._bindings is not None

    @property
    def _token_expired(self) -> bool:
        return self._token_expires_at is not None and self._token_expires_at <= time.time()

    @property
    def _idle(self) -> bool:
        return self._has_bound_tools and _IDLE_REGISTRATIONS.get(
            (self.connection_scope, _persistent_registration_key(self))
        ) is self

    def retire(self) -> None:
        """Prevent stale agent references from reopening an evicted registration."""
        self._retired = True
        self._bindings = None

    def start_tool_discovery(self) -> asyncio.Task[list[MCPToolBinding]]:
        """Start shared background discovery without waiting for the server."""
        task = self._discovery_task
        if not self._retired and task is not None and not task.cancelled():
            if not task.done():
                return task
            if self.tools_ready and not self.config.command and not self._token_expired:
                return task
        if self._session is None:
            self._bindings = None

        async def discover() -> list[MCPToolBinding]:
            return [
                MCPToolBinding(schema=schema, func=func)
                async for schema, func, _ in collect_mcp_tool(self)
            ]

        self._discovery_task = asyncio.create_task(
            discover(), name=f"mcp-{self.config.server_name}-discovery"
        )
        return self._discovery_task

    def get_status(self) -> dict[str, Any]:
        """Read connection/discovery state without performing MCP I/O."""
        task = self._discovery_task
        if self._retired:
            status = "disconnected"
        elif (task is not None and not task.done()) or (
            self._session is None and self._close_event is not None and not self._close_event.is_set()
        ):
            status = "connecting"
        elif self.tools_ready:
            status = "ready"
        elif self._session is not None:
            status = "connected"
        elif self._authorization_required:
            status = "authorization_required"
        elif self._last_error is not None:
            status = "unavailable"
        elif self._idle:
            status = "idle"
        else:
            status = "disconnected"
        tools = [binding.func.__name__ for binding in self._bindings or []] if status == "ready" else []
        return {
            "description": (self._server_purpose if self._session is not None else "") or self.config.description,
            "status": status,
            "transport": self.config.transport,
            "tool_count": len(tools),
            "tools": tools,
            "error": self._last_error,
        }

    def _mark_unavailable(self, exc: BaseException) -> None:
        self._bindings = None
        # Exception messages can contain credentials or authorization headers.
        self._authorization_required = isinstance(exc, MCPAuthorizationRequired)
        self._last_error = None if self._authorization_required else type(exc).__name__

    async def _get_tool_bindings(self) -> list[MCPToolBinding]:
        async with self._lock:
            if self._retired:
                return []
            try:
                await self._ensure_session_locked()
                if self._bindings is not None:
                    return self._bindings
                self._bindings = await self._discover_tool_bindings()
                self._last_error = None
                await _refresh_session_expiry(self)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._mark_unavailable(exc)
                # anyio may report transport shutdown as a BaseExceptionGroup.
                # Cleanup must not replace the original connection failure.
                try:
                    await self._close_connection()
                except BaseException as cleanup_exc:
                    logger.debug(
                        "MCP server '{}' cleanup after connection failure: {}",
                        self.config.server_name,
                        cleanup_exc,
                    )
                raise

            return self._bindings

    async def call_tool(self, tool_name: str, arguments: Mapping[str, Any]) -> str | list[dict[str, Any]]:
        try:
            async with self._lock:
                await self._ensure_session_locked()
                session = self._session
                if session is None or self._retired:
                    raise MCPToolError("MCP server is temporarily unavailable")
                # Reserve this session under the lifecycle lock so a rebuild
                # cannot close it between validation and the actual tool call.
                self._active_calls += 1
        except MCPAuthorizationRequired:
            raise
        except _MCPRegistrationRetiredError:
            raise MCPToolError("MCP server is temporarily unavailable") from None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "MCP server '{}' failed to reconnect ({})",
                self.config.server_name,
                type(exc).__name__,
            )
            raise MCPToolError("MCP server is temporarily unavailable") from None

        try:
            result = await asyncio.wait_for(
                session.call_tool(tool_name, arguments=dict(arguments)),
                timeout=self.config.tool_timeout,
            )
            await _refresh_session_expiry(self)
            return _render_mcp_result(result)
        except MCPToolError:
            raise
        except TimeoutError:
            logger.warning(
                "MCP tool '{}.{}' timed out after {}s",
                self.config.server_name,
                tool_name,
                self.config.tool_timeout,
            )
            raise TimeoutError(f"MCP tool call timed out after {self.config.tool_timeout}s") from None
        except asyncio.CancelledError:
            task = asyncio.current_task()
            if task is not None and task.cancelling() > 0:
                raise
            logger.warning(
                "MCP tool '{}.{}' was cancelled by the server or MCP SDK",
                self.config.server_name,
                tool_name,
            )
            raise MCPToolError("MCP tool call was cancelled") from None
        except Exception as exc:
            if _is_session_terminated(exc):
                logger.warning(
                    "MCP server '{}' session ended ({}); the next request can reconnect",
                    self.config.server_name,
                    type(exc).__name__,
                )
                async with self._lock:
                    if self._session is session:
                        self._mark_unavailable(exc)
                        await self._close_connection()
                raise MCPToolError("MCP server is temporarily unavailable") from None
            logger.exception(
                "MCP tool '{}.{}' failed: {}: {}",
                self.config.server_name,
                tool_name,
                type(exc).__name__,
                exc,
            )
            raise MCPToolError(f"MCP tool call failed: {type(exc).__name__}") from None
        finally:
            async with self._lock:
                self._active_calls -= 1
                self._drained.notify_all()

    async def aclose(self) -> None:
        discovery_task = self._discovery_task
        if discovery_task is not None and discovery_task is not asyncio.current_task():
            if not discovery_task.done():
                discovery_task.cancel()
                await asyncio.gather(discovery_task, return_exceptions=True)
        await self._close_connection()

    def _request_close(self) -> None:
        """Detach the session immediately, retaining the owner until cleanup finishes."""
        self._session = None
        self._token_expires_at = None
        self._sandbox_fingerprint = None
        if self._close_event is not None:
            self._close_event.set()

    async def _close_connection(self) -> None:
        """Close transport state without cancelling a new conversation's discovery."""
        self._request_close()
        owner_task = self._owner_task
        self._owner_task = None
        self._close_event = None
        if owner_task is not None and owner_task is not asyncio.current_task():
            await owner_task

    async def _ensure_session(self) -> None:
        async with self._lock:
            await self._ensure_session_locked()

    async def _ensure_session_locked(self) -> None:
        """Validate sandbox configuration and refresh the connection under the lock."""
        if self._retired:
            raise _MCPRegistrationRetiredError("MCP registration has been retired")
        if self._session is None and self._has_bound_tools:
            async with _mcp_connections_lock():
                if self._idle:
                    _activate_registration_locked(self, _persistent_registration_key(self))
        if self.config.command and self._sandbox_fingerprint is not None:
            sandbox = await build_sandbox_command(
                [self.config.command, *self.config.args], self.config.workspace,
                network_isolation=False, skills_loader=self.config.skills_loader,
            )
            sandbox_fingerprint = sandbox.fingerprint
            # Concurrent calls with unchanged configuration keep sharing the
            # connection. Configuration changes wait for existing calls.
            while (
                self._session is not None
                and self._sandbox_fingerprint is not None
                and self._sandbox_fingerprint != sandbox_fingerprint
                and self._active_calls
            ):
                await self._drained.wait()
            if self._retired:
                raise _MCPRegistrationRetiredError("MCP registration has been retired")
            if self._sandbox_fingerprint is not None and self._sandbox_fingerprint != sandbox_fingerprint:
                await self._close_connection()
        if self._token_expired:
            await self._drained.wait_for(lambda: not self._active_calls or not self._token_expired)
            if self._token_expired:
                await self._close_connection()
        if self._session is None:
            try:
                await self._connect()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._mark_unavailable(exc)
                with suppress(BaseException):
                    await self._close_connection()
                raise

    async def _connect(self) -> None:
        await self._close_connection()
        if self._retired:
            raise _MCPRegistrationRetiredError("MCP registration has been retired")
        # A replacement session may expose different tools and schemas.
        self._bindings = None
        loop = asyncio.get_running_loop()
        ready: asyncio.Future[None] = loop.create_future()
        close_event = asyncio.Event()
        owner_task = asyncio.create_task(
            self._run_connection(ready, close_event),
            name=f"mcp-{self.config.server_name}-connection",
        )
        self._owner_task = owner_task
        self._close_event = close_event
        try:
            await asyncio.wait_for(ready, timeout=self.config.connect_timeout)
            if self._retired:
                raise _MCPRegistrationRetiredError("MCP registration has been retired")
            self._authorization_required = False
            self._last_error = None
            await _refresh_session_expiry(self)
        except BaseException:
            close_event.set()
            owner_task.cancel()
            with suppress(BaseException):
                await owner_task
            if self._owner_task is owner_task:
                self._owner_task = None
                self._close_event = None
            raise

    async def _run_connection(
        self,
        ready: asyncio.Future[None],
        close_event: asyncio.Event,
    ) -> None:
        cfg = self.config
        workspace = cfg.workspace.resolve()
        session = None
        sandbox_fingerprint = None
        rejected = False
        credential: str | None = None

        async def check_authorization(response: httpx.Response) -> None:
            """上报被拒绝的令牌和缺少的权限，让后续连接刷新凭据或提示用户授权。"""
            nonlocal rejected
            scope = ""
            if response.status_code == 403 and cfg.oauth2:
                from mcp.client.auth.utils import extract_field_from_www_auth, extract_scope_from_www_auth

                if extract_field_from_www_auth(response, "error") == "insufficient_scope":
                    scope = (extract_scope_from_www_auth(response) or "")[:4096]
            if response.status_code != 401 and not scope:
                return
            rejected = True
            if credential and self.user_id:
                with suppress(httpx.HTTPError):
                    async with mcp_token_client(self.user_id) as client:
                        await client.post("/v1/token/reject", json={
                            "mcp_name": cfg.server_name, "access_token": credential, "scope": scope,
                        })
            error = MCPAuthorizationRequired("请先发送 /mcp-auth 完成 MCP 授权。")
            if cfg.transport == "sse" and response.request.method == "POST" and not ready.done():
                # SSE SDK 的写入任务会捕获 POST 错误，直接通知等待连接的调用方。
                ready.set_exception(error)
            raise error

        try:
            async with AsyncExitStack() as stack:
                from mcp import ClientSession, StdioServerParameters, types
                from mcp.client.sse import sse_client
                from mcp.client.stdio import stdio_client
                from mcp.client.streamable_http import streamable_http_client

                if cfg.command:
                    if platform.system() != "Linux" or shutil.which("bwrap") is None:
                        raise RuntimeError("Stdio MCP requires Linux with bubblewrap")
                    missing = [name for name in SANDBOX_EXECUTABLES if shutil.which(name) is None]
                    if missing:
                        raise RuntimeError(f"Stdio MCP requires executable(s) on PATH: {', '.join(missing)}")
                    # MCP servers may need host-local services; keep the host
                    # network while retaining filesystem and process isolation.
                    sandbox = await build_sandbox_command(
                        [cfg.command, *cfg.args], workspace, network_isolation=False,
                        skills_loader=cfg.skills_loader,
                    )
                    sandbox_fingerprint = sandbox.fingerprint
                    server_params = StdioServerParameters(
                        command=sandbox.args[0],
                        args=sandbox.args[1:],
                        env=dict(cfg.env) if cfg.env is not None else None,
                        cwd=workspace,
                    )
                    read, write = await stack.enter_async_context(stdio_client(server_params))
                else:
                    headers = await _resolve_http_headers(
                        cfg.headers,
                        cfg.command_authorization_token_template,
                        self.user_id,
                    )
                    if cfg.oauth2:
                        if not self.user_id:
                            raise ValueError("MCP OAuth2 requires a user-scoped registration")
                        try:
                            async with mcp_token_client(self.user_id) as client:
                                result = await resolve_mcp_token(client, cfg.server_name, start_authorization=False)
                        except MCPTokenResponseError as exc:
                            logger.warning("MCP token lookup failed for {} (HTTP {})", cfg.server_name, exc.status_code)
                            result = {}
                        except (httpx.HTTPError, ValueError) as exc:
                            logger.warning("MCP token lookup failed for {} ({})", cfg.server_name, type(exc).__name__)
                            result = {}
                        if "access_token" in result:
                            expires_at = result.get("expires_at")
                            if not isinstance(expires_at, int) or expires_at <= time.time():
                                raise ValueError("Invalid or expired MCP access token")
                            self._token_expires_at = expires_at
                            credential = result["access_token"]
                            headers["Authorization"] = f"Bearer {credential}"
                    oauth_http = {}
                    if cfg.oauth2:
                        oauth_http = {
                            "trust_env": False,
                            "event_hooks": {"response": [check_authorization]},
                        }
                    if cfg.transport == "sse":
                        read, write = await stack.enter_async_context(
                            sse_client(
                                cfg.url,
                                headers=headers or None,
                                timeout=cfg.connect_timeout,
                                httpx_client_factory=partial(
                                    httpx.AsyncClient,
                                    follow_redirects=not cfg.oauth2,
                                    verify=cfg.verify_tls,
                                    **oauth_http,
                                ),
                            )
                        )
                    elif cfg.transport == "streamable-http":
                        http_client = await stack.enter_async_context(
                            httpx.AsyncClient(
                                headers=headers or None,
                                follow_redirects=not cfg.oauth2,
                                verify=cfg.verify_tls,
                                timeout=httpx.Timeout(
                                    cfg.tool_timeout,
                                    connect=cfg.connect_timeout,
                                    read=300.0,
                                ),
                                **oauth_http,
                            )
                        )
                        transport_result = await stack.enter_async_context(
                            streamable_http_client(cfg.url, http_client=http_client)
                        )
                        read, write = transport_result[:2]
                    else:
                        raise ValueError(f"Unsupported MCP transport: {cfg.transport}")

                async def list_roots_callback(_context: Any) -> types.ListRootsResult:
                    return types.ListRootsResult(
                        roots=[types.Root(uri=workspace.as_uri(), name=workspace.name)]
                    )

                session = await stack.enter_async_context(
                    ClientSession(
                        read,
                        write,
                        list_roots_callback=list_roots_callback,
                    )
                )
                initialized = await asyncio.wait_for(session.initialize(), timeout=cfg.tool_timeout)
                server_info = _get_attr_or_key(initialized, "serverInfo")
                description = _get_attr_or_key(server_info, "description")
                instructions = (_get_attr_or_key(initialized, "instructions") or "").strip()
                self._server_purpose = (
                    instructions
                    or (description.strip() if isinstance(description, str) else "")
                    or cfg.description.strip()
                )
                self._session = session
                self._sandbox_fingerprint = sandbox_fingerprint
                logger.info("MCP server '{}' connected", cfg.server_name)
                ready.set_result(None)
                await close_event.wait()
        except BaseException as exc:
            if rejected and not isinstance(exc, asyncio.CancelledError):
                exc = MCPAuthorizationRequired("请先发送 /mcp-auth 完成 MCP 授权。")
            if not ready.done():
                ready.set_exception(exc)
            elif (
                self._owner_task is asyncio.current_task()
                and not close_event.is_set()
                and not isinstance(exc, asyncio.CancelledError)
            ):
                self._mark_unavailable(exc)
                logger.warning("MCP server '{}' connection owner failed ({})", cfg.server_name, type(exc).__name__)
        finally:
            if self._session is session:
                self._session = None
                self._sandbox_fingerprint = None
            if self._owner_task is asyncio.current_task():
                self._owner_task = None
                self._close_event = None

    async def _discover_tool_bindings(self) -> list[MCPToolBinding]:
        tools_result = await asyncio.wait_for(
            self._session.list_tools(),
            timeout=self.config.tool_timeout,
        )
        tool_defs = _iter_tools(tools_result)
        bindings: list[MCPToolBinding] = []
        registered_names: set[str] = set()

        for tool_def in tool_defs:
            original_name = _get_attr_or_key(tool_def, "name")
            if not original_name:
                continue
            if not any(fnmatchcase(str(original_name), pattern) for pattern in self.config.enabled_tools):
                continue
            wrapped_name = _mcp_tool_name(self.config.server_name, str(original_name))
            if wrapped_name in registered_names:
                raise ValueError(f"Duplicate MCP tool name: {wrapped_name}")
            registered_names.add(wrapped_name)

            description = _get_attr_or_key(tool_def, "description") or f"MCP tool {original_name}"
            raw_schema = (
                _get_attr_or_key(tool_def, "inputSchema", None)
                or _get_attr_or_key(tool_def, "input_schema", None)
                or {"type": "object", "properties": {}}
            )
            schema = _normalize_schema_for_openai(raw_schema)
            model_cls = _schema_to_model(wrapped_name, schema)
            tool_func = self._build_tool_func(str(original_name), wrapped_name, str(description), model_cls)
            bindings.append(
                MCPToolBinding(
                    schema={
                        "type": "function",
                        "function": {
                            "name": wrapped_name,
                            "description": str(description),
                            "parameters": schema,
                        },
                    },
                    func=tool_func,
                )
            )

        logger.info(
            "MCP server '{}' discovered {} enabled tools",
            self.config.server_name,
            len(bindings),
        )
        return bindings

    def _build_tool_func(
        self,
        original_name: str,
        wrapped_name: str,
        description: str,
        model_cls: type[BaseModel],
    ) -> Callable[[BaseModel], Any]:
        self._has_bound_tools = True

        async def call_mcp_tool(args: BaseModel) -> str | list[dict[str, Any]]:
            fields_set = getattr(args, "model_fields_set", set())
            arguments = args.model_dump(mode="json", include=fields_set)
            return await self.call_tool(original_name, arguments)

        call_mcp_tool.__name__ = wrapped_name
        call_mcp_tool.mcp_original_name = original_name
        call_mcp_tool.__qualname__ = wrapped_name
        call_mcp_tool.__doc__ = description
        call_mcp_tool.__annotations__ = {"args": model_cls, "return": str | list[dict[str, Any]]}
        call_mcp_tool.__signature__ = inspect.Signature(
            parameters=[
                inspect.Parameter(
                    "args",
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    annotation=model_cls,
                )
            ],
            return_annotation=str | list[dict[str, Any]],
        )
        return call_mcp_tool


def create_mcp_registration(
    *,
    server_name: str,
    workspace: Path,
    skills_loader: SkillsLoader,
    transport: MCPTransport,
    description: str = "",
    command: str | None = None,
    args: Sequence[str] | None = None,
    env: Mapping[str, str] | None = None,
    url: str | None = None,
    command_authorization_token_template: str | None = None,
    oauth2: bool = False,
    user_scoped: bool = False,
    headers: Mapping[str, str] | None = None,
    verify_tls: bool = True,
    enabled_tools: Sequence[str] | None = None,
    tool_timeout: float = 30.0,
    connect_timeout: float | None = None,
    filter: str | None = None,
    defer_loading: bool = False,
) -> MCPServerRegistration:
    """Create an MCP server registration from configuration."""

    return MCPServerRegistration(
        MCPServerConfig(
            server_name=server_name,
            description=description,
            workspace=workspace.resolve(),
            command=command,
            args=tuple(args or ()),
            env=dict(env) if env is not None else None,
            url=url,
            transport=transport,
            command_authorization_token_template=command_authorization_token_template,
            oauth2=oauth2,
            user_scoped=user_scoped or oauth2,
            headers=dict(headers) if headers is not None else None,
            verify_tls=verify_tls,
            enabled_tools=("*",) if enabled_tools is None else tuple(enabled_tools),
            tool_timeout=tool_timeout,
            connect_timeout=(
                MCP_CONNECT_TIMEOUT_SECONDS if connect_timeout is None else connect_timeout
            ),
            filter=filter,
            skills_loader=skills_loader,
        ),
        defer_loading=defer_loading,
    )


def create_mcp_registration_from_config(
    server_name: str,
    config: MCPServerSettings,
    workspace: Path,
    *,
    skills_loader: SkillsLoader,
) -> MCPServerRegistration:
    return create_mcp_registration(
        server_name=server_name,
        description=config.description,
        workspace=workspace,
        command=config.command,
        args=config.args,
        env=config.env,
        url=config.url,
        transport=config.transport,
        command_authorization_token_template=config.command_authorization_token_template,
        oauth2=config.oauth2 is not None,
        user_scoped=config.user_scoped,
        headers=config.headers,
        verify_tls=config.verify_tls,
        enabled_tools=config.enabled_tools,
        tool_timeout=config.tool_timeout,
        connect_timeout=config.connect_timeout,
        filter=config.filter,
        skills_loader=skills_loader,
        defer_loading=config.defer_loading,
    )


def _hashable_mapping(value: Mapping[str, str] | None) -> tuple[tuple[str, str], ...] | None:
    if value is None:
        return None
    return tuple(sorted((str(key), str(item)) for key, item in value.items()))


def _persistent_registration_key(registration: MCPServerRegistration) -> tuple[Any, ...]:
    config = registration.config
    loader = config.skills_loader if config.command else None
    return (
        config.server_name,
        config.description,
        config.workspace,
        config.command,
        config.args,
        _hashable_mapping(config.env),
        config.url,
        config.transport,
        config.command_authorization_token_template,
        config.oauth2,
        config.user_scoped,
        _hashable_mapping(config.headers),
        config.verify_tls,
        config.enabled_tools,
        float(config.tool_timeout),
        float(config.connect_timeout),
        config.filter,
        registration.defer_loading,
        loader.channel if loader is not None else None,
        loader.user_id if loader is not None else None,
        loader.user_organization if loader is not None else None,
    )


async def get_session_mcp_registration_from_config(
    user_id: str,
    server_name: str,
    config: MCPServerSettings,
    workspace: Path,
    *,
    skills_loader: SkillsLoader,
) -> MCPServerRegistration:
    """Always isolate stdio; share remote connections unless authorization/config requires isolation."""
    if not user_id:
        raise ValueError("user_id cannot be empty")
    user_scoped = (
        config.transport == "stdio"
        or config.command_authorization_token_template is not None
        or config.user_scoped
    )
    if not user_scoped:
        # Shared transports and roots must never inherit the first user's workspace.
        server_key = hashlib.sha256(server_name.encode("utf-8")).hexdigest()
        workspace = settings.path.cache_path / "mcp" / f"server__{server_key}"
    registration = create_mcp_registration_from_config(
        server_name, config, workspace=workspace, skills_loader=skills_loader,
    )
    if user_scoped:
        registration.user_id = user_id
    key = _persistent_registration_key(registration)
    async with _mcp_connections_lock():
        cached = MCP_CONNECTIONS.get(registration.connection_scope, {}).get(key)
        if cached is not None:
            return cached
        if not user_scoped:
            registration.config.workspace.mkdir(parents=True, exist_ok=True)
        return _activate_registration_locked(registration, key)


def _activate_registration_locked(
    registration: MCPServerRegistration, key: tuple[Any, ...],
) -> MCPServerRegistration:
    """New runners and existing tool functions share the same session after idle expiry."""
    scope = registration.connection_scope
    registration = _IDLE_REGISTRATIONS.pop((scope, key), registration)
    MCP_CONNECTIONS.setdefault(scope, {})[key] = registration
    _schedule_session_expiry_locked(scope)
    return registration


def _schedule_session_expiry_locked(scope: MCPConnectionScope) -> None:
    if scope in _SESSION_EXPIRY_HANDLES:
        return

    handle: asyncio.TimerHandle

    def expire() -> None:
        asyncio.create_task(
            _expire_session(scope, handle),
            name=f"mcp-expiry-{scope}",
        )

    handle = asyncio.get_running_loop().call_later(MCP_CONNECTION_TTL_SECONDS, expire)
    _SESSION_EXPIRY_HANDLES[scope] = handle


async def _refresh_session_expiry(registration: MCPServerRegistration) -> None:
    """Extend a pooled connection scope's idle lifetime after successful MCP I/O."""
    scope = registration.connection_scope
    async with _mcp_connections_lock():
        registrations = MCP_CONNECTIONS.get(scope, {})
        if registrations.get(_persistent_registration_key(registration)) is not registration:
            return
        expiry_handle = _SESSION_EXPIRY_HANDLES.pop(scope, None)
        if expiry_handle is not None:
            expiry_handle.cancel()
        _schedule_session_expiry_locked(scope)


async def _expire_session(scope: MCPConnectionScope, handle: asyncio.TimerHandle) -> None:
    async with _mcp_connections_lock():
        if _SESSION_EXPIRY_HANDLES.get(scope) is not handle:
            return
        _SESSION_EXPIRY_HANDLES.pop(scope, None)
        registrations = MCP_CONNECTIONS.get(scope, {})
        if any(
            reg._active_calls or reg._lock.locked()
            or (reg._discovery_task is not None and not reg._discovery_task.done())
            for reg in registrations.values()
        ):
            _schedule_session_expiry_locked(scope)
            return

        MCP_CONNECTIONS.pop(scope, None)
        owners = []
        for key, registration in registrations.items():
            if registration._has_bound_tools:
                _IDLE_REGISTRATIONS[scope, key] = registration
            else:
                registration.retire()
            # Detach synchronously before releasing the pool lock. A new call
            # waits for this owner in _connect and must not be closed by expiry.
            registration._bindings = None
            registration._discovery_task = None
            registration._request_close()
            if registration._owner_task is not None:
                owners.append(registration._owner_task)

    logger.info(
        "MCP session '{}' expired after {}s without successful MCP activity",
        scope,
        MCP_CONNECTION_TTL_SECONDS,
    )
    await asyncio.gather(*owners, return_exceptions=True)


async def close_session_mcp_connections(user_id: str, workspace: Path | None = None) -> None:
    """Close one user's connections, optionally limited to a workspace."""
    if workspace is not None:
        workspace = workspace.resolve()
    async with _mcp_connections_lock():
        scopes = [
            scope for scope in MCP_CONNECTIONS
            if scope[0] == user_id and (workspace is None or scope[1] == workspace)
        ]
        registrations = [
            registration
            for scope in scopes
            for registration in MCP_CONNECTIONS.pop(scope).values()
        ]
        for (scope, key), registration in list(_IDLE_REGISTRATIONS.items()):
            if scope[0] == user_id and (workspace is None or scope[1] == workspace):
                del _IDLE_REGISTRATIONS[scope, key]
                registrations.append(registration)
        for registration in registrations:
            registration.retire()
        for scope in scopes:
            expiry_handle = _SESSION_EXPIRY_HANDLES.pop(scope, None)
            if expiry_handle is not None:
                expiry_handle.cancel()
    await asyncio.gather(
        *(registration.aclose() for registration in registrations),
        return_exceptions=True,
    )


async def close_all_mcp_connections() -> None:
    async with _mcp_connections_lock():
        registrations = [
            registration
            for session_connections in MCP_CONNECTIONS.values()
            for registration in session_connections.values()
        ]
        registrations.extend(_IDLE_REGISTRATIONS.values())
        _IDLE_REGISTRATIONS.clear()
        for registration in registrations:
            registration.retire()
        MCP_CONNECTIONS.clear()
        for handle in _SESSION_EXPIRY_HANDLES.values():
            handle.cancel()
        _SESSION_EXPIRY_HANDLES.clear()

    await asyncio.gather(
        *(registration.aclose() for registration in registrations),
        return_exceptions=True,
    )


async def collect_mcp_tool(
    registration: MCPServerRegistration,
) -> AsyncIterator[tuple[dict[str, Any], Callable[[BaseModel], Any], str]]:
    try:
        bindings = await registration._get_tool_bindings()
    except MCPAuthorizationRequired:
        return
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning(
            "MCP server '{}' failed to connect/discover tools ({})",
            registration.config.server_name,
            type(exc).__name__,
        )
        return

    for binding in bindings:
        yield binding.schema, binding.func, binding.func.__name__


def build_mcp_server_status_tool(*, registrations: Mapping[str, MCPServerRegistration]):
    def deferred_or_unready_services():
        for name, registration in registrations.items():
            status = registration.get_status()
            if status["status"] in {"ready", "connected", "idle"} and not registration.defer_loading:
                continue
            purpose = registration.config.description
            if registration.defer_loading:
                purpose = status.get("description", purpose)
            description = purpose.strip() or "未配置用途说明"
            yield normalize_mcp_server_name(name), description, status["status"], registration.defer_loading

    async def list_deferred_or_unready_mcp_servers() -> str:
        """列出当前通道的所有延迟加载服务和未就绪的普通 MCP 服务，返回服务名、用途、状态和是否延迟加载。

        延迟加载的服务即使就绪也会列出。普通服务在 ready、connected 或 idle 时省略。查询只读取本地状态。
        idle 表示连接因空闲已回收，无需等待。延迟工具可用 tool_search 查询定义，用 tool_call 调用，调用时自动重连。
        connecting 表示正在连接或发现工具，请根据服务用途判断是否需要等待。
        connected 表示已连接但尚未重新发现工具，ready 表示已就绪。
        authorization_required 表示当前用户尚未完成 OAuth2 授权，请提示用户发送 /mcp-auth，授权后重新发起请求。
        unavailable 表示上次连接或发现失败，disconnected 表示未连接。
        """
        services = []
        for name, purpose, status, defer in deferred_or_unready_services():
            header = f"## {name}（状态 {status}，延迟加载 {'是' if defer else '否'}）"
            services.append(f"{header}\n{purpose}")
        return "\n\n".join(services) or "当前没有延迟加载或未就绪的 MCP 服务。"

    services = "\n\n".join(
        f"## {name}{'（延迟加载）' if defer else ''}\n{purpose}"
        for name, purpose, _, defer in deferred_or_unready_services()
    )
    if services:
        list_deferred_or_unready_mcp_servers.__doc__ = (
            f"{inspect.cleandoc(list_deferred_or_unready_mcp_servers.__doc__)}\n\n"
            f"延迟加载或未就绪的 MCP 服务及用途\n{services}"
        )
    return list_deferred_or_unready_mcp_servers


def register_mcp_bindings(
    task: asyncio.Task[list[MCPToolBinding]],
    *,
    registration: MCPServerRegistration,
    provider: Any,
    execution_request_tools: list[str],
    execution_request_tool_prompts: Mapping[str, str] | None,
) -> None:
    if not task.done() or task.cancelled():
        return
    bindings = task.result()
    if registration.get_status()["status"] != "ready":
        return

    def confirmation_for(tool_name: str) -> ExecutionConfirmationParam | None:
        """按原始工具名匹配执行确认规则。"""
        if not any(fnmatchcase(tool_name, pattern) for pattern in execution_request_tools):
            return None
        prompt = next(
            (
                prompt for pattern, prompt in (execution_request_tool_prompts or {}).items()
                if fnmatchcase(tool_name, pattern)
            ),
            None,
        )
        return ExecutionConfirmationParam(prompt=prompt)

    # Keep this callback synchronous: chat must see either none or all of this
    # server's tools, with schemas and callables drawn from the same snapshot.
    for binding in bindings:
        register_tool(
            provider,
            binding.func,
            requires_confirmation=confirmation_for(binding.func.mcp_original_name),
            mcp_schema=binding.schema,
            defer_loading=registration.defer_loading,
        )

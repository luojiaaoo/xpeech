"""管理 MCP 授权、令牌刷新和后台轮询。"""

import asyncio
import hmac
import secrets
import time
from dataclasses import dataclass, field
from weakref import WeakValueDictionary

from loguru import logger

from ...config.settings import (
    MCPServerSettings,
    normalize_mcp_server_name,
    settings,
)
from ...utils.security.network import https_url
from .dao import Key, TokenStore
from .oauth import OAuthError, Pending, Token, TokenResponse, authorization_code, common, device_code, discovery

REFRESH_AHEAD = 15 * 60
RETRY_INTERVAL = 60
MIN_LINK_VALIDITY_SECONDS = 60
AUTHORIZATION_ATTEMPT_SECONDS = 300
MCP_OAUTH2_CALLBACK_PREFIX = "/mcp/oauth2/callback/"


@dataclass
class AuthorizationAttempt:
    """等待浏览器回调的一次性授权。"""

    registration: discovery.ClientRegistration
    state: str = field(repr=False)
    authorization_url: str = field(repr=False)
    code_verifier: str | None = field(repr=False)
    expires_at: int

    @property
    def link(self) -> dict[str, str]:
        return {"authorization_url": self.authorization_url}


@dataclass
class DeviceGrant:
    """等待用户确认的设备授权及下一次轮询时间。"""

    registration: discovery.ClientRegistration
    pending: Pending
    next_poll_at: float


class TokenManager:
    """同一服务和用户的授权、刷新和写入串行执行，不同用户可以并发操作。"""

    def __init__(self, store: TokenStore, servers: dict[str, MCPServerSettings]):
        """保存可自动发现的服务配置，建立回调路径到配置原名的映射。"""
        self.store = store
        self.servers = servers
        self.callback_servers = {normalize_mcp_server_name(name): name for name in self.servers}
        self.locks: WeakValueDictionary[Key, asyncio.Lock] = WeakValueDictionary()
        self.changed = asyncio.Event()
        self.attempts: dict[Key, AuthorizationAttempt] = {}
        self.states: dict[str, Key] = {}
        self.device_grants: dict[Key, DeviceGrant] = {}
        self.additional_scopes: dict[Key, list[str]] = {}
        self.confidential_endpoints: dict[str, tuple[str, str]] = {}

    def _lock(self, key: Key) -> asyncio.Lock:
        """复用正在使用的锁。没有请求持有锁时，弱引用允许它被回收。"""
        return self.locks.setdefault(key, asyncio.Lock())

    def _schedule_token(self, key: Key, token: Token, next_action_at: float) -> None:
        """保存令牌和维护时间，唤醒后台任务重新计算等待时间。"""
        self.store.save_token(key, token, next_action_at)
        self.changed.set()

    def _save_token(
        self, key: Key, result: TokenResponse, client: common.TokenClient, scope: str, previous: Token | None = None,
    ) -> Token:
        """计算到期时间并安排下一次刷新。刷新响应省略刷新令牌时沿用旧值。"""
        now = int(time.time())
        refresh_token = result.refresh_token
        refresh_expires_at = None
        if previous:
            refresh_token = refresh_token or previous.refresh_token
            if refresh_token == previous.refresh_token:
                refresh_expires_at = previous.refresh_expires_at
        if refresh_token and result.refresh_token_expires_in:
            refresh_expires_at = now + result.refresh_token_expires_in
        token = Token(
            access_token=result.access_token, expires_at=now + result.expires_in,
            refresh_token=refresh_token, refresh_expires_at=refresh_expires_at,
            scope=result.scope if result.scope is not None else scope,
            resource=client.resource,
            configured_client_id=None if client.dynamic else client.client_id,
            refresh_client=client if refresh_token else None,
        )
        next_action = token.expires_at
        if refresh_token:
            # 短期令牌至少使用半个有效期，避免刚签发就反复刷新。
            next_action -= min(REFRESH_AHEAD, result.expires_in // 2)
            if refresh_expires_at:
                next_action = min(next_action, refresh_expires_at)
        self._schedule_token(key, token, next_action)
        self.additional_scopes.pop(key, None)
        return token

    def _matches_service(self, key: Key, token: Token) -> bool:
        """核对资源地址、客户端和显式权限，避免继续使用配置变更前的令牌。"""
        server = self.servers[key[0]]
        assert server.oauth2 is not None and server.url is not None
        try:
            resource = str(https_url(server.url))
        except ValueError:
            return False
        if token.resource != resource or token.configured_client_id != server.oauth2.client_id:
            return False
        scopes = server.oauth2.scopes
        # 省略 scope 参数时，服务商可能在令牌中返回默认权限。
        return not scopes or set(token.scope.split()) == set(scopes)

    def _discard_pending(self, key: Key) -> None:
        """清除旧授权，包括设备轮询或浏览器回调的一次性 state 索引。"""
        self.device_grants.pop(key, None)
        attempt = self.attempts.pop(key, None)
        if attempt:
            self.states.pop(attempt.state, None)

    async def resolve(
        self, key: Key, *, start_authorization: bool,
    ) -> Token | Pending | AuthorizationAttempt | None:
        """优先返回有效令牌。后台查询缺少令牌时返回 None，主动授权才会生成链接。"""
        async with self._lock(key):
            row = self.store.load_token(key)
            if row is not None:
                token, next_action = row
                if not self._matches_service(key, token):
                    self.store.remove_token(key)
                    token = None
                elif next_action <= time.time():
                    token = await self._refresh(key, token)
                if token is not None:
                    if token.expires_at <= time.time():
                        raise OAuthError("temporary_failure")
                    return token
            if not start_authorization:
                return None
            return await self._start_discovery(key)

    async def _start_discovery(self, key: Key) -> AuthorizationAttempt | Pending:
        """复用待确认链接，或从远端发现授权方式并发起新请求。调用方已持锁。"""
        name = key[0]
        server = self.servers[name]
        config = server.oauth2
        assert config is not None and server.url is not None
        origin = str(settings.tool.mcp.token_manager_url).rstrip("/")
        redirect_uri = f"{origin}{MCP_OAUTH2_CALLBACK_PREFIX}{normalize_mcp_server_name(name)}"
        now = time.time()
        grant = self.device_grants.get(key)
        if grant and grant.pending.expires_at - now > MIN_LINK_VALIDITY_SECONDS:
            logger.info("MCP reusing pending device authorization")
            return grant.pending
        attempt = self.attempts.get(key)
        if attempt and attempt.expires_at - now > MIN_LINK_VALIDITY_SECONDS:
            logger.info("MCP reusing pending browser authorization")
            return attempt
        # 新授权准备好后再替换，避免临时故障使仍有效的链接和轮询失效。
        overrides = [field for field in ("client_id", "client_secret", "scopes") if getattr(config, field) is not None]
        if overrides:
            logger.warning("MCP server '{}' OAuth2 overrides: {}", name, ", ".join(overrides))
        try:
            async with asyncio.timeout(25):
                logger.info("MCP OAuth2 discovery started host={}", https_url(server.url).host)
                provider = await discovery.discover(server.url, scopes=self.additional_scopes.get(key))
                logger.info(
                    "MCP OAuth2 flow={} dynamic_registration={} auth_methods={} scope_count={} callback={}",
                    "device_code" if provider.device_url else "authorization_code",
                    bool(provider.metadata.registration_endpoint), provider.metadata.token_endpoint_auth_methods_supported,
                    len(config.scopes if config.scopes is not None else provider.scopes),
                    None if provider.device_url else redirect_uri,
                )
                registration = await discovery.register(
                    provider, config, None if provider.device_url else redirect_uri,
                )
                logger.info("MCP client ready dynamic={} auth_method={}", registration.dynamic, registration.token_auth_method)
                if config.client_secret:
                    # 本次运行中，配置密钥只发给首次发现的颁发者和令牌端点。
                    endpoint = (registration.issuer, registration.token_url)
                    if self.confidential_endpoints.setdefault(name, endpoint) != endpoint:
                        raise OAuthError("client_issuer_changed")
                if provider.device_url:
                    pending = await device_code.start(registration, config.client_secret)
                    self._discard_pending(key)
                    self._schedule_poll(key, pending, registration)
                    return pending
        except TimeoutError:
            logger.warning("MCP OAuth2 authorization exceeded 25s timeout")
            raise OAuthError("temporary_failure") from None
        methods = provider.metadata.code_challenge_methods_supported or []
        verifier = secrets.token_urlsafe(64) if "S256" in methods else None
        logger.info("MCP generating browser authorization link pkce_s256={}", verifier is not None)
        url, state = authorization_code.authorization_url(
            str(provider.metadata.authorization_endpoint), client_id=registration.client_id,
            redirect_uri=redirect_uri, resource=registration.resource, code_verifier=verifier, scopes=registration.scopes,
        )
        attempt = AuthorizationAttempt(
            registration=registration, state=state, code_verifier=verifier, authorization_url=url,
            expires_at=int(time.time()) + AUTHORIZATION_ATTEMPT_SECONDS,
        )
        self._discard_pending(key)
        self.attempts[key] = attempt
        self.states[state] = key
        return attempt

    async def complete_authorization(
        self, callback_name: str, state: str, code: str | None, *, issuer: str | None = None,
    ) -> bool:
        """根据回调路径和 state 确认服务及发起人，校验颁发者后换取并保存令牌。"""
        key = self.states.get(state)
        if key is None or self.callback_servers.get(callback_name) != key[0]:
            return False
        async with self._lock(key):
            attempt = self.attempts.get(key)
            if attempt is None or attempt.state != state:
                return False
            if attempt.expires_at <= time.time():
                self._discard_pending(key)
                return False
            registration = attempt.registration
            if (issuer is not None or registration.require_issuer) and issuer != registration.issuer:
                return False
            # 用户拒绝授权也要消费 state，防止旧回调再次使用。
            self._discard_pending(key)
            if not code:
                return False
            token = await authorization_code.request_token(
                registration, self.servers[key[0]].oauth2.client_secret, code=code, code_verifier=attempt.code_verifier,
            )
            self._save_token(key, token, registration, " ".join(registration.scopes))
            return True

    def _schedule_poll(self, key: Key, pending: Pending, registration: discovery.ClientRegistration) -> None:
        """安排下一次轮询，最迟在授权过期时唤醒清理。"""
        next_poll = min(pending.expires_at, time.time() + pending.interval)
        self.device_grants[key] = DeviceGrant(registration, pending, next_poll)
        self.changed.set()

    async def _poll(self, key: Key, grant: DeviceGrant) -> None:
        """轮询一次设备授权。等待确认时继续轮询，限流或临时故障时延长间隔。"""
        registration = grant.registration
        pending = grant.pending
        if pending.expires_at <= time.time():
            self.device_grants.pop(key)
            return
        try:
            result = await device_code.poll(registration, self.servers[key[0]].oauth2.client_secret, pending.device_code)
        except OAuthError as error:
            if error.code == "slow_down":
                pending.interval += 5
            elif error.code == "temporary_failure":
                pending.interval *= 2
            elif error.code != "authorization_pending":
                self.device_grants.pop(key)
                return
            self._schedule_poll(key, pending, registration)
        else:
            self.device_grants.pop(key)
            self._save_token(key, result, registration, " ".join(registration.scopes))

    async def _refresh(self, key: Key, token: Token) -> Token | None:
        """刷新令牌。临时故障安排重试，刷新凭据失效时仅保留尚未过期的访问令牌。"""
        now = time.time()
        client = token.refresh_client
        if client and token.refresh_token and (token.refresh_expires_at is None or token.refresh_expires_at > now):
            try:
                result = await common.refresh_token(
                    client, self.servers[key[0]].oauth2.client_secret, token.refresh_token,
                )
            except OAuthError as error:
                if error.code not in {"invalid_grant", "invalid_client"}:
                    retry_at = time.time() + RETRY_INTERVAL
                    if token.refresh_expires_at:
                        retry_at = min(retry_at, token.refresh_expires_at)
                    self._schedule_token(key, token, retry_at)
                    if token.expires_at > time.time():
                        return token
                    raise
            else:
                return self._save_token(key, result, client, token.scope, token)
        if token.expires_at > time.time():
            token.refresh_client = None
            token.refresh_token = None
            token.refresh_expires_at = None
            self._schedule_token(key, token, token.expires_at)
            return token
        self.store.remove_token(key)
        return None

    async def reject(self, key: Key, credential: str, scope: str = "") -> None:
        """仅处理当前令牌的拒绝响应。权限不足时记录追加范围，否则立即尝试刷新。"""
        async with self._lock(key):
            row = self.store.load_token(key)
            if row is None or not hmac.compare_digest(
                row[0].access_token.encode(), credential.encode(),
            ):
                return
            token = row[0]
            if scope:
                self.store.remove_token(key)
                if self.servers[key[0]].oauth2.scopes is None:
                    self.additional_scopes[key] = list(dict.fromkeys([*token.scope.split(), *scope.split()]))
                return
            now = int(time.time())
            self._schedule_token(key, token.model_copy(update={"expires_at": now}), now)

    async def process_due(self, key: Key) -> None:
        """获取锁后重新读取计划，跳过已被请求处理或推迟的任务。"""
        async with self._lock(key):
            row = self.store.load_token(key)
            if row is not None and row[1] <= time.time():
                if self._matches_service(key, row[0]):
                    await self._refresh(key, row[0])
                else:
                    self.store.remove_token(key)
            elif row is None:
                grant = self.device_grants.get(key)
                if grant and grant.next_poll_at <= time.time():
                    await self._poll(key, grant)

    async def run(self) -> None:
        """按最早到期时间唤醒，新增任务会提前触发扫描。每分钟清理过期回调。"""
        async def process(key: Key) -> None:
            """隔离单个用户的维护失败，确保后续扫描仍能调度该用户。"""
            try:
                await self.process_due(key)
            except Exception as error:  # noqa: BLE001 - 单个用户的维护异常不能中止其他任务。
                logger.warning("MCP token maintenance failed for {} ({})", key[0], type(error).__name__)
            finally:
                running.remove(key)

        running: set[Key] = set()
        prune_at = 0.0
        async with asyncio.TaskGroup() as tasks:
            while True:
                self.changed.clear()
                delay = RETRY_INTERVAL
                try:
                    now = time.time()
                    if now >= prune_at:
                        for key, attempt in list(self.attempts.items()):
                            if attempt.expires_at <= now:
                                self._discard_pending(key)
                        prune_at = now + RETRY_INTERVAL
                    due, next_action = self.store.due(now)
                    for key, grant in self.device_grants.items():
                        if grant.next_poll_at <= now:
                            due.append(key)
                        else:
                            delay = min(delay, grant.next_poll_at - now)
                    for key in due:
                        if key not in running:
                            running.add(key)
                            tasks.create_task(process(key))
                    if next_action is not None:
                        delay = min(delay, max(0, next_action - time.time()))
                except Exception as error:  # noqa: BLE001 - 数据库暂时不可用时保留后台扫描。
                    logger.warning("MCP token scan failed ({})", type(error).__name__)
                try:
                    await asyncio.wait_for(self.changed.wait(), timeout=delay)
                except TimeoutError:
                    pass

"""管理 MCP 授权、令牌刷新和后台轮询。"""

import asyncio
import hmac
import secrets
import time
from enum import Enum
from weakref import WeakValueDictionary

from loguru import logger

from ...config.settings import (
    MCPServerSettings,
    normalize_mcp_server_name,
)
from ...utils.security.network import https_url
from .dao import AuthorizationAttempt, Key, TokenStore
from .oauth import OAuthError, Pending, Token, TokenResponse, authorization_code, common, device_code, discovery

REFRESH_AHEAD = 15 * 60
RETRY_INTERVAL = 60
MIN_LINK_VALIDITY_SECONDS = 60
AUTHORIZATION_ATTEMPT_SECONDS = 300
MCP_OAUTH2_CALLBACK_PREFIX = "/mcp/oauth2/callback/"


class Anonymous(Enum):
    """MCP 服务接受匿名连接，调用方可以直接使用工具。"""

    ALLOWED = "anonymous"


class TokenManager:
    """同一服务和用户的授权、刷新和写入串行执行，不同用户可以并发操作。"""

    def __init__(self, store: TokenStore, servers: dict[str, MCPServerSettings]):
        """保存可自动发现的服务配置，建立回调路径到配置原名的映射。"""
        self.store = store
        self.servers = servers
        self.callback_servers = {normalize_mcp_server_name(name): name for name in self.servers}
        self.locks: WeakValueDictionary[Key, asyncio.Lock] = WeakValueDictionary()
        self.changed = asyncio.Event()

    def _lock(self, key: Key) -> asyncio.Lock:
        """复用正在使用的锁。没有请求持有锁时，弱引用允许它被回收。"""
        return self.locks.setdefault(key, asyncio.Lock())

    def _schedule_token(self, key: Key, token: Token, next_action_at: float) -> None:
        """保存令牌和维护时间，唤醒后台任务重新计算等待时间。"""
        self.store.save_token(key, token, next_action_at)
        self.changed.set()

    def _save_token(
        self, key: Key, result: TokenResponse, registration: discovery.ClientRegistration, previous: Token | None = None,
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
        scope = previous.scope if previous else " ".join(registration.scopes)
        token = Token(
            access_token=result.access_token, expires_at=now + result.expires_in,
            refresh_token=refresh_token, refresh_expires_at=refresh_expires_at,
            scope=result.scope if result.scope is not None else scope,
            grant_type="device_code" if registration.device_url else "authorization_code",
        )
        next_action = token.expires_at
        if refresh_token:
            # 短期令牌至少使用半个有效期，避免刚签发就反复刷新。
            next_action -= min(REFRESH_AHEAD, result.expires_in // 2)
            if refresh_expires_at:
                next_action = min(next_action, refresh_expires_at)
        self._schedule_token(key, token, next_action)
        return token

    def _bound_registration(self, key: Key) -> discovery.ClientRegistration | None:
        """核对资源地址和预注册客户端 ID，避免把旧令牌发送给变更后的服务。"""
        name = key[0]
        registration = self.store.load_registration(key)
        if registration is None:
            return None
        server = self.servers[name]
        assert server.oauth2 is not None and server.url is not None
        try:
            resource = str(https_url(server.url))
        except ValueError:
            return None
        if registration.resource != resource:
            return None
        if registration.registration_url is None and server.oauth2.client_id != registration.client_id:
            return None
        return registration

    async def resolve(
        self, key: Key, *, start_authorization: bool,
    ) -> Token | Pending | AuthorizationAttempt | Anonymous | None:
        """优先返回有效令牌。后台查询缺少令牌时返回 None，主动授权才会生成链接。"""
        async with self._lock(key):
            row = self.store.load_token(key)
            if row is not None:
                token, next_action = row
                if self._bound_registration(key) is None:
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

    async def _start_discovery(self, key: Key) -> AuthorizationAttempt | Pending | Anonymous:
        """复用待确认链接，或从远端发现授权方式并发起新请求。调用方已持锁。"""
        name = key[0]
        server = self.servers[name]
        config = server.oauth2
        assert config is not None and server.url is not None
        redirect_uri = f"http://127.0.0.1:7884{MCP_OAUTH2_CALLBACK_PREFIX}{normalize_mcp_server_name(name)}"
        bound = self._bound_registration(key)
        additional_scopes = bound.additional_scopes if bound is not None else []
        if bound and bound.device_url:
            grant = self.store.load_device_grant(key)
            if grant and grant[0].expires_at - time.time() > MIN_LINK_VALIDITY_SECONDS:
                return grant[0]
        elif bound and bound.redirect_uri == redirect_uri:
            attempt = self.store.load_authorization(key)
            if attempt and attempt.expires_at - time.time() > MIN_LINK_VALIDITY_SECONDS:
                return attempt
        try:
            async with asyncio.timeout(25):
                provider = await discovery.discover(
                    server.url, scopes=[*config.scopes, *additional_scopes],
                )
                if provider is None:
                    return Anonymous.ALLOWED
                registration = await discovery.register(
                    provider, config, None if provider.device_url else redirect_uri, self.store.load_registration(key),
                )
                registration.additional_scopes = additional_scopes
                if provider.device_url:
                    pending = await device_code.start(registration, config.client_secret)
                    self._schedule_poll(key, pending, registration)
                    return pending
        except TimeoutError:
            raise OAuthError("temporary_failure") from None
        methods = provider.metadata.code_challenge_methods_supported or []
        verifier = secrets.token_urlsafe(64) if "S256" in methods else None
        url, state = authorization_code.authorization_url(
            str(provider.metadata.authorization_endpoint), client_id=registration.client_id,
            redirect_uri=redirect_uri, resource=registration.resource, code_verifier=verifier, scopes=registration.scopes,
        )
        attempt = AuthorizationAttempt(
            code_verifier=verifier, authorization_url=url,
            expires_at=int(time.time()) + AUTHORIZATION_ATTEMPT_SECONDS,
        )
        self.store.save_authorization(key, registration, state, attempt)
        return attempt

    async def complete_authorization(
        self, callback_name: str, state: str, code: str | None, *, issuer: str | None = None,
    ) -> bool:
        """根据回调路径和 state 确认服务及发起人，校验颁发者后换取令牌并验证工具列表。"""
        name = self.callback_servers.get(callback_name)
        if name is None:
            return False
        user_id = self.store.authorization_user(name, state)
        if user_id is None:
            return False
        key = (name, user_id)
        async with self._lock(key):
            attempt = self.store.load_authorization(key, state)
            if attempt is None or attempt.expires_at <= time.time():
                return False
            registration = self._bound_registration(key)
            if registration is None or registration.redirect_uri is None:
                return False
            if (issuer is not None or registration.require_issuer) and issuer != registration.issuer:
                return False
            # 用户拒绝授权也要消费 state，防止旧回调再次使用。
            if not self.store.consume_authorization(key, state) or not code:
                return False
            token = await authorization_code.request_token(
                registration, self.servers[name].oauth2.client_secret, code=code, code_verifier=attempt.code_verifier,
            )
            await common.verify_connection(registration.resource, token.access_token)
            self._save_token(key, token, registration)
            return True

    def _schedule_poll(
        self, key: Key, pending: Pending, registration: discovery.ClientRegistration | None = None,
    ) -> None:
        """安排下一次轮询，最迟在授权过期时唤醒清理。"""
        self.store.save_device_grant(key, pending, min(pending.expires_at, time.time() + pending.interval), registration)
        self.changed.set()

    async def _poll(self, key: Key, pending: Pending) -> None:
        """轮询一次设备授权。等待确认时继续轮询，限流或临时故障时延长间隔。"""
        registration = self._bound_registration(key)
        if pending.expires_at <= time.time() or registration is None or not registration.device_url:
            self.store.remove_device_grant(key)
            return
        try:
            result = await device_code.poll(registration, self.servers[key[0]].oauth2.client_secret, pending.device_code)
        except OAuthError as error:
            if error.code == "slow_down":
                pending.interval += 5
            elif error.code == "temporary_failure":
                pending.interval *= 2
            elif error.code != "authorization_pending":
                self.store.remove_device_grant(key)
                return
            self._schedule_poll(key, pending)
        else:
            try:
                await common.verify_connection(registration.resource, result.access_token)
            except OAuthError:
                # 设备码已经兑换，不能再次轮询同一个授权。
                self.store.remove_device_grant(key)
                raise
            self._save_token(key, result, registration)

    async def _refresh(self, key: Key, token: Token) -> Token | None:
        """刷新令牌。临时故障安排重试，刷新凭据失效时仅保留尚未过期的访问令牌。"""
        now = time.time()
        registration = self._bound_registration(key)
        if registration is None:
            self.store.remove_token(key)
            return None
        if token.refresh_token and (token.refresh_expires_at is None or token.refresh_expires_at > now):
            try:
                result = await common.refresh_token(
                    registration, self.servers[key[0]].oauth2.client_secret, token.refresh_token,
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
                return self._save_token(key, result, registration, token)
        if token.expires_at > time.time():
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
                registration = self._bound_registration(key)
                if registration is not None:
                    scopes = list(dict.fromkeys([
                        *registration.additional_scopes, *token.scope.split(), *scope.split(),
                    ]))
                    self.store.require_scopes(key, scopes)
                    return
            now = int(time.time())
            self._schedule_token(key, token.model_copy(update={"expires_at": now}), now)

    async def process_due(self, key: Key) -> None:
        """获取锁后重新读取计划，跳过已被请求处理或推迟的任务。"""
        async with self._lock(key):
            row = self.store.load_token(key)
            if row is not None and row[1] <= time.time():
                await self._refresh(key, row[0])
            elif row is None:
                grant = self.store.load_device_grant(key)
                if grant and grant[1] <= time.time():
                    await self._poll(key, grant[0])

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
                        self.store.prune_authorizations(now)
                        prune_at = now + RETRY_INTERVAL
                    due, next_action = self.store.due(now)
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

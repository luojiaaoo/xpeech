"""Serialize device grants, refreshes and external saves for each MCP identity."""

import asyncio
import time
from weakref import WeakValueDictionary

from loguru import logger

from ...config.settings import MCPOAuth2Config
from .dao import Key, TokenStore
from .oauth import OAuthError, Pending, Token, TokenResponse, device_code, refresh_token

REFRESH_AHEAD = 15 * 60
RETRY_INTERVAL = 60
MIN_LINK_VALIDITY_SECONDS = 60


class TokenManager:
    def __init__(self, store: TokenStore, servers: dict[str, MCPOAuth2Config]):
        self.store = store
        self.servers = servers
        self.locks: WeakValueDictionary[Key, asyncio.Lock] = WeakValueDictionary()
        self.changed = asyncio.Event()

    def _lock(self, key: Key) -> asyncio.Lock:
        return self.locks.setdefault(key, asyncio.Lock())

    def _save_token(self, key: Key, result: TokenResponse, previous: Token | None = None) -> Token:
        now = int(time.time())
        refresh_token = result.refresh_token
        refresh_expires_at = None
        if previous and not refresh_token:
            refresh_token = previous.refresh_token
            refresh_expires_at = previous.refresh_expires_at
        if refresh_token and result.refresh_token_expires_in:
            refresh_expires_at = now + result.refresh_token_expires_in
        scope = previous.scope if previous else " ".join(self.servers[key[0]].scopes)
        token = Token(
            access_token=result.access_token, expires_at=now + result.expires_in,
            refresh_token=refresh_token, refresh_expires_at=refresh_expires_at,
            scope=result.scope if result.scope is not None else scope,
        )
        next_action = token.expires_at
        if refresh_token:
            # Short-lived tokens should have time to be used before the first refresh.
            next_action -= min(REFRESH_AHEAD, result.expires_in // 2)
            if refresh_expires_at:
                next_action = min(next_action, refresh_expires_at)
        self.store.save(key, token, next_action)
        self.changed.set()
        return token

    async def save(self, key: Key, response: TokenResponse) -> Token:
        async with self._lock(key):
            return self._save_token(key, response)

    async def resolve(self, key: Key, *, start_authorization: bool) -> Token | Pending | None:
        async with self._lock(key):
            row = self.store.load(key)
            now = time.time()
            if row:
                state, next_action = row
                if isinstance(state, Pending) and start_authorization and (
                    state.expires_at - now > MIN_LINK_VALIDITY_SECONDS
                ):
                    return state
                if isinstance(state, Token):
                    if next_action <= now:
                        state = await self._refresh(key, state)
                    if state and state.expires_at > time.time():
                        return state
                    if state:
                        raise OAuthError("temporary_failure")
            if not start_authorization:
                return None
            pending = await device_code.start(self.servers[key[0]])
            self._schedule_poll(key, pending)
            return pending

    def _schedule_poll(self, key: Key, pending: Pending) -> None:
        self.store.save(key, pending, min(pending.expires_at, time.time() + pending.interval))
        self.changed.set()

    async def _poll(self, key: Key, pending: Pending) -> None:
        if pending.expires_at <= time.time():
            self.store.remove(key)
            return
        try:
            result = await device_code.poll(self.servers[key[0]], pending.device_code)
        except OAuthError as error:
            if error.code == "slow_down":
                pending.interval += 5
            elif error.code == "temporary_failure":
                pending.interval *= 2
            elif error.code != "authorization_pending":
                self.store.remove(key)
                return
            self._schedule_poll(key, pending)
        else:
            self._save_token(key, result)

    async def _refresh(self, key: Key, token: Token) -> Token | None:
        now = time.time()
        if token.refresh_token and (token.refresh_expires_at is None or token.refresh_expires_at > now):
            try:
                result = await refresh_token(self.servers[key[0]], token.refresh_token)
            except OAuthError as error:
                if error.code != "invalid_grant":
                    retry_at = time.time() + RETRY_INTERVAL
                    if token.refresh_expires_at:
                        retry_at = min(retry_at, token.refresh_expires_at)
                    self.store.save(key, token, retry_at)
                    self.changed.set()
                    if token.expires_at > time.time():
                        return token
                    raise
            else:
                return self._save_token(key, result, token)
        if token.expires_at > time.time():
            token.refresh_token = None
            token.refresh_expires_at = None
            self.store.save(key, token, token.expires_at)
            self.changed.set()
            return token
        self.store.remove(key)
        return None

    async def process_due(self, key: Key) -> None:
        async with self._lock(key):
            # A request may have saved new credentials since the scan.
            row = self.store.load(key)
            if row is None or row[1] > time.time():
                return
            state = row[0]
            if isinstance(state, Pending):
                await self._poll(key, state)
            else:
                await self._refresh(key, state)

    async def run(self) -> None:
        async def process(key: Key) -> None:
            try:
                await self.process_due(key)
            except Exception as error:
                logger.warning("MCP token maintenance failed for {} ({})", key[0], type(error).__name__)
            finally:
                running.remove(key)

        running: set[Key] = set()
        async with asyncio.TaskGroup() as tasks:
            while True:
                self.changed.clear()
                delay = RETRY_INTERVAL
                try:
                    due, next_action = self.store.due(time.time())
                    for key in due:
                        if key not in running:
                            running.add(key)
                            tasks.create_task(process(key))
                    if next_action is not None:
                        delay = min(delay, max(0, next_action - time.time()))
                except Exception as error:
                    logger.warning("MCP token scan failed ({})", type(error).__name__)
                try:
                    await asyncio.wait_for(self.changed.wait(), timeout=delay)
                except TimeoutError:
                    pass

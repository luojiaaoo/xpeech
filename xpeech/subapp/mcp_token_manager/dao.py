"""MCP OAuth2 持久化。每张表按服务名和用户 ID 唯一定位一条记录。

时间字段统一使用 Unix 秒。令牌、密钥和授权链接在写入数据库前加密。
"""

from base64 import urlsafe_b64encode
from hashlib import sha256

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from pydantic import BaseModel
from sqlalchemy import JSON, BigInteger, CheckConstraint, Engine, ForeignKeyConstraint, func
from sqlalchemy.orm import registry
from sqlmodel import Field, Session, SQLModel, delete, select

from ...config.settings import settings
from ...utils.database import create_tables
from .oauth import Pending, Token
from .oauth.discovery import ClientRegistration

Key = tuple[str, str]  # mcp_name, user_id


class _UserService(SQLModel, registry=registry()):
    """同一用户在不同 MCP 服务上的授权相互独立。"""

    mcp_name: str = Field(primary_key=True)
    user_id: str = Field(primary_key=True)


class StoredToken(_UserService, table=True):
    """已签发的令牌。没有刷新令牌时，next_action_at 是清理时间。"""

    __tablename__ = "mcp_oauth_tokens"
    __table_args__ = (
        CheckConstraint("grant_type IN ('device_code', 'authorization_code')", name="ck_mcp_oauth_grant_type"),
    )

    grant_type: str
    access_token_ciphertext: str = Field(repr=False)
    refresh_token_ciphertext: str | None = Field(default=None, repr=False)
    access_expires_at: int = Field(sa_type=BigInteger)
    refresh_expires_at: int | None = Field(default=None, sa_type=BigInteger)
    scope: str
    next_action_at: float = Field(index=True)


class DeviceGrant(_UserService, table=True):
    """等待用户确认的设备授权。轮询间隔和下次轮询时间随服务端响应更新。"""

    __tablename__ = "mcp_oauth_device_grants"

    device_code_ciphertext: str = Field(repr=False)
    authorization_url_ciphertext: str = Field(repr=False)
    user_code_ciphertext: str | None = Field(default=None, repr=False)
    expires_at: int = Field(sa_type=BigInteger)
    poll_interval_seconds: int
    next_poll_at: float = Field(index=True)


class OAuthClient(_UserService, table=True):
    """两种授权流程共用的客户端注册信息。用户令牌过期后仍可复用注册信息。"""

    __tablename__ = "mcp_oauth_clients"
    __table_args__ = (
        CheckConstraint(
            "(redirect_uri IS NULL) <> (device_url IS NULL)",
            name="ck_mcp_oauth_client_flow",
        ),
    )

    resource: str
    issuer: str
    token_url: str
    redirect_uri: str | None
    device_url: str | None
    require_issuer: bool
    client_id: str
    token_auth_method: str
    registration_url: str | None  # 为空时使用配置中的预注册客户端。
    client_secret_ciphertext: str | None = Field(default=None, repr=False)
    client_secret_expires_at: int | None = Field(default=None, sa_type=BigInteger)
    scopes: list[str] = Field(sa_type=JSON)
    additional_scopes: list[str] = Field(sa_type=JSON)


class CodeAttempt(_UserService, table=True):
    """等待浏览器回调的一次性授权请求。通过 state 摘要查找发起人。"""

    __tablename__ = "mcp_oauth_code_attempts"
    __table_args__ = (
        ForeignKeyConstraint(
            ["mcp_name", "user_id"], ["mcp_oauth_clients.mcp_name", "mcp_oauth_clients.user_id"],
            ondelete="CASCADE",
        ),
    )

    state_hash: str = Field(unique=True)
    code_verifier_ciphertext: str | None = Field(default=None, repr=False)
    authorization_url_ciphertext: str = Field(repr=False)
    expires_at: int = Field(sa_type=BigInteger, index=True)


class AuthorizationAttempt(BaseModel):
    """解密后的授权请求。授权链接可交给用户，PKCE 验证值只用于换取令牌。"""

    authorization_url: str = Field(repr=False)
    code_verifier: str | None = Field(default=None, repr=False)
    expires_at: int

    @property
    def link(self) -> dict[str, str]:
        """返回与设备授权共用的链接响应格式。"""
        return {"authorization_url": self.authorization_url}


class TokenStore:
    """集中处理数据库事务和敏感字段加解密。调用方负责同一用户和服务的并发控制。"""

    def __init__(self, engine: Engine):
        """从内部密钥派生 MCP 专用加密密钥，服务重启后仍能读取已保存的凭据。"""
        self.engine = engine
        key = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=b"xpeech-mcp-oauth").derive(
            settings.jwt.secret_key.encode(),
        )
        self._cipher = Fernet(urlsafe_b64encode(key))

    def _seal(self, value: str) -> str:
        """将敏感值加密为可存入文本列的 Fernet 密文。"""
        return self._cipher.encrypt(value.encode()).decode("ascii")

    def _unseal(self, value: str) -> str:
        """验证密文完整性并解密。密钥已轮换或密文损坏时抛出 InvalidToken。"""
        return self._cipher.decrypt(value.encode()).decode()

    def initialize(self, names: set[str]) -> None:
        """建表并清理已移除或已关闭 OAuth2 的服务。"""
        create_tables(self.engine, _UserService.metadata)
        with Session(self.engine) as session:
            session.exec(delete(DeviceGrant).where(DeviceGrant.mcp_name.not_in(names)))
            # 删除客户端时，外键同时清理该客户端等待回调的请求。
            session.exec(delete(OAuthClient).where(OAuthClient.mcp_name.not_in(names)))
            session.exec(delete(StoredToken).where(StoredToken.mcp_name.not_in(names)))
            session.commit()

    def load_token(self, key: Key) -> tuple[Token, float] | None:
        """读取令牌和下次维护时间。无法解密的令牌需要重新授权。"""
        with Session(self.engine) as session:
            row = session.get(StoredToken, key)
            if row is None:
                return None
            try:
                token = Token(
                    access_token=self._unseal(row.access_token_ciphertext),
                    refresh_token=self._unseal(row.refresh_token_ciphertext) if row.refresh_token_ciphertext else None,
                    expires_at=row.access_expires_at,
                    refresh_expires_at=row.refresh_expires_at,
                    scope=row.scope,
                    grant_type=row.grant_type,
                )
            except InvalidToken:
                session.delete(row)
                session.commit()
                return None
            return token, row.next_action_at

    def save_token(self, key: Key, token: Token, next_action_at: float) -> None:
        """原子替换访问令牌和刷新令牌，同时结束仍在等待的设备授权。"""
        with Session(self.engine) as session:
            session.merge(StoredToken(
                mcp_name=key[0],
                user_id=key[1],
                grant_type=token.grant_type,
                access_token_ciphertext=self._seal(token.access_token),
                refresh_token_ciphertext=self._seal(token.refresh_token) if token.refresh_token else None,
                access_expires_at=token.expires_at,
                refresh_expires_at=token.refresh_expires_at,
                scope=token.scope,
                next_action_at=next_action_at,
            ))
            if token.grant_type == "device_code":
                session.exec(delete(DeviceGrant).where(DeviceGrant.mcp_name == key[0], DeviceGrant.user_id == key[1]))
            session.commit()

    def remove_token(self, key: Key) -> None:
        """删除失效令牌，保留客户端注册信息供重新授权。"""
        with Session(self.engine) as session:
            session.exec(delete(StoredToken).where(StoredToken.mcp_name == key[0], StoredToken.user_id == key[1]))
            session.commit()

    def load_device_grant(self, key: Key) -> tuple[Pending, float] | None:
        """恢复设备授权链接、轮询间隔和下次轮询时间。"""
        with Session(self.engine) as session:
            row = session.get(DeviceGrant, key)
            if row is None:
                return None
            try:
                link = {"authorization_url": self._unseal(row.authorization_url_ciphertext)}
                if row.user_code_ciphertext:
                    link["user_code"] = self._unseal(row.user_code_ciphertext)
                pending = Pending(
                    device_code=self._unseal(row.device_code_ciphertext),
                    link=link,
                    expires_at=row.expires_at,
                    interval=row.poll_interval_seconds,
                )
            except InvalidToken:
                session.delete(row)
                session.commit()
                return None
            return pending, row.next_poll_at

    def save_device_grant(
        self, key: Key, pending: Pending, next_poll_at: float, registration: ClientRegistration | None = None,
    ) -> None:
        """保存新设备授权，或更新已有授权的轮询计划。"""
        user_code = pending.link.get("user_code")
        with Session(self.engine) as session:
            if registration is not None:
                session.merge(self._client_row(key, registration))
                session.exec(delete(CodeAttempt).where(CodeAttempt.mcp_name == key[0], CodeAttempt.user_id == key[1]))
            session.merge(DeviceGrant(
                mcp_name=key[0],
                user_id=key[1],
                device_code_ciphertext=self._seal(pending.device_code),
                authorization_url_ciphertext=self._seal(pending.link["authorization_url"]),
                user_code_ciphertext=self._seal(user_code) if user_code else None,
                expires_at=pending.expires_at,
                poll_interval_seconds=pending.interval,
                next_poll_at=next_poll_at,
            ))
            session.commit()

    def remove_device_grant(self, key: Key) -> None:
        """停止轮询已过期、被拒绝或无法继续的设备授权。"""
        with Session(self.engine) as session:
            session.exec(delete(DeviceGrant).where(DeviceGrant.mcp_name == key[0], DeviceGrant.user_id == key[1]))
            session.commit()

    def load_registration(self, key: Key) -> ClientRegistration | None:
        """恢复客户端注册信息。预注册密钥由配置提供，数据库只保存动态注册的密钥。"""
        with Session(self.engine) as session:
            row = session.get(OAuthClient, key)
            if row is None:
                return None
            try:
                secret = self._unseal(row.client_secret_ciphertext) if row.client_secret_ciphertext else None
            except InvalidToken:
                return None
            return ClientRegistration.model_validate({**row.model_dump(), "client_secret": secret})

    def _client_row(self, key: Key, registration: ClientRegistration) -> OAuthClient:
        """将动态注册密钥加密后与发现的端点、客户端身份一起保存。"""
        secret = registration.client_secret
        return OAuthClient(
            mcp_name=key[0],
            user_id=key[1],
            **registration.model_dump(exclude={"client_secret"}),
            client_secret_ciphertext=self._seal(secret.get_secret_value()) if secret else None,
        )

    def save_authorization(
        self, key: Key, registration: ClientRegistration, state: str, attempt: AuthorizationAttempt,
    ) -> None:
        """在同一事务中保存客户端和待回调请求。新请求替换旧请求，使旧链接立即失效。"""
        with Session(self.engine) as session:
            session.merge(self._client_row(key, registration))
            session.exec(delete(DeviceGrant).where(DeviceGrant.mcp_name == key[0], DeviceGrant.user_id == key[1]))
            session.merge(CodeAttempt(
                mcp_name=key[0],
                user_id=key[1],
                state_hash=sha256(state.encode()).hexdigest(),
                code_verifier_ciphertext=self._seal(attempt.code_verifier) if attempt.code_verifier else None,
                authorization_url_ciphertext=self._seal(attempt.authorization_url),
                expires_at=attempt.expires_at,
            ))
            session.commit()

    def load_authorization(self, key: Key, state: str | None = None) -> AuthorizationAttempt | None:
        """读取待回调请求。处理回调时再次核对 state，防止等待锁期间链接被替换。"""
        with Session(self.engine) as session:
            row = session.get(CodeAttempt, key)
            if row is None:
                return None
            if state is not None and row.state_hash != sha256(state.encode()).hexdigest():
                return None
            try:
                return AuthorizationAttempt(
                    authorization_url=self._unseal(row.authorization_url_ciphertext),
                    code_verifier=self._unseal(row.code_verifier_ciphertext) if row.code_verifier_ciphertext else None,
                    expires_at=row.expires_at,
                )
            except InvalidToken:
                return None

    def authorization_user(self, name: str, state: str) -> str | None:
        """浏览器回调没有用户 JWT，通过服务名和一次性 state 找到发起人。"""
        with Session(self.engine) as session:
            return session.exec(select(CodeAttempt.user_id).where(
                CodeAttempt.mcp_name == name, CodeAttempt.state_hash == sha256(state.encode()).hexdigest(),
            )).one_or_none()

    def consume_authorization(self, key: Key, state: str) -> bool:
        """在换取令牌前消费一次性请求。只有成功删除对应记录的回调可以继续。"""
        with Session(self.engine) as session:
            result = session.exec(delete(CodeAttempt).where(
                CodeAttempt.mcp_name == key[0], CodeAttempt.user_id == key[1],
                CodeAttempt.state_hash == sha256(state.encode()).hexdigest(),
            ))
            session.commit()
            return result.rowcount == 1

    def prune_authorizations(self, now: float) -> None:
        """清理超过回调期限的请求，释放其中的 PKCE 验证值。"""
        with Session(self.engine) as session:
            session.exec(delete(CodeAttempt).where(CodeAttempt.expires_at <= now))
            session.commit()

    def require_scopes(self, key: Key, scopes: list[str]) -> None:
        """原子记录追加权限并撤销旧令牌，下一次授权会请求合并后的权限。"""
        with Session(self.engine) as session:
            client = session.get_one(OAuthClient, key)
            client.additional_scopes = scopes
            session.exec(delete(StoredToken).where(StoredToken.mcp_name == key[0], StoredToken.user_id == key[1]))
            session.commit()

    def due(self, now: float) -> tuple[list[Key], float | None]:
        """找出到期任务和下一次唤醒时间。扫描只读取主键和时间列。"""
        with Session(self.engine) as session:
            tasks = select(StoredToken.mcp_name, StoredToken.user_id, StoredToken.next_action_at).union_all(
                select(DeviceGrant.mcp_name, DeviceGrant.user_id, DeviceGrant.next_poll_at),
            ).subquery()
            rows = session.exec(select(tasks.c.mcp_name, tasks.c.user_id).where(tasks.c.next_action_at <= now))
            keys = [(name, user_id) for name, user_id in rows]
            next_action = session.exec(
                select(func.min(tasks.c.next_action_at)).where(tasks.c.next_action_at > now)
            ).one()
            return keys, next_action

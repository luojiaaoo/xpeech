"""按 MCP 服务和用户保存已签发的令牌及其刷新凭据。"""

import json
from base64 import urlsafe_b64encode

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from sqlalchemy import BigInteger, CheckConstraint, Engine, func
from sqlalchemy.orm import registry
from sqlmodel import Field, Session, SQLModel, delete, select

from ...config.settings import settings
from ...utils.database import create_tables
from .oauth import Token
from .oauth.common import TokenClient

Key = tuple[str, str]  # mcp_name, user_id


class _MCPModel(SQLModel, registry=registry()):
    pass


class StoredToken(_MCPModel, table=True):
    """每个用户在每个服务上最多持有一组令牌。时间字段使用 Unix 秒。"""

    __tablename__ = "mcp_oauth_tokens"
    __table_args__ = (
        CheckConstraint(
            "(refresh_token_ciphertext IS NULL) = (refresh_client_ciphertext IS NULL)",
            name="ck_mcp_oauth_refresh_credentials",
        ),
    )

    mcp_name: str = Field(primary_key=True)
    user_id: str = Field(primary_key=True)
    resource: str
    configured_client_id: str | None
    access_token_ciphertext: str = Field(repr=False)
    refresh_token_ciphertext: str | None = Field(default=None, repr=False)
    refresh_client_ciphertext: str | None = Field(default=None, repr=False)
    access_expires_at: int = Field(sa_type=BigInteger)
    refresh_expires_at: int | None = Field(default=None, sa_type=BigInteger)
    scope: str
    next_action_at: float = Field(index=True)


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
        create_tables(self.engine, StoredToken.metadata)
        with Session(self.engine) as session:
            session.exec(delete(StoredToken).where(StoredToken.mcp_name.not_in(names)))
            session.commit()

    def load_token(self, key: Key) -> tuple[Token, float] | None:
        """读取令牌和下次维护时间。无法解密的令牌需要重新授权。"""
        with Session(self.engine) as session:
            row = session.get(StoredToken, key)
            if row is None:
                return None
            try:
                client = None
                if row.refresh_client_ciphertext:
                    data = json.loads(self._unseal(row.refresh_client_ciphertext))
                    client = TokenClient(resource=row.resource, **data)
                token = Token(
                    resource=row.resource,
                    configured_client_id=row.configured_client_id,
                    access_token=self._unseal(row.access_token_ciphertext),
                    refresh_token=self._unseal(row.refresh_token_ciphertext) if row.refresh_token_ciphertext else None,
                    refresh_client=client,
                    expires_at=row.access_expires_at,
                    refresh_expires_at=row.refresh_expires_at,
                    scope=row.scope,
                )
            except (InvalidToken, ValueError):
                session.delete(row)
                session.commit()
                return None
            return token, row.next_action_at

    def save_token(self, key: Key, token: Token, next_action_at: float) -> None:
        """原子替换访问令牌、刷新令牌和对应的客户端凭据。"""
        client = token.refresh_client
        encrypted_client = None
        if client is not None:
            # 首次签发时 client 可能是 ClientRegistration，仅保存刷新所需的字段。
            data = client.model_dump(
                include={"token_url", "client_id", "dynamic", "token_auth_method", "client_secret_expires_at"},
                exclude_none=True,
            )
            if client.dynamic and client.client_secret:
                data["client_secret"] = client.client_secret.get_secret_value()
            encrypted_client = self._seal(json.dumps(data))
        with Session(self.engine) as session:
            session.merge(StoredToken(
                mcp_name=key[0],
                user_id=key[1],
                resource=token.resource,
                configured_client_id=token.configured_client_id,
                access_token_ciphertext=self._seal(token.access_token),
                refresh_token_ciphertext=self._seal(token.refresh_token) if token.refresh_token else None,
                refresh_client_ciphertext=encrypted_client,
                access_expires_at=token.expires_at,
                refresh_expires_at=token.refresh_expires_at,
                scope=token.scope,
                next_action_at=next_action_at,
            ))
            session.commit()

    def remove_token(self, key: Key) -> None:
        """删除失效令牌及其刷新凭据。"""
        with Session(self.engine) as session:
            session.exec(delete(StoredToken).where(StoredToken.mcp_name == key[0], StoredToken.user_id == key[1]))
            session.commit()

    def due(self, now: float) -> tuple[list[Key], float | None]:
        """只读取到期任务的主键和下一次唤醒时间。"""
        with Session(self.engine) as session:
            rows = session.exec(select(StoredToken.mcp_name, StoredToken.user_id).where(StoredToken.next_action_at <= now))
            keys = [(name, user_id) for name, user_id in rows]
            next_action = session.exec(
                select(func.min(StoredToken.next_action_at)).where(StoredToken.next_action_at > now)
            ).one()
            return keys, next_action

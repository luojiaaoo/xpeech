"""One credential or pending device grant per MCP server and user."""

from sqlalchemy import JSON, BigInteger, Engine, func
from sqlalchemy.orm import registry
from sqlmodel import Field, Session, SQLModel, delete, select

from ...utils.database import create_tables
from .oauth import Pending, Token

Key = tuple[str, str]  # mcp_name, user_id


class _MCPModel(SQLModel, registry=registry()):
    pass


class Credential(_MCPModel, table=True):
    __tablename__ = "mcp_token_sessions"

    mcp_name: str = Field(primary_key=True)
    user_id: str = Field(primary_key=True)
    access_token: str | None = Field(default=None, repr=False)
    refresh_token: str | None = Field(default=None, repr=False)
    refresh_expires_at: int | None = Field(default=None, sa_type=BigInteger)
    scope: str = ""
    device_code: str | None = Field(default=None, repr=False)
    link: dict[str, str] = Field(default_factory=dict, sa_type=JSON, repr=False)
    interval: int = 0
    expires_at: int = Field(sa_type=BigInteger)
    next_action_at: float = Field(index=True)


class TokenStore:
    def __init__(self, engine: Engine):
        self.engine = engine

    def initialize(self, names: set[str]) -> None:
        create_tables(self.engine, _MCPModel.metadata)
        with Session(self.engine) as session:
            # An empty configuration also removes the final server's credentials.
            session.exec(delete(Credential).where(Credential.mcp_name.not_in(names)))
            session.commit()

    def load(self, key: Key) -> tuple[Pending | Token, float] | None:
        with Session(self.engine) as session:
            row = session.get(Credential, key)
            if row is None:
                return None
            if row.device_code is not None:
                state = Pending.model_validate(row, from_attributes=True)
            else:
                state = Token.model_validate(row, from_attributes=True)
            return state, row.next_action_at

    def save(self, key: Key, state: Pending | Token, next_action_at: float) -> None:
        row = Credential(
            mcp_name=key[0], user_id=key[1],
            **state.model_dump(),
            next_action_at=next_action_at,
        )
        with Session(self.engine) as session:
            session.merge(row)
            session.commit()

    def remove(self, key: Key) -> None:
        with Session(self.engine) as session:
            session.exec(delete(Credential).where(Credential.mcp_name == key[0], Credential.user_id == key[1]))
            session.commit()

    def due(self, now: float) -> tuple[list[Key], float | None]:
        with Session(self.engine) as session:
            rows = session.exec(
                select(Credential.mcp_name, Credential.user_id).where(Credential.next_action_at <= now)
            )
            keys = [(name, user_id) for name, user_id in rows]
            next_action = session.exec(
                select(func.min(Credential.next_action_at)).where(Credential.next_action_at > now)
            ).one()
            return keys, next_action

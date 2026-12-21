from contextvars import ContextVar
from uuid import NAMESPACE_URL, uuid5

user_id_var: ContextVar[str | None] = ContextVar("user_id", default=None)
session_id_var: ContextVar[str | None] = ContextVar("session_id", default=None)
model_affinity_id_var: ContextVar[str | None] = ContextVar("model_affinity_id", default=None)
request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)
lark_user_access_token_var: ContextVar[str | None] = ContextVar("lark_user_access_token", default=None)


def derive_model_affinity_id(user_id: str | None, session_id: str | None) -> str | None:
    """避免复用默认会话 ID 的不同用户共享模型路由。"""
    if not user_id or not session_id:
        return None
    return str(uuid5(NAMESPACE_URL, f"xpeech:{user_id}:{session_id}"))


def get_user_id() -> str | None:
    return user_id_var.get()


def get_session_id() -> str | None:
    return session_id_var.get()


def get_model_affinity_id() -> str | None:
    return model_affinity_id_var.get()


def get_request_id() -> str | None:
    return request_id_var.get()


def get_lark_user_access_token() -> str | None:
    return lark_user_access_token_var.get()

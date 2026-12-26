# xpeech/agent/server/middleware.py
from uuid import uuid4

from fastapi.security.utils import get_authorization_scheme_param
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .auth import request_bearer
from .context import (
    derive_model_affinity_id,
    model_affinity_id_var,
    request_id_var,
    session_id_var,
    user_id_var,
)


def _request_identity(scope: Scope, headers: Headers) -> tuple[str | None, str | None]:
    """Read context from verified credentials; route dependencies enforce access."""
    scheme, token = get_authorization_scheme_param(headers.get("authorization"))
    if scheme.lower() != "bearer":
        return None, None
    identity = request_bearer(scope, token)
    if identity is None:
        return None, None
    if identity.channel is not None:
        return identity.user_id, identity.channel
    return headers.get("x-user-id"), None


class ContextASGIMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):

        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        user_id, channel = _request_identity(scope, headers)
        session_id = headers.get("x-session-id")
        model_affinity_id = derive_model_affinity_id(user_id, session_id)
        request_id = str(uuid4())

        user_id_token = user_id_var.set(user_id)
        session_id_token = session_id_var.set(session_id)
        model_affinity_id_token = model_affinity_id_var.set(model_affinity_id)
        request_id_token = request_id_var.set(request_id)

        async def send_wrapper(message: Message):

            if message["type"] == "http.response.start":
                response_headers = MutableHeaders(scope=message)
                if user_id is not None:
                    response_headers["x-user-id"] = user_id
                if channel is not None:
                    response_headers["x-channel"] = channel
                if session_id is not None:
                    response_headers["x-session-id"] = session_id
                response_headers["x-request-id"] = request_id

            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            request_id_var.reset(request_id_token)
            model_affinity_id_var.reset(model_affinity_id_token)
            session_id_var.reset(session_id_token)
            user_id_var.reset(user_id_token)

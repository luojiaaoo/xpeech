"""Web session forwarding on top of the shared user JWT header contract."""

import json
from typing import Any

import httpx
from yarl import URL

from ....utils.answer import InteractionType
from ..helper import BackendAuthParams, _backend_headers, answer_form


async def open_chat_sync(
    auth: BackendAuthParams,
    sender_name: str,
    content: str,
    session_metadata: str,
    chat_url: str,
    *,
    files: Any = None,
) -> httpx.Response:
    """Call the non-interactive /chat_sync and wait for the full JSON event list.

    No ``x-session-id`` is sent: the backend generates a fresh session per run.
    """
    headers = _backend_headers(auth, sender_name)
    headers.update({
        "Accept": "application/json",
        "Cache-Control": "no-store",
    })
    async with httpx.AsyncClient(timeout=None) as client:
        return await client.post(
            chat_url,
            headers=headers,
            data={"session_metadata": session_metadata, "content": content},
            files=files,
        )


async def chat_status(
    auth: BackendAuthParams,
    chat_url: str,
    *,
    session_id: str,
) -> httpx.Response:
    headers = _backend_headers(auth)
    headers["x-session-id"] = session_id
    async with httpx.AsyncClient(timeout=30) as client:
        return await client.get(str(URL(chat_url) / "chat" / "status"), headers=headers)


async def stop_chat(
    auth: BackendAuthParams,
    chat_url: str,
    *,
    session_id: str,
) -> httpx.Response:
    headers = _backend_headers(auth)
    headers["x-session-id"] = session_id
    async with httpx.AsyncClient(timeout=30) as client:
        return await client.post(str(URL(chat_url) / "chat" / "stop"), headers=headers)


async def submit_answer(
    auth: BackendAuthParams,
    result: Any,
    chat_url: str,
    *,
    session_id: str,
    interaction_id: str,
    interaction_type: InteractionType,
    extra_data: dict[str, Any] | None = None,
) -> httpx.Response:
    headers = _backend_headers(auth)
    headers["x-session-id"] = session_id
    answer = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
    async with httpx.AsyncClient(timeout=30) as client:
        return await client.post(
            str(URL(chat_url) / "answer"), headers=headers,
            data=answer_form(answer, interaction_id, interaction_type, extra_data),
        )

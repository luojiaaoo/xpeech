"""Streaming and non-interactive Agent execution inside the backend."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any

import anyio
from fastapi import HTTPException, UploadFile, status

from ..exceptions import PathProtectionError
from ..utils.file_io import save_to_workspace
from ..utils.ids import validate_session_id
from .runner import AgentRunner
from .server.chat_streams import CHAT_STREAMS
from .server.schema import InboundMessage, InputContent


@contextmanager
def _workspace_http_errors():
    try:
        yield
    except PathProtectionError as exc:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(exc)) from None


async def _prepare_chat(
    user_id: str,
    *,
    content: InputContent,
    sender_name: str,
    channel: str,
    session_id: str,
    session_metadata: dict[str, str] | None = None,
    files: list[UploadFile] | None = None,
    json_output: bool = False,
    not_interactive: bool = False,
    profile: str | None = None,
) -> tuple[AgentRunner, InboundMessage]:
    """Prepare a runner and inbound message, saving attachments in the workspace."""
    runner = await AgentRunner.create(
        user_id, not_interactive=not_interactive, channel=channel, profile=profile,
    )
    saved_files = []
    for file in files or []:
        saved_files.append(await save_to_workspace(file=file, workspace=runner.workspace))

    message = InboundMessage(
        user_id=user_id,
        session_id=validate_session_id(session_id),
        sender_name=sender_name,
        channel=channel,
        session_metadata=session_metadata or {},
        content=content,
        files=saved_files,
        json_output=json_output,
    )
    return runner, message


@asynccontextmanager
async def execute_chat_stream(
    user_id: str,
    *,
    content: InputContent,
    sender_name: str,
    channel: str,
    session_id: str,
    session_metadata: dict[str, str] | None = None,
    files: list[UploadFile] | None = None,
    json_output: bool = False,
    profile: str | None = None,
) -> AsyncIterator[AsyncIterator[dict[str, Any]]]:
    """Prepare the workspace before exposing the event stream to the caller."""
    with _workspace_http_errors():
        runner, message = await _prepare_chat(
            user_id,
            content=content,
            sender_name=sender_name,
            channel=channel,
            session_id=session_id,
            session_metadata=session_metadata,
            files=files,
            json_output=json_output,
            profile=profile,
        )
    events = CHAT_STREAMS.stream(user_id, session_id, runner.run(message=message))
    try:
        yield events
    finally:
        with anyio.CancelScope(shield=True):
            await events.aclose()


async def execute_chat(
    user_id: str,
    *,
    content: InputContent,
    sender_name: str,
    channel: str,
    session_id: str,
    session_metadata: dict[str, str] | None = None,
    files: list[UploadFile] | None = None,
    json_output: bool = False,
    profile: str | None = None,
) -> list[dict[str, Any]]:
    """Run a non-interactive Agent call in the caller's session and return all events."""
    with _workspace_http_errors():
        runner, message = await _prepare_chat(
            user_id,
            content=content,
            sender_name=sender_name,
            channel=channel,
            session_id=session_id,
            session_metadata=session_metadata,
            files=files,
            json_output=json_output,
            not_interactive=True,
            profile=profile,
        )
        return await runner.run_not_interactive(message)

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from xpeech.agent.loop import AgentLoop, PendingAnswer
from xpeech.agent.server.api import app
from xpeech.agent.server.dependencies import (
    content,
    sender_name_header,
    session_id_header,
    settings,
)
from xpeech.agent.server.routes.chat import submit_answer
from xpeech.utils.channel_jwt import UserTokenParams, create_token

UUID7_SESSION_ID = "018f0000-0000-7000-8000-000000000001"


def test_content_dependency_returns_parsed_list():
    parsed = content('[{"text": "hello"}]')

    assert parsed == [{"text": "hello"}]


def test_sender_name_header_is_required():
    parameters = app.openapi()["paths"]["/chat"]["post"]["parameters"]
    sender_name = next(parameter for parameter in parameters if parameter["name"] == "x-sender-name")

    assert sender_name["in"] == "header"
    assert sender_name["required"] is True


def test_session_id_header_is_required_without_a_default_value():
    for path in ("/chat", "/chat/stop", "/answer"):
        parameters = app.openapi()["paths"][path]["post"]["parameters"]
        session_id = next(parameter for parameter in parameters if parameter["name"] == "x-session-id")
        assert session_id["in"] == "header"
        assert session_id["required"] is True
        assert "default" not in session_id["schema"]


def test_chat_sync_declares_no_session_id_header():
    parameters = app.openapi()["paths"]["/chat_sync"]["post"]["parameters"]

    assert all(parameter["name"] != "x-session-id" for parameter in parameters)


def test_session_id_header_accepts_uuidv7():
    assert session_id_header(UUID7_SESSION_ID) == UUID7_SESSION_ID


@pytest.mark.parametrize(
    "session_id",
    ["018f0000-0000-7000-8000-000000000002", UUID7_SESSION_ID],
)
@pytest.mark.parametrize("channel", ["web_client", "feishu"])
@pytest.mark.parametrize("json_requested", [False, True])
def test_chat_initializes_all_tools_for_every_session(
    tmp_path,
    monkeypatch,
    session_id,
    channel,
    json_requested,
    backend_openai_client,
):
    from xpeech.agent import execute as execute_module

    messages = []

    async def run(*, message, inbox):
        messages.append(message)
        yield {"event": "assistant", "context": "ok"}

    create = AsyncMock(return_value=SimpleNamespace(workspace=tmp_path, run=run))
    monkeypatch.setattr(execute_module.AgentRunner, "create", create)
    monkeypatch.setattr(settings.llm, "support_json_output", True)
    token = create_token(UserTokenParams(channel, user_id="user"))
    headers = {
        "Authorization": f"Bearer {token}",
        "x-session-id": session_id,
        "x-sender-name": "Alice",
    }

    text = "hello::请严格以JSON格式回复::" if json_requested else "hello"
    data = {"content": '[{"text":"' + text + '"}]'}
    response = TestClient(app).post(
        "/chat",
        headers=headers,
        data=data,
        files=[("files", ("report.txt", b"report content"))],
    )

    assert response.status_code == 200
    create.assert_awaited_once_with(
        "user", openai_client=backend_openai_client, not_interactive=False, channel=channel,
    )
    assert messages[0].session_id == session_id
    assert messages[0].channel == channel
    assert messages[0].json_output is json_requested
    [saved_file] = messages[0].files
    assert saved_file.is_relative_to(tmp_path)
    assert saved_file.read_bytes() == b"report content"


@pytest.mark.parametrize(
    "session_id",
    [
        None,
        "",
        " ",
        "chat-1",
        "default",
        "01234567-89ab-4def-8123-456789abcdef",
        UUID7_SESSION_ID.upper(),
        UUID7_SESSION_ID.replace("-", ""),
    ],
)
@pytest.mark.parametrize("path", ["/chat", "/chat/stop", "/answer"])
@pytest.mark.parametrize("channel", ["web_client", "feishu"])
def test_chat_rejects_missing_empty_or_invalid_session_ids(session_id, path, channel):
    token = create_token(UserTokenParams(channel, user_id="user"))
    headers = {
        "Authorization": f"Bearer {token}",
        "x-sender-name": "Alice",
    }
    if session_id is not None:
        headers["x-session-id"] = session_id
    response = TestClient(app).post(
        path,
        headers=headers,
        data={
            "content": '[{"text":"hello"}]', "answer": "yes", "interaction_id": "form-1", "interaction_type": "question",
        },
    )

    assert response.status_code == 422
    if session_id is None:
        assert any(error["loc"] == ["header", "x-session-id"] for error in response.json()["detail"])
        assert "x-session-id" not in response.headers
    else:
        assert response.json() == {"detail": "Invalid session_id"}


def test_unsupported_json_output_returns_http_error_before_starting_stream(monkeypatch):
    from xpeech.agent import execute as execute_module

    monkeypatch.setattr(settings.llm, "support_json_output", False)
    create = AsyncMock()
    monkeypatch.setattr(execute_module.AgentRunner, "create", create)
    token = create_token(UserTokenParams("web_client", user_id="user"))
    response = TestClient(app).post(
        "/chat",
        headers={
            "Authorization": f"Bearer {token}",
            "x-session-id": UUID7_SESSION_ID,
            "x-sender-name": "Alice",
        },
        data={"content": '[{"text":"hello::请严格以JSON格式回复::"}]'},
    )

    assert response.status_code == 400
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {"detail": "The configured model does not support JSON output"}
    create.assert_not_awaited()


def test_sender_name_header_decodes_and_rejects_blank_values():
    assert sender_name_header("demo-user") == "demo-user"
    assert sender_name_header("%E5%BC%A0%E4%B8%89") == "张三"

    with pytest.raises(HTTPException) as exc_info:
        sender_name_header("%20")

    assert exc_info.value.status_code == 422


@pytest.mark.asyncio
async def test_answer_wakes_only_the_matching_user_session():
    first = PendingAnswer(interaction_type="question")
    second = PendingAnswer(interaction_type="question")
    AgentLoop.PENDING_ANSWERS[("user", "chat-1")] = first
    AgentLoop.PENDING_ANSWERS[("user", "chat-2")] = second
    try:
        response = await submit_answer("user", "chat-1", "yes", first.interaction_id, first.interaction_type)
    finally:
        AgentLoop.PENDING_ANSWERS.clear()

    assert response == {"message": "Answer received"}
    assert first.answer == "yes"
    assert first.event.is_set()
    assert not second.event.is_set()

from datetime import UTC, datetime
import os

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from xpeech.agent.server.api import app
from xpeech.config.settings import settings
from xpeech.subapp.channel.web_client.dao import User
from xpeech.subapp.channel.web_client.history import JsonlEventHistoryRepository
from xpeech.subapp.channel.web_client.routes import proxy
from xpeech.utils.jwt_auth import ChannelToken, VerifyChannelToken, create_token, verify_token


@pytest.fixture
def chat_command_client(tmp_path, mock_builtin_skill_dirs, monkeypatch):
    monkeypatch.setattr(settings.path, "workspace_base_path", tmp_path)
    mock_builtin_skill_dirs([])
    workspace = tmp_path / "alice"
    workspace.mkdir()
    token = create_token(ChannelToken("web_client", user_id="alice"))
    return TestClient(app), workspace, {"Authorization": f"Bearer {token}"}


def test_catalog_returns_public_skills_and_real_commands(chat_command_client):
    client, workspace, headers = chat_command_client
    for name, internal in (("demo", False), ("private", True)):
        path = workspace / "skills" / name / "SKILL.md"
        path.parent.mkdir(parents=True)
        path.write_text(f"---\nname: {name}\ndescription: Describe {name}\ninternal: {str(internal).lower()}\n---\nInstructions")
    response = client.get("/chat_command", headers=headers, params={"user_id": "bob"})
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert {item["name"] for item in response.json()["commands"]} == {"help", "new", "clear", "feishu-auth", "mcp-auth"}
    assert response.json()["skills"] == [{
        "name": "demo", "description": "Describe demo",
    }]
    assert client.get("/chat_command").status_code == 401


def test_file_choices_use_name_prefixes_and_stay_in_the_users_workspace(chat_command_client, tmp_path):
    client, workspace, headers = chat_command_client
    (workspace / "Report.txt").write_text("report")
    (workspace / "old-report.txt").write_text("old report")
    (workspace / "Reports").mkdir()
    (workspace / "Reports" / "中文 文件.txt").write_text("nested")
    outside = tmp_path / "bob"
    outside.mkdir()
    (outside / "secret.txt").write_text("private")
    (workspace / "escape").symlink_to(outside, target_is_directory=True)
    (workspace / "secret-link.txt").symlink_to(outside / "secret.txt")
    (workspace / "loop").symlink_to(workspace / "loop")
    response = client.get("/files/list", params={"query": "rep", "user_id": "bob"}, headers=headers)
    assert response.status_code == 200
    assert response.json()["truncated"] is False
    assert [{key: item[key] for key in ("name", "path", "is_directory")} for item in response.json()["entries"]] == [
        {"name": "Reports", "path": "Reports", "is_directory": True},
        {"name": "Report.txt", "path": "Report.txt", "is_directory": False},
    ]
    entries = client.get("/files/list", headers=headers).json()["entries"]
    assert {item["name"] for item in entries} == {"Report.txt", "old-report.txt", "Reports"}
    nested = client.get("/files/list", params={"path": "Reports", "query": "中文"}, headers=headers)
    assert nested.json()["entries"][0]["path"] == "Reports/中文 文件.txt"
    for path in ("../bob", str(outside), "escape"):
        assert client.get("/files/list", params={"path": path}, headers=headers).status_code == 403
    assert client.get("/files/list", params={"path": "missing"}, headers=headers).status_code == 404
    assert client.get("/files/list").status_code == 401


def test_file_candidates_include_modification_dates_and_file_sizes(chat_command_client):
    client, workspace, headers = chat_command_client
    (workspace / "docs").mkdir()
    (workspace / "report.txt").write_bytes("内容".encode("utf-8"))
    (workspace / "empty.txt").touch()
    modified_at = datetime(2026, 11, 17, 6, 5, tzinfo=UTC)
    for name in ("docs", "report.txt", "empty.txt"):
        os.utime(workspace / name, (modified_at.timestamp(), modified_at.timestamp()))
    response = client.get("/files/list", headers=headers)
    assert response.status_code == 200
    entries = {item["name"]: item for item in response.json()["entries"]}
    assert {name: item["modified_at"] for name, item in entries.items()} == {
        name: modified_at.isoformat() for name in ("docs", "report.txt", "empty.txt")
    }
    assert entries["docs"]["is_directory"] is True and entries["docs"]["size"] is None
    assert entries["report.txt"]["is_directory"] is False and entries["report.txt"]["size"] == 6
    assert entries["empty.txt"]["is_directory"] is False and entries["empty.txt"]["size"] == 0


def test_file_choices_limit_results_and_handle_new_workspaces(chat_command_client):
    client, workspace, headers = chat_command_client
    for index in range(105):
        (workspace / f"file-{index:03}.txt").touch()
    result = client.get("/files/list", headers=headers).json()
    assert len(result["entries"]) == 100
    assert result["truncated"] is True
    second_page = client.get("/files/list", headers=headers, params={"offset": 100}).json()
    assert len(second_page["entries"]) == 5
    assert second_page["truncated"] is False
    assert not {item["path"] for item in result["entries"]} & {item["path"] for item in second_page["entries"]}
    assert client.get("/files/list", headers=headers, params={"offset": -1}).status_code == 422
    token = create_token(ChannelToken("web_client", user_id="new-user"))
    assert client.get("/files/list", headers={"Authorization": f"Bearer {token}"}).json() == {
        "entries": [], "truncated": False,
    }
    assert (workspace.parent / "new-user").is_dir()


def test_workspace_root_cannot_redirect_to_another_user(chat_command_client, tmp_path):
    client, workspace, _ = chat_command_client
    (tmp_path / "alias").symlink_to(workspace, target_is_directory=True)
    token = create_token(ChannelToken("web_client", user_id="alias"))
    headers = {"Authorization": f"Bearer {token}"}
    assert client.get("/files/list", headers=headers).status_code == 403


@pytest.mark.parametrize("identity", ["jwt", "cookie"])
@pytest.mark.parametrize("endpoint", ["chat_command", "files/list"])
@pytest.mark.parametrize("status_code", [200, 403])
def test_chat_command_proxy_preserves_auth_query_and_errors(tmp_path, monkeypatch, identity, endpoint, status_code):
    token = create_token(ChannelToken("web_client", user_id="alice"))
    if identity == "jwt":
        user = verify_token(VerifyChannelToken(token))
    else:
        user = User(user_id="alice", username="Alice", password_hash="unused")

    def current_user():
        return user

    web_app = FastAPI()
    web_app.include_router(proxy.create_proxy_router(
        "http://backend.test", current_user, current_user, JsonlEventHistoryRepository(tmp_path), "test_cookie",
    ))

    def respond(request):
        assert request.url.path == f"/{endpoint}"
        assert request.url.params["query"] == "中文"
        forwarded = request.headers["authorization"].removeprefix("Bearer ")
        assert verify_token(VerifyChannelToken(forwarded)).user_id == "alice"
        if identity == "jwt":
            assert forwarded == token
        return httpx.Response(status_code, json={"result": "choices"})

    client_class = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client_class(
        transport=httpx.MockTransport(respond), **kwargs,
    ))
    response = TestClient(web_app).get(f"/api/{endpoint}", params={"query": "中文"})
    assert response.status_code == status_code
    assert response.json() == {"result": "choices"}
    assert response.headers["cache-control"] == "no-store"

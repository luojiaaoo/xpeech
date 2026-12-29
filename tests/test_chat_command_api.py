import json
import os
import time
from datetime import UTC, datetime
from functools import partial
from unittest.mock import AsyncMock

import anyio
import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlmodel import create_engine

from xpeech.agent.commands import feishu as feishu_auth
from xpeech.agent.loop import AgentLoop
from xpeech.agent.server.api import app
from xpeech.config.settings import ToolConfig, settings
from xpeech.subapp.channel.feishu.formatting import FeishuEventFormatter
from xpeech.subapp.channel.schema import ChatEvent
from xpeech.subapp.channel.web_client.dao import User
from xpeech.subapp.channel.web_client.history import JsonlEventHistoryRepository
from xpeech.subapp.channel.web_client.routes import proxy
from xpeech.subapp.lark_token_manager import app as token_manager
from xpeech.utils.jwt_auth import (
    MCP_TOKEN_MANAGER_AUDIENCE,
    ChannelToken,
    VerifyChannelToken,
    VerifyInternalUserToken,
    create_token,
    verify_token,
)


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
        "name": "demo", "description": "Describe demo", "sandbox_filepath": str(workspace / "skills/demo/SKILL.md"),
    }]
    assert client.get("/chat_command").status_code == 401


@pytest.mark.parametrize(("channel", "state"), [
    ("feishu", "mixed"), ("web_client", "mixed"), ("feishu", "authorized"), ("web_client", "empty"),
])
@pytest.mark.parametrize("callback_public", [False, True])
def test_mcp_auth_chat_command(chat_command_client, backend_openai_client, monkeypatch, channel, state, callback_public):
    client, _, _ = chat_command_client
    server = {"transport": "streamable-http", "url": "https://mcp.example.test", "oauth2": {}}
    long_description = "订单" * 40
    servers = {
        "crm": {
            **server,
            "description": "  查询客户\n  |  联系记录  ",
            "filter": f'channel("{channel}") and org("研发/") and user_id("alice")',
        },
        "orders": {**server, "description": long_description},
        "authorized": server,
        "failed": server,
        "hidden": {**server, "filter": 'user_id("bob")'},
        "public": {"transport": "streamable-http", "url": "https://public.example.test"},
    }
    monkeypatch.setattr(app.state, "token_manager_url", "http://manager:7884", raising=False)
    monkeypatch.setattr(settings, "tool", ToolConfig(
        mcp={
            "token_manager_callback_url": "https://tokens.example.org/mcp/oauth2/callback",
            "token_manager_callback_public": callback_public,
        },
        mcp_servers={} if state == "empty" else servers,
    ))
    monkeypatch.setattr(type(settings.extra_user_info), "resolve_user_organization", AsyncMock(return_value="研发/平台"))
    monkeypatch.setattr("xpeech.agent.tools.mcp_client.MCPServerRegistration._get_tool_bindings", AsyncMock(return_value=[]))
    calls = []

    def respond(request):
        assert request.url == "http://manager:7884/v1/token/resolve"
        token = request.headers["authorization"].removeprefix("Bearer ")
        assert verify_token(VerifyInternalUserToken(token, MCP_TOKEN_MANAGER_AUDIENCE)).user_id == "alice"
        payload = json.loads(request.content)
        assert payload["start_authorization"] is True
        name = payload["mcp_name"]
        calls.append(name)
        if state == "authorized" or name == "authorized":
            return httpx.Response(200, json={"access_token": "secret"})
        if name == "failed":
            return httpx.Response(502, json={"detail": "secret"})
        detail = {"type": "authorization_required"}
        if name == "crm":
            detail["grant_type"] = "authorization_code"
            detail["authorization_url"] = "https://auth.example.test/authorize?code=(ABCD)&scope=a|b"
        else:
            detail["grant_type"] = "device_code"
            detail["authorization_url"] = "https://auth.example.test/device"
            detail["user_code"] = "1234"
        return httpx.Response(428, json={"detail": detail})

    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(respond)))
    token = create_token(ChannelToken(channel, user_id="alice"))
    response = client.post("/chat", headers={
        "Authorization": f"Bearer {token}", "x-user-id": "bob", "x-sender-name": "Alice",
        "x-session-id": "00000000-0000-7000-8000-000000000000",
    }, data={"content": json.dumps([{"text": "/mcp-auth bob"}])})
    assert response.status_code == 200
    user, command = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert command["event"] == "command" and command["turn_id"] == user["turn_id"]
    backend_openai_client.chat.completions.create.assert_not_awaited()
    if state == "empty":
        assert not calls
        assert json.loads(command["context"]) == {"type": "raw", "content": "当前没有可用的 OAuth2 MCP 服务。"}
        return
    assert sorted(calls) == ["authorized", "crm", "failed", "orders"]
    header = "| MCP 名称 | 授权链接 | 描述 | 需要内网 |\n| --- | --- | --- | --- |\n"
    crm_description = r"查询客户 \| 联系记录"
    orders_description = long_description[:59] + "…"
    if state == "authorized":
        content = header + (
            f"| crm | 已授权 | {crm_description} |  |\n"
            f"| orders | 已授权 | {orders_description} |  |\n"
            "| authorized | 已授权 | — |  |\n"
            "| failed | 已授权 | — |  |"
        )
    else:
        intranet = "" if callback_public else "✓"
        content = header + (
            "| crm | [去授权](https://auth.example.test/authorize?code=%28ABCD%29&scope=a%7Cb) "
            f"| {crm_description} | {intranet} |\n"
            "| orders | [去授权](https://auth.example.test/device) 请在授权页面输入用户码 1234。 "
            f"| {orders_description} |  |\n"
            "| authorized | 已授权 | — |  |\n"
            "| failed | 暂时无法获取授权链接，请稍后重试。 | — |  |"
        )
    assert json.loads(command["context"]) == {"type": "markdown", "content": content}
    card, _ = FeishuEventFormatter()._format_chat_event(ChatEvent.model_validate(command))
    assert card["card"]["body"]["elements"][0]["content"] == f"**[命令]**\n\n{content}"


@pytest.mark.parametrize("prior_grant", [
    "missing", "manual_code", "partial", "expired", "authorized", "refreshable", "revoked", "reduced_scopes",
    "expired_refresh_with_valid_access", "missing_refresh_with_valid_access",
])
def test_feishu_auth_chat_command(chat_command_client, backend_openai_client, tmp_path, monkeypatch, prior_grant):
    # Keep background MCP discovery from using the token manager's HTTP mock.
    monkeypatch.setattr(settings.tool, "mcp_servers", {})
    client, _, headers = chat_command_client
    scopes = feishu_auth.FEISHU_AUTH_SCOPES
    assert len(scopes) == len(set(scopes))
    assert "task:comment:read" in scopes
    assert "vc:meeting.bot.join:write" not in scopes
    assert "vc:meeting.realtime:read" not in scopes
    engine = create_engine(f"sqlite:///{tmp_path / 'lark.db'}")
    try:
        token_manager.DeviceAuthorization.metadata.create_all(engine)
        store = token_manager.TokenStore(engine)
        monkeypatch.setattr(token_manager, "store", store)
        now = int(time.time())
        if prior_grant not in {"missing", "manual_code"}:
            valid_access = prior_grant in {
                "authorized", "expired_refresh_with_valid_access", "missing_refresh_with_valid_access",
            }
            expired_refresh = prior_grant in {"expired", "expired_refresh_with_valid_access"}
            existing_scopes = set(scopes)
            if prior_grant == "partial":
                existing_scopes.remove("task:comment:read")
            store.update_session("alice", {
                "scope": " ".join(sorted(existing_scopes)),
                "access_token": "access",
                "refresh_token": None if prior_grant == "missing_refresh_with_valid_access" else "refresh",
                "access_expires_at": now + (3600 if valid_access else -60),
                "refresh_expires_at": now + (-60 if expired_refresh else 3600),
                "status": "authorized",
            }, create=True)
        refreshed_scopes = scopes[:-1] if prior_grant == "reduced_scopes" else scopes
        refresh_post = AsyncMock(return_value={
            "access_token": "new-access", "refresh_token": "new-refresh",
            "scope": " ".join(refreshed_scopes),
        })
        if prior_grant == "revoked":
            refresh_post.side_effect = RuntimeError("invalid_grant")
        monkeypatch.setattr(token_manager, "_form_post", refresh_post)
        url = "https://accounts.feishu.cn/device?code=(ABCD)"
        link = "[打开飞书授权页面](https://accounts.feishu.cn/device?code=%28ABCD%29)"
        if prior_grant == "manual_code":
            url = "https://accounts.feishu.cn/device"
            link = "[打开飞书授权页面](https://accounts.feishu.cn/device) 请在授权页面输入用户码 ABCD。"
        device_code = AsyncMock(return_value={
            "device_code": "private", "verification_uri_complete": url, "user_code": "ABCD",
            "verification_uri": "https://accounts.feishu.cn/device",
        })
        monkeypatch.setattr(token_manager, "_request_device_code", device_code)
        monkeypatch.setattr(token_manager, "_schedule_poll", lambda user_id: None)
        manager_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=token_manager.app))
        monkeypatch.setattr(feishu_auth.httpx, "AsyncClient", lambda **kwargs: manager_client)
        monkeypatch.setenv("XPEECH_TOKEN_MANAGER_URL", "http://token-manager:7883/")
        model_chat = AsyncMock(side_effect=AssertionError("Authorization must bypass the model"))
        monkeypatch.setattr(AgentLoop, "chat", model_chat)

        response = client.post("/chat", headers={
            **headers,
            "x-session-id": "00000000-0000-7000-8000-000000000000",
            "x-sender-name": "Alice",
            "x-user-id": "bob",
        }, data={"content": json.dumps([{"text": " /feishu-auth\n授权给 bob"}])})

        assert response.status_code == 200
        user, command = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        assert user["event"] == "user"
        assert user["turn_id"] == command["turn_id"]
        assert command["event"] == "command"
        assert set(command) == {"event", "context", "turn_id"}
        assert store.row("bob") is None
        model_chat.assert_not_awaited()
        if prior_grant in {"refreshable", "revoked", "reduced_scopes"}:
            refresh_post.assert_awaited_once()
        else:
            refresh_post.assert_not_awaited()
        if prior_grant in {
            "authorized", "refreshable", "expired_refresh_with_valid_access", "missing_refresh_with_valid_access",
        }:
            device_code.assert_not_awaited()
            assert json.loads(command["context"]) == {"type": "raw", "content": "已授权全部预设飞书权限。"}
        else:
            device_code.assert_awaited_once_with(sorted((*scopes, "offline_access")))
            assert json.loads(command["context"]) == {"type": "markdown", "content": link}
            card, _ = FeishuEventFormatter()._format_chat_event(ChatEvent.model_validate(command))
            [element] = card["card"]["body"]["elements"]
            assert element["tag"] == "markdown"
            assert link in element["content"]
    finally:
        engine.dispose()


def test_skill_catalog_orders_filtered_builtins_then_workspace_then_public_builtins(chat_command_client, mock_builtin_skill_dirs, tmp_path, monkeypatch):
    client, workspace, headers = chat_command_client
    builtins = []
    for name, expression in (
        ("z-public", None), ("channel-match", 'channel("web_client")'),
        ("a-public", None), ("org-match", 'org("公司/研发/")'),
        ("denied", 'channel("crm")'),
    ):
        directory = tmp_path / "builtins" / name
        directory.mkdir(parents=True)
        filter_line = f"filter: {expression}\n" if expression else ""
        (directory / "SKILL.md").write_text(f"---\nname: {name}\n{filter_line}---\nBody")
        builtins.append(directory)
    mock_builtin_skill_dirs(builtins)
    monkeypatch.setattr(type(settings.extra_user_info), "resolve_user_organization", AsyncMock(return_value="公司/研发/平台"))
    for name, expression in (("workspace-denied", "False"), ("workspace-match", "True"), ("workspace-public", None)):
        path = workspace / "skills" / name / "SKILL.md"
        path.parent.mkdir(parents=True)
        filter_line = f"filter: '{expression}'\n" if expression else ""
        path.write_text(f"---\nname: {name}\n{filter_line}---\nBody")
    expected = ["channel-match", "org-match", "workspace-denied", "workspace-match", "workspace-public", "z-public", "a-public"]
    assert [item["metadata"]["name"] for item in client.get("/skills", headers=headers).json()] == expected
    assert [item["name"] for item in client.get("/chat_command", headers=headers).json()["skills"]] == expected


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


@pytest.mark.parametrize(("endpoint", "params"), [
    ("/files/search", {"query": "*"}),
    ("/files/list", {}),
    ("/files/list", {"initial_load": True}),
])
def test_file_candidates_include_modification_dates_and_file_sizes(chat_command_client, endpoint, params):
    client, workspace, headers = chat_command_client
    (workspace / "docs").mkdir()
    (workspace / "report.txt").write_bytes("内容".encode("utf-8"))
    (workspace / "empty.txt").touch()
    modified_at = datetime(2026, 11, 17, 6, 5, tzinfo=UTC)
    for name in ("docs", "report.txt", "empty.txt"):
        os.utime(workspace / name, (modified_at.timestamp(), modified_at.timestamp()))
    response = client.get(endpoint, headers=headers, params=params)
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
    matches = client.get("/files/search", headers=headers, params={"query": "file-*"}).json()
    assert len(matches["entries"]) == 100
    assert matches["truncated"] is True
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


@pytest.mark.usefixtures("backend_openai_client")
def test_workspace_routes_reject_workspace_roots_linked_to_another_user(chat_command_client, tmp_path):
    client, _, _ = chat_command_client
    other = tmp_path / "bob"
    other.mkdir()
    (other / "private.txt").write_text("private")
    (tmp_path / "alias").symlink_to(other, target_is_directory=True)
    token = create_token(ChannelToken("web_client", user_id="alias"))
    headers = {"Authorization": f"Bearer {token}"}
    for endpoint, params in (
        ("/files/list", {}), ("/files/search", {"query": "*"}), ("/files", {"path": "private.txt"}),
        ("/skills", {}), ("/chat_command", {}),
    ):
        assert client.get(endpoint, headers=headers, params=params).status_code == 403
    chat_headers = {
        **headers, "x-sender-name": "Alias", "x-session-id": "00000000-0000-7000-8000-000000000000",
    }
    data = {"content": '[{"text": "hello"}]'}
    for endpoint in ("/chat", "/chat_sync"):
        for files in (None, [("files", ("note.txt", b"attachment"))]):
            response = client.post(endpoint, headers=chat_headers, data=data, files=files)
            assert response.status_code == 403
            assert response.json() == {"detail": "User workspace must not redirect to another directory"}
    assert client.get("/chat/status", headers=chat_headers).json() == {"active": False}


def test_file_search_matches_names_recursively_and_stays_in_user_workspace(chat_command_client, tmp_path):
    client, workspace, headers = chat_command_client
    (workspace / "docs" / "nested").mkdir(parents=True)
    (workspace / "Report.txt").touch()
    (workspace / "docs" / "nested" / "report-final.txt").touch()
    (workspace / "docs" / "old-report.txt").touch()
    outside = tmp_path / "bob"
    outside.mkdir()
    (outside / "report-secret.txt").touch()
    (workspace / "report-escape").symlink_to(outside, target_is_directory=True)
    (workspace / "report-secret.txt").symlink_to(outside / "report-secret.txt")
    (workspace / "report-loop").symlink_to(workspace / "report-loop")
    response = client.get("/files/search", headers=headers, params={"query": "rep*", "user_id": "bob"})
    assert response.status_code == 200
    assert {item["path"] for item in response.json()["entries"]} == {"Report.txt", "docs/nested/report-final.txt"}
    folders = client.get("/files/search", headers=headers, params={"query": "docs"}).json()["entries"]
    assert [(item["path"], item["is_directory"]) for item in folders] == [("docs", True)]
    assert client.get("/files/search", headers=headers, params={"query": "../bob/rep"}).status_code == 403
    assert client.get("/files/search", headers=headers, params={"query": ""}).status_code == 422
    assert client.get("/files/search", headers=headers).status_code == 422
    assert client.get("/files/search", params={"query": "rep"}).status_code == 401


@pytest.mark.parametrize(("query", "expected"), [
    ("*.PY", {"main.py", "src/a.py", "src/nested/b.py", "docs/aabbcc.py"}),
    ("src/*.py", set()),
    ("**/*.py", set()),
    ("[ab].py", {"src/a.py", "src/nested/b.py"}),
    ("report?.txt", {"report1.txt"}),
    ("main.py", {"main.py"}),
    ("main", set()),
    ("*bb*", {"docs/aabbcc.py"}),
    ("src", {"src"}),
    ("*src*", {"src"}),
    ("a**.py", {"src/a.py", "docs/aabbcc.py"}),
    ("[", set()),
])
def test_file_search_fnmatch_patterns_match_only_names(chat_command_client, query, expected):
    client, workspace, headers = chat_command_client
    for name in ("main.py", "main.py.bak", "src/a.py", "src/nested/b.py", "report1.txt", "report12.txt", "docs/aabbcc.py"):
        path = workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    response = client.get("/files/search", headers=headers, params={"query": query})
    assert response.status_code == 200
    assert {item["path"] for item in response.json()["entries"]} == expected


def test_search_prunes_internal_directories_but_tree_can_browse_them(chat_command_client, monkeypatch):
    client, workspace, headers = chat_command_client
    excluded = {
        ".git", ".idea", ".vscode", ".venv", ".local_lib", "node_modules", "__pycache__", ".cache",
        "site-packages", "dist-packages",
    }
    for directory in sorted(excluded):
        path = workspace / directory / "internal.txt"
        path.parent.mkdir(parents=True)
        path.touch()
    for name in (
        "docs/report.md", "docs/node_modules/internal.txt", ".notes/readme.md", "build/result.pdf", "dist/report.html",
        "home/.local/lib/python3.12/site-packages/internal.py", "usr/lib/python3/dist-packages/internal.py", "src/main.py",
    ):
        path = workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (workspace / "git-alias").symlink_to(workspace / ".git", target_is_directory=True)
    (workspace / "internal-link.txt").symlink_to(workspace / ".git" / "internal.txt")
    (workspace / ".DS_Store").touch()
    walk = anyio.Path.walk
    visited = []

    async def track_walk(path, **kwargs):
        async for directory, dirs, files in walk(path, **kwargs):
            visited.append(directory.relative_to(workspace).parts)
            yield directory, dirs, files

    monkeypatch.setattr(anyio.Path, "walk", track_walk)
    response = client.get("/files/search", headers=headers, params={"query": "*"})
    assert response.status_code == 200
    paths = {item["path"] for item in response.json()["entries"]}
    assert {"docs/report.md", ".notes/readme.md", "build/result.pdf", "dist/report.html", "src/main.py"} <= paths
    assert all(not excluded.intersection(path.split("/")) for path in paths)
    assert "git-alias" not in paths
    assert "internal-link.txt" not in paths
    assert ("docs",) in visited
    assert all(not excluded.intersection(parts) for parts in visited)
    assert ("git-alias",) not in visited
    for query in (".git", "node_modules", "site-packages", "dist-packages", "internal.py", "git-alias", "internal-link.txt"):
        assert client.get("/files/search", headers=headers, params={"query": query}).json() == {
            "entries": [], "truncated": False,
        }
    listed = client.get("/files/list", headers=headers).json()["entries"]
    assert excluded <= {item["name"] for item in listed}
    suggestions = client.get("/files/list", headers=headers, params={"initial_load": True}).json()
    assert suggestions["truncated"] is False
    assert {item["path"] for item in suggestions["entries"]} == {"docs", ".notes", "build", "dist", "home", "usr", "src"}
    for directory in sorted(excluded):
        entries = client.get("/files/list", headers=headers, params={"path": directory}).json()["entries"]
        assert [item["name"] for item in entries] == ["internal.txt"]
        assert client.get("/files/list", headers=headers, params={
            "path": directory, "initial_load": True,
        }).json() == {"entries": [], "truncated": False}


@pytest.mark.parametrize("gopath", ["home/go", "custom-gopath"])
def test_go_package_caches_are_pruned_from_search_and_initial_load(chat_command_client, monkeypatch, gopath):
    client, workspace, headers = chat_command_client
    caches = {f"{gopath}/pkg/mod", f"{gopath}/pkg/sum"}
    for directory in caches:
        path = workspace / directory / "cache/download/memory.go"
        path.parent.mkdir(parents=True)
        path.touch()
    sources = {f"{gopath}/src/memory.go", "docs/mod/memory.go", "docs/pkg/memory.go", "docs/go/memory.go"}
    for name in sources:
        path = workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (workspace / "cache-alias").symlink_to(workspace / gopath / "pkg/mod", target_is_directory=True)
    (workspace / "memory-link.go").symlink_to(workspace / gopath / "pkg/mod/cache/download/memory.go")
    walk = anyio.Path.walk
    visited = []

    async def track_walk(path, **kwargs):
        async for directory, dirs, files in walk(path, **kwargs):
            visited.append(directory.relative_to(workspace).as_posix())
            yield directory, dirs, files

    monkeypatch.setattr(anyio.Path, "walk", track_walk)
    response = client.get("/files/search", headers=headers, params={"query": "*"})
    assert response.status_code == 200
    paths = {item["path"] for item in response.json()["entries"]}
    assert sources <= paths
    assert not {"cache-alias", "memory-link.go"} & paths
    assert all(not any(path == cache or path.startswith(f"{cache}/") for cache in caches) for path in paths | set(visited))
    assert f"{gopath}/pkg" in visited
    assert client.get("/files/list", headers=headers, params={
        "path": f"{gopath}/pkg", "initial_load": True,
    }).json() == {"entries": [], "truncated": False}
    initial = client.get("/files/list", headers=headers, params={"initial_load": True}).json()["entries"]
    assert not {"cache-alias", "memory-link.go"} & {item["path"] for item in initial}
    for directory in caches:
        assert client.get("/files/list", headers=headers, params={
            "path": directory, "initial_load": True,
        }).json() == {"entries": [], "truncated": False}
        entries = client.get("/files/list", headers=headers, params={"path": directory}).json()["entries"]
        assert [item["name"] for item in entries] == ["cache"]


def test_initial_load_filters_entries_before_pagination(chat_command_client):
    client, workspace, headers = chat_command_client
    for name in (".git", ".venv", ".idea", ".vscode", "node_modules"):
        (workspace / name).mkdir()
    for index in range(105):
        (workspace / f"file-{index:03}.txt").touch()
    first = client.get("/files/list", headers=headers, params={"initial_load": True}).json()
    second = client.get("/files/list", headers=headers, params={
        "initial_load": True, "offset": 100,
    }).json()
    assert len(first["entries"]) == 100 and first["truncated"] is True
    assert len(second["entries"]) == 5 and second["truncated"] is False
    assert {item["name"] for item in first["entries"] + second["entries"]} == {
        f"file-{index:03}.txt" for index in range(105)
    }


def test_search_stops_walking_after_enough_matches(chat_command_client, monkeypatch):
    client, workspace, headers = chat_command_client
    names = [f"file-{index}.txt" for index in range(120)]
    for name in names:
        (workspace / name).touch()

    async def bounded_walk(path, **kwargs):
        yield path, [], names
        raise AssertionError("Search must stop walking after finding 101 matches")

    monkeypatch.setattr(anyio.Path, "walk", bounded_walk)
    result = client.get("/files/search", headers=headers, params={"query": "*.txt"}).json()
    assert len(result["entries"]) == 100
    assert result["truncated"] is True


@pytest.mark.parametrize("identity", ["cookie", "jwt"])
@pytest.mark.parametrize("endpoint", ["chat_command", "files/list", "files/search"])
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

"""Custom JWT channels select public and matching Skill/MCP resources."""

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import jwt
import pytest
from fastapi.testclient import TestClient

from xpeech.agent.prompt.system import build_context_messages
from xpeech.agent.runner import AgentRunner
from xpeech.agent.server.api import app
from xpeech.agent.skills.skill import SkillsLoader
from xpeech.agent.tools import mcp_client, registry
from xpeech.config.settings import JWTChannelConfig, JWTConfig, MCPServerSettings, ToolConfig, settings

CRM_KEY = "crm-channel-key-that-is-at-least-32-characters"
ERP_KEY = "erp-channel-key-that-is-at-least-32-characters"
UUID7_SESSION_ID = "018f0000-0000-7000-8000-000000000001"


@pytest.fixture
def channels(monkeypatch):
    channels = {
        **settings.jwt.channels,
        "crm": JWTChannelConfig(secret_key=CRM_KEY),
        "erp": JWTChannelConfig(secret_key=ERP_KEY),
    }
    monkeypatch.setattr(settings.jwt, "channels", channels)
    return channels


@pytest.mark.asyncio
async def test_channel_prompt_replaces_identity_and_appends_custom_prompt(channels, monkeypatch, tmp_path):
    monkeypatch.setattr(settings.llm, "system_identity_prompt", "Global identity")
    monkeypatch.setattr(settings.llm, "custom_system_prompt", "Global custom prompt")
    channels["crm"].system_identity_prompt = "CRM identity"
    channels["crm"].custom_system_prompt = "CRM custom prompt"

    context = await build_context_messages(tmp_path, channel="crm")
    prompt = context.system_message["content"]

    assert "<identity>\nCRM identity" in prompt
    assert "Global identity" not in prompt
    assert prompt.index("<instructions>") < prompt.index("Global custom prompt")
    assert prompt.index("Global custom prompt") < prompt.index("CRM custom prompt") < prompt.index("</instructions>")

    fallback = (await build_context_messages(tmp_path, channel="erp")).system_message["content"]
    assert "<identity>\nGlobal identity" in fallback
    assert "Global custom prompt" in fallback
    assert "CRM custom prompt" not in fallback


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["feishu", "web_client"])
async def test_only_feishu_system_prompt_includes_scheduled_task_instructions(tmp_path, channel):
    context = await build_context_messages(tmp_path, channel=channel)
    prompt = context.system_message["content"]

    assert ("Scheduled tasks run in non-interactive mode" in prompt) == (channel == "feishu")
    assert ("ask them to run the same task manually in the current Feishu chat" in prompt) == (channel == "feishu")


@pytest.mark.parametrize("name", ["internal", "", "bad name"])
def test_custom_channels_reject_reserved_or_invalid_names(name):
    config = settings.jwt.model_dump()
    config["channels"] = {name: {"secret_key": CRM_KEY}}

    with pytest.raises(ValueError, match="channel names"):
        JWTConfig.model_validate(config)


@pytest.mark.parametrize("key_source", ["internal", "web_client", "feishu"])
def test_custom_channel_cannot_reuse_builtin_key(key_source):
    config = settings.jwt.model_dump()
    secret_key = config["secret_key"] if key_source == "internal" else config["channels"][key_source]["secret_key"]
    config["channels"]["crm"] = {"secret_key": secret_key}

    with pytest.raises(ValueError, match="distinct values"):
        JWTConfig.model_validate(config)


def test_custom_channels_cannot_share_keys():
    config = settings.jwt.model_dump()
    config["channels"] = {name: {"secret_key": CRM_KEY} for name in ["crm", "erp"]}
    with pytest.raises(ValueError, match="distinct values"):
        JWTConfig.model_validate(config)


@pytest.mark.parametrize("session_id", ["00000000-0000-7000-8000-000000000000", UUID7_SESSION_ID])
def test_custom_channel_can_get_token_and_use_business_endpoints(channels, session_id):
    client = TestClient(app)
    response = client.post("/token", auth=("crm", CRM_KEY), data={"username": "tag-test"})
    assert response.status_code == 200
    token = response.json()["access_token"]
    assert jwt.get_unverified_header(token)["kid"] == "crm"
    headers = {
        "Authorization": f"Bearer {token}",
        "x-session-id": session_id,
    }
    assert client.post("/answer_question", data={"answer": "ok"}, headers=headers).status_code == 200
    assert client.get("/statistics", headers=headers).status_code == 401
    assert client.post("/internal/scheduled-run", headers=headers).status_code == 404


def test_custom_channel_rejects_wrong_key(channels):
    token = jwt.encode(
        {"exp": datetime.now(UTC) + timedelta(seconds=60)},
        ERP_KEY,
        algorithm=settings.jwt.algorithm,
        headers={"kid": "crm"},
    )
    response = TestClient(app).post(
        "/answer_question",
        data={"answer": "ok"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 401


def test_skill_api_filters_using_channel_and_profile(
    channels,
    mock_builtin_skill_dirs, monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(settings.path, "workspace_base_path", tmp_path)
    builtin_dirs = []
    for name, filter_expr in [
        ("public", None),
        ("crm-skill", 'channel("crm")'),
        ("erp-skill", 'channel("erp")'),
        ("shared", 'channel("crm", "erp")'),
        ("web-skill", 'channel("web_client")'),
        ("crm-finance", 'channel("crm") and profile("finance")'),
    ]:
        skill_file = tmp_path / "builtin" / name / "SKILL.md"
        skill_file.parent.mkdir(parents=True)
        filter_line = f"filter: {filter_expr}\n" if filter_expr else ""
        skill_file.write_text(f"---\nname: {name}\n{filter_line}---\n# {name}\n")
        builtin_dirs.append(skill_file.parent)
    mock_builtin_skill_dirs(builtin_dirs)
    for name, filter_expr in [("user-public", None), ("user-crm", 'channel("crm")'), ("user-erp", 'channel("erp")')]:
        skill_file = tmp_path / "tag-user" / "skills" / name / "SKILL.md"
        skill_file.parent.mkdir(parents=True)
        filter_line = f"filter: {filter_expr}\n" if filter_expr else ""
        skill_file.write_text(f"---\nname: {name}\n{filter_line}---\n# {name}\n")

    client = TestClient(app)

    def visible_skills(kid, key, *, params=None, **extra_claims):
        token = jwt.encode(
            {"exp": datetime.now(UTC) + timedelta(seconds=60), "sub": "tag-user", **extra_claims},
            key,
            algorithm=settings.jwt.algorithm,
            headers={"kid": kid},
        )
        response = client.get(
            "/skills",
            params=params,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 200
        return {skill["metadata"]["name"] for skill in response.json()}

    # 工作区技能由用户自己放置，不受过滤表达式限制；内置技能仍按渠道过滤。
    all_user_skills = {"user-public", "user-crm", "user-erp"}
    crm_skills = all_user_skills | {"public", "crm-skill", "shared"}
    assert visible_skills("crm", CRM_KEY, channel="erp", profile="finance") == crm_skills
    assert visible_skills("crm", CRM_KEY, params={"profile": "Finance"}) == crm_skills
    assert visible_skills("crm", CRM_KEY, params={"profile": "finance"}) == crm_skills | {"crm-finance"}
    assert visible_skills("erp", ERP_KEY, params={"profile": "finance"}) == all_user_skills | {
        "public", "erp-skill", "shared",
    }
    assert visible_skills(
        "web_client", settings.jwt.channels["web_client"].secret_key, channel="crm"
    ) == all_user_skills | {"public", "web-skill"}


@pytest.mark.asyncio
async def test_generic_skill_tags_do_not_restrict_channel_access(mock_builtin_skill_dirs, monkeypatch, tmp_path):
    skill_dir = tmp_path / "builtin" / "classified"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("---\nname: classified\ntags: [finance, 'Long Form']\n---\n# Instructions\n")
    mock_builtin_skill_dirs([skill_dir])

    [skill] = await SkillsLoader(tmp_path, channel="web_client").list_skill_info()
    assert skill.metadata.filter is None
    assert skill.metadata.kwargs["tags"] == ["finance", "Long Form"]


@pytest.mark.parametrize("path, not_interactive", [("/chat", False), ("/chat_sync", True)])
@pytest.mark.parametrize("session_id", ["00000000-0000-7000-8000-000000000000", UUID7_SESSION_ID])
def test_chat_passes_verified_channel_and_profile_to_registration(
    channels,
    monkeypatch,
    tmp_path,
    path,
    not_interactive,
    session_id,
):
    created = []

    async def run(message):
        yield {"event": "assistant", "context": "ok"}

    async def run_not_interactive(message):
        return [event async for event in run(message)]

    async def create(user_id, **kwargs):
        created.append((user_id, kwargs))
        return SimpleNamespace(workspace=tmp_path, run=run, run_not_interactive=run_not_interactive)

    monkeypatch.setattr(AgentRunner, "create", create)
    token = jwt.encode(
        {
            "exp": datetime.now(UTC) + timedelta(seconds=60),
            "sub": "tag-user",
            "channel": "erp",

        },
        CRM_KEY,
        algorithm=settings.jwt.algorithm,
        headers={"kid": "crm"},
    )
    headers = {
        "Authorization": f"Bearer {token}",
        "x-session-id": session_id,
        "x-sender-name": "test",
    }
    response = TestClient(app).post(
        path,
        headers=headers,
        data={
            "content": '[{"text":"hello"}]',
            "session_metadata": '{"channel":"erp","channel_name":"erp","channel_tag":"erp","profile":"hr"}',
            "profile": "finance",
        },
    )
    assert response.status_code == 200
    assert created == [("tag-user", {"not_interactive": not_interactive, "channel": "crm", "profile": "finance"})]


@pytest.mark.parametrize("source", ["builtin", "workspace"])
@pytest.mark.asyncio
async def test_always_skill_filter_restricts_builtin_skills_only(mock_builtin_skill_dirs, monkeypatch, tmp_path, source):
    skill_root = tmp_path / "builtin" if source == "builtin" else tmp_path / "skills"
    skill_file = skill_root / "dedicated" / "SKILL.md"
    skill_file.parent.mkdir(parents=True)
    expression = 'channel("crm") and profile("finance")'
    skill_file.write_text(f'---\nname: dedicated\nfilter: {expression}\nalways: true\n---\n# CRM instructions')
    builtin_dirs = [skill_file.parent] if source == "builtin" else []
    mock_builtin_skill_dirs(builtin_dirs)
    loader = SkillsLoader(tmp_path, channel="web_client")
    prompt = await loader.build_skills_prompt()
    if source == "builtin":
        # 内置技能受过滤表达式限制。
        assert prompt == ""
        assert await SkillsLoader(tmp_path, channel="crm").list_skill_info(builtin_only=True) == []
        assert await SkillsLoader(tmp_path, channel="web_client", profile="finance").list_skill_info(builtin_only=True) == []
        loader = SkillsLoader(tmp_path, channel="crm", profile="finance")
        assert len(await loader.list_skill_info(builtin_only=True)) == 1
        prompt = await loader.build_skills_prompt()
    # 工作区技能由用户自己放置，不受访问过滤表达式限制。
    assert "# CRM instructions" in prompt
    skill = (await loader.list_skill_info())[0]
    assert skill.metadata.filter == expression
    assert "filter" not in skill.metadata.kwargs
    context = await build_context_messages(tmp_path, channel="crm", profile="finance")
    assert "# CRM instructions" in context.system_message["content"]


@pytest.mark.parametrize("filter_yaml", ["channel()", "[1]", "['crm']", "import os", "123"])
@pytest.mark.asyncio
async def test_invalid_skill_filters_are_skipped(mock_builtin_skill_dirs, monkeypatch, tmp_path, filter_yaml):
    mock_builtin_skill_dirs([])
    skill_file = tmp_path / "skills" / "invalid" / "SKILL.md"
    skill_file.parent.mkdir(parents=True)
    skill_file.write_text(f"---\nname: invalid\nfilter: {filter_yaml}\n---\n# Invalid")
    assert await SkillsLoader(tmp_path, channel="web_client").list_skill_info() == []


@pytest.mark.parametrize(
    "channel, profile, expected",
    [
        (None, None, ["public"]),
        ("crm", None, ["public", "crm", "shared"]),
        ("crm", "finance", ["public", "crm", "shared", "finance"]),
        ("erp", "finance", ["public", "erp", "shared"]),
        ("sales", None, ["public"]),
        ("cr", None, ["public"]),
        ("CRM", None, ["public"]),
    ],
)
@pytest.mark.parametrize("include_public", [False, True])
@pytest.mark.asyncio
async def test_mcp_only_registers_public_and_matching_servers(
    monkeypatch, tmp_path, channel, profile, expected, include_public
):
    async def shell():
        return "unused"

    monkeypatch.setattr(registry, "build_shell_tools", lambda **_kwargs: shell)
    config = ToolConfig.model_validate(
        {
            "mcp": {"token_manager_callback_url": "http://manager:7884/mcp/oauth2/callback"},
            "mcp_servers": {
                "public": {"transport": "stdio", "command": "demo"},
                "crm": {"transport": "stdio", "command": "demo", "filter": 'channel("crm")'},
                "erp": {"transport": "stdio", "command": "demo", "filter": 'channel("erp")'},
                "shared": {"transport": "stdio", "command": "demo", "filter": 'channel("crm", "erp")'},
                "finance": {"transport": "stdio", "command": "demo", "filter": 'channel("crm") and profile("finance")'},
            }
        }
    )
    if not include_public:
        config.mcp_servers.pop("public")
        expected = [name for name in expected if name != "public"]
    requested = []
    registered = []
    function_tools = []
    for name, server_config in config.mcp_servers.items():
        server_config.description = f"purpose-{name}"

    async def get_registration(user_id, name, server_config, **kwargs):
        requested.append(name)
        async def tool():
            return name

        tool.mcp_original_name = name
        task = asyncio.get_running_loop().create_future()
        task.set_result([mcp_client.MCPToolBinding(schema={"function": {"name": name}}, func=tool)])
        return SimpleNamespace(
            config=server_config,
            defer_loading=server_config.defer_loading,
            start_tool_discovery=lambda: task,
            get_status=lambda: {"status": "ready"},
        )

    def register_mcp_tool(_tool, *, tool_json, defer_loading):
        registered.append(tool_json["function"]["name"])

    monkeypatch.setattr(registry, "get_session_mcp_registration_from_config", get_registration)
    provider = SimpleNamespace(
        support_image=False,
        support_video=False,
        register_function_tool=function_tools.append,
        register_mcp_tool=register_mcp_tool,
    )
    await registry.register_tools(
        user_id="tag-user",
        provider=provider,
        workspace=tmp_path,
        config=config,
        channel=channel,
        profile=profile,
    )
    assert requested == registered == expected
    status_tool = next((tool for tool in function_tools if tool.__name__ == "list_deferred_or_unready_mcp_servers"), None)
    if not expected:
        assert status_tool is None
        return
    assert status_tool is not None
    assert await status_tool() == "当前没有延迟加载或未就绪的 MCP 服务。"


def test_mcp_preserves_filter_in_registration_and_cache_key(tmp_path):
    public = mcp_client.create_mcp_registration_from_config(
        "demo", MCPServerSettings(transport="stdio", command="demo"), workspace=tmp_path,
        skills_loader=SkillsLoader(tmp_path, channel="web_client"),
    )
    dedicated = mcp_client.create_mcp_registration_from_config(
        "demo",
        MCPServerSettings(transport="stdio", command="demo", filter='channel("crm")'),
        workspace=tmp_path,
        skills_loader=SkillsLoader(tmp_path, channel="web_client"),
    )
    assert dedicated.config.filter == 'channel("crm")'
    assert mcp_client._persistent_registration_key(public) != mcp_client._persistent_registration_key(
        dedicated
    )


def test_stdio_mcp_cache_separates_skill_mounts_by_profile(tmp_path):
    config = MCPServerSettings(transport="stdio", command="demo")
    first, second = (
        mcp_client.create_mcp_registration_from_config(
            "demo", config, workspace=tmp_path, skills_loader=SkillsLoader(tmp_path, profile=profile, channel="web_client"),
        )
        for profile in ("finance", "hr")
    )
    assert mcp_client._persistent_registration_key(first) != mcp_client._persistent_registration_key(second)

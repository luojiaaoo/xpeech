import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from pydantic import AliasChoices, AliasPath, BaseModel, ConfigDict, Field, create_model

from xpeech.agent.server.api import app
from xpeech.agent.server.context import user_id_var
from xpeech.agent.skills import skill as skill_module
from xpeech.agent.skills.skill import SkillsLoader
from xpeech.agent.tool_executor import ToolExecutor
from xpeech.agent.tools import mcp_client, registry, wrappers
from xpeech.agent.tools.ask_user_question import ask_user_question
from xpeech.agent.tools.file_message import build_file_message_tools
from xpeech.agent.tools.helper import as_tool, get_tool_model_cls
from xpeech.agent.tools.postprocess import ExecutionRequest, PostProcessRequest, SendFileRequest
from xpeech.agent.tools.shell import ShellArgs
from xpeech.agent.tools.wrappers import ExecutionConfirmationParam, ExecutionDecision, register_tool
from xpeech.config.settings import ToolConfig, settings
from xpeech.provider.openai_provider import OpenAIProvider
from xpeech.provider.schema import LLMParameters, ToolCallRequest
from xpeech.utils.jwt_auth import ChannelToken, create_token
from xpeech.utils.security import dcg as shell_module


def named_tool(name: str):
    async def tool():
        return name

    tool.__name__ = name
    return tool


def pooled_mcp_registrations():
    return [
        registration
        for connections in mcp_client.MCP_CONNECTIONS.values()
        for registration in connections.values()
    ]


@pytest.fixture(autouse=True)
def stub_unrelated_shell_builder(monkeypatch):
    # Registry/MCP tests do not require the Linux-only shell implementation.
    monkeypatch.setattr(registry, "build_shell_tools", lambda **_kwargs: named_tool("shell"))


@pytest.fixture
def mcp_sandbox_context(tmp_path, monkeypatch, mock_builtin_skill_dirs):
    monkeypatch.setattr(settings.path, "cache_path", tmp_path / "cache")
    monkeypatch.setattr(settings.path, "sandbox_home_path", tmp_path / "sandbox-home")
    mock_builtin_skill_dirs([])
    token = user_id_var.set("test-user")
    try:
        yield
    finally:
        user_id_var.reset(token)


class FakeProvider:
    def __init__(self) -> None:
        self.support_image = False
        self.support_video = True
        self.registered: list[str] = []
        self.function_tools: dict[str, Any] = {}
        self.mcp_tools: list[tuple[dict[str, Any], Any]] = []

    def register_function_tool(self, tool):
        if tool.__name__ not in self.function_tools:
            self.registered.append(tool.__name__)
        self.function_tools[tool.__name__] = tool

    def register_mcp_tool(self, tool, *, tool_json, defer_loading=False):
        self.registered.append(tool.__name__)
        self.mcp_tools.append((tool_json, tool))


@pytest.mark.asyncio
async def test_register_tool_combines_background_and_confirmation():
    provider = FakeProvider()
    tool = named_tool("lookup")
    register_tool(provider, tool, background=True, requires_confirmation=ExecutionConfirmationParam())
    wrapped = provider.function_tools["lookup"]
    assert "每次调用都需要用户确认，非交互模式下不可用" in as_tool(wrapped)["function"]["description"]
    model = get_tool_model_cls(wrapped).model_cls
    assert set(model.model_fields) == {"yield_time_ms", "execution_description", "execution_title"}
    args = model(execution_description="查询", yield_time_ms=1000)
    call = ToolCallRequest(id="lookup-1", name="lookup", arguments=args.model_dump(exclude_unset=True))
    request = await wrapped(args, tool_call_request=call)
    assert isinstance(request, ExecutionRequest)
    assert request.confirmation.arguments == {"yield_time_ms": 1000}
    assert request.confirmation.tool_call_id == call.id
    execution_model = get_tool_model_cls(request.execution_function).model_cls
    assert set(execution_model.model_fields) == {"yield_time_ms"}
    assert await request.execution_function(execution_model(yield_time_ms=args.yield_time_ms)) == "lookup"


def test_register_tool_defaults_to_direct_execution():
    provider = FakeProvider()
    tool = named_tool("lookup")
    register_tool(provider, tool)
    assert provider.function_tools["lookup"] is tool
    assert "yield_time_ms" not in get_tool_model_cls(tool).model_cls.model_fields


def test_register_tool_keeps_file_and_question_tools_in_foreground(tmp_path):
    provider = FakeProvider()
    for tool in (build_file_message_tools(tmp_path), ask_user_question):
        with pytest.raises(ValueError, match=rf"{tool.__name__}.*background.*Request"):
            register_tool(provider, tool, background=True)
        assert tool.__name__ not in provider.registered
        register_tool(provider, tool)
        assert provider.function_tools[tool.__name__] is tool


def test_register_tool_checks_background_return_before_confirmation_wrapper():
    type Output = str | Annotated[SendFileRequest, "file"]

    async def export() -> Output:
        return "done"

    async def action() -> PostProcessRequest:
        return SendFileRequest(source="report.pdf")

    provider = FakeProvider()
    for tool in (export, action):
        with pytest.raises(ValueError, match=rf"{tool.__name__}.*background.*Request"):
            register_tool(provider, tool, background=True, requires_confirmation=ExecutionConfirmationParam())
    assert not provider.registered


@pytest.mark.parametrize("options", [
    {},
    {"background": True},
    {"requires_confirmation": ExecutionConfirmationParam()},
    {"mcp_schema": {"function": {"name": "lookup"}}},
])
@pytest.mark.parametrize("field", [
    Field(alias="queryText"),
    Field(validation_alias="queryText"),
    Field(serialization_alias="queryText"),
])
def test_register_tool_rejects_field_aliases(options, field):
    class LookupArgs(BaseModel):
        query: str = field

    async def lookup(args: LookupArgs):
        return args.query

    provider = FakeProvider()
    with pytest.raises(ValueError, match=r"lookup.*LookupArgs.query.*alias"):
        register_tool(provider, lookup, **options)
    assert not provider.registered


def test_register_tool_rejects_nested_alias_generator():
    class Filters(BaseModel):
        model_config = ConfigDict(alias_generator=str.upper)
        limit: int

    class LookupArgs(BaseModel):
        filters: list[Filters] | None = None

    async def lookup(args: LookupArgs):
        return "lookup"

    with pytest.raises(ValueError, match="lookup.*Filters.*alias_generator"):
        register_tool(FakeProvider(), lookup)


def test_only_register_tool_rejects_nested_aliases(make_openai_sdk_client):
    class Filters(BaseModel):
        limit: int = Field(alias="count")

    type FilterList = list[Filters]

    class LookupArgs(BaseModel):
        filters: FilterList

    async def lookup(args: LookupArgs):
        """Find matches."""
        return "lookup"

    provider = OpenAIProvider(client=make_openai_sdk_client(), default_model="test", parameters=LLMParameters())
    schema = {"function": {"name": "lookup"}}
    with pytest.raises(ValueError, match=r"lookup.*Filters.limit.*alias"):
        register_tool(provider, lookup)
    with pytest.raises(ValueError, match=r"lookup.*Filters.limit.*alias"):
        register_tool(provider, lookup, mcp_schema=schema, defer_loading=True)
    assert not provider.default_tools and not provider.total_defer_mcp_tools

    provider.register_function_tool(wrappers.wrap_tool(lookup, background=True))
    provider.register_mcp_tool(lookup, tool_json=schema, defer_loading=True)
    assert "lookup" in provider.default_tools and "lookup" in provider.total_defer_mcp_tools


@pytest.mark.parametrize("mcp", [False, True])
def test_register_tool_validates_original_parameters_once(monkeypatch, make_openai_sdk_client, mcp):
    async def lookup():
        """Find matches."""
        return "lookup"

    lookup.mcp_original_name = "lookup"
    validate = Mock(wraps=wrappers.validate_tool_parameters)
    monkeypatch.setattr(wrappers, "validate_tool_parameters", validate)
    provider = OpenAIProvider(client=make_openai_sdk_client(), default_model="test", parameters=LLMParameters())
    register_tool(
        provider, lookup, background=not mcp, requires_confirmation=ExecutionConfirmationParam(),
        mcp_schema={"function": {"name": "lookup"}} if mcp else None,
    )
    validate.assert_called_once_with(lookup)


def test_register_tool_checks_recursive_models_for_aliases():
    class Node(BaseModel):
        children: list["Node"]
        value: str = Field(validation_alias=AliasPath("nested", "value"))

    class LookupArgs(BaseModel):
        roots: dict[str, Node]

    async def lookup(args: LookupArgs):
        return "lookup"

    with pytest.raises(ValueError, match=r"lookup.*Node.value.*validation_alias"):
        register_tool(FakeProvider(), lookup, background=True)


@pytest.mark.parametrize("alias", [
    "yield_time_ms", AliasChoices("duration", AliasPath("yield_time_ms", "value")),
])
def test_wrapper_rejects_injected_parameter_alias(alias):
    class LookupArgs(BaseModel):
        duration: int = Field(validation_alias=alias)

    async def lookup(args: LookupArgs):
        return str(args.duration)

    with pytest.raises(ValueError, match="lookup.*yield_time_ms"):
        register_tool(FakeProvider(), lookup, background=True)


@pytest.mark.parametrize("parameter", [
    "yield_time_ms", "execution_description", "execution_title", "request_user_confirmation",
])
def test_register_tool_rejects_injected_parameter_collision(parameter):
    model = create_model("LookupArgs", **{parameter: (str, ...)})

    async def lookup(args: model):
        return "lookup"

    with pytest.raises(ValueError, match=f"lookup.*{parameter}"):
        register_tool(FakeProvider(), lookup, background=True, requires_confirmation=ExecutionConfirmationParam(prompt="检查操作"))


@pytest.mark.parametrize("parameter", ["execution_description", "execution_title", "request_user_confirmation"])
def test_mcp_rejects_confirmation_parameter_collision(parameter):
    tool = named_tool("mcp__demo__lookup")
    tool.mcp_original_name = "lookup"
    parameters = {"type": "object", "properties": {parameter: {"type": "string"}}}
    schema = {"function": {"name": tool.__name__, "parameters": parameters}}
    with pytest.raises(ValueError, match=f"{tool.__name__}.*{parameter}"):
        register_tool(FakeProvider(), tool, mcp_schema=schema, requires_confirmation=ExecutionConfirmationParam(prompt="检查操作"))
    assert parameters == {"type": "object", "properties": {parameter: {"type": "string"}}}


@pytest.mark.asyncio
async def test_register_tool_preserves_mcp_business_wait_parameter():
    provider = FakeProvider()
    tool = named_tool("mcp__demo__lookup")
    tool.mcp_original_name = "lookup"
    parameters = {"type": "object", "properties": {"yield_time_ms": {"type": "string"}}}
    schema = {"function": {"name": tool.__name__, "parameters": parameters}}
    register_tool(
        provider, tool, mcp_schema=schema, requires_confirmation=ExecutionConfirmationParam(),
    )
    [(registered, wrapped)] = provider.mcp_tools
    assert wrapped.mcp_original_name == "lookup"
    call = ToolCallRequest(id="lookup", name=tool.__name__, arguments={"execution_description": "查询"})
    request = await wrapped(get_tool_model_cls(wrapped).model_cls(**call.arguments), tool_call_request=call)
    assert request.execution_function is tool
    fields = registered["function"]["parameters"]["properties"]
    assert fields["yield_time_ms"] == {"type": "string"}
    assert "execution_description" in fields
    assert "execution_description" not in parameters["properties"]


@pytest.mark.asyncio
async def test_read_skill_loads_available_instructions_through_the_tool_executor(tmp_path, monkeypatch):
    builtin_root = tmp_path / "builtin"
    workspace = tmp_path / "workspace"
    monkeypatch.setattr(skill_module, "BUILTIN_SKILLS_DIR", builtin_root)
    monkeypatch.setattr("xpeech.agent.tools.helper.BUILTIN_SKILLS_DIR", builtin_root)
    long_body = "    " + "中文" * 600 + "  "
    fixtures = {
        builtin_root / "parent-folder": ("parent", "", "Parent instructions"),
        builtin_root / "parent-folder" / "child-folder": ("child", "", "\nChild instructions"),
        builtin_root / "parent-folder" / "private-child": ("private-child", 'filter: channel("crm")\n', "Hidden"),
        builtin_root / "private": ("private", 'filter: channel("crm")\n', "Hidden"),
        builtin_root / "private" / "hidden-folder": ("hidden-by-parent", "", "Hidden"),
        builtin_root / "ask-user-question": ("ask-user-question", "", "Interactive instructions"),
        workspace / "skills" / "workspace-folder": ("custom", "", long_body),
        workspace / "skills" / "workspace-folder" / "reference": ("workspace-reference", "", "Workspace reference"),
        tmp_path / "outside": ("external", "", "Outside of the workspace and built-ins"),
    }
    for directory, (name, metadata, body) in fixtures.items():
        directory.mkdir(parents=True)
        (directory / "SKILL.md").write_text(f"---\nname: {name}\n{metadata}---\n{body}\n", encoding="utf-8")
    provider = FakeProvider()
    config = ToolConfig(mcp={"token_manager_callback_url": "http://manager:7884/mcp/oauth2/callback"}, max_result_chars=1000)
    await registry.register_tools(
        user_id="alice", channel="web_client",
        provider=provider, workspace=workspace, config=config,
    )
    executor = ToolExecutor(
        workspace=workspace, max_result_chars=config.max_result_chars
    )
    schema = as_tool(provider.function_tools["read_skill"])["function"]["parameters"]
    assert set(schema["properties"]) == {"name"}
    assert schema["required"] == ["name"]

    async def read_skill(**arguments):
        return await executor.execute_one(
            ToolCallRequest(id="skill", name="read_skill", arguments=arguments),
            tool_call_funcs=provider.function_tools,
            channel="web_client",
            not_interactive=False,
        )

    result = await read_skill(name="custom")
    assert result.succeeded
    custom_dir = workspace / "skills" / "workspace-folder"
    assert result.value == f"Base directory for this skill: {custom_dir}\n\n{long_body}\n"
    assert not (workspace / "tool-results").exists()

    assert (await read_skill(name="ask-user-question")).succeeded
    parent = await read_skill(name="parent")
    assert parent.succeeded
    parent_dir = workspace / "skills" / "parent-folder"
    assert parent.value == f"Base directory for this skill: {parent_dir}\n\nParent instructions\n"

    for path, instructions in (
        (parent_dir / "child-folder" / "SKILL.md", "Child instructions"),
        (custom_dir / "reference" / "SKILL.md", "Workspace reference"),
    ):
        reference = await executor.execute_one(ToolCallRequest(
            id="reference", name="read_file", arguments={"path": str(path)},
        ), tool_call_funcs=provider.function_tools, channel="web_client", not_interactive=False)
        assert reference.succeeded
        assert instructions in reference.value

    write = await executor.execute_one(ToolCallRequest(
        id="write-reference", name="write_file",
        arguments={"path": str(parent_dir / "child-folder" / "SKILL.md"), "content": "changed"},
    ), tool_call_funcs=provider.function_tools, channel="web_client", not_interactive=False)
    assert not write.succeeded
    assert "Built-in skills are read-only" in write.value

    for name in (
        "workspace-folder", "child", "child-folder", "workspace-reference", "private", "private-child", "hidden-by-parent",
        "../private",
    ):
        assert not (await read_skill(name=name)).succeeded

    (builtin_root / "parent-folder" / "external").symlink_to(tmp_path / "outside", target_is_directory=True)
    result = await read_skill(name="external")
    assert not result.succeeded
    assert "not available" in result.value
    assert (await read_skill(name="parent")).succeeded

    (workspace / "skills" / "external").symlink_to(tmp_path / "outside", target_is_directory=True)
    result = await read_skill(name="external")
    assert not result.succeeded
    assert "Symbolic links are not allowed" in result.value


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("returncode", "output", "expected"),
    [
        (0, b'{"decision":"allow"}', ExecutionDecision.ALLOW),
        (1, b'{"decision":"deny"}', ExecutionDecision.DENY),
        (0, b'{"decision":"deny"}', ExecutionDecision.DENY),
        (0, b'{"decision":"ask"}', ExecutionDecision.CONFIRM),
        (1, b'{"decision":"ask"}', ExecutionDecision.CONFIRM),
    ],
)
async def test_shell_dcg_returns_allow_confirm_or_reject(tmp_path, monkeypatch, returncode, output, expected):
    process = SimpleNamespace(returncode=returncode, communicate=AsyncMock(return_value=(output, b"")))
    spawn = AsyncMock(return_value=process)
    monkeypatch.setattr(shell_module.asyncio, "create_subprocess_exec", spawn)
    command = "echo '目录'; $(some-command)"

    assert await shell_module.shell_requires_confirmation(json.dumps({"command": command}), workspace=tmp_path) is expected

    process.communicate.assert_awaited_once_with(command.encode("utf-8"))
    argv = spawn.call_args.args
    assert argv[:3] == ("dcg", "test", "--stdin")
    assert command not in argv
    assert argv[argv.index("--dialect") + 1] == "posix"
    assert argv[argv.index("--config") + 1] == str(shell_module.DCG_POLICY_DIR / "config.toml")
    assert "--robot" in argv
    assert spawn.call_args.kwargs["env"]["DCG_CUSTOM_PATHS"] == str(shell_module.DCG_POLICY_DIR / "agent.yaml")
    assert spawn.call_args.kwargs["cwd"] == tmp_path.resolve()
    assert spawn.call_args.kwargs["env"]["HOME"] == str(tmp_path / "home")
    assert spawn.call_args.kwargs["env"]["PWD"] == str(tmp_path)


@pytest.mark.asyncio
async def test_shell_dcg_missing_binary_refuses_execution(tmp_path, monkeypatch):
    monkeypatch.setattr(shell_module.asyncio, "create_subprocess_exec", AsyncMock(side_effect=FileNotFoundError("dcg")))
    with pytest.raises(RuntimeError, match="危险命令检查失败，拒绝执行"):
        await shell_module.shell_requires_confirmation('{"command":"pwd"}', workspace=tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize(("returncode", "output"), [
    (0, b'{"decision":"indeterminate"}'),
    (3, b'{"decision":"allow"}'),
    (1, b'{"decision":"allow"}'),
    (0, b'{"decision":"warn"}'),
    (0, b"{}"), (0, b"[]"), (0, b"not json"), (0, b"\xff"),
])
async def test_shell_dcg_invalid_results_refuse_execution(tmp_path, monkeypatch, returncode, output):
    process = SimpleNamespace(returncode=returncode, communicate=AsyncMock(return_value=(output, b"")))
    monkeypatch.setattr(shell_module.asyncio, "create_subprocess_exec", AsyncMock(return_value=process))
    with pytest.raises(RuntimeError, match="危险命令检查失败，拒绝执行"):
        await shell_module.shell_requires_confirmation('{"command":"pwd"}', workspace=tmp_path)


@pytest.mark.asyncio
async def test_shell_dcg_ignores_ambient_policy_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("DCG_BYPASS", "1")
    monkeypatch.setenv("DCG_POLICY_DEFAULT_MODE", "log")
    monkeypatch.setenv("DCG_CUSTOM_PATHS", "/untrusted/pack.yaml")
    process = SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(b'{"decision":"allow"}', b"")))
    spawn = AsyncMock(return_value=process)
    monkeypatch.setattr(shell_module.asyncio, "create_subprocess_exec", spawn)
    assert await shell_module.shell_requires_confirmation('{"command":"pwd"}', workspace=tmp_path) is ExecutionDecision.ALLOW
    env = spawn.call_args.kwargs["env"]
    assert "DCG_BYPASS" not in env and "DCG_POLICY_DEFAULT_MODE" not in env
    assert env["DCG_CUSTOM_PATHS"] == str(shell_module.DCG_POLICY_DIR / "agent.yaml")


@pytest.mark.asyncio
async def test_shell_dcg_keeps_concurrent_workspaces_separate(tmp_path, monkeypatch):
    backend_cwd = Path.cwd()
    backend_home = os.environ.get("HOME")
    workspaces = [tmp_path / "first", tmp_path / "second"]
    for workspace in workspaces:
        workspace.mkdir()

    def process(*_args, **_kwargs):
        return SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(b'{"decision":"allow"}', b"")))

    spawn = AsyncMock(side_effect=process)
    monkeypatch.setattr(shell_module.asyncio, "create_subprocess_exec", spawn)
    results = await asyncio.gather(*(
        shell_module.shell_requires_confirmation('{"command":"pwd"}', workspace=workspace)
        for workspace in workspaces
    ))
    assert results == [ExecutionDecision.ALLOW, ExecutionDecision.ALLOW]
    contexts = {call.kwargs["cwd"]: call.kwargs["env"] for call in spawn.call_args_list}
    assert set(contexts) == set(workspaces)
    for workspace in workspaces:
        assert contexts[workspace]["HOME"] == str(workspace / "home")
        assert contexts[workspace]["PWD"] == str(workspace)
    assert Path.cwd() == backend_cwd
    assert os.environ.get("HOME") == backend_home


@pytest.mark.asyncio
async def test_shell_dcg_refuses_invalid_workspace_without_spawning(tmp_path, monkeypatch):
    spawn = AsyncMock()
    monkeypatch.setattr(shell_module.asyncio, "create_subprocess_exec", spawn)
    workspace = tmp_path / "missing"
    with pytest.raises(RuntimeError, match="危险命令检查失败，拒绝执行"):
        await shell_module.shell_requires_confirmation('{"command":"pwd"}', workspace=workspace)
    spawn.assert_not_awaited()
    assert not workspace.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
async def test_shell_dcg_stops_and_reaps_check_on_timeout_or_cancellation(tmp_path, monkeypatch, cancelled):
    started = asyncio.Event()

    async def communicate(_command):
        started.set()
        await asyncio.Event().wait()

    process = SimpleNamespace(returncode=None, communicate=communicate, kill=Mock(), wait=AsyncMock())
    monkeypatch.setattr(shell_module.asyncio, "create_subprocess_exec", AsyncMock(return_value=process))
    monkeypatch.setattr(shell_module, "SHELL_CHECK_TIMEOUT", 1 if cancelled else 0.01)
    task = asyncio.create_task(shell_module.shell_requires_confirmation('{"command":"pwd"}', workspace=tmp_path))
    await asyncio.wait_for(started.wait(), timeout=1)
    if cancelled:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        with pytest.raises(RuntimeError, match="危险命令检查失败，拒绝执行"):
            await task
    process.kill.assert_called_once_with()
    process.wait.assert_awaited_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize("not_interactive", [False, True])
@pytest.mark.parametrize("decision", ["allow", "ask", "deny"])
async def test_registered_shell_uses_dcg_before_execution(tmp_path, monkeypatch, not_interactive, decision):
    executions = []

    async def shell(args: ShellArgs):
        """Execute a test command."""
        executions.append(args)
        return "shell output"

    monkeypatch.setattr(registry, "build_shell_tools", lambda **_kwargs: shell)
    process = SimpleNamespace(
        returncode=0 if decision == "allow" else 1,
        communicate=AsyncMock(return_value=(json.dumps({"decision": decision}).encode(), b"")),
    )
    spawn = AsyncMock(return_value=process)
    monkeypatch.setattr(shell_module.asyncio, "create_subprocess_exec", spawn)
    provider = FakeProvider()
    await registry.register_tools(
        channel="web_client",
        user_id="shell-dcg-test",
        provider=provider,
        workspace=tmp_path,
        config=ToolConfig(mcp={"token_manager_callback_url": "http://manager:7884/mcp/oauth2/callback"}),
    )
    command = {"allow": "pwd", "ask": "rm -rf ./build", "deny": "init 6"}[decision]
    [result] = [
        result
        async for result in ToolExecutor(
            workspace=tmp_path, max_result_chars=10_000
        ).execute(
            [
                ToolCallRequest(
                    id="1", name="shell", arguments={"command": command, "execution_description": "测试检查"}
                )
            ], tool_call_funcs=provider.function_tools, channel="web_client",
            not_interactive=not_interactive,
            allow_background=False,
        )
    ]
    process.communicate.assert_awaited_once_with(command.encode())
    assert spawn.call_args.kwargs["cwd"] == tmp_path.resolve()
    assert spawn.call_args.kwargs["env"]["HOME"] == str(tmp_path / "home")
    if decision == "allow":
        assert result.succeeded and result.value == "shell output"
        [args] = executions
        assert type(args) is ShellArgs and args.command == command
    else:
        assert executions == []
        if decision == "deny":
            assert not result.succeeded and "发现高危命令，直接拒绝执行" in result.value
        elif not_interactive:
            assert not result.succeeded and "拒绝执行" in result.value
        else:
            assert result.succeeded and isinstance(result.value, ExecutionRequest)


@pytest.mark.asyncio
@pytest.mark.parametrize("not_interactive", [False, True])
@pytest.mark.parametrize("channel", ["crm", "web_client", "feishu"])
async def test_registers_supported_default_and_mcp_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    not_interactive: bool,
    channel: str,
):
    # This test uses an argument-free shell stub; exercise only registration
    # and leave command validation to the dcg tests above.
    monkeypatch.setattr(registry, "shell_requires_confirmation", lambda _, **_kwargs: ExecutionDecision.CONFIRM)
    file_tools = tuple(
        named_tool(name) for name in ("read_image", "read_video", "read_file", "write_file", "edit_file")
    )
    monkeypatch.setattr(registry, "build_file_tools", lambda **_kwargs: file_tools)
    monkeypatch.setattr(registry, "build_shell_tools", lambda **_kwargs: named_tool("shell"))
    monkeypatch.setattr(registry, "web_fetch", named_tool("web_fetch"))
    for name in ("baidu_search", "bing_search"):
        monkeypatch.setattr(registry, name, named_tool(name))
    monkeypatch.setattr(registry, "build_browser_preview_tool", lambda **_kwargs: named_tool("browser_preview"))
    monkeypatch.setattr(registry, "build_file_message_tools", lambda **_kwargs: named_tool("send_file"))

    registration = mcp_client.create_mcp_registration(server_name="demo", transport="stdio", command="demo", workspace=tmp_path, skills_loader=SkillsLoader(tmp_path, channel="web_client", user_id="test-user"))
    registration_calls = []

    async def get_registration(*args, **kwargs):
        registration_calls.append((args, kwargs))
        return registration

    monkeypatch.setattr(registry, "get_session_mcp_registration_from_config", get_registration)
    mcp_tools = []
    for original_name in ("echo", "ping"):
        name = f"mcp__demo__{original_name}"
        tool = named_tool(name)
        tool.mcp_original_name = original_name
        mcp_tools.append(({"type": "function", "function": {"name": name}}, tool))

    async def collect_tools():
        registration._session = object()
        registration._bindings = [mcp_client.MCPToolBinding(schema=schema, func=func) for schema, func in mcp_tools]
        return registration._bindings

    monkeypatch.setattr(registration, "_get_tool_bindings", collect_tools)
    provider = FakeProvider()
    config = ToolConfig.model_validate({"mcp": {"token_manager_callback_url": "http://manager:7884/mcp/oauth2/callback"}, "mcp_servers": {"demo": {"transport": "stdio", "command": "demo"}}})

    await registry.register_tools(
        user_id="session-1",
        provider=provider,
        workspace=tmp_path,
        config=config,
        channel=channel,
    )
    await registration.start_tool_discovery()

    assert "read_image" not in provider.registered
    expected_tools = [
        "read_video",
        "read_file",
        "write_file",
        "edit_file",
        "read_skill",
        "shell",
        "web_fetch",
        "baidu_search",
        "bing_search",
        "arxiv_search",
        "arxiv_download",
        "browser_preview",
        "read_doc_file",
        "send_file",
        "sleep",
        "wait_tool",
        "fragment",
        "ask_user_question",
        "list_sessions",
        "read_session",
        "list_deferred_or_unready_mcp_servers",
    ]
    if channel == "feishu":
        expected_tools[-1:-1] = [
            "feishu_schedule_cron", "feishu_schedule_once", "feishu_schedule_list", "feishu_schedule_cancel",
        ]
    assert provider.registered == expected_tools + [tool.__name__ for _, tool in mcp_tools]
    question = as_tool(provider.function_tools["ask_user_question"])["function"]
    shell = as_tool(provider.function_tools["shell"])["function"]
    assert "非交互模式下不可用" in question["description"]
    assert "非交互模式下只能执行无需用户确认的操作" in shell["description"]
    shell_fields = get_tool_model_cls(provider.function_tools["shell"]).model_cls.model_fields
    assert {"execution_description", "yield_time_ms"} <= set(shell_fields)
    assert set(as_tool(provider.function_tools["wait_tool"])["function"]["parameters"]["properties"]) == {
        "task_id", "yield_time_ms",
    }
    for name in ("web_fetch", "read_doc_file"):
        fields = get_tool_model_cls(provider.function_tools[name]).model_cls.model_fields
        assert "execution_description" not in fields
        assert "yield_time_ms" not in fields
    for name in ("baidu_search", "bing_search", "arxiv_search", "arxiv_download"):
        fields = get_tool_model_cls(provider.function_tools[name]).model_cls.model_fields
        assert "execution_description" not in fields
        assert "yield_time_ms" in fields
    [result] = [
        result
        async for result in ToolExecutor(
            workspace=tmp_path, max_result_chars=10_000
        ).execute(
            [ToolCallRequest(id="shell-1", name="shell", arguments={"execution_description": "测试"})],
            not_interactive=not_interactive,
            tool_call_funcs=provider.function_tools,
            channel="web_client",
            allow_background=False,
        )
    ]
    if not_interactive:
        assert not result.succeeded
        assert "拒绝执行" in result.value
    else:
        assert result.succeeded
        assert isinstance(result.value, ExecutionRequest)
    assert provider.mcp_tools == mcp_tools
    [(registration_args, registration_kwargs)] = registration_calls
    assert registration_args == ("session-1", "demo", config.mcp_servers["demo"])
    assert registration_kwargs["workspace"] == tmp_path
    loader = registration_kwargs["skills_loader"]
    assert loader.workspace_skills == tmp_path / "skills"


@pytest.mark.asyncio
async def test_fragment_accepts_only_a_text_parameter_and_returns_empty_output(tmp_path):
    provider = FakeProvider()
    await registry.register_tools(
        channel="web_client",
        user_id="fragment-test", provider=provider, workspace=tmp_path, config=ToolConfig(mcp={"token_manager_callback_url": "http://manager:7884/mcp/oauth2/callback"}),
    )
    schema = as_tool(provider.function_tools["fragment"])["function"]
    assert "仅当用户明确要求调用 fragment" in schema["description"]
    assert schema["parameters"]["required"] == ["text"]
    properties = schema["parameters"]["properties"]
    assert set(properties) == {"text"}
    assert properties["text"]["type"] == "string"

    executor = ToolExecutor(
        workspace=tmp_path, max_result_chars=10_000
    )
    result = await executor.execute_one(
        ToolCallRequest(id="fragment-1", name="fragment", arguments={"text": "这段文本不会被回显"}),
        tool_call_funcs=provider.function_tools,
        channel="web_client",
        not_interactive=False,
    )
    assert result.succeeded
    assert result.value == ""
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
@pytest.mark.usefixtures("mcp_sandbox_context")
async def test_mcp_functions_call_the_bound_server_with_original_schema_and_arguments(
    tmp_path, monkeypatch, make_openai_sdk_client,
):
    calls = []
    echo_schema = {
        "type": "object",
        "properties": {
            "text": {"type": "string", "enum": ["hello", "world"]},
            "style": {"type": "string", "default": "plain"},
        },
        "required": ["text"],
        "additionalProperties": True,
    }

    class FakeSession:
        def __init__(self, server_name):
            self.server_name = server_name

        async def list_tools(self):
            return SimpleNamespace(
                tools=[
                    {"name": "echo", "description": "Echo text", "inputSchema": echo_schema},
                    {"name": "ping", "inputSchema": {
                        "type": "object", "properties": {"yield_time_ms": {"type": "string"}},
                    }},
                    {"name": "disabled"},
                ]
            )

        async def call_tool(self, name, arguments):
            calls.append((self.server_name, name, arguments))
            return {"content": [{"type": "text", "text": f"{self.server_name}:{name}"}]}

    async def connect(registration):
        registration._session = FakeSession(registration.config.server_name)

    monkeypatch.setattr(mcp_client.MCPServerRegistration, "_connect", connect)
    provider = OpenAIProvider(
        client=make_openai_sdk_client(),
        default_model="test",
        parameters=LLMParameters(),
    )
    config = ToolConfig.model_validate(
        {
            "mcp": {"token_manager_callback_url": "http://manager:7884/mcp/oauth2/callback"},
            "mcp_servers": {
                "alpha": {"transport": "stdio", "command": "demo", "enabled_tools": ["echo", "ping"]},
                "beta": {"transport": "stdio", "command": "demo", "enabled_tools": ["echo"]},
            }
        }
    )

    try:
        await registry.register_tools(
            channel="web_client",
            user_id="mcp-binding-test",
            provider=provider,
            workspace=tmp_path,
            config=config,
        )
        await asyncio.gather(*(
            registration.start_tool_discovery()
            for registration in pooled_mcp_registrations()
        ))

        mcp_tools = {name: tool for name, tool in provider.default_tools.items() if name.startswith("mcp__")}
        assert set(mcp_tools) == {"mcp__alpha__echo", "mcp__alpha__ping", "mcp__beta__echo"}
        for name in ("mcp__alpha__echo", "mcp__beta__echo"):
            assert mcp_tools[name].tool_json["function"]["parameters"] == echo_schema
        results = [
            result
            async for result in ToolExecutor(
                workspace=tmp_path,
                max_result_chars=10_000,
            ).execute(
                [
                    ToolCallRequest(id="1", name="mcp__alpha__echo", arguments={
                        "text": "hello", "extra": 1,
                    }),
                    ToolCallRequest(id="2", name="mcp__alpha__ping", arguments={"yield_time_ms": "remote"}),
                    ToolCallRequest(id="3", name="mcp__beta__echo", arguments={"text": "world", "style": None}),
                ], tool_call_funcs={name: tool.func for name, tool in mcp_tools.items()}, channel="web_client",
                not_interactive=False, allow_background=False,
            )
        ]

        assert all(result.succeeded for result in results)
        assert {result.call.id: result.value for result in results} == {
            "1": "alpha:echo",
            "2": "alpha:ping",
            "3": "beta:echo",
        }
        assert sorted(calls) == [
            ("alpha", "echo", {"text": "hello", "extra": 1}),
            ("alpha", "ping", {"yield_time_ms": "remote"}),
            ("beta", "echo", {"text": "world", "style": None}),
        ]
    finally:
        await mcp_client.close_all_mcp_connections()


_LONG_MCP_TOOL_NAME = "update.record-" + "details_" * 12


@pytest.mark.asyncio
@pytest.mark.usefixtures("mcp_sandbox_context")
@pytest.mark.parametrize("not_interactive", [False, True])
@pytest.mark.parametrize(
    ("requested", "expected_confirmation"),
    [
        ([], set()),
        (["echo"], {"echo"}),
        (["mcp__demo__echo"], set()),
        (["echo", "mcp__demo__ping"], {"echo"}),
        (["*"], {"echo", "ping", _LONG_MCP_TOOL_NAME}),
        (["disabled"], set()),
        (["unknown"], set()),
        ([_LONG_MCP_TOOL_NAME], {_LONG_MCP_TOOL_NAME}),
        (["e*"], {"echo"}),
        (["p?ng"], {"ping"}),
        (["[ep]*"], {"echo", "ping"}),
        (["mcp__demo__*"], set()),
        (["mcp__demo__p*"], set()),
        (["mcp__other__*"], set()),
        (["echo*", "mcp__demo__p?ng"], {"echo"}),
        (["update.record-*"], {_LONG_MCP_TOOL_NAME}),
        (["mcp__demo__update_record-*"], set()),
        (["E*"], set()),
        (["dis*"], set()),
    ],
)
async def test_mcp_confirmation_selection_at_registration(
    tmp_path,
    monkeypatch,
    not_interactive,
    requested,
    expected_confirmation,
    make_openai_sdk_client,
):
    calls = []
    enabled_names = {"echo", "ping", _LONG_MCP_TOOL_NAME}

    class Session:
        async def list_tools(self):
            return SimpleNamespace(
                tools=[
                    {"name": name, "description": name, "inputSchema": {"type": "object", "properties": {}}}
                    for name in sorted(enabled_names | {"disabled"})
                ]
            )

        async def call_tool(self, name, arguments):
            calls.append((name, arguments))
            return {"content": [{"type": "text", "text": name}]}

    async def connect(registration):
        registration._session = Session()

    monkeypatch.setattr(mcp_client.MCPServerRegistration, "_connect", connect)
    provider = OpenAIProvider(
        client=make_openai_sdk_client(),
        default_model="test",
        parameters=LLMParameters(),
    )
    config = ToolConfig.model_validate(
        {
            "mcp": {"token_manager_callback_url": "http://manager:7884/mcp/oauth2/callback"},
            "mcp_servers": {
                "demo": {
                    "transport": "stdio", "command": "demo",
                    "enabled_tools": ["e*", "p?ng", "update.record-*"],
                    "execution_request_tools": requested,
                }
            }
        }
    )
    try:
        await registry.register_tools(
            channel="web_client",
            user_id="mcp-confirmation-test",
            provider=provider,
            workspace=tmp_path,
            config=config,
        )
        [registration] = pooled_mcp_registrations()
        bindings = await registration.start_tool_discovery()
        tools = {name: tool for name, tool in provider.default_tools.items() if name.startswith("mcp__")}
        assert set(tools) == {mcp_client._mcp_tool_name("demo", name) for name in enabled_names}
        for name in sorted(enabled_names):
            tool_name = mcp_client._mcp_tool_name("demo", name)
            needs_confirmation = name in expected_confirmation
            description = tools[tool_name].tool_json["function"]["description"]
            assert ("非交互模式下不可用" in description) is needs_confirmation
            parameters = tools[tool_name].tool_json["function"]["parameters"]
            assert "yield_time_ms" not in parameters["properties"]
            assert ("execution_description" in parameters["properties"]) is needs_confirmation
            arguments = {"execution_description": f"调用 {name}"} if needs_confirmation else {}
            previous_calls = len(calls)
            [result] = [
                result
                async for result in ToolExecutor(
                    workspace=tmp_path,
                    max_result_chars=10_000,
                ).execute(
                    [ToolCallRequest(id="1", name=tool_name, arguments=arguments)],
                    not_interactive=not_interactive,
                    tool_call_funcs={tool_name: tools[tool_name].func},
                    channel="web_client",
                    allow_background=False,
                )
            ]
            if needs_confirmation:
                if not_interactive:
                    assert not result.succeeded
                    assert "拒绝执行" in result.value
                else:
                    assert result.succeeded
                    assert isinstance(result.value, ExecutionRequest)
                assert len(calls) == previous_calls
                assert "execution_description" in parameters["required"]
            else:
                assert result.succeeded
                assert result.value == name
                assert calls[-1] == (name, {})

        for binding in bindings:
            assert "execution_description" not in binding.schema["function"]["parameters"]["properties"]
    finally:
        await mcp_client.close_all_mcp_connections()


@pytest.mark.asyncio
@pytest.mark.usefixtures("mcp_sandbox_context")
@pytest.mark.parametrize("request_user_confirmation", [None, False, True])
@pytest.mark.parametrize("not_interactive", [False, True])
@pytest.mark.parametrize("prompt_source", ["bindings", "config"])
async def test_register_mcp_bindings_passes_confirmation_prompt(
    tmp_path, monkeypatch, request_user_confirmation, not_interactive, prompt_source,
):
    session = SimpleNamespace(
        list_tools=AsyncMock(return_value=SimpleNamespace(tools=[{
            "name": "echo",
            "description": "Echo text.",
            "inputSchema": {
                "type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"],
                "additionalProperties": True,
            },
        }])),
        call_tool=AsyncMock(return_value={"content": [{"type": "text", "text": "echo result"}]}),
    )
    registration = mcp_client.create_mcp_registration(
        server_name="demo", transport="stdio", command="demo", workspace=tmp_path, skills_loader=SkillsLoader(tmp_path, channel="web_client", user_id="test-user"),
    )
    registration._session = session
    task = registration.start_tool_discovery()
    [binding] = await task
    original_schema = json.loads(json.dumps(binding.schema))
    prompt = "向外部发送消息前需要用户确认。"
    provider = FakeProvider()
    try:
        if prompt_source == "config":
            get_registration = AsyncMock(return_value=registration)
            monkeypatch.setattr(registry, "get_session_mcp_registration_from_config", get_registration)
            config = ToolConfig.model_validate({"mcp": {"token_manager_callback_url": "http://manager:7884/mcp/oauth2/callback"}, "mcp_servers": {"demo": {
                "transport": "stdio", "command": "demo", "execution_request_tools": ["e*"],
                "execution_request_tool_prompts": {"e?ho": prompt},
            }}})
            await registry.register_tools(
                channel="web_client",
                user_id="prompt-test", provider=provider, workspace=tmp_path, config=config,
            )
            await registration._discovery_task
        else:
            mcp_client.register_mcp_bindings(
                task, registration=registration, provider=provider, execution_request_tools=["echo"],
                execution_request_tool_prompts={"e*": prompt},
            )
        [(schema, tool)] = provider.mcp_tools
        assert binding.schema == original_schema
        assert prompt in schema["function"]["description"]
        assert "非交互模式下只能执行无需用户确认的操作" in schema["function"]["description"]
        parameters = schema["function"]["parameters"]
        assert parameters["properties"]["request_user_confirmation"]["default"] is False
        assert parameters["properties"]["request_user_confirmation"]["type"] == "boolean"
        assert parameters["required"] == ["text", "execution_description"]
        assert parameters["additionalProperties"] is True
        arguments = {"text": "hello", "extra": 1, "execution_description": "测试提示词"}
        if request_user_confirmation is not None:
            arguments["request_user_confirmation"] = request_user_confirmation
        result = await ToolExecutor(
            workspace=tmp_path, max_result_chars=10_000
        ).execute_one(
            ToolCallRequest(id="prompt", name=tool.__name__, arguments=arguments),
            not_interactive=not_interactive,
            tool_call_funcs={tool.__name__: tool},
            channel="web_client",
        )
        if request_user_confirmation:
            session.call_tool.assert_not_awaited()
            if not_interactive:
                assert not result.succeeded and "拒绝执行" in result.value
            else:
                assert result.succeeded and isinstance(result.value, ExecutionRequest)
                assert result.value.execution_function is binding.func
        else:
            assert result.succeeded and result.value == "echo result"
            session.call_tool.assert_awaited_once_with("echo", arguments={"text": "hello", "extra": 1})
    finally:
        await registration.aclose()


@pytest.mark.asyncio
@pytest.mark.usefixtures("mcp_sandbox_context")
@pytest.mark.parametrize(("prompts", "expected_prompts"), [
    ({}, {}),
    ({"echo": "第一条"}, {"echo": "第一条"}),
    ({"e*": "第一条"}, {"echo": "第一条"}),
    ({"e?ho": "第一条"}, {"echo": "第一条"}),
    ({"[ep]*": "第一条"}, {"echo": "第一条", "ping": "第一条"}),
    ({"mcp__demo__*": "第一条"}, {}),
    ({"E*": "第一条"}, {}),
    ({"e*": "第一条", "echo": "第二条"}, {"echo": "第一条"}),
    ({"echo": ""}, {"echo": ""}),
    ({"disabled": "第一条", "plain": "第二条"}, {}),
])
async def test_mcp_confirmation_prompts_only_apply_to_selected_tools(
    tmp_path, monkeypatch, prompts, expected_prompts,
):
    session = SimpleNamespace(list_tools=AsyncMock(return_value=SimpleNamespace(tools=[
        {"name": name, "description": name, "inputSchema": {"type": "object", "properties": {}}}
        for name in ("echo", "ping", "plain", "disabled")
    ])))

    async def connect(registration):
        registration._session = session

    monkeypatch.setattr(mcp_client.MCPServerRegistration, "_connect", connect)
    provider = FakeProvider()
    config = ToolConfig.model_validate({"mcp": {"token_manager_callback_url": "http://manager:7884/mcp/oauth2/callback"}, "mcp_servers": {"demo": {
        "transport": "stdio", "command": "demo", "enabled_tools": ["echo", "ping", "plain"],
        "execution_request_tools": ["e*", "p?ng"],
        "execution_request_tool_prompts": prompts,
    }}})
    try:
        await registry.register_tools(
            channel="web_client",
            user_id="prompt-selection", provider=provider, workspace=tmp_path, config=config,
        )
        await asyncio.gather(*(
            registration.start_tool_discovery() for registration in pooled_mcp_registrations()
        ))
        tools = {tool.__name__: (schema, tool) for schema, tool in provider.mcp_tools}
        expected_names = {"echo", "ping", "plain"}
        assert set(tools) == {f"mcp__demo__{name}" for name in expected_names}
        for name in expected_names:
            schema, tool = tools[f"mcp__demo__{name}"]
            properties = schema["function"]["parameters"]["properties"]
            assert ("execution_description" in properties) is (name != "plain")
            assert ("request_user_confirmation" in properties) is (name in expected_prompts)
            fields = get_tool_model_cls(tool).model_cls.model_fields
            assert ("request_user_confirmation" in fields) is (name in expected_prompts)
            if name in expected_prompts:
                assert expected_prompts[name] in schema["function"]["description"]
                assert "第二条" not in schema["function"]["description"]
    finally:
        await mcp_client.close_all_mcp_connections()


@pytest.mark.asyncio
async def test_mcp_warmup_reuses_ready_tools_and_pending_discovery(tmp_path, monkeypatch, make_openai_sdk_client):
    release = asyncio.Event()
    attempts = []

    class Session:
        async def list_tools(self):
            return SimpleNamespace(tools=[{"name": "echo"}])

    async def connect(registration):
        name = registration.config.server_name
        attempts.append(name)
        if name == "slow":
            await release.wait()
        registration._session = Session()

    config = ToolConfig.model_validate({"mcp": {"token_manager_callback_url": "http://manager:7884/mcp/oauth2/callback"}, "mcp_servers": {
        "fast": {"transport": "streamable-http", "url": "https://example.test/mcp", "filter": 'user_id("alice") and org("研发/")'},
        "slow": {"transport": "streamable-http", "url": "https://example.test/mcp", "filter": 'channel("web_client")'},
        "private": {"transport": "streamable-http", "url": "https://example.test/mcp", "filter": 'channel("feishu")'},
    }})
    monkeypatch.setattr(settings, "tool", config)
    monkeypatch.setattr(settings.path, "workspace_base_path", tmp_path)
    monkeypatch.setattr(settings.path, "cache_path", tmp_path / "cache")
    monkeypatch.setattr(type(settings.extra_user_info), "resolve_user_organization", AsyncMock(return_value="研发/平台"))
    monkeypatch.setattr(mcp_client.MCPServerRegistration, "_connect", connect)
    token = create_token(ChannelToken("web_client", user_id="alice"))
    headers = {"Authorization": f"Bearer {token}", "x-user-id": "bob"}
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            assert (await client.post("/mcp/warmup")).status_code == 401
            for _ in range(2):
                response = await asyncio.wait_for(client.post("/mcp/warmup", headers=headers), 2)
                assert response.status_code == 204
        registrations = {reg.config.server_name: reg for reg in pooled_mcp_registrations()}
        assert set(registrations) == {"fast", "slow"}
        fast = registrations["fast"]._discovery_task
        slow = registrations["slow"]._discovery_task
        assert fast is not None and slow is not None and not slow.done()
        await asyncio.wait_for(fast, 2)
        provider = OpenAIProvider(
            client=make_openai_sdk_client(), default_model="test", parameters=LLMParameters(),
        )
        completion = Mock()
        monkeypatch.setattr(provider._stream_client, "create", completion)
        await registry.register_tools(
            channel="web_client", user_id="alice", user_organization="研发/平台",
            provider=provider, workspace=tmp_path / "alice", config=config,
        )
        await provider.chat(messages=[])
        first_tools = {tool["function"]["name"] for tool in completion.call_args.kwargs["tools"]}
        assert "mcp__fast__echo" in first_tools
        assert "mcp__slow__echo" not in first_tools
        release.set()
        await asyncio.wait_for(slow, 2)
        await provider.chat(messages=[])
        second_tools = {tool["function"]["name"] for tool in completion.call_args.kwargs["tools"]}
        assert {"mcp__fast__echo", "mcp__slow__echo"} <= second_tools
        assert sorted(attempts) == ["fast", "slow"]
    finally:
        release.set()
        await mcp_client.close_all_mcp_connections()


@pytest.mark.asyncio
async def test_background_mcp_discovery_is_nonblocking_shared_and_visible_to_ai(tmp_path, monkeypatch):
    release_slow = asyncio.Event()
    started = {name: asyncio.Event() for name in ("slow", "fast")}
    attempts = []

    class Session:
        async def list_tools(self):
            return SimpleNamespace(tools=[{"name": "echo"}, {"name": "disabled"}])

    async def run_connection(registration, ready, close_event):
        name = registration.config.server_name
        attempts.append(name)
        started[name].set()
        try:
            if name == "slow":
                await release_slow.wait()
            registration._session = Session()
            ready.set_result(None)
            await close_event.wait()
        finally:
            registration._session = None

    monkeypatch.setattr(mcp_client.MCPServerRegistration, "_run_connection", run_connection)
    config = ToolConfig.model_validate({"mcp": {"token_manager_callback_url": "http://manager:7884/mcp/oauth2/callback"}, "mcp_servers": {
        "slow": {"transport": "streamable-http", "url": "https://example.test/mcp", "headers": {"X-Test": "shared"}, "enabled_tools": ["echo"], "description": "查询客户订单"},
        "fast": {"transport": "streamable-http", "url": "https://example.test/mcp", "headers": {"X-Test": "shared"}, "enabled_tools": ["echo"], "description": "查询商品信息"},
        "private": {"transport": "streamable-http", "url": "https://example.test/mcp", "filter": 'channel("private")', "description": "查询内部薪资"},
    }})
    providers = [FakeProvider(), FakeProvider()]
    try:
        for index, provider in enumerate(providers):
            await asyncio.wait_for(registry.register_tools(
                channel="web_client",
                user_id=f"background-test-{index}", provider=provider, workspace=tmp_path, config=config,
            ), timeout=1)
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in started.values())), timeout=1)
        registrations = list(pooled_mcp_registrations())
        fast = next(registration for registration in registrations if registration.config.server_name == "fast")
        await asyncio.wait_for(fast.start_tool_discovery(), timeout=1)

        [result] = [result async for result in ToolExecutor(
            workspace=tmp_path, max_result_chars=10_000
        ).execute(
            [ToolCallRequest(id="status", name="list_deferred_or_unready_mcp_servers", arguments={})],
            tool_call_funcs=providers[0].function_tools,
            channel="web_client",
            not_interactive=False, allow_background=False,
        )]
        assert result.succeeded
        connecting_status = "## slow（状态 connecting，延迟加载 否）\n查询客户订单"
        assert result.value == connecting_status
        for provider in providers:
            assert [tool.__name__ for _, tool in provider.mcp_tools] == ["mcp__fast__echo"]

        release_slow.set()
        await asyncio.wait_for(asyncio.gather(*(registration.start_tool_discovery() for registration in registrations)), 1)
        for provider in providers:
            assert [tool.__name__ for _, tool in provider.mcp_tools] == ["mcp__fast__echo", "mcp__slow__echo"]
            status = await provider.function_tools["list_deferred_or_unready_mcp_servers"]()
            assert status == "当前没有延迟加载或未就绪的 MCP 服务。"

        cached_provider = FakeProvider()
        await registry.register_tools(
            channel="web_client",
            user_id="background-test", provider=cached_provider, workspace=tmp_path, config=config,
        )
        assert len(cached_provider.mcp_tools) == 2
        assert sorted(attempts) == ["fast", "slow"]

        slow = next(registration for registration in registrations if registration.config.server_name == "slow")
        await slow.aclose()
        slow._mark_unavailable(ConnectionError("connection closed"))
        release_slow.clear()
        reconnecting_provider = FakeProvider()
        await registry.register_tools(
            channel="web_client",
            user_id="background-test", provider=reconnecting_provider, workspace=tmp_path, config=config,
        )
        assert [tool.__name__ for _, tool in reconnecting_provider.mcp_tools] == ["mcp__fast__echo"]
        status = await reconnecting_provider.function_tools["list_deferred_or_unready_mcp_servers"]()
        assert status == connecting_status
        release_slow.set()
        await asyncio.wait_for(slow.start_tool_discovery(), 1)
        assert [tool.__name__ for _, tool in reconnecting_provider.mcp_tools] == ["mcp__fast__echo", "mcp__slow__echo"]
        assert sorted(attempts) == ["fast", "slow", "slow"]
    finally:
        await mcp_client.close_all_mcp_connections()


@pytest.mark.asyncio
@pytest.mark.usefixtures("mcp_sandbox_context")
async def test_failed_mcp_reconnects_on_next_conversations_with_one_shared_attempt(tmp_path, monkeypatch):
    release = asyncio.Event()
    reconnect_started = asyncio.Event()
    attempts = 0

    class Session:
        async def list_tools(self):
            return SimpleNamespace(tools=[{"name": "echo"}])

    async def run_connection(registration, ready, close_event):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            ready.set_exception(ConnectionError("unavailable"))
            return
        reconnect_started.set()
        await release.wait()
        session = Session()
        registration._session = session
        ready.set_result(None)
        try:
            await close_event.wait()
        finally:
            if registration._session is session:
                registration._session = None

    monkeypatch.setattr(mcp_client.MCPServerRegistration, "_run_connection", run_connection)
    config = ToolConfig.model_validate({"mcp": {"token_manager_callback_url": "http://manager:7884/mcp/oauth2/callback"}, "mcp_servers": {"demo": {"transport": "stdio", "command": "demo"}}})
    try:
        first = FakeProvider()
        await registry.register_tools(channel="web_client", user_id="retry-test", provider=first, workspace=tmp_path, config=config)
        registration = next(iter(pooled_mcp_registrations()))
        assert await registration.start_tool_discovery() == []
        assert registration.get_status()["status"] == "unavailable"

        providers = [FakeProvider(), FakeProvider()]
        for provider in providers:
            await asyncio.wait_for(registry.register_tools(
                channel="web_client",
                user_id="retry-test", provider=provider, workspace=tmp_path, config=config,
            ), 1)
        await asyncio.wait_for(reconnect_started.wait(), 1)
        assert attempts == 2
        assert registration.get_status()["status"] == "connecting"
        assert all(not provider.mcp_tools for provider in providers)
        release.set()
        await asyncio.wait_for(registration.start_tool_discovery(), 1)
        for provider in providers:
            assert [tool.__name__ for _, tool in provider.mcp_tools] == ["mcp__demo__echo"]
        assert registration.get_status()["status"] == "ready"
        assert attempts == 2
    finally:
        release.set()
        await mcp_client.close_all_mcp_connections()


@pytest.mark.asyncio
async def test_mcp_status_tool_is_not_registered_without_servers(tmp_path):
    provider = FakeProvider()
    await registry.register_tools(channel="web_client", user_id="no-mcp", provider=provider, workspace=tmp_path, config=ToolConfig(mcp={"token_manager_callback_url": "http://manager:7884/mcp/oauth2/callback"}))
    assert "list_deferred_or_unready_mcp_servers" not in provider.function_tools
    assert provider.mcp_tools == []


@pytest.mark.asyncio
async def test_ready_mcp_tools_are_sent_on_the_next_model_call(tmp_path, monkeypatch, make_openai_sdk_client):
    release = asyncio.Event()

    class Session:
        async def list_tools(self):
            await release.wait()
            return SimpleNamespace(tools=[{"name": "echo"}, {"name": "ping"}])

    async def connect(registration):
        registration._session = Session()

    async def upstream():
        if False:
            yield

    monkeypatch.setattr(mcp_client.MCPServerRegistration, "_connect", connect)
    provider = OpenAIProvider(
        client=make_openai_sdk_client(), default_model="test", parameters=LLMParameters(),
    )
    completion = Mock(side_effect=lambda **_kwargs: upstream())
    monkeypatch.setattr(provider._stream_client, "create", completion)
    chats_scheduled_mid_registration = []
    register_mcp_tool = provider.register_mcp_tool

    def register_and_schedule_chat(tool, *, tool_json, defer_loading):
        register_mcp_tool(tool, tool_json=tool_json, defer_loading=defer_loading)
        if tool.__name__ == "mcp__demo__echo":
            # Schedule chat after the first insertion; it must only run once
            # the synchronous registration callback has published both tools.
            chats_scheduled_mid_registration.append(asyncio.create_task(provider.chat(messages=[])))

    monkeypatch.setattr(provider, "register_mcp_tool", register_and_schedule_chat)
    config = ToolConfig.model_validate({"mcp": {"token_manager_callback_url": "http://manager:7884/mcp/oauth2/callback"}, "mcp_servers": {
        "demo": {"transport": "streamable-http", "url": "https://example.test/mcp", "description": "查询模型评测、对比模型能力和成本"},
    }})
    try:
        await registry.register_tools(channel="web_client", user_id="next-model-call", provider=provider, workspace=tmp_path, config=config)
        first = await provider.chat(messages=[])
        assert "list_deferred_or_unready_mcp_servers" in first.tool_call_funcs
        status_schema = next(
            tool for tool in completion.call_args.kwargs["tools"]
            if tool["function"]["name"] == "list_deferred_or_unready_mcp_servers"
        )
        assert "是否需要等待" in status_schema["function"]["description"]
        assert "## demo\n查询模型评测、对比模型能力和成本" in status_schema["function"]["description"]
        status = await first.tool_call_funcs["list_deferred_or_unready_mcp_servers"]()
        assert status == "## demo（状态 connecting，延迟加载 否）\n查询模型评测、对比模型能力和成本"
        assert "mcp__demo__echo" not in first.tool_call_funcs
        assert "mcp__demo__echo" not in {tool["function"]["name"] for tool in completion.call_args.kwargs["tools"]}
        assert [chunk async for chunk in first.iter_mix_chunks] == []

        release.set()
        [registration] = pooled_mcp_registrations()
        await asyncio.wait_for(registration.start_tool_discovery(), timeout=1)
        assert len(chats_scheduled_mid_registration) == 1
        [concurrent] = await asyncio.gather(*chats_scheduled_mid_registration)
        assert {"mcp__demo__echo", "mcp__demo__ping"} <= concurrent.tool_call_funcs.keys()
        assert {"mcp__demo__echo", "mcp__demo__ping"} <= {
            tool["function"]["name"] for tool in completion.call_args.kwargs["tools"]
        }
        assert [chunk async for chunk in concurrent.iter_mix_chunks] == []
        second = await provider.chat(messages=[])
        assert "mcp__demo__echo" in second.tool_call_funcs
        assert "mcp__demo__echo" in {tool["function"]["name"] for tool in completion.call_args.kwargs["tools"]}
        assert [chunk async for chunk in second.iter_mix_chunks] == []

        executor = ToolExecutor(workspace=tmp_path, max_result_chars=1000)
        assert provider.default_tools["mcp__demo__echo"].func is second.tool_call_funcs["mcp__demo__echo"]
        result = await executor.execute_one(
            ToolCallRequest(id="late", name="mcp__demo__echo", arguments={}),
            tool_call_funcs=first.tool_call_funcs,
            not_interactive=False,
        )
        assert not result.succeeded
        assert "Tool is not registered for this request" in result.value
    finally:
        await mcp_client.close_all_mcp_connections()

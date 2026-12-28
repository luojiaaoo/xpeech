import asyncio
import json
from contextlib import aclosing
from copy import deepcopy
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from xpeech.agent.loop import AgentLoop
from xpeech.agent.server.context import user_id_var
from xpeech.agent.server.routes.chat import submit_answer
from xpeech.agent.skills.skill import SkillsLoader
from xpeech.agent.tool_executor import ToolExecutor
from xpeech.agent.tools import shell as shell_module
from xpeech.agent.tools.ask_user_question import ask_user_question
from xpeech.agent.tools.helper import as_tool, get_tool_model_cls
from xpeech.agent.tools.mcp_client import create_mcp_registration
from xpeech.agent.tools.postprocess import ExecutionRequest, PostProcessRequest, SendFileRequest, WaitRequest
from xpeech.agent.tools.wait_tool import WaitToolArgs
from xpeech.agent.tools.wrappers import ExecutionConfirmationParam, ExecutionDecision, wrap_tool
from xpeech.agent.tools.wrappers.execution_request import execution_request_schema
from xpeech.config.settings import settings
from xpeech.provider.openai_provider import OpenAIProvider
from xpeech.provider.schema import LLMParameters, ToolCallRequest
from xpeech.subapp.channel.feishu.cards import build_feishu_interaction_card
from xpeech.utils import answer as answer_utils
from xpeech.utils.answer import QuestionContext, QuestionForm, build_execution_confirmation
from xpeech.utils.security import dcg as dcg_module
from xpeech.utils.security.sandbox import executor as executor_module
from xpeech.utils.security.sandbox.schema import CommandResult


class CommandArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    command: str
    timeout_ms: int = Field(default=100, gt=0)


def provider():
    return OpenAIProvider(
        client=SimpleNamespace(), default_model="test", parameters=LLMParameters()
    )


def stream_for(tmp_path, current_provider, calls, history, *, tool_timeout=1, not_interactive):
    agent_loop = AgentLoop.__new__(AgentLoop)
    agent_loop.tool_executor = ToolExecutor(
        workspace=tmp_path,
        max_result_chars=10_000,
        max_tool_timeout=tool_timeout,
    )
    response = SimpleNamespace(
        tool_calls=calls,
        content="",
        tool_call_funcs={name: tool.func for name, tool in current_provider.default_tools.items()},
    )
    return agent_loop.tool_call(
        response,
        history,
        0,
        "approval-user",
        "approval-session",
        "Alice",
        session_metadata={"source": "test"},
        channel="web",
        not_interactive=not_interactive,
    )


async def answer(event, value):
    result = await submit_answer(
        "approval-user", "approval-session", value, json.loads(event["context"])["interaction_id"], event["event"],
    )
    assert result == {"message": "Answer received"}


@pytest.mark.asyncio
async def test_execution_request_carries_confirmation_without_running_original_function(tmp_path):
    async def shell(args: CommandArgs):
        """Execute a command."""
        pytest.fail("placeholder executed the actual command")

    current_provider = provider()
    current_provider.register_function_tool(wrap_tool(shell, requires_confirmation=ExecutionConfirmationParam()))
    call = ToolCallRequest(
        id="1", name="shell", arguments={"command": "echo hello", "execution_description": "输出 hello"}
    )
    [result] = [
        result
        async for result in ToolExecutor(
            workspace=tmp_path,
            max_result_chars=10_000,
        ).execute(
            [call], tool_call_funcs={"shell": current_provider.default_tools["shell"].func}, channel="web_client",
            not_interactive=False, allow_background=False,
        )
    ]
    assert result.succeeded
    assert isinstance(result.value, ExecutionRequest)
    assert result.value.confirmation.model_dump() == {
        "title": "执行确认",
        "description": "输出 hello",
        "tool_call_id": call.id,
        "tool_name": call.name,
        "arguments": {"command": "echo hello"},
        "timeout_seconds": 300,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["shutdown -h now", "reboot", "poweroff", "init 6", "telinit 0"])
async def test_power_commands_are_rejected_without_prompting(tmp_path, monkeypatch, command):
    monkeypatch.setattr(executor_module.platform, "system", lambda: "Linux")
    monkeypatch.setattr(executor_module.shutil, "which", lambda name: f"/usr/bin/{name}")
    initialize = AsyncMock()
    execute = AsyncMock()
    monkeypatch.setattr(executor_module.SandboxExecutor, "ensure_python_environment", initialize)
    monkeypatch.setattr(executor_module.sandbox_manager, "run", execute)
    process = SimpleNamespace(returncode=1, communicate=AsyncMock(return_value=(b'{"decision":"deny"}', b"")))
    monkeypatch.setattr(dcg_module.asyncio, "create_subprocess_exec", AsyncMock(return_value=process))
    current_provider = provider()
    current_provider.register_function_tool(
        wrap_tool(
            shell_module.build_shell_tools(tmp_path, skills_loader=SkillsLoader(tmp_path, channel="web_client", user_id="test-user")),
            requires_confirmation=ExecutionConfirmationParam(callback=partial(dcg_module.shell_requires_confirmation, workspace=tmp_path)),
        )
    )
    call = ToolCallRequest(
        id="1", name="shell", arguments={"command": command, "execution_description": "测试硬拦截"}
    )
    events = []
    async for event in stream_for(tmp_path, current_provider, [call], [], not_interactive=False):
        events.append(event)
        if event["event"] == "execution_confirmation":
            await answer(event, "confirm")
    assert [event["event"] for event in events] == ["tool_call", "tool_call_result"]
    assert "发现高危命令，直接拒绝执行" in json.loads(events[-1]["context"])["result"]
    initialize.assert_not_awaited()
    execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_shell_checks_once_before_confirmed_execution(tmp_path, monkeypatch):
    monkeypatch.setattr(executor_module.platform, "system", lambda: "Linux")
    monkeypatch.setattr(executor_module.shutil, "which", lambda name: f"/usr/bin/{name}")
    initialize = AsyncMock()
    execute = AsyncMock(return_value=CommandResult(b"removed", b"", 0))
    monkeypatch.setattr(executor_module.SandboxExecutor, "ensure_python_environment", initialize)
    monkeypatch.setattr(executor_module.sandbox_manager, "run", execute)
    process = SimpleNamespace(returncode=1, communicate=AsyncMock(return_value=(b'{"decision":"ask"}', b"")))
    check = AsyncMock(return_value=process)
    monkeypatch.setattr(dcg_module.asyncio, "create_subprocess_exec", check)
    current_provider = provider()
    current_provider.register_function_tool(
        wrap_tool(
            shell_module.build_shell_tools(tmp_path, skills_loader=SkillsLoader(tmp_path, channel="web_client", user_id="test-user")),
            requires_confirmation=ExecutionConfirmationParam(callback=partial(dcg_module.shell_requires_confirmation, workspace=tmp_path)),
        )
    )
    call = ToolCallRequest(
        id="1", name="shell", arguments={"command": "rm -rf ./build", "execution_description": "删除构建目录"}
    )
    events = []
    async for event in stream_for(tmp_path, current_provider, [call], [], not_interactive=False):
        events.append(event)
        if event["event"] == "execution_confirmation":
            execute.assert_not_awaited()
            await answer(event, "confirm")
    assert [event["event"] for event in events] == ["tool_call", "execution_confirmation", "tool_call_result"]
    assert "removed" in json.loads(events[-1]["context"])["result"]
    check.assert_awaited_once()
    execute.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("async_check", [False, True])
@pytest.mark.parametrize("decision", list(ExecutionDecision))
@pytest.mark.parametrize("not_interactive", [False, True])
@pytest.mark.parametrize("request_user_confirmation", [None, False, True])
async def test_optional_confirmation_check_receives_json_and_controls_prompt(
    tmp_path, async_check, decision, not_interactive, request_user_confirmation,
):
    checks = []
    executions = []

    def check(payload: str) -> ExecutionDecision:
        checks.append(json.loads(payload))
        return decision

    async def async_checker(payload: str) -> ExecutionDecision:
        return check(payload)

    def shell(args: CommandArgs):
        """Execute a command."""
        executions.append(args)
        return "command output"

    current_provider = provider()
    current_provider.register_function_tool(
        wrap_tool(
            shell,
            requires_confirmation=ExecutionConfirmationParam(
                callback=async_checker if async_check else check,
                prompt="根据本次操作判断是否需要确认。" if request_user_confirmation is not None else None,
            ),
        )
    )
    arguments = {"command": "echo hello", "execution_description": "输出 hello"}
    if request_user_confirmation is not None:
        arguments["request_user_confirmation"] = request_user_confirmation
    call = ToolCallRequest(id="1", name="shell", arguments=arguments)
    events = []
    history = []
    async for event in stream_for(tmp_path, current_provider, [call], history, not_interactive=not_interactive):
        events.append(event)
        if event["event"] == "execution_confirmation":
            assert not not_interactive
            assert executions == []
            await answer(event, "confirm")

    assert checks == [arguments]
    needs_confirmation = decision is ExecutionDecision.CONFIRM or request_user_confirmation is True
    denied = decision is ExecutionDecision.DENY or (needs_confirmation and not_interactive)
    confirmed = needs_confirmation and not denied
    assert [event["event"] for event in events] == (
        ["tool_call", "execution_confirmation", "tool_call_result"]
        if confirmed
        else ["tool_call", "tool_call_result"]
    )
    result = json.loads(events[-1]["context"])["result"]
    assert result.startswith("【用户确认后执行】") is confirmed
    assert history[-1]["content"].endswith("\n\n" + result)
    if denied:
        assert "PermissionError" in result and "拒绝执行" in result
        assert executions == []
        assert ("approval-user", "approval-session") not in AgentLoop.PENDING_ANSWERS
        return
    assert result.split("\n\n")[-1] == "command output"
    [args] = executions
    assert type(args) is CommandArgs
    assert args.command == "echo hello" and args.timeout_ms == 100


@pytest.mark.asyncio
@pytest.mark.parametrize("request_user_confirmation", [None, False, True])
@pytest.mark.parametrize("not_interactive", [False, True])
@pytest.mark.parametrize("has_arguments", [False, True])
async def test_prompt_confirmation_uses_model_decision(
    tmp_path, request_user_confirmation, not_interactive, has_arguments,
):
    executions = []

    def shell(args: CommandArgs):
        """Execute a command."""
        assert type(args) is CommandArgs
        executions.append(args.model_dump(exclude_unset=True))
        return "done"

    async def ping():
        """Ping."""
        executions.append({})
        return "done"

    prompt = "删除文件需要确认，读取信息可直接执行。"
    tool = wrap_tool(
        shell if has_arguments else ping, requires_confirmation=ExecutionConfirmationParam(prompt=prompt),
    )
    schema = as_tool(tool)["function"]
    assert prompt in schema["description"]
    assert schema["parameters"]["properties"]["request_user_confirmation"]["type"] == "boolean"
    assert get_tool_model_cls(tool).model_cls.model_fields["request_user_confirmation"].default is False

    current_provider = provider()
    current_provider.register_function_tool(tool)
    original_arguments = {"command": "echo hello"} if has_arguments else {}
    arguments = {**original_arguments, "execution_description": "测试模型判断"}
    if request_user_confirmation is not None:
        arguments["request_user_confirmation"] = request_user_confirmation
    call = ToolCallRequest(id="prompt", name=tool.__name__, arguments=arguments)
    events = []
    async for event in stream_for(tmp_path, current_provider, [call], [], not_interactive=not_interactive):
        events.append(event)
        if event["event"] == "execution_confirmation":
            assert executions == []
            assert json.loads(event["context"])["arguments"] == original_arguments
            await answer(event, "confirm")

    assert [event["event"] for event in events] == (
        ["tool_call", "execution_confirmation", "tool_call_result"]
        if request_user_confirmation and not not_interactive else ["tool_call", "tool_call_result"]
    )
    result = json.loads(events[-1]["context"])
    if request_user_confirmation and not_interactive:
        assert not result["success"] and "拒绝执行" in result["result"]
        assert executions == []
    else:
        assert result["success"] and result["result"].endswith("done")
        assert executions == [original_arguments]


@pytest.mark.asyncio
@pytest.mark.parametrize("behavior", ["error", "timeout", "invalid_result", "deny"])
@pytest.mark.parametrize("model_requests_confirmation", [False, True])
async def test_confirmation_check_failure_never_prompts_or_executes(tmp_path, behavior, model_requests_confirmation):
    async def ping():
        """Ping."""
        pytest.fail("failed check executed the actual tool")

    async def check(payload):
        if behavior == "error":
            raise RuntimeError("check failed")
        if behavior == "timeout":
            await asyncio.sleep(1)
        return ExecutionDecision.DENY if behavior == "deny" else "invalid"

    current_provider = provider()
    current_provider.register_function_tool(wrap_tool(
        ping, requires_confirmation=ExecutionConfirmationParam(callback=check, prompt="根据本次操作判断是否需要确认。"),
    ))
    call = ToolCallRequest(id="1", name="ping", arguments={
        "execution_description": "测试", "request_user_confirmation": model_requests_confirmation,
    })
    events = [event async for event in stream_for(
        tmp_path, current_provider, [call], [], tool_timeout=0.05,
        not_interactive=False,
    )]
    assert [event["event"] for event in events] == ["tool_call", "tool_call_result"]
    result = json.loads(events[-1]["context"])["result"]
    if behavior == "error":
        assert result == "RuntimeError: check failed"
    elif behavior == "timeout":
        assert "timed out" in result
    elif behavior == "deny":
        assert result == "PermissionError: 发现高危命令，直接拒绝执行。"
    else:
        assert result == "TypeError: requires_confirmation.callback must return an ExecutionDecision"


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_result", [None, True, False, "allow", "confirm", "deny"])
async def test_callback_requires_enum_and_never_executes_legacy_values(tmp_path, invalid_result):
    async def ping():
        """Ping."""
        pytest.fail("invalid decision executed the tool")

    current_provider = provider()
    current_provider.register_function_tool(wrap_tool(
        ping, requires_confirmation=ExecutionConfirmationParam(callback=lambda _: invalid_result),
    ))
    call = ToolCallRequest(id="1", name="ping", arguments={"execution_description": "测试决策类型"})
    events = [event async for event in stream_for(tmp_path, current_provider, [call], [], not_interactive=False)]
    assert [event["event"] for event in events] == ["tool_call", "tool_call_result"]
    assert json.loads(events[-1]["context"])["result"] == (
        "TypeError: requires_confirmation.callback must return an ExecutionDecision"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("confirm", "confirmed"),
        ("cancel", "cancelled"),
        ('{"decision":"confirm"}', "invalid"),
        ('{"decision":"cancel"}', "invalid"),
        ("unconfirmed", "invalid"),
        ("answer=confirm", "invalid"),
        ("confirm cancel", "invalid"),
        ("invalid", "invalid"),
        ("", "invalid"),
    ],
)
async def test_execution_confirmation_requires_an_exact_plain_text_reply(tmp_path, reply, expected):
    executions = []

    async def shell(args: CommandArgs):
        """Execute a test command."""
        executions.append(args)
        return "command output"

    current_provider = provider()
    current_provider.register_function_tool(wrap_tool(shell, requires_confirmation=ExecutionConfirmationParam()))
    call = ToolCallRequest(
        id="shell-1", name="shell", arguments={"command": "echo hello", "execution_description": "输出 hello"}
    )
    history = []
    events = []
    async for event in stream_for(tmp_path, current_provider, [call], history, not_interactive=False):
        events.append(event)
        if event["event"] == "execution_confirmation":
            assert executions == []
            form = json.loads(event["context"])
            assert form["tool_call_id"] == call.id
            assert form["description"] == "输出 hello"
            assert form["arguments"] == {"command": "echo hello"}
            assert form["timeout_seconds"] == 300
            assert "type" not in form
            assert "fields" not in form
            card = build_feishu_interaction_card(event["context"], confirmation=True)
            assert card["header"]["subtitle"] == {"tag": "plain_text", "content": ""}
            [description, details, hint, actions] = card["body"]["elements"]
            assert description == {
                "tag": "div",
                "text": {
                    "tag": "plain_text",
                    "content": "输出 hello",
                    "text_size": "normal",
                    "text_align": "left",
                    "text_color": "default",
                },
                "margin": "0px 0px 0px 0px",
            }
            assert details["tag"] == "collapsible_panel" and details["expanded"] is False
            assert "echo hello" in details["elements"][0]["content"]
            assert "shell" in details["elements"][0]["content"]
            assert "请在" in hint["content"]
            buttons = [column["elements"][0] for column in actions["columns"]]
            assert [button["text"]["content"] for button in buttons] == ["确认", "取消"]
            assert [button["behaviors"][0]["value"] for button in buttons] == [
                {"decision": "confirm", "tool_call_id": call.id},
                {"decision": "cancel", "tool_call_id": call.id},
            ]
            await answer(event, reply)

    assert [event["event"] for event in events] == ["tool_call", "execution_confirmation", "tool_call_result"]
    result = json.loads(events[-1]["context"])
    assert (result["tool_call_id"], result["name"]) == ("shell-1", "shell")
    if expected == "confirmed":
        assert result["result"].startswith("【用户确认后执行】")
        assert history[-1]["content"].endswith(result["result"])
    else:
        assert history[-1]["content"].endswith("\n\n" + result["result"])
    assert ("approval-user", "approval-session") not in AgentLoop.PENDING_ANSWERS
    if expected == "confirmed":
        assert result["result"].split("\n\n")[-1] == "command output"
        [args] = executions
        assert type(args) is CommandArgs
        assert args.command == "echo hello" and args.timeout_ms == 100
    elif expected == "cancelled":
        assert executions == []
        assert "取消" in result["result"]
    else:
        assert executions == []
        assert "格式异常" in result["result"]


@pytest.mark.asyncio
@pytest.mark.parametrize("conditional", [False, True])
@pytest.mark.parametrize(
    "arguments",
    [
        {"command": "ok"},
        {"command": "ok", "execution_description": "  "},
        {"command": "ok", "execution_description": "用途", "timeout_ms": -1},
    ],
)
async def test_invalid_request_never_prompts_or_executes(tmp_path, arguments, conditional):
    async def shell(args: CommandArgs):
        """Execute a command."""
        pytest.fail("invalid request executed")

    def check(payload):
        pytest.fail("invalid request reached confirmation check")

    current_provider = provider()
    current_provider.register_function_tool(wrap_tool(
        shell, requires_confirmation=ExecutionConfirmationParam(callback=check if conditional else None),
    ))
    call = ToolCallRequest(id="1", name="shell", arguments=arguments)
    events = [event async for event in stream_for(tmp_path, current_provider, [call], [], not_interactive=False)]
    assert [event["event"] for event in events] == ["tool_call", "tool_call_result"]
    assert "ValidationError" in json.loads(events[-1]["context"])["result"]


@pytest.mark.asyncio
async def test_timeout_does_not_execute(tmp_path, monkeypatch):
    monkeypatch.setattr(answer_utils, "USER_TIMEOUT", 0.01)

    async def ping():
        """Ping."""
        pytest.fail("timed out request executed")

    current_provider = provider()
    current_provider.register_function_tool(wrap_tool(ping, requires_confirmation=ExecutionConfirmationParam()))
    call = ToolCallRequest(id="1", name="ping", arguments={"execution_description": "测试连通性"})
    history = []
    events = [event async for event in stream_for(tmp_path, current_provider, [call], history, not_interactive=False)]
    confirmation_event = next(event for event in events if event["event"] == "execution_confirmation")
    assert json.loads(confirmation_event["context"])["timeout_seconds"] == 1
    assert "超时" in json.loads(events[-1]["context"])["result"]
    assert not history[-1]["content"].startswith("【用户确认后执行】")
    assert ("approval-user", "approval-session") not in AgentLoop.PENDING_ANSWERS


@pytest.mark.asyncio
async def test_multiple_requests_are_confirmed_individually(tmp_path):
    executions = []

    def ping():
        """Synchronous ping."""
        executions.append("ping")
        return "pong"

    current_provider = provider()
    current_provider.register_function_tool(wrap_tool(ping, requires_confirmation=ExecutionConfirmationParam()))
    calls = [
        ToolCallRequest(id=str(i), name="ping", arguments={"execution_description": f"测试 {i}"}) for i in range(2)
    ]
    questions = []
    results = []
    async for event in stream_for(tmp_path, current_provider, calls, [], not_interactive=False):
        if event["event"] == "execution_confirmation":
            questions.append(event)
            assert executions == []
            await answer(event, "cancel" if len(questions) == 1 else "confirm")
        elif event["event"] == "tool_call_result":
            results.append(json.loads(event["context"]))
    assert len(questions) == 2
    forms = [json.loads(event["context"]) for event in questions]
    assert {form["tool_call_id"]: form["description"] for form in forms} == {"0": "测试 0", "1": "测试 1"}
    assert executions == ["ping"]
    assert "取消" in results[0]["result"]
    assert results[1]["result"].startswith("【用户确认后执行】")
    assert results[1]["result"].split("\n\n")[-1] == "pong"


@pytest.mark.asyncio
async def test_confirmed_execution_runs_while_next_confirmation_is_pending(tmp_path):
    release = asyncio.Event()
    started = asyncio.Event()

    async def ping():
        """Wait for release."""
        started.set()
        await release.wait()
        return "pong"

    current_provider = provider()
    current_provider.register_function_tool(wrap_tool(ping, requires_confirmation=ExecutionConfirmationParam()))
    calls = [
        ToolCallRequest(id=str(i), name="ping", arguments={"execution_description": f"测试 {i}"}) for i in range(2)
    ]
    stream = stream_for(tmp_path, current_provider, calls, [], tool_timeout=5, not_interactive=False)
    try:
        async with asyncio.timeout(2):
            assert (await anext(stream))["event"] == "tool_call"
            first = await anext(stream)
            assert first["event"] == "execution_confirmation"
            await answer(first, "confirm")
            second = await anext(stream)
            assert second["event"] == "execution_confirmation"
            with pytest.raises(HTTPException) as exc:
                await answer(first, "confirm")
            assert exc.value.status_code == 409
            await started.wait()
            release.set()
            result = json.loads((await anext(stream))["context"])
            assert result["tool_call_id"] == json.loads(first["context"])["tool_call_id"]
            assert result["success"] and result["result"].endswith("pong")
            await answer(second, "cancel")
            result = json.loads((await anext(stream))["context"])
            assert result["tool_call_id"] == json.loads(second["context"])["tool_call_id"]
            assert not result["success"]
    finally:
        release.set()
        await stream.aclose()


@pytest.mark.asyncio
async def test_cancelling_while_waiting_cleans_up_without_execution(tmp_path):
    async def ping():
        """Ping."""
        pytest.fail("cancelled request executed")

    current_provider = provider()
    current_provider.register_function_tool(wrap_tool(ping, requires_confirmation=ExecutionConfirmationParam()))
    call = ToolCallRequest(id="1", name="ping", arguments={"execution_description": "测试"})
    question_received = asyncio.Event()

    async def consume():
        async for event in stream_for(tmp_path, current_provider, [call], [], not_interactive=False):
            if event["event"] == "execution_confirmation":
                question_received.set()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(question_received.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert ("approval-user", "approval-session") not in AgentLoop.PENDING_ANSWERS


@pytest.mark.asyncio
async def test_confirmation_wait_does_not_consume_execution_timeout(tmp_path):
    async def ping():
        """Ping."""
        return "pong"

    current_provider = provider()
    current_provider.register_function_tool(wrap_tool(ping, requires_confirmation=ExecutionConfirmationParam()))
    call = ToolCallRequest(id="1", name="ping", arguments={"execution_description": "测试"})
    async for event in stream_for(tmp_path, current_provider, [call], [], tool_timeout=0.01, not_interactive=False):
        if event["event"] == "execution_confirmation":
            await asyncio.sleep(0.03)
            await answer(event, "confirm")
        elif event["event"] == "tool_call_result":
            result = json.loads(event["context"])["result"]
            assert result.startswith("【用户确认后执行】")
            assert result.split("\n\n")[-1] == "pong"


@pytest.mark.asyncio
@pytest.mark.parametrize("needs_confirmation", [False, True])
@pytest.mark.parametrize("behavior", ["error", "timeout", "large_result"])
async def test_direct_execution_preserves_error_timeout_and_result_handling(
    tmp_path, behavior, needs_confirmation
):
    async def ping():
        """Ping."""
        if behavior == "error":
            raise RuntimeError("test failure")
        if behavior == "timeout":
            await asyncio.sleep(1)
        return "x" * 10_100

    current_provider = provider()
    current_provider.register_function_tool(wrap_tool(
        ping, requires_confirmation=ExecutionConfirmationParam(
            callback=lambda _: ExecutionDecision.CONFIRM if needs_confirmation else ExecutionDecision.ALLOW,
        ),
    ))
    call = ToolCallRequest(id="1", name="ping", arguments={"execution_description": "测试"})
    history = []
    async for event in stream_for(
        tmp_path, current_provider, [call], history, tool_timeout=0.05,
        not_interactive=False,
    ):
        if event["event"] == "execution_confirmation":
            await answer(event, "confirm")
        elif event["event"] == "tool_call_result":
            payload = json.loads(event["context"])
            result = payload["result"]
            assert payload["success"] is (behavior == "large_result")
            if needs_confirmation:
                assert result.startswith("【用户确认后执行】")
                assert history[-1]["content"].endswith(result)
            else:
                assert history[-1]["content"].endswith("\n\n" + result)
            if behavior == "error":
                assert result.split("\n\n")[-1] == "RuntimeError: test failure"
            elif behavior == "timeout":
                assert "timed out" in result
            else:
                saved_path = result.split("Full result saved to: ")[1]
                assert (tmp_path / saved_path).read_text() == "x" * 10_100


@pytest.mark.asyncio
async def test_confirmed_execution_injects_runtime_context(tmp_path):
    async def shell(args: CommandArgs, session_metadata, user_id, sender_name, channel, session_id):
        """Execute a command."""
        return f"{args.command}:{user_id}:{sender_name}:{channel}:{session_id}:{session_metadata['source']}"

    current_provider = provider()
    current_provider.register_function_tool(wrap_tool(shell, requires_confirmation=ExecutionConfirmationParam()))
    call = ToolCallRequest(
        id="1", name="shell", arguments={"command": "echo hello", "execution_description": "输出 hello"}
    )
    result = None
    async for event in stream_for(tmp_path, current_provider, [call], [], not_interactive=False):
        if event["event"] == "execution_confirmation":
            await answer(event, "confirm")
        elif event["event"] == "tool_call_result":
            result = json.loads(event["context"])["result"]
    assert result.startswith("【用户确认后执行】")
    assert result.split("\n\n")[-1] == "echo hello:approval-user:Alice:web:approval-session:test"


@pytest.mark.asyncio
@pytest.mark.parametrize("needs_confirmation", [False, True])
async def test_confirmation_notice_preserves_multimodal_output(tmp_path, needs_confirmation):
    blocks = [
        {"type": "text", "text": "tool output"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,test"}},
    ]
    executions = []

    async def render():
        """Return multimodal content."""
        executions.append("executed")
        return blocks

    current_provider = provider()
    current_provider.register_function_tool(wrap_tool(
        render, requires_confirmation=ExecutionConfirmationParam(
            callback=lambda _: ExecutionDecision.CONFIRM if needs_confirmation else ExecutionDecision.ALLOW,
        ),
    ))
    call = ToolCallRequest(id="render", name="render", arguments={"execution_description": "测试返回内容"})
    history = []
    async for event in stream_for(tmp_path, current_provider, [call], history, not_interactive=False):
        if event["event"] == "execution_confirmation":
            assert executions == []
            await answer(event, "confirm")
        elif event["event"] == "tool_call_result":
            payload = json.loads(event["context"])
            assert payload["success"]
            if needs_confirmation:
                assert payload["result"][0]["text"].startswith("【用户确认后执行】")
                assert payload["result"][1:] == blocks
            else:
                assert payload["result"] == blocks
            assert history[-1]["content"][1:] == payload["result"]
    content = history[-1]["content"]
    if needs_confirmation:
        assert content[0]["text"].startswith("【工具调用】发起时间：")
        assert content[1]["type"] == "text" and content[1]["text"].startswith("【用户确认后执行】")
        assert content[2:] == blocks
    else:
        assert content[0]["text"].startswith("【工具调用】发起时间：")
        assert content[1:] == blocks
    assert executions == ["executed"]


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


@pytest.mark.asyncio
@pytest.mark.usefixtures("mcp_sandbox_context")
@pytest.mark.parametrize("needs_confirmation", [None, False, True])
@pytest.mark.parametrize("not_interactive", [False, True])
async def test_mcp_placeholder_preserves_schema_and_only_sends_original_arguments(
    tmp_path, needs_confirmation, not_interactive
):
    remote_calls = []

    class Session:
        async def list_tools(self):
            return SimpleNamespace(
                tools=[
                    {
                        "name": "echo",
                        "description": "Echo",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "text": {"type": "string", "enum": ["hello", "world"]},
                                "style": {"type": "string", "default": "plain"},
                            },
                            "required": ["text"],
                            "additionalProperties": True,
                        },
                    }
                ]
            )

        async def call_tool(self, name, arguments):
            remote_calls.append((name, arguments))
            return {"content": [{"type": "text", "text": "remote result"}]}

    registration = create_mcp_registration(server_name="demo", transport="stdio", command="demo", enabled_tools=["*"], workspace=tmp_path, skills_loader=SkillsLoader(tmp_path, channel="web_client", user_id="test-user"))
    registration._session = Session()
    [binding] = await registration._discover_tool_bindings()
    original = deepcopy(binding.schema)
    wrapped_schema = execution_request_schema(binding.schema)
    assert binding.schema == original
    parameters = wrapped_schema["function"]["parameters"]
    assert parameters["required"] == ["text", "execution_description"]
    assert parameters["properties"]["text"]["enum"] == ["hello", "world"]
    assert parameters["additionalProperties"] is True

    current_provider = provider()
    checks = []

    def check(payload):
        checks.append(json.loads(payload))
        return ExecutionDecision.CONFIRM if needs_confirmation else ExecutionDecision.ALLOW

    current_provider.register_mcp_tool(
        wrap_tool(
            binding.func, requires_confirmation=ExecutionConfirmationParam(callback=check if needs_confirmation is not None else None),
        ),
        tool_json=wrapped_schema,
    )
    call = ToolCallRequest(
        id="1",
        name="mcp__demo__echo",
        arguments={
            "text": "hello",
            "extra": 1,
            "execution_description": "测试 MCP 调用",
            "execution_title": "发送测试消息",
        },
    )
    denied = not_interactive and needs_confirmation is not False
    events = []
    async for event in stream_for(tmp_path, current_provider, [call], [], not_interactive=not_interactive):
        events.append(event)
        if event["event"] == "execution_confirmation":
            assert not not_interactive
            question = json.loads(event["context"])
            assert question["title"] == "发送测试消息"
            assert question["description"] == "测试 MCP 调用"
            assert question["arguments"] == {"text": "hello", "extra": 1}
            assert "confirm_label" not in question
            assert "view_label" not in question
            assert "execution_title" not in question["description"]
            assert remote_calls == []
            await answer(event, "confirm")
        elif event["event"] == "tool_call_result":
            result = json.loads(event["context"])["result"]
            if denied:
                assert "PermissionError" in result and "拒绝执行" in result
            else:
                confirmed = not not_interactive and needs_confirmation is not False
                assert result.startswith("【用户确认后执行】") is confirmed
                assert result.split("\n\n")[-1] == "remote result"
    if not_interactive:
        assert [event["event"] for event in events] == ["tool_call", "tool_call_result"]
    assert remote_calls == ([] if denied else [("echo", {"text": "hello", "extra": 1})])
    assert checks == ([] if needs_confirmation is None else [call.arguments])


@pytest.mark.asyncio
async def test_ask_user_question_passes_structured_form_to_channels_and_returns_user_answer(tmp_path):
    current_provider = provider()
    current_provider.register_function_tool(ask_user_question)
    questions = [
        {**CHOICE_QUESTION, "question": "选哪个？"},
        {**CHOICE_QUESTION, "question": "选哪些？", "multi_select": True},
    ]
    arguments = {"questions": questions}
    call = ToolCallRequest(id="1", name="ask_user_question", arguments=arguments)
    reply = (
        '1. 选哪个？ → {"choices":[],"supplement":"自定义答案"}\n'
        '2. 选哪些？ → {"choices":["选项甲","选项乙"],"supplement":"补充内容"}'
    )
    history = []
    question_shown = result_received = False
    async for event in stream_for(tmp_path, current_provider, [call], history, not_interactive=False):
        if event["event"] == "question":
            question_shown = True
            form = QuestionContext.model_validate_json(event["context"])
            assert form.model_dump() == {
                "interaction_id": form.interaction_id,
                "questions": [{"multi_select": False, **questions[0]}, questions[1]],
            }
            card = build_feishu_interaction_card(event["context"])
            assert "header" not in card
            assert card["config"] == {"update_multi": True}
            elements = card["body"]["elements"][0]["elements"]
            assert elements[0] == {"tag": "markdown", "content": "【范围】选哪个？"}
            assert elements[1]["options"][0] == {
                "text": {"tag": "plain_text", "content": "选项甲"}, "value": "option1_1",
            }
            assert elements[2]["name"] == "question_1_supplement"
            assert elements[3] == {"tag": "hr"}
            assert elements[5]["tag"] == "multi_select_static"
            assert elements[6]["name"] == "question_2_supplement"
            await answer(event, reply)
        elif event["event"] == "tool_call_result":
            result_received = True
            payload = json.loads(event["context"])
            assert payload["result"] == reply
            assert payload["success"] is True
            assert history[-1]["role"] == "tool"
            timing, saved_reply = history[-1]["content"].split("\n\n", 1)
            assert timing.startswith("【工具调用】发起时间：")
            assert timing.endswith(f"；耗时：{payload['duration_seconds']:.2f} 秒")
            assert saved_reply == reply
    assert question_shown and result_received


CHOICE_QUESTION = {
    "question": "选哪个？",
    "header": "范围",
    "options": [
        {"label": "选项甲", "description": "选择甲"},
        {"label": "选项乙", "description": "选择乙"},
    ],
}


@pytest.mark.asyncio
@pytest.mark.parametrize("request_value", [
    PostProcessRequest(),
    WaitRequest(WaitToolArgs(task_id="a" * 32)),
    ExecutionRequest(
        confirmation=build_execution_confirmation(
            ToolCallRequest(id="nested", name="run", arguments={"execution_description": "嵌套确认"})
        ),
        execution_function=AsyncMock(),
    ),
    SendFileRequest(source="report.pdf"),
    ask_user_question(QuestionForm(questions=[CHOICE_QUESTION])),
])
async def test_confirmed_execution_rejects_nested_requests_except_yield(tmp_path, request_value):
    async def run():
        """Return a request."""
        return request_value

    current_provider = provider()
    current_provider.register_function_tool(wrap_tool(run, requires_confirmation=ExecutionConfirmationParam()))
    call = ToolCallRequest(id="1", name="run", arguments={"execution_description": "测试确认"})
    stream = stream_for(tmp_path, current_provider, [call], [], not_interactive=False)
    assert (await anext(stream))["event"] == "tool_call"
    event = await anext(stream)
    assert event["event"] == "execution_confirmation"
    await answer(event, "confirm")
    with pytest.raises(TypeError, match=f"确认执行后不允许返回 {type(request_value).__name__}"):
        await anext(stream)


@pytest.mark.asyncio
async def test_confirmed_execution_rejects_wait_request_when_registration_fails(tmp_path, monkeypatch):
    release = asyncio.Event()

    async def failed_save(user_id, session_id, task):
        release.set()
        raise OSError("disk full")

    async def run():
        """Request a second tool operation."""
        await release.wait()
        return WaitRequest(WaitToolArgs(task_id="a" * 32))

    monkeypatch.setattr("xpeech.agent.tool_batch.save_background_task", failed_save)
    current_provider = provider()
    current_provider.register_function_tool(wrap_tool(
        run, background=True, requires_confirmation=ExecutionConfirmationParam(),
    ))
    call = ToolCallRequest(id="1", name="run", arguments={
        "execution_description": "测试确认", "yield_time_ms": 1000,
    })
    stream = stream_for(tmp_path, current_provider, [call], [], tool_timeout=5, not_interactive=False)
    assert (await anext(stream))["event"] == "tool_call"
    event = await anext(stream)
    assert event["event"] == "execution_confirmation"
    await answer(event, "confirm")
    with pytest.raises(TypeError, match="确认执行后不允许返回 WaitRequest"):
        await anext(stream)


@pytest.mark.asyncio
async def test_ask_user_question_timeout_is_failed_and_cleans_up_waiter(tmp_path, monkeypatch):
    monkeypatch.setattr(answer_utils, "USER_TIMEOUT", 0.01)
    current_provider = provider()
    current_provider.register_function_tool(ask_user_question)
    call = ToolCallRequest(id="ask-timeout", name="ask_user_question", arguments={"questions": [CHOICE_QUESTION]})
    events = [event async for event in stream_for(tmp_path, current_provider, [call], [], not_interactive=False)]
    payload = json.loads(events[-1]["context"])
    assert events[-1]["event"] == "tool_call_result"
    assert payload["tool_call_id"] == "ask-timeout"
    assert payload["success"] is False
    assert "timeout" in payload["result"]
    assert ("approval-user", "approval-session") not in AgentLoop.PENDING_ANSWERS


@pytest.mark.asyncio
async def test_expired_form_cannot_answer_identical_question_in_same_session(tmp_path, monkeypatch):
    current_provider = provider()
    current_provider.register_function_tool(ask_user_question)
    call = ToolCallRequest(id="same-call", name="ask_user_question", arguments={"questions": [CHOICE_QUESTION]})
    with monkeypatch.context() as patch:
        patch.setattr(answer_utils, "USER_TIMEOUT", 0.01)
        expired = [event async for event in stream_for(tmp_path, current_provider, [call], [], not_interactive=False)]
    old = next(event for event in expired if event["event"] == "question")

    stream = stream_for(tmp_path, current_provider, [call], [], not_interactive=False)
    async with asyncio.timeout(2), aclosing(stream):
        assert (await anext(stream))["event"] == "tool_call"
        current = await anext(stream)
        assert current["event"] == "question"
        assert json.loads(old["context"])["interaction_id"] != json.loads(current["context"])["interaction_id"]
        with pytest.raises(HTTPException) as exc:
            await answer(old, "old answer")
        assert exc.value.status_code == 409
        pending = AgentLoop.PENDING_ANSWERS["approval-user", "approval-session"]
        assert not pending.event.is_set()
        await answer(current, "current answer")
        result = await anext(stream)
        assert result["event"] == "tool_call_result"
        assert json.loads(result["context"])["result"] == "current answer"


def test_placeholder_schema_keeps_original_constraints_and_hides_injected_context():
    async def shell(args: CommandArgs, session_id):
        """Run a command."""

    placeholder = wrap_tool(shell, requires_confirmation=ExecutionConfirmationParam())
    schema = as_tool(placeholder)["function"]["parameters"]
    assert placeholder.__name__ == "shell"
    assert set(schema["properties"]) == {"command", "timeout_ms", "execution_description", "execution_title"}
    assert "execution_description" in schema["required"]
    assert schema["properties"]["timeout_ms"]["exclusiveMinimum"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("needs_confirmation", [False, True])
async def test_custom_confirmation_copy_is_not_passed_to_original_tool(tmp_path, needs_confirmation):
    executions = []

    async def shell(args: CommandArgs):
        """Run a command."""
        executions.append(args.model_dump(exclude_unset=True))
        return "hello"

    current_provider = provider()
    current_provider.register_function_tool(wrap_tool(
        shell, requires_confirmation=ExecutionConfirmationParam(
            callback=lambda _: ExecutionDecision.CONFIRM if needs_confirmation else ExecutionDecision.ALLOW,
        ),
    ))
    call = ToolCallRequest(id="custom-copy", name="shell", arguments={
        "command": "echo hello", "execution_description": "输出 hello",
        "execution_title": "测试命令",
    })
    async for event in stream_for(tmp_path, current_provider, [call], [], not_interactive=False):
        if event["event"] == "execution_confirmation":
            question = json.loads(event["context"])
            assert question["title"] == "测试命令"
            assert question["description"] == "输出 hello"
            assert question["arguments"] == {"command": "echo hello"}
            assert "confirm_label" not in question
            assert "view_label" not in question
            assert "execution_title" not in question["description"]
            card = build_feishu_interaction_card(event["context"], confirmation=True)
            assert card["body"]["elements"][-1]["columns"][0]["elements"][0]["text"]["content"] == "确认"
            await answer(event, "confirm")
        elif event["event"] == "tool_call_result":
            result = json.loads(event["context"])["result"]
            assert result.startswith("【用户确认后执行】") is needs_confirmation
            assert result.split("\n\n")[-1] == "hello"
    assert executions == [{"command": "echo hello"}]


@pytest.mark.parametrize("parameter", ["execution_title"])
def test_confirmation_copy_is_in_schema_and_rejects_blank_values(parameter):
    async def ping():
        """Ping."""

    from xpeech.agent.tools.helper import get_tool_model_cls

    wrapped = wrap_tool(ping, requires_confirmation=ExecutionConfirmationParam())
    model = get_tool_model_cls(wrapped).model_cls
    assert parameter in as_tool(wrapped)["function"]["parameters"]["properties"]
    assert "execution_confirm_label" not in as_tool(wrapped)["function"]["parameters"]["properties"]
    assert "execution_view_label" not in as_tool(wrapped)["function"]["parameters"]["properties"]
    with pytest.raises(ValueError):
        model(execution_description="测试", **{parameter: "  "})

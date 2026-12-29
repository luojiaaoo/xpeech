from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from xpeech.agent import runner as runner_module
from xpeech.agent.runner import AgentRunner
from xpeech.agent.server.schema import InboundMessage, InputText
from xpeech.config.settings import ExtraUserInfoConfig, ToolConfig, settings


class FakeProvider:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs


class FakeAgentLoop:
    instances: list["FakeAgentLoop"] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.messages: list[InboundMessage] = []
        self.not_interactive_values: list[bool] = []
        self.instances.append(self)

    async def run(self, message: InboundMessage, *, not_interactive: bool, inbox=None):
        self.messages.append(message)
        self.not_interactive_values.append(not_interactive)
        yield {"event": "assistant", "context": "hello"}


def make_config(workspace_base_path: Path):
    return SimpleNamespace(
        path=settings.path.model_copy(update={"workspace_base_path": workspace_base_path}),
        llm=SimpleNamespace(
            default_model="test-model",
            parameters=object(),
            support_image=True,
            support_video=False,
            support_json_output=True,
        ),
        tool=ToolConfig(mcp={"token_manager_callback_url": "http://manager:7884/mcp/oauth2/callback"}),
        extra_user_info=ExtraUserInfoConfig(),
    )


@pytest.fixture
def runner_dependencies(monkeypatch: pytest.MonkeyPatch):
    FakeAgentLoop.instances.clear()
    create_templates = AsyncMock()
    register_tools = AsyncMock(return_value=None)
    monkeypatch.setattr(runner_module, "create_workspace_templates", create_templates)
    monkeypatch.setattr(runner_module, "OpenAIProvider", FakeProvider)
    monkeypatch.setattr(runner_module, "AgentLoop", FakeAgentLoop)
    monkeypatch.setattr(runner_module, "register_tools", register_tools)
    return create_templates, register_tools


@pytest.mark.asyncio
async def test_runner_initializes_dependencies_once_and_yields_events(
    tmp_path: Path,
    runner_dependencies,
    make_openai_sdk_client,
):
    create_templates, register_tools = runner_dependencies
    config = make_config(tmp_path)
    client = make_openai_sdk_client()
    runner = await AgentRunner.create(
        "session-1", channel="test", config=config, openai_client=client,
        not_interactive=False,
    )
    message = InboundMessage(
        user_id="session-1",
        session_id="chat-1",
        sender_name="Alice",
        channel="test",
        session_metadata={},
        content=[InputText(text="Hi")],
        timestamp="2026-09-05T10:00:00",
        files=[],
    )

    assert [event async for event in runner.run(message)] == [
        {"event": "assistant", "context": "hello"}
    ]
    assert runner.workspace == (tmp_path / "session-1").resolve()
    assert runner.workspace.is_dir()
    create_templates.assert_awaited_once_with(runner.workspace)
    register_tools.assert_awaited_once()
    assert set(register_tools.await_args.kwargs) == {
        "user_id", "provider", "workspace", "config", "channel", "user_organization",
    }
    assert register_tools.await_args.kwargs["channel"] == "test"
    assert len(FakeAgentLoop.instances) == 1
    assert FakeAgentLoop.instances[0].messages == [message]
    assert FakeAgentLoop.instances[0].not_interactive_values == [False]

    provider = FakeAgentLoop.instances[0].kwargs["provider"]
    assert provider.kwargs["client"] is client


@pytest.mark.asyncio
async def test_runner_resolves_organization_once_before_registering_tools(
    monkeypatch, tmp_path, runner_dependencies, make_openai_sdk_client,
):
    config = make_config(tmp_path)
    config.extra_user_info = ExtraUserInfoConfig(user_organization_claim=".organization", command_extra_user_info_template="lookup ${user_id}", timeout=2.0)
    lookup = AsyncMock(return_value="公司/研发/平台")
    monkeypatch.setattr(ExtraUserInfoConfig, "resolve_user_organization", lookup)
    _, register_tools = runner_dependencies

    async def check_registration(**kwargs):
        lookup.assert_awaited_once_with("alice")
        assert kwargs["user_organization"] == "公司/研发/平台"

    register_tools.side_effect = check_registration
    runner = await AgentRunner.create(
        "alice", channel="test", config=config, openai_client=make_openai_sdk_client(),
        not_interactive=False,
    )
    assert runner.user_organization == "公司/研发/平台"
    assert FakeAgentLoop.instances[0].kwargs["user_organization"] == "公司/研发/平台"


@pytest.mark.asyncio
async def test_runner_rejects_message_for_another_session(tmp_path: Path):
    runner = AgentRunner("session-1", channel="test", config=make_config(tmp_path), not_interactive=False)
    message = InboundMessage(
        user_id="session-2",
        session_id="chat-1",
        sender_name="Alice",
        channel="test",
        session_metadata={},
        content=[InputText(text="Hi")],
        timestamp="2026-09-05T10:00:00",
        files=[],
    )

    with pytest.raises(ValueError, match="user_id"):
        _ = [event async for event in runner.run(message)]


@pytest.mark.asyncio
async def test_runner_requires_async_factory(tmp_path: Path):
    runner = AgentRunner("session-1", channel="test", config=make_config(tmp_path), not_interactive=False)
    message = InboundMessage(
        user_id="session-1",
        session_id="chat-1",
        sender_name="Alice",
        channel="test",
        session_metadata={},
        content=[InputText(text="Hi")],
        timestamp="2026-09-05T10:00:00",
        files=[],
    )

    with pytest.raises(RuntimeError, match=r"AgentRunner\.create\(\)"):
        _ = [event async for event in runner.run(message)]


@pytest.mark.asyncio
async def test_runner_can_run_without_interaction(tmp_path: Path, runner_dependencies, make_openai_sdk_client):
    runner = await AgentRunner.create(
        "session-1", config=make_config(tmp_path), openai_client=make_openai_sdk_client(),
        not_interactive=True, channel="crm",
    )
    message = InboundMessage(
        user_id="session-1",
        session_id="chat-1",
        sender_name="Scheduler",
        channel="feishu",
        session_metadata={"source": "scheduled_task"},
        content=[InputText(text="Run scheduled prompt")],
        timestamp="2026-09-06T10:00:00",
        files=[],
    )

    _ = [event async for event in runner.run(message)]

    assert FakeAgentLoop.instances[0].not_interactive_values == [True]
    _, register_tools = runner_dependencies
    assert "not_interactive" not in register_tools.await_args.kwargs
    assert register_tools.await_args.kwargs["channel"] == "crm"
    assert FakeAgentLoop.instances[0].kwargs["channel"] == "crm"


@pytest.mark.asyncio
async def test_run_not_interactive_preserves_events_and_merges_text_chunks(tmp_path: Path):
    runner = AgentRunner("session-1", channel="test", config=make_config(tmp_path), not_interactive=True)

    class EventLoop:
        async def run(self, message, *, not_interactive, inbox=None):
            assert not_interactive is True
            yield {"event": "assistant", "context": "draft"}
            yield {"event": "assistant_end", "context": ""}
            yield {"event": "tool_call", "context": "ignored"}
            yield {"event": "thinking", "context": "think "}
            yield {"event": "thinking", "context": "more"}
            yield {"event": "thinking_end", "context": ""}
            yield {"event": "question", "context": {"question": "Continue?"}}
            yield {"event": "send_file", "context": "report.txt"}
            yield {"event": "tool_call_result", "context": "result"}
            yield {"event": "assistant", "context": "final "}
            yield {"event": "assistant", "context": "answer"}
            yield {"event": "assistant_end", "context": ""}
            yield {"event": "token_usage", "context": "ignored"}

    runner._agent_loop = EventLoop()
    message = InboundMessage(
        user_id="session-1",
        session_id="chat-1",
        sender_name="Alice",
        channel="test",
        session_metadata={},
        content=[InputText(text="Hi")],
        timestamp="2026-09-05T10:00:00",
        files=[],
    )

    assert await runner.run_not_interactive(message) == [
        {"event": "assistant", "context": "draft"},
        {"event": "tool_call", "context": "ignored"},
        {"event": "thinking", "context": "think more"},
        {"event": "question", "context": {"question": "Continue?"}},
        {"event": "send_file", "context": "report.txt"},
        {"event": "tool_call_result", "context": "result"},
        {"event": "assistant", "context": "final answer"},
        {"event": "token_usage", "context": "ignored"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "events, expected",
    [
        ([], []),
        ([{"event": "assistant_end", "context": ""}, {"event": "thinking_end", "context": ""}], []),
        (
            [
                {"event": "assistant", "context": "first"},
                {"event": "assistant_end", "context": ""},
                {"event": "assistant", "context": "second"},
            ],
            [{"event": "assistant", "context": "first"}, {"event": "assistant", "context": "second"}],
        ),
        ([{"event": "command", "context": '{"type":"raw","content":"help"}'}], [{"event": "command", "context": '{"type":"raw","content":"help"}'}]),
        ([{"event": "thinking", "context": "only thinking"}], [{"event": "thinking", "context": "only thinking"}]),
        (
            [{"event": "assistant", "context": ""}, {"event": "assistant", "context": "fallback"}],
            [{"event": "assistant", "context": "fallback"}],
        ),
        (
            [{"event": "assistant", "context": "before"}, {"event": "thinking", "context": "after"}],
            [{"event": "assistant", "context": "before"}, {"event": "thinking", "context": "after"}],
        ),
        (
            [{"event": "command", "context": '{"type":"raw","content":"one"}'}, {"event": "command", "context": '{"type":"raw","content":"two"}'}],
            [{"event": "command", "context": '{"type":"raw","content":"one"}'}, {"event": "command", "context": '{"type":"raw","content":"two"}'}],
        ),
        (
            [{"event": "assistant", "context": "one", "id": 1}, {"event": "assistant", "context": "two", "id": 2}],
            [{"event": "assistant", "context": "one", "id": 1}, {"event": "assistant", "context": "two", "id": 2}],
        ),
    ],
)
async def test_run_not_interactive_preserves_partial_and_non_assistant_output(tmp_path: Path, events, expected):
    runner = AgentRunner("session-1", channel="test", config=make_config(tmp_path), not_interactive=True)

    class EventLoop:
        async def run(self, message, *, not_interactive, inbox=None):
            assert not_interactive is True
            for event in events:
                yield event

    runner._agent_loop = EventLoop()
    message = InboundMessage(
        user_id="session-1",
        session_id="chat-1",
        sender_name="Alice",
        channel="test",
        session_metadata={},
        content=[InputText(text="Hi")],
        timestamp="2026-09-05T10:00:00",
        files=[],
    )

    original_events = [event.copy() for event in events]
    assert await runner.run_not_interactive(message) == expected
    assert events == original_events

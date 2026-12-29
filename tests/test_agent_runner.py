from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from xpeech.agent import runner as runner_module
from xpeech.agent.runner import AgentRunner
from xpeech.agent.server.schema import InboundMessage, InputText
from xpeech.config.settings import OrganizationConfig, settings
from xpeech.exceptions import PathProtectionError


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

    async def run(self, message: InboundMessage, *, not_interactive: bool = False):
        self.messages.append(message)
        self.not_interactive_values.append(not_interactive)
        yield {"event": "assistant", "context": "hello"}


def make_config(workspace_base_path: Path):
    return SimpleNamespace(
        path=settings.path.model_copy(update={"workspace_base_path": workspace_base_path}),
        llm=SimpleNamespace(
            api_key="test-key",
            api_base="https://llm.test",
            default_model="test-model",
            parameters=object(),
            support_image=True,
            support_video=False,
            support_json_output=True,
            default_tools=["tool-a"],
            summary_tokens=100,
            max_iterations=5,
        ),
        tool=object(),
        organization=OrganizationConfig(),
    )


@pytest.fixture
def runner_dependencies(monkeypatch: pytest.MonkeyPatch):
    FakeAgentLoop.instances.clear()
    create_templates = AsyncMock()
    register_tools = AsyncMock()
    monkeypatch.setattr(runner_module, "create_workspace_templates", create_templates)
    monkeypatch.setattr(runner_module, "LiteLLMProvider", FakeProvider)
    monkeypatch.setattr(runner_module, "AgentLoop", FakeAgentLoop)
    monkeypatch.setattr(runner_module, "register_tools", register_tools)
    return create_templates, register_tools


@pytest.mark.asyncio
async def test_runner_initializes_dependencies_once_and_yields_events(
    tmp_path: Path,
    runner_dependencies,
):
    create_templates, register_tools = runner_dependencies
    config = make_config(tmp_path)
    runner = await AgentRunner.create("session-1", config=config, channel="web_client")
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
        "user_id", "provider", "workspace", "config", "channel", "user_organization", "profile",
    }
    assert register_tools.await_args.kwargs["channel"] == "web_client"
    assert len(FakeAgentLoop.instances) == 1
    assert FakeAgentLoop.instances[0].messages == [message]
    assert FakeAgentLoop.instances[0].not_interactive_values == [False]

    provider = FakeAgentLoop.instances[0].kwargs["provider"]
    assert provider.kwargs["api_key"] == "test-key"
    assert provider.kwargs["extra_headers"] == {"Authorization": "Bearer test-key"}


@pytest.mark.asyncio
async def test_runner_resolves_organization_once_before_registering_tools(
    monkeypatch, tmp_path, runner_dependencies,
):
    config = make_config(tmp_path)
    config.organization = OrganizationConfig(command_template="lookup ${user_id}", timeout=2.0)
    lookup = AsyncMock(return_value="公司/研发/平台")
    monkeypatch.setattr(OrganizationConfig, "resolve_user_organization", lookup)
    register_tools = runner_dependencies[1]

    async def check_registration(**kwargs):
        lookup.assert_awaited_once_with("alice")
        assert kwargs["user_organization"] == "公司/研发/平台"
        assert kwargs["profile"] == "finance"

    register_tools.side_effect = check_registration
    runner = await AgentRunner.create("alice", config=config, profile="finance", channel="web_client")
    assert runner.user_organization == "公司/研发/平台"
    assert FakeAgentLoop.instances[0].kwargs["user_organization"] == "公司/研发/平台"
    assert FakeAgentLoop.instances[0].kwargs["profile"] == "finance"


@pytest.mark.asyncio
async def test_runner_rejects_redirected_workspace_before_initialization(tmp_path, runner_dependencies):
    (tmp_path / "bob").mkdir()
    (tmp_path / "alice").symlink_to(tmp_path / "bob", target_is_directory=True)
    with pytest.raises(PathProtectionError):
        await AgentRunner.create("alice", config=make_config(tmp_path), channel="web_client")
    for dependency in runner_dependencies:
        dependency.assert_not_awaited()


@pytest.mark.asyncio
async def test_runner_rejects_message_for_another_session(tmp_path: Path):
    runner = AgentRunner("session-1", config=make_config(tmp_path), channel="web_client")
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
    runner = AgentRunner("session-1", config=make_config(tmp_path), channel="web_client")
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
async def test_runner_can_run_without_interaction(tmp_path: Path, runner_dependencies):
    runner = await AgentRunner.create(
        "session-1", config=make_config(tmp_path), not_interactive=True, channel="crm",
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
    register_tools = runner_dependencies[1]
    assert register_tools.await_args.kwargs["channel"] == "crm"
    assert FakeAgentLoop.instances[0].kwargs["channel"] == "crm"


@pytest.mark.asyncio
async def test_run_not_interactive_preserves_events_and_merges_text_chunks(tmp_path: Path):
    runner = AgentRunner("session-1", config=make_config(tmp_path), not_interactive=True, channel="web_client")

    class EventLoop:
        async def run(self, message, *, not_interactive=False):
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
    runner = AgentRunner("session-1", config=make_config(tmp_path), not_interactive=True, channel="web_client")

    class EventLoop:
        async def run(self, message, *, not_interactive=False):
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

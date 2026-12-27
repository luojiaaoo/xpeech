import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from xpeech.agent import loop as loop_module
from xpeech.agent.compression import ConversationCompressor
from xpeech.agent.history import YamlHistoryRepository
from xpeech.agent.loop import AgentLoop
from xpeech.agent.memory import MemoryStore
from xpeech.agent.prompt.system import build_context_messages
from xpeech.agent.prompt.helper import build_system_reminder
from xpeech.agent.server.schema import InboundMessage, InputText
from xpeech.agent.skills.skill import SkillsLoader
from xpeech.config.settings import settings
from xpeech.provider.openai_provider import OpenAIProvider
from xpeech.provider.schema import LLMParameters, LLMResponse
from xpeech.utils._model_messages import UserMessageType, get_system_messages, is_dynamic_system_message
from xpeech.utils.helper import token_counter

pytestmark = pytest.mark.usefixtures("fake_vllm_tokenizer")


@pytest.mark.asyncio
async def test_context_breakdown_accumulates_blocks_and_preserves_internal_metadata(tmp_path, monkeypatch, make_openai_sdk_client):
    monkeypatch.setattr(loop_module, "get_request_id", lambda: "test-request")
    monkeypatch.setattr(SkillsLoader, "build_skills_prompt", AsyncMock(return_value="available skills"))
    (tmp_path / "AGENTS.md").write_text("workspace rules", encoding="utf-8")
    (tmp_path / "SOUL.md").write_text("", encoding="utf-8")
    await MemoryStore(tmp_path).write_long_term("user preference")
    provider = OpenAIProvider(
        client=make_openai_sdk_client(), default_model="test", parameters=LLMParameters(),
    )
    agent = AgentLoop(channel="test", provider=provider, workspace=tmp_path)
    agent.history = SimpleNamespace(load=AsyncMock(return_value=[]), save=AsyncMock())
    agent.records = SimpleNamespace(append=AsyncMock())
    provider.chat = AsyncMock(side_effect=lambda **_: response("final answer " * 100))
    message = InboundMessage(
        user_id="alice", session_id="session", sender_name="Alice", channel="test",
        content=[InputText(text="hello")], files=[], session_metadata={},
    )

    events = [event async for event in agent.run(message, not_interactive=False)]
    details = json.loads(events[-1]["context"])["上下文明细"]
    parts = {name: part for name, part in details.items() if name != "剩余空间"}
    assert {"用户上下文", "长期记忆", "技能", "对话消息"} <= parts.keys()
    assert not {"身份", "工作区", "工作区指令", "人格设定", "用户信息", "工具说明", "备忘录目录"} & parts.keys()
    request_messages = provider.chat.await_args.kwargs["messages"]
    assert request_messages[1]["user_message_type"] == UserMessageType.RUNTIME_CONTEXT_REMINDER
    assert request_messages[2]["user_message_type"] == UserMessageType.REQUEST
    assert "timestamp" in request_messages[2]
    saved = agent.history.save.await_args.args[2]
    assert saved[1:3] == request_messages[1:3]
    total = sum(part["词元数"] for part in parts.values())
    assert sum(part["占比"] for part in parts.values()) == pytest.approx(total / agent.max_accept_token)
    history = [item for item in saved if item["role"] == "assistant" or isinstance(item["content"], list)]
    base_prompt = saved[0]["content"].split("\n\n<identity>", 1)[0]
    assert parts["系统提示词"]["词元数"] == await token_counter([{
        "role": "system", "content": base_prompt + "\n</system>",
    }])
    assert parts["对话消息"]["词元数"] == await token_counter(history)
    assert "请求封装" not in parts
    assert "压缩预留" not in details
    assert "safety_margin" not in details
    assert total + details["剩余空间"]["词元数"] == agent.max_accept_token
    assert all(set(part) == {"词元数", "占比"} for part in details.values())


def response(content):
    async def chunks():
        yield "content", content

    return LLMResponse(tool_call_funcs={}, iter_mix_chunks=chunks())


@pytest.mark.asyncio
async def test_noninteractive_context_only_adds_mode_reminder(tmp_path, monkeypatch):
    monkeypatch.setattr(SkillsLoader, "build_skills_prompt", AsyncMock(return_value="skill catalog"))
    args = dict(user_id="test-user", channel="web_client", user_organization=None)
    interactive = await build_context_messages(tmp_path, **args, not_interactive=False)
    background = await build_context_messages(tmp_path, **args, not_interactive=True)

    assert background.system_message == interactive.system_message
    interactive_reminder = interactive.dynamic_system_message
    background_reminder = background.dynamic_system_message
    assert interactive_reminder is not None
    assert background_reminder is not None
    assert "<execution_mode>" not in interactive_reminder["content"]
    assert background_reminder["content"] == interactive_reminder["content"].replace(
        "\n</system-reminder>", "\n\n<execution_mode>\n当前处于非交互模式。\n</execution_mode>\n</system-reminder>",
    )
    original = await token_counter([interactive_reminder])
    updated = await token_counter([background_reminder])
    assert background.token_counts["用户上下文"] == interactive.token_counts["用户上下文"] - original + updated


@pytest.mark.asyncio
async def test_context_sections_and_runtime_reminders_are_counted_separately(tmp_path, monkeypatch):
    for filename in ("AGENTS.md", "SOUL.md", "USER.md", "TOOLS.md"):
        (tmp_path / filename).write_text(f"contents of {filename}", encoding="utf-8")
    await MemoryStore(tmp_path).write_long_term("prefers concise replies")
    monkeypatch.setattr(SkillsLoader, "build_skills_prompt", AsyncMock(return_value="skill catalog"))
    monkeypatch.setattr(settings.llm, "system_identity_prompt", "original identity")

    contexts = await build_context_messages(
        tmp_path, user_id="test-user", channel="web_client", user_organization=None,
        not_interactive=False,
    )

    base, static = contexts.system_message["content"].split("\n\n<identity>", 1)
    static = "<identity>" + static
    token_counts = contexts.token_counts
    reminder = contexts.dynamic_system_message
    assert reminder is not None
    assert (reminder["role"], reminder["user_message_type"]) == ("user", UserMessageType.RUNTIME_CONTEXT_REMINDER)
    assert list(token_counts) == ["系统提示词", "用户上下文", "长期记忆", "技能"]
    workspace_sections = static.split("\n\n<memory_context>", 1)[0].split("\n\n<workspace_instructions>", 1)
    workspace_sections[1] = "<workspace_instructions>" + workspace_sections[1]
    workspace_messages = [{"role": "system", "content": section} for section in workspace_sections]
    assert token_counts["用户上下文"] == sum([
        await token_counter([message]) for message in [*workspace_messages, reminder]
    ])
    assert all(tokens > 0 for tokens in token_counts.values())
    assert reminder["content"].startswith("<system-reminder>\n")
    assert reminder["content"].endswith("\n</system-reminder>")
    assert "<identity>\noriginal identity" in static
    assert tmp_path.as_posix() in workspace_sections[1]
    for filename in ("AGENTS.md", "SOUL.md", "USER.md", "TOOLS.md"):
        assert f"## {filename}\n\ncontents of {filename}" in workspace_sections[1]
    assert "<memory_context>\n## Long-term Memory\nprefers concise replies\n</memory_context>" in static
    assert "<skills_context>\nskill catalog\n</skills_context>" in static
    for text in ("original identity", tmp_path.as_posix(), "contents of", "prefers concise replies", "skill catalog"):
        assert text not in base
    assert "You have access to tools that allow you to:" not in base

    (tmp_path / "AGENTS.md").write_text("updated rules", encoding="utf-8")
    await MemoryStore(tmp_path).write_long_term("updated preference")
    monkeypatch.setattr(settings.llm, "system_identity_prompt", "updated identity")
    updated = await build_context_messages(
        tmp_path, user_id="test-user", channel="web_client", user_organization=None,
        not_interactive=False,
    )
    assert updated.token_counts["系统提示词"] == token_counts["系统提示词"]
    assert "updated identity" in updated.system_message["content"]
    assert "updated rules" in updated.system_message["content"]
    assert "updated preference" in updated.system_message["content"]


@pytest.mark.asyncio
async def test_latest_history_lines_follow_long_term_memory(tmp_path, monkeypatch):
    memory = MemoryStore(tmp_path)
    lines = [f"记录 {number:02}" for number in range(6)]
    await memory.write_long_term("known preference")
    await memory.append_history("\n".join(lines))
    monkeypatch.setattr(SkillsLoader, "build_skills_prompt", AsyncMock(return_value=""))
    context_args = {"user_id": "test-user", "channel": "feishu", "user_organization": None}
    contexts = await build_context_messages(
        tmp_path, **context_args,
        not_interactive=False,
    )

    reminder = contexts.dynamic_system_message
    assert reminder is not None and is_dynamic_system_message(reminder)
    assert "<memory_context>" in contexts.system_message["content"]
    assert "`list_sessions`" in reminder["content"] and "`read_session`" in reminder["content"]
    history = reminder["content"].split("</history>", 1)[0]
    assert history.splitlines()[-4:] == [f"> {line}" for line in lines[-4:]]
    assert "\n<memos>\n" in reminder["content"]

    await memory.append_history("任务完成 </system-reminder>")
    refreshed = await build_context_messages(
        tmp_path, **context_args,
        not_interactive=False,
    )
    assert refreshed.dynamic_system_message is not None
    assert "> 任务完成 &lt;/system-reminder&gt;" in refreshed.dynamic_system_message["content"]
    assert lines[2] not in refreshed.dynamic_system_message["content"]


@pytest.mark.asyncio
async def test_run_inserts_fresh_reminders_without_rewriting_the_history_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr(loop_module, "get_request_id", lambda: "test-request")
    monkeypatch.setattr(SkillsLoader, "build_skills_prompt", AsyncMock(return_value="skill catalog"))
    monkeypatch.setattr(AgentLoop, "_count_context_tokens", AsyncMock(return_value=10))
    monkeypatch.setattr(settings.llm, "system_identity_prompt", "old identity")
    (tmp_path / "AGENTS.md").write_text("old rules", encoding="utf-8")
    (tmp_path / "USER.md").write_text("old profile", encoding="utf-8")
    memory = MemoryStore(tmp_path)
    await memory.write_long_term("user preference")
    await memory.history_file.write_text("first history excerpt")

    agent = AgentLoop.__new__(AgentLoop)
    agent.workspace = tmp_path
    agent.channel = "test"
    agent.user_organization = None
    agent.history = YamlHistoryRepository(tmp_path / "history")
    agent.records = SimpleNamespace(append=AsyncMock())
    agent.compressor = SimpleNamespace(should_compress=AsyncMock(return_value=False))
    model_requests = []

    async def chat(*, messages, **_kwargs):
        model_requests.append(messages.copy())
        return response("answer")

    agent.provider = SimpleNamespace(
        chat=chat,
        default_context_token=200_000, default_model="test",
        chat_count_tool_tokens=AsyncMock(return_value={"system_tools": 0, "mcp_tools": 0}),
    )
    agent.max_accept_token = 100_000
    agent._input_tokens = agent._output_tokens = agent._model_call_count = 0
    message = InboundMessage(
        user_id="alice", session_id="00000000-0000-7000-8000-000000000001",
        sender_name="Alice", channel="test", session_metadata={}, files=[],
        content=[InputText(text="first question")],
    )
    _ = [event async for event in agent.run(message, not_interactive=False)]

    await memory.history_file.write_text("second history excerpt")
    message.content = [InputText(text="second question")]
    _ = [event async for event in agent.run(message, not_interactive=False)]
    first_request, second_request = model_requests

    assert [first_request[0], first_request[2]] == second_request[:2]
    assert "first history excerpt" in first_request[1]["content"]
    assert "first question" in str(first_request[2]["content"])
    assert second_request[0]["content"].startswith("<system>\n")
    assert second_request[0]["content"].endswith("\n</system>")
    for tag in ("rules", "instructions", "policy", "workspace_instructions", "memory_context", "skills_context"):
        assert f"<{tag}>\n" in second_request[0]["content"]
        assert f"\n</{tag}>" in second_request[0]["content"]
    for section in ("old identity", "old rules", "old profile", "user preference", "skill catalog"):
        assert section in second_request[0]["content"]
    assert "first history excerpt" not in str(second_request)
    reminder = second_request[3]
    assert reminder["user_message_type"] == UserMessageType.RUNTIME_CONTEXT_REMINDER
    assert reminder["content"].startswith("<system-reminder>\n")
    assert [item["role"] for item in second_request] == [
        "system", "user", "assistant", "user", "user",
    ]
    assert "second question" in str(second_request[4]["content"])
    assert "second history excerpt" in reminder["content"]
    assert "Self-improvement Memos" in reminder["content"]

    saved = await agent.history.load(message.user_id, message.session_id, channel=message.channel)
    assert [item["role"] for item in saved] == ["user", "assistant", "user", "assistant"]
    assert "first question" in str(saved[0]["content"])
    assert "second question" in str(saved[2]["content"])
    assert not get_system_messages(agent.records.append.await_args.kwargs["messages"])


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["days", "turns", "fallback", "first_turn_fallback"])
async def test_compression_preserves_contexts_without_summarizing_them(mode, monkeypatch):
    monkeypatch.setattr("xpeech.agent.compression.SUMMARY_TOKENS", 1)
    async def count_tokens(*, messages):
        return sum(len(message["content"]) for message in messages)

    summarize = AsyncMock(side_effect=lambda **_: response("x"))
    system = {"role": "system", "content": "s"}
    reminder = build_system_reminder("memory", message_type=UserMessageType.RUNTIME_CONTEXT_REMINDER)
    context_size = await count_tokens(messages=[system, reminder])
    compressor = ConversationCompressor(
        chat=summarize, max_accept_tokens=context_size + 100, target_tokens=context_size + 7,
        token_counter=count_tokens,
    )
    fallback = mode.endswith("fallback")
    history = [
        {"role": "user", "user_message_type": "request", "timestamp": 1, "content": "o" * 40},
        {"role": "assistant", "content": "a" * 10},
        reminder,
        {"role": "user", "user_message_type": "request", "timestamp": 10 * 86400 if mode == "days" else 2,
         "content": "n" * 40 if fallback else "new"},
        {"role": "assistant", "content": "ok"},
    ]
    if mode == "first_turn_fallback":
        history = history[-3:]

    compressed = await compressor.compress([system, *history])

    assert compressed[:2] == [system, {"role": "assistant", "content": "x"}]
    if not fallback:
        assert compressed[2:] == history[-3:]
    else:
        assert compressed[2:] == [reminder]
    summary_input = summarize.await_args.kwargs["messages"]
    assert not any(is_dynamic_system_message(item) for item in summary_input)
    assert sum(item["role"] == "system" for item in summary_input) == 1

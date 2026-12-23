import asyncio
import json
from itertools import count
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from lark_channel import SendResult

from xpeech.agent.loop import AgentLoop
from xpeech.agent.skills.skill import SkillsLoader
from xpeech.agent.tool_executor import ToolExecutor
from xpeech.agent.tools import shell as shell_module
from xpeech.agent.tools.execution_request import ExecutionDecision, build_execution_request_tool
from xpeech.provider.schema import ToolCallRequest
from xpeech.subapp.channel.feishu import conversation as conversation_module
from xpeech.subapp.channel.feishu import delivery, tools
from xpeech.subapp.channel.feishu.bridge import FeishuBridge
from xpeech.subapp.channel.feishu.channel import XpeechFeishuChannel
from xpeech.subapp.channel.feishu.formatting import OUTPUT_EVENT_TYPES
from xpeech.subapp.channel.feishu.tools import ToolProgress
from xpeech.subapp.channel.schema import ChatEvent, ChatEventType, Message, TextData
from xpeech.utils.security.sandbox.schema import CommandResult


def tool_event(event_type, entries):
    return ChatEvent(event=event_type, context=json.dumps(entries))


def bridge_with_channel():
    card_ids = count()
    channel = SimpleNamespace(
        on=MagicMock(),
        send=AsyncMock(return_value=SendResult(success=True, message_id="message")),
        create_card_instance=AsyncMock(side_effect=lambda _card: f"card-{next(card_ids)}"),
        send_card_by_reference=AsyncMock(return_value=SendResult(success=True, message_id="message")),
        update_card_element_content=AsyncMock(),
        patch_card_element=AsyncMock(),
        finish_streaming_card=AsyncMock(),
    )
    bridge = FeishuBridge("http://backend.test", "cli_test", "secret", channel=channel)
    bridge.conversation.add_reaction = AsyncMock()
    return bridge


def message():
    return Message(
        message_id="input",
        chat_id="chat",
        user_id="alice",
        sender_name="Alice",
        content=[TextData(text="hello")],
        timestamp=0,
        session_metadata={},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("with_assistant", [False, True])
async def test_each_tool_has_its_own_card_and_result_updates_by_id(monkeypatch, with_assistant):
    bridge = bridge_with_channel()
    channel = bridge.channel
    monkeypatch.setattr(delivery, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)

    async def assistant_text():
        yield "continuing"

    async def events(*_args, **_kwargs):
        yield tool_event(ChatEventType.TOOL_CALL, [
            {"tool_call_id": "slow", "name": "shell", "arguments": {"command": "slow"}},
            {"tool_call_id": "fast", "name": "shell", "arguments": {"command": "fast"}},
        ])
        assert channel.create_card_instance.await_count == 2
        yield tool_event(ChatEventType.TOOL_CALL_RESULT, {
            "tool_call_id": "fast", "name": "shell", "result": "fast result",
        })
        first = channel.update_card_element_content.await_args
        assert first.args == ("card-1", "main", "fast result")
        yield tool_event(ChatEventType.TOOL_CALL_RESULT, {
            "tool_call_id": "slow", "name": "shell", "result": "slow result",
        })
        if with_assistant:
            yield ChatEvent(event=ChatEventType.ASSISTANT, context=assistant_text())
        yield tool_event(ChatEventType.TOOL_CALL, [
            {"tool_call_id": "fast", "name": "echo", "arguments": {"text": "second round"}},
        ])
        channel.finish_streaming_card.assert_any_await("card-0", sequence=2)
        channel.finish_streaming_card.assert_any_await("card-1", sequence=2)
        yield tool_event(ChatEventType.TOOL_CALL_RESULT, {
            "tool_call_id": "fast", "name": "echo", "result": "second result",
        })

    monkeypatch.setattr(conversation_module, "iter_chat_events", events)
    await bridge.consume([message()])
    assert channel.create_card_instance.await_count == (4 if with_assistant else 3)
    for index, command in enumerate(["slow", "fast"]):
        card = channel.create_card_instance.await_args_list[index].args[0]
        assert card["config"]["streaming_mode"] is True
        [panel] = card["body"]["elements"]
        assert panel["tag"] == "collapsible_panel" and panel["expanded"] is False
        title = panel["header"]["title"]["content"]
        assert title == f'> 工具调用 · shell {{"command":"{command}"}}'
        assert panel["elements"][0]["content"] == "执行中…"
    second_card_id = "card-3" if with_assistant else "card-2"
    channel.update_card_element_content.assert_any_await(
        second_card_id, "main", "second result", sequence=1,
    )
    channel.finish_streaming_card.assert_any_await(second_card_id, sequence=2)
    assert channel.finish_streaming_card.await_count == (4 if with_assistant else 3)
    channel.patch_card_element.assert_not_awaited()


@pytest.mark.asyncio
async def test_tool_delivery_obeys_shared_style_and_truncation_configuration(monkeypatch):
    output = {
        **OUTPUT_EVENT_TYPES[ChatEventType.TOOL_CALL],
        "title": "自定义工具标题",
        "text_size": "normal",
        "text_align": "center",
        "icon": None,
        "max_argument_chars": 8,
        "max_result_chars": 12,
    }
    monkeypatch.setitem(OUTPUT_EVENT_TYPES, ChatEventType.TOOL_CALL, output)
    monkeypatch.setattr(delivery, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    bridge = bridge_with_channel()
    progress = ToolProgress()
    await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL, [{"tool_call_id": "id", "name": "echo", "arguments": "a" * 30}]), progress)
    await bridge.tools.send_tool_progress(
        "chat",
        tool_event(
            ChatEventType.TOOL_CALL_RESULT,
            {"tool_call_id": "id", "name": "echo", "result": "x" * 30, "duration_seconds": 0},
        ),
        progress,
    )

    card = bridge.channel.create_card_instance.await_args.args[0]
    [element] = card["body"]["elements"]
    assert element["header"]["title"]["content"] == "> 自定义工具标题 · echo aaaaaaa…"
    assert element["tag"] == "collapsible_panel"
    assert "a" * 30 not in element["header"]["title"]["content"]
    body = element["elements"][0]
    assert body["text_size"] == "normal"
    assert body["text_align"] == "center"
    assert "icon" not in body
    bridge.channel.update_card_element_content.assert_awaited_once_with(
        "card-0",
        "main",
        "x" * 11 + "…",
        sequence=1,
    )


@pytest.mark.asyncio
async def test_rss_batch_results_are_escaped_before_card_updates(monkeypatch):
    bridge = bridge_with_channel()
    channel = bridge.channel
    monkeypatch.setattr(delivery, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    rss = '<?xml version="1.0"?><rss><channel><title>A &amp; B</title></channel></rss>'

    async def reject_raw_markup(_card_id, _element_id, content, *, sequence):
        assert "<" not in content and ">" not in content

    channel.update_card_element_content.side_effect = reject_raw_markup

    async def assistant_text():
        yield "All RSS results received"

    async def events(*_args, **_kwargs):
        yield tool_event(
            ChatEventType.TOOL_CALL,
            [{"tool_call_id": str(i), "name": "web_fetch", "arguments": {"url": "https://example.test/rss"}} for i in range(10)],
        )
        for i in range(10):
            yield tool_event(
                ChatEventType.TOOL_CALL_RESULT,
                {"tool_call_id": str(i), "name": "web_fetch", "result": rss, "duration_seconds": 0},
            )
        yield ChatEvent(event=ChatEventType.ASSISTANT, context=assistant_text())

    monkeypatch.setattr(conversation_module, "iter_chat_events", events)
    await bridge.consume([message()])

    updates = [call for call in channel.update_card_element_content.await_args_list if call.args[0] in {f"card-{i}" for i in range(10)}]
    assert len(updates) == 10
    assert {call.args[0] for call in updates} == {f"card-{i}" for i in range(10)}
    assert channel.create_card_instance.await_count == 11
    assert all("&lt;rss&gt;" in call.args[2] for call in updates)
    channel.update_card_element_content.assert_any_await(
        "card-10", "main", "All RSS results received", sequence=1,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize("failed_card", [None, "card-0", "card-1"])
async def test_tool_card_stream_is_finished_when_consumption_fails_or_is_cancelled(
    monkeypatch, cancel, failed_card,
):
    bridge = bridge_with_channel()
    waiting = asyncio.Event()

    async def finish(card_id, *, sequence):
        if card_id == failed_card:
            raise RuntimeError("card close failed")

    bridge.channel.finish_streaming_card.side_effect = finish

    async def events(*_args, **_kwargs):
        yield tool_event(ChatEventType.TOOL_CALL, [
            {"tool_call_id": call_id, "name": "shell", "arguments": {}} for call_id in ["a", "b"]
        ])
        waiting.set()
        if cancel:
            await asyncio.Event().wait()
        raise RuntimeError("backend disconnected")

    monkeypatch.setattr(conversation_module, "iter_chat_events", events)
    task = asyncio.create_task(bridge.consume([message()]))
    try:
        await asyncio.wait_for(waiting.wait(), timeout=1)
    finally:
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await task

    bridge.channel.finish_streaming_card.assert_any_await("card-0", sequence=1)
    bridge.channel.finish_streaming_card.assert_any_await("card-1", sequence=1)
    assert bridge.channel.finish_streaming_card.await_count == 2


@pytest.mark.asyncio
async def test_tool_card_finish_failure_does_not_interrupt_the_next_batch(monkeypatch):
    bridge = bridge_with_channel()
    bridge.channel.finish_streaming_card.side_effect = [RuntimeError("card close failed"), None, None]

    async def events(*_args, **_kwargs):
        yield tool_event(ChatEventType.TOOL_CALL, [
            {"tool_call_id": call_id, "name": "shell", "arguments": {}} for call_id in ["a", "b"]
        ])
        yield tool_event(ChatEventType.TOOL_CALL, [
            {"tool_call_id": "c", "name": "echo", "arguments": {}},
        ])

    monkeypatch.setattr(conversation_module, "iter_chat_events", events)
    await bridge.consume([message()])

    assert bridge.channel.create_card_instance.await_count == 3
    assert [call.args[0] for call in bridge.channel.finish_streaming_card.await_args_list] == [
        "card-0", "card-1", "card-2",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("success", [False, True])
async def test_header_patch_uses_sdk_partial_update_and_checks_response(monkeypatch, success):
    channel = XpeechFeishuChannel(app_id="cli_test", app_secret="test-secret")
    patch = AsyncMock(return_value=SimpleNamespace(success=lambda: success, code=0 if success else 1, msg="test"))
    monkeypatch.setattr(channel.client.cardkit.v1.card_element, "apatch", patch)
    header = {"header": {"title": {"tag": "plain_text", "content": "工具调用"}}}
    if success:
        await channel.patch_card_element("card", "tools", header, sequence=3)
    else:
        with pytest.raises(RuntimeError, match="update card element failed"):
            await channel.patch_card_element("card", "tools", header, sequence=3)
    request = patch.await_args.args[0]
    assert request.card_id == "card"
    assert request.element_id == "tools"
    assert request.request_body.sequence == 3
    assert json.loads(request.request_body.partial_element) == header


@pytest.mark.asyncio
async def test_result_without_matching_call_does_not_create_a_card():
    bridge = bridge_with_channel()
    progress = ToolProgress()
    await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL_RESULT, {
        "tool_call_id": "unknown", "name": "shell", "result": "done",
    }), progress)
    assert progress.cards == {}
    bridge.channel.create_card_instance.assert_not_awaited()
    bridge.channel.send_card_by_reference.assert_not_awaited()
    bridge.channel.update_card_element_content.assert_not_awaited()
    bridge.channel.patch_card_element.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_field", ["tool_call_id", "result"])
async def test_tool_results_require_current_protocol_fields(missing_field):
    bridge = bridge_with_channel()
    progress = ToolProgress()
    await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL, [
        {"tool_call_id": "a", "name": "shell", "arguments": {}},
    ]), progress)
    result = {"tool_call_id": "a", "name": "shell", "result": "done"}
    del result[missing_field]
    with pytest.raises(KeyError, match=missing_field):
        await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL_RESULT, result), progress)
    bridge.channel.update_card_element_content.assert_not_awaited()
    bridge.channel.patch_card_element.assert_not_awaited()


@pytest.mark.asyncio
async def test_repeated_tool_result_replaces_matching_id_instead_of_appending(monkeypatch):
    bridge = bridge_with_channel()
    monkeypatch.setattr(delivery, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    progress = ToolProgress()
    await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL, [
        {"tool_call_id": "a", "name": "shell", "arguments": {}},
        {"tool_call_id": "b", "name": "shell", "arguments": {}},
    ]), progress)
    for call_id, result in [("b", "old B"), ("a", "A"), ("b", "new B")]:
        await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL_RESULT, {
            "tool_call_id": call_id, "name": "shell", "result": result, "duration_seconds": 0,
        }), progress)
    content = bridge.channel.update_card_element_content.await_args.args[2]
    assert "new B" in content and "old B" not in content
    assert "A" not in content
    assert bridge.channel.update_card_element_content.await_args.args[0] == "card-1"
    bridge.channel.update_card_element_content.assert_any_await("card-0", "main", "A", sequence=1)


@pytest.mark.asyncio
async def test_tool_result_truncation_preserves_escaped_text(monkeypatch):
    bridge = bridge_with_channel()
    monkeypatch.setattr(delivery, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    monkeypatch.setitem(OUTPUT_EVENT_TYPES, ChatEventType.TOOL_CALL, {
        **OUTPUT_EVENT_TYPES[ChatEventType.TOOL_CALL], "max_chars": 15,
    })
    progress = ToolProgress()
    await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL, [
        {"tool_call_id": "a", "name": "shell", "arguments": {}},
    ]), progress)
    await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL_RESULT, {
        "tool_call_id": "a", "name": "shell", "result": "<&" * 20,
    }), progress)
    assert bridge.channel.update_card_element_content.await_args.args[2] == "&lt;&amp;&lt;…"
    bridge.channel.patch_card_element.assert_not_awaited()


@pytest.mark.asyncio
async def test_tool_result_xml_code_keeps_fences(monkeypatch):
    bridge = bridge_with_channel()
    monkeypatch.setattr(delivery, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    progress = ToolProgress()
    code = '```xml\n<root>&amp; <at id="all" /></root>\n```\n'
    await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL, [
        {"tool_call_id": call_id, "name": "shell", "arguments": {}} for call_id in ["a", "b"]
    ]), progress)
    for call_id in ("a", "b"):
        await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL_RESULT, {
            "tool_call_id": call_id, "name": "shell", "result": code + "正文 <outside/>",
        }), progress)
    for update in bridge.channel.update_card_element_content.await_args_list:
        assert update.args[2] == code + "正文 &lt;outside/&gt;"
    bridge.channel.patch_card_element.assert_not_awaited()


@pytest.mark.asyncio
async def test_streamed_xml_code_is_preserved_across_split_fences_and_tags(monkeypatch):
    bridge = bridge_with_channel()
    monkeypatch.setattr(delivery, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)

    async def chunks():
        for token in ["正文 <outside/>\n`", "``xml\n<root>&", "amp;</root>\n`", "``\n<outside/>"]:
            yield token

    message, stream = bridge.formatter._format_chat_event(ChatEvent(event=ChatEventType.ASSISTANT, context=chunks()))
    await bridge.delivery.send("chat", message, stream)
    updates = [call.args[2] for call in bridge.channel.update_card_element_content.await_args_list]
    prefix = "正文 &lt;outside/&gt;\n"
    assert updates == [
        prefix + "`",
        prefix + "```xml\n<root>&",
        prefix + "```xml\n<root>&amp;</root>\n`",
        prefix + "```xml\n<root>&amp;</root>\n```\n&lt;outside/&gt;",
    ]


@pytest.mark.asyncio
async def test_truncated_tool_code_block_does_not_swallow_the_next_result(monkeypatch):
    bridge = bridge_with_channel()
    monkeypatch.setattr(delivery, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    monkeypatch.setitem(OUTPUT_EVENT_TYPES, ChatEventType.TOOL_CALL, {
        **OUTPUT_EVENT_TYPES[ChatEventType.TOOL_CALL], "max_result_chars": 20,
    })
    progress = ToolProgress()
    code = "```xml\n<root>" + "x" * 30 + "</root>\n```"
    await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL, [
        {"tool_call_id": call_id, "name": "shell", "arguments": {}} for call_id in ["a", "b"]
    ]), progress)
    for call_id, result in [("a", code), ("b", "<error/>")]:
        await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL_RESULT, {
            "tool_call_id": call_id, "name": "shell", "result": result,
        }), progress)
    updates = bridge.channel.update_card_element_content.await_args_list
    assert updates[0].args[2] == code[:19] + "…\n```"
    assert updates[1].args[2] == "&lt;error/&gt;"


@pytest.mark.asyncio
async def test_legacy_backend_tool_events_update_feishu_cards_without_protocol_changes(tmp_path, monkeypatch):
    bridge = bridge_with_channel()
    monkeypatch.setattr(delivery, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)

    async def run(command, **_kwargs):
        return (
            CommandResult(b"", b"bash: line 1: aaaa: command not found\n", 127)
            if command == "aaaa" else CommandResult(b"aaaa\n", b"", 0)
        )

    sandbox = SimpleNamespace(idle_timeout=60, run=run)
    monkeypatch.setattr(shell_module.sandbox, "SandboxExecutor", lambda *_args, **_kwargs: sandbox)
    shell = build_execution_request_tool(
        shell_module.build_shell_tools(tmp_path, skills_loader=SkillsLoader(tmp_path, channel="web_client")),
        lambda _: ExecutionDecision.ALLOW,
    )
    calls = [
        ToolCallRequest(id=call_id, name="shell", arguments={
            "command": command, "execution_description": "测试命令退出状态",
        })
        for call_id, command in [("failed", "aaaa"), ("succeeded", "echo aaaa")]
    ]
    agent = AgentLoop.__new__(AgentLoop)
    agent.tool_executor = ToolExecutor(workspace=tmp_path, max_result_chars=10_000)
    results = {}

    async def events(*_args, **_kwargs):
        async for event in agent.tool_call(SimpleNamespace(tool_calls=calls, content="", tool_call_funcs={"shell": shell}), [], 0, "alice", "session", "Alice", channel="web_client"):
            if event["event"] == "tool_call_result":
                result = json.loads(event["context"])
                assert set(result) == {"id", "name", "result", "duration_seconds"}
                results[result["id"]] = result["result"]
            yield ChatEvent(**event)

    monkeypatch.setattr(conversation_module, "iter_chat_events", events)
    await bridge.consume([message()])

    assert set(results) == {"failed", "succeeded"}
    updates = {call.args[0]: call.args[2] for call in bridge.channel.update_card_element_content.await_args_list}
    assert "STDERR:" in updates["card-0"]
    assert "Exit code: 127" in updates["card-0"]
    assert "Exit code: 0" in updates["card-1"]
    assert all('<font' not in content for content in updates.values())
    bridge.channel.patch_card_element.assert_not_awaited()


@pytest.mark.asyncio
async def test_empty_tool_output_is_not_left_running(monkeypatch):
    bridge = bridge_with_channel()
    monkeypatch.setattr(delivery, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    progress = ToolProgress()
    await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL, [
        {"tool_call_id": "empty", "name": "shell", "arguments": {}},
    ]), progress)
    await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL_RESULT, {
        "tool_call_id": "empty", "name": "shell", "result": "",
    }), progress)
    assert bridge.channel.update_card_element_content.await_args.args[2] == "（无输出）"


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", ["shell", "read_file", "custom_tool"])
async def test_all_tools_show_unmodified_arguments_in_header_and_only_output_when_expanded(monkeypatch, tool_name):
    bridge = bridge_with_channel()
    monkeypatch.setattr(delivery, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    progress = ToolProgress()
    arguments = {
        "command": "mkdir -p test", "timeout_ms": 10000,
        "execution_description": "创建名为 test 的文件夹。",
    }
    await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL, [
        {"tool_call_id": "create-test", "name": tool_name, "arguments": arguments},
    ]), progress)
    card = bridge.channel.create_card_instance.await_args.args[0]
    [summary] = card["body"]["elements"]
    title = f'工具调用 · {tool_name} ' + json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
    assert summary["header"] == {
        "title": {"tag": "plain_text", "content": f"> {title}"},
        "expanded_title": {"tag": "plain_text", "content": f"∨ {title}"},
    }
    assert summary["elements"][0]["content"] == "执行中…"

    await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL_RESULT, {
        "tool_call_id": "create-test", "name": tool_name, "result": "Exit code: 0",
    }), progress)
    content = bridge.channel.update_card_element_content.await_args.args[2]
    assert content == "Exit code: 0"


@pytest.mark.asyncio
async def test_brief_updates_legacy_tool_events_and_sends_final_reply_before_usage(monkeypatch):
    bridge = bridge_with_channel()
    channel = bridge.channel
    bridge.conversation.output_mode = "brief"

    async def thinking():
        yield "a" * 200
        yield "drain the rest of the stream"

    async def reply():
        yield "Final "
        yield "<answer>"

    async def send_usage(**kwargs):
        assert kwargs["message_type"] == ChatEventType.TOKEN_USAGE
        channel.send.assert_awaited_once()
        final = channel.send.await_args.kwargs
        assert final["opts"] == {"reply_to": "input"}
        [element] = final["message"]["card"]["body"]["elements"]
        assert element["content"] == "Final &lt;answer&gt;"
        channel.finish_streaming_card.assert_not_awaited()

    bridge.delivery.channel_send = AsyncMock(side_effect=send_usage)

    async def events(*_args, **_kwargs):
        yield ChatEvent(event=ChatEventType.THINKING, context=thinking())
        yield ChatEvent(event=ChatEventType.ASSISTANT, context="Continuing")
        yield tool_event(ChatEventType.TOOL_CALL, [
            ("one", "shell", {"command": "echo"}),
            ("two", "read_file", {}),
        ])
        yield tool_event(ChatEventType.TOOL_CALL_RESULT, {"id": "two", "result": "private result"})
        partial = channel.patch_card_element.await_args.args[2]["text"]["content"]
        assert "执行中 · shell" in partial
        assert "已结束 · read_file" in partial
        yield tool_event(ChatEventType.TOOL_CALL_RESULT, {"id": "one", "result": ""})
        yield tool_event(ChatEventType.TOOL_CALL_RESULT, {"id": "missing", "result": ""})
        yield ChatEvent(event=ChatEventType.ASSISTANT, context=reply())
        yield tool_event(ChatEventType.TOKEN_USAGE, {"总 Token": "1"})

    monkeypatch.setattr(conversation_module, "iter_chat_events", events)
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    await bridge.consume([message()])

    channel.create_card_instance.assert_awaited_once()
    [panel] = channel.create_card_instance.await_args.args[0]["body"]["elements"]
    assert panel["expanded"] is False
    assert panel["header"]["title"]["content"] == "> 工作中…"
    [entry] = panel["elements"]
    assert entry["text"]["text_size"] == "notation"
    assert "drain the rest" not in entry["text"]["content"]
    *_, body, header = channel.patch_card_element.await_args_list
    summary = body.args[2]["text"]["content"]
    assert "思考" in summary and "Continuing" in summary
    assert '已结束 · shell · {"command":"echo"}' in summary
    assert "已结束 · read_file" in summary
    assert "private result" not in summary and "Final" not in summary
    assert header.args[2]["header"]["title"]["content"] == "> 已完成"
    channel.update_card_element_content.assert_not_awaited()
    channel.finish_streaming_card.assert_awaited_once()
    bridge.delivery.channel_send.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["interrupted", "send_failed", "pending_tool"])
async def test_brief_retains_reply_preview_when_final_reply_is_unavailable(monkeypatch, outcome):
    bridge = bridge_with_channel()
    bridge.conversation.output_mode = "brief"
    bridge.channel.send.return_value = SendResult(success=False, error="delivery failed")
    bridge.delivery.channel_send = AsyncMock()

    async def events(*_args, **_kwargs):
        if outcome == "pending_tool":
            yield tool_event(ChatEventType.TOOL_CALL, [("one", "shell", {})])
        yield ChatEvent(event=ChatEventType.ASSISTANT, context="Keep this preview")
        if outcome != "interrupted":
            yield tool_event(ChatEventType.TOKEN_USAGE, {"总 Token": "1"})

    monkeypatch.setattr(conversation_module, "iter_chat_events", events)
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    await bridge.consume([message()])

    channel = bridge.channel
    channel.create_card_instance.assert_awaited_once()
    panel = channel.create_card_instance.await_args.args[0]["body"]["elements"][0]
    bodies = [panel["elements"][0]["text"]["content"]]
    bodies.extend(call.args[2]["text"]["content"] for call in channel.patch_card_element.await_args_list
                  if call.args[1] == "main")
    assert "Keep this preview" in bodies[-1]
    if outcome == "pending_tool":
        assert "已中断 · shell" in bodies[-1]
    assert channel.send.await_count == (1 if outcome == "send_failed" else 0)
    assert bridge.delivery.channel_send.await_count == (0 if outcome == "interrupted" else 1)
    assert channel.patch_card_element.await_args.args[2]["header"]["title"]["content"] == "> 已中断"
    channel.finish_streaming_card.assert_awaited_once()

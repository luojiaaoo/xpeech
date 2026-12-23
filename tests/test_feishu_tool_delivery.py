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
from xpeech.agent.tools.wrappers import ExecutionConfirmationParam, ExecutionDecision, wrap_tool
from xpeech.config.settings import FeishuConfig, FeishuOutputMode
from xpeech.provider.schema import ToolCallRequest
from xpeech.subapp.channel.feishu import conversation as conversation_module
from xpeech.subapp.channel.feishu import delivery
from xpeech.subapp.channel.feishu.bridge import FeishuBridge
from xpeech.subapp.channel.feishu.channel import XpeechFeishuChannel
from xpeech.subapp.channel.feishu.formatting import OUTPUT_EVENT_TYPES, collapsible_header
from xpeech.subapp.channel.feishu.progress import FeishuProgress, _preview
from xpeech.subapp.channel.schema import ChatEvent, ChatEventType, Message, TextData
from xpeech.utils.security.sandbox.schema import CommandResult


@pytest.fixture(autouse=True)
def disable_card_update_delay(monkeypatch):
    monkeypatch.setattr(delivery, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)


def process_rows(channel):
    for call in reversed(channel.patch_card_element.await_args_list):
        if call.args[:2] == ("card-0", "process") and "elements" in call.args[2]:
            return call.args[2]["elements"]
    definition = channel.create_card_instance.await_args_list[0].args[0]
    return definition["body"]["elements"][0]["elements"]


def process_body(channel):
    steps = []
    for row in process_rows(channel):
        if row["tag"] == "collapsible_panel":
            steps.append(row["header"]["title"]["content"] + "\n\n" + row["elements"][0]["content"])
        elif row["tag"] == "div":
            steps.append(row["text"]["content"])
        else:
            steps.append(row["content"])
    return "\n\n---\n\n".join(steps)


@pytest.mark.parametrize("mode", list(FeishuOutputMode))
def test_feishu_config_parses_and_serializes_string_enum_modes(mode):
    config = FeishuConfig(app_id="app", app_secret="secret", output_mode=mode.value)
    assert config.output_mode is mode
    assert config.model_dump(mode="json")["output_mode"] == mode.value
    assert FeishuConfig(app_id="app", app_secret="secret").output_mode is FeishuOutputMode.DETAILED
    assert {mode.value for mode in FeishuOutputMode} == {"detailed", "brief"}


def tool_event(event_type, entries):
    return ChatEvent(event=event_type, context=json.dumps(entries))


def bridge_with_channel(*, output_mode=FeishuOutputMode.DETAILED):
    card_ids = count()
    channel = SimpleNamespace(
        on=MagicMock(),
        create_card_instance=AsyncMock(side_effect=lambda _card: f"card-{next(card_ids)}"),
        send_card_by_reference=AsyncMock(return_value=SendResult(success=True, message_id="message")),
        update_card_element_content=AsyncMock(),
        patch_card_element=AsyncMock(),
        replace_card_element=AsyncMock(),
        finish_streaming_card=AsyncMock(),
    )
    bridge = FeishuBridge("http://backend.test", "cli_test", "secret", channel=channel, output_mode=output_mode)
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
@pytest.mark.parametrize("mixed", [False, True])
async def test_fragment_uses_the_shared_process_card(monkeypatch, mixed):
    bridge = bridge_with_channel()
    channel = bridge.channel

    async def events(*_args, **_kwargs):
        calls = [{"tool_call_id": "fragment-id", "name": "fragment", "arguments": {"text": "片段原文"}}]
        if mixed:
            calls.append({"tool_call_id": "echo-id", "name": "echo", "arguments": {"text": "ordinary"}})
        yield tool_event(ChatEventType.TOOL_CALL, calls)
        yield tool_event(ChatEventType.TOOL_CALL_RESULT, {
            "tool_call_id": "fragment-id", "name": "fragment", "result": "", "success": True,
        })
        if mixed:
            yield tool_event(ChatEventType.TOOL_CALL_RESULT, {
                "tool_call_id": "echo-id", "name": "echo", "result": "ordinary result", "success": True,
            })

    monkeypatch.setattr(conversation_module, "iter_chat_events", events)
    await bridge.consume([message()])

    assert channel.create_card_instance.await_count == 1
    assert channel.send_card_by_reference.await_count == 1
    assert channel.finish_streaming_card.await_count == 1
    content = process_body(channel)
    assert "fragment" in content and "片段原文" in content and "（无输出）" in content
    assert ("ordinary result" in content) == mixed


@pytest.mark.asyncio
async def test_rss_batch_results_are_escaped_before_card_updates(monkeypatch):
    bridge = bridge_with_channel()
    channel = bridge.channel
    rss = '<?xml version="1.0"?><rss><channel><title>A &amp; B</title></channel></rss>'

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
                {"tool_call_id": str(i), "name": "web_fetch", "result": rss, "duration_seconds": 0, "success": True},
            )
        yield ChatEvent(event=ChatEventType.ASSISTANT, context=assistant_text())

    monkeypatch.setattr(conversation_module, "iter_chat_events", events)
    await bridge.consume([message()])

    assert channel.create_card_instance.await_count == 2
    content = process_body(channel)
    assert content.count("&lt;rss&gt;") == 10
    assert "<rss>" not in content
    channel.update_card_element_content.assert_awaited_once_with(
        "card-1", "reply_1", "All RSS results received", sequence=1,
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
        yield ChatEvent(event=ChatEventType.ASSISTANT, context="开始检查")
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

    bridge.channel.finish_streaming_card.assert_any_await("card-0", sequence=4)
    bridge.channel.finish_streaming_card.assert_any_await("card-1", sequence=2)
    assert bridge.channel.finish_streaming_card.await_count == 2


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
async def test_replace_card_element_sends_both_actions_in_one_cardkit_request(monkeypatch):
    channel = XpeechFeishuChannel(app_id="cli_test", app_secret="test-secret")
    update = AsyncMock(return_value=SimpleNamespace(success=lambda: True))
    monkeypatch.setattr(channel.client.cardkit.v1.card, "abatch_update", update)
    element = {"tag": "markdown", "element_id": "reply_2", "content": ""}

    await channel.replace_card_element("card", "reply_1", element, sequence=4)

    request = update.await_args.args[0]
    assert request.card_id == "card"
    assert request.request_body.sequence == 4
    assert json.loads(request.request_body.actions) == [
        {
            "action": "add_elements",
            "params": {"type": "insert_before", "target_element_id": "reply_1", "elements": [element]},
        },
        {"action": "delete_elements", "params": {"element_ids": ["reply_1"]}},
    ]


@pytest.mark.asyncio
async def test_confirmation_cards_are_updated_by_tool_call_id_with_out_of_order_results(monkeypatch):
    bridge = bridge_with_channel()
    channel = bridge.channel
    channel.send = AsyncMock(side_effect=[
        SendResult(success=True, message_id="question-b"),
        SendResult(success=True, message_id="question-a"),
    ])
    channel.update_card = AsyncMock(return_value=SendResult(success=True))

    async def events(*_args, **_kwargs):
        yield tool_event(ChatEventType.TOOL_CALL, [
            {"tool_call_id": "a", "name": "shell", "arguments": {"command": "A"}},
            {"tool_call_id": "b", "name": "shell", "arguments": {"command": "B"}},
        ])
        for call_id in ["b", "a"]:
            yield tool_event(ChatEventType.EXECUTION_CONFIRMATION, {
                "interaction_id": f"confirm-{call_id}", "title": f"确认 {call_id}", "description": "执行命令",
                "tool_call_id": call_id, "tool_name": "shell",
                "arguments": {"command": call_id.upper()}, "timeout_seconds": 300,
            })
            assert list(bridge.interactions.interaction_cards) == [f"question-{call_id}"]
        yield tool_event(ChatEventType.TOOL_CALL_RESULT, {
            "tool_call_id": "b", "name": "shell", "result": "RuntimeError: B failed", "success": False, "duration_seconds": 0,
        })
        yield tool_event(ChatEventType.TOOL_CALL_RESULT, {
            "tool_call_id": "a", "name": "shell", "result": "A done", "success": True, "duration_seconds": 1,
        })

    monkeypatch.setattr(conversation_module, "iter_chat_events", events)
    await bridge.consume([message()])
    updates = channel.update_card.await_args_list
    assert len(updates) == 2
    assert [call.args[0] for call in updates] == ["question-b", "question-a"]
    assert updates[0].args[1]["header"]["template"] == "red"
    assert updates[1].args[1]["header"]["template"] == "green"
    assert "RuntimeError: B failed" in json.dumps(updates[0].args[1])
    assert "A done" in json.dumps(updates[1].args[1])
    assert "RuntimeError" not in json.dumps(updates[1].args[1])
    for update in updates:
        buttons = update.args[1]["body"]["elements"][-1]["columns"]
        assert all(column["elements"][0]["disabled"] for column in buttons)
    assert bridge.interactions.interaction_cards == {}
    for call, call_id in zip(channel.send.await_args_list, ["b", "a"], strict=True):
        card = call.args[1]["card"]
        button = card["body"]["elements"][-1]["columns"][0]["elements"][0]
        assert button["behaviors"][0]["value"]["decision"] == "confirm"
        assert button["behaviors"][0]["value"]["tool_call_id"] == call_id


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", list(FeishuOutputMode))
async def test_background_receipts_are_distinct_from_success_in_tool_and_confirmation_cards(monkeypatch, mode):
    bridge = bridge_with_channel(output_mode=mode)
    channel = bridge.channel
    channel.send = AsyncMock(return_value=SendResult(success=True, message_id="confirm"))
    channel.update_card = AsyncMock(return_value=SendResult(success=True))

    async def events(*_args, **_kwargs):
        for call_id, name in [("a", "shell"), ("b", "wait_tool"), ("c", "wait_tool")]:
            yield tool_event(ChatEventType.TOOL_CALL, [{"tool_call_id": call_id, "name": name, "arguments": {}}])
            if call_id == "a":
                yield tool_event(ChatEventType.EXECUTION_CONFIRMATION, {
                    "interaction_id": f"confirm-{call_id}", "title": "确认",
                    "description": "执行命令", "tool_call_id": call_id,
                    "tool_name": name, "arguments": {}, "timeout_seconds": 300,
                })
            payload = {"tool_call_id": call_id, "name": name, "success": True, "result": "output"}
            if call_id != "c":
                payload["background_task_id"] = "a" * 32
            yield tool_event(ChatEventType.TOOL_CALL_RESULT, payload)

    monkeypatch.setattr(conversation_module, "iter_chat_events", events)
    await bridge.consume([message()])
    card = channel.update_card.await_args.args[1]
    assert card["header"]["template"] == "blue"
    assert "已转入后台执行" in json.dumps(card, ensure_ascii=False)
    assert "执行完成" not in json.dumps(card, ensure_ascii=False)
    assert all(col["elements"][0]["disabled"] for col in card["body"]["elements"][-1]["columns"])
    content = process_body(channel)
    assert content.index("已转入后台执行") < content.index("仍在后台执行") < content.index("工具 · 成功")
    rows = process_rows(channel)
    assert len(rows) == 3
    if mode is FeishuOutputMode.DETAILED:
        assert all(row["tag"] == "collapsible_panel" and row["expanded"] is False for row in rows)
        assert all(row["header"]["title"]["lines"] == 1 for row in rows)
        assert [row["header"]["icon"]["color"] for row in rows] == ["blue", "blue", "green"]
        assert content.count("output") == 3
    else:
        assert all(row["tag"] == "div" and row["text"]["lines"] == 1 for row in rows)
        assert "output" not in content


@pytest.mark.asyncio
async def test_result_without_matching_call_does_not_create_a_card():
    bridge = bridge_with_channel()
    progress = FeishuProgress(bridge.channel, bridge.formatter, "chat", "input", mode=FeishuOutputMode.DETAILED)
    await progress.send_tool(tool_event(ChatEventType.TOOL_CALL_RESULT, {
        "tool_call_id": "unknown", "name": "shell", "result": "done", "success": True,
    }))
    assert progress.entries == []
    bridge.channel.create_card_instance.assert_not_awaited()
    bridge.channel.send_card_by_reference.assert_not_awaited()
    bridge.channel.update_card_element_content.assert_not_awaited()
    bridge.channel.patch_card_element.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_field", ["tool_call_id", "success"])
async def test_tool_results_require_current_protocol_fields(missing_field):
    bridge = bridge_with_channel()
    progress = FeishuProgress(bridge.channel, bridge.formatter, "chat", "input", mode=FeishuOutputMode.DETAILED)
    await progress.send_tool(tool_event(ChatEventType.TOOL_CALL, [
        {"tool_call_id": "a", "name": "shell", "arguments": {}},
    ]))
    result = {"tool_call_id": "a", "name": "shell", "result": "done", "success": True}
    del result[missing_field]
    with pytest.raises(KeyError, match=missing_field):
        await progress.send_tool(tool_event(ChatEventType.TOOL_CALL_RESULT, result))
    bridge.channel.update_card_element_content.assert_not_awaited()
    bridge.channel.patch_card_element.assert_not_awaited()


@pytest.mark.asyncio
async def test_repeated_tool_result_replaces_matching_id_instead_of_appending():
    bridge = bridge_with_channel()
    progress = FeishuProgress(bridge.channel, bridge.formatter, "chat", "input", mode=FeishuOutputMode.DETAILED)
    await progress.send_tool(tool_event(ChatEventType.TOOL_CALL, [
        {"tool_call_id": "a", "name": "shell", "arguments": {}},
        {"tool_call_id": "b", "name": "shell", "arguments": {}},
    ]))
    for call_id, result in [("b", "old B"), ("a", "A"), ("b", "new B")]:
        await progress.send_tool(tool_event(ChatEventType.TOOL_CALL_RESULT, {
            "tool_call_id": call_id, "name": "shell", "result": result, "duration_seconds": 0, "success": True,
        }))
    content = process_body(bridge.channel)
    assert "new B" in content and "old B" not in content
    assert content.index("\n\nA\n\n") < content.index("new B")


@pytest.mark.asyncio
async def test_streamed_xml_code_is_preserved_across_split_fences_and_tags():
    bridge = bridge_with_channel()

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
    monkeypatch.setitem(OUTPUT_EVENT_TYPES, ChatEventType.TOOL_CALL, {
        **OUTPUT_EVENT_TYPES[ChatEventType.TOOL_CALL], "max_result_chars": 20,
    })
    progress = FeishuProgress(bridge.channel, bridge.formatter, "chat", "input", mode=FeishuOutputMode.DETAILED)
    code = "```xml\n<root>" + "x" * 30 + "</root>\n```"
    await progress.send_tool(tool_event(ChatEventType.TOOL_CALL, [
        {"tool_call_id": call_id, "name": "shell", "arguments": {}} for call_id in ["a", "b"]
    ]))
    for call_id, result, success in [("a", code, True), ("b", "<error/>", False)]:
        await progress.send_tool(tool_event(ChatEventType.TOOL_CALL_RESULT, {
            "tool_call_id": call_id, "name": "shell", "result": result, "success": success,
        }))
    content = process_body(bridge.channel)
    assert code[:19] + "…\n```\n\n---" in content
    assert "&lt;error/&gt;" in content


@pytest.mark.asyncio
async def test_shell_command_results_use_matching_timeline_rows(tmp_path, monkeypatch):
    bridge = bridge_with_channel()

    async def run(command, **_kwargs):
        return (
            CommandResult(b"", b"bash: line 1: aaaa: command not found\n", 127)
            if command == "aaaa" else CommandResult(b"aaaa\n", b"", 0)
        )

    sandbox = SimpleNamespace(idle_timeout=60, run=run)
    monkeypatch.setattr(shell_module.sandbox, "SandboxExecutor", lambda *_args, **_kwargs: sandbox)
    shell = wrap_tool(
        shell_module.build_shell_tools(tmp_path, skills_loader=SkillsLoader(tmp_path, channel="web_client", user_id="test-user")),
        requires_confirmation=ExecutionConfirmationParam(callback=lambda _: ExecutionDecision.ALLOW),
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
        response = SimpleNamespace(tool_calls=calls, content="", tool_call_funcs={"shell": shell})
        async for event in agent.tool_call(
            response, [], 0, "alice", "session", "Alice", channel="test",
            not_interactive=False,
        ):
            if event["event"] == "tool_call_result":
                result = json.loads(event["context"])
                results[result["tool_call_id"]] = result["success"]
            yield ChatEvent(**event)

    monkeypatch.setattr(conversation_module, "iter_chat_events", events)
    await bridge.consume([message()])

    assert results == {"failed": False, "succeeded": True}
    assert [row["header"]["icon"]["color"] for row in process_rows(bridge.channel)] == ["red", "green"]
    failed, succeeded = process_body(bridge.channel).split("\n\n---\n\n")
    assert "工具 · 失败" in failed
    assert "RuntimeError: STDERR:" in failed and "Exit code: 127" in failed
    assert "工具 · 成功" in succeeded
    assert "Exit code: 0" in succeeded


@pytest.mark.asyncio
async def test_empty_tool_output_is_not_left_running():
    bridge = bridge_with_channel()
    progress = FeishuProgress(bridge.channel, bridge.formatter, "chat", "input", mode=FeishuOutputMode.DETAILED)
    await progress.send_tool(tool_event(ChatEventType.TOOL_CALL, [
        {"tool_call_id": "empty", "name": "shell", "arguments": {}},
    ]))
    await progress.send_tool(tool_event(ChatEventType.TOOL_CALL_RESULT, {
        "tool_call_id": "empty", "name": "shell", "result": "", "success": True,
    }))
    content = process_body(bridge.channel)
    assert "工具 · 成功" in content and "（无输出）" in content
    assert not progress.pending


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", list(FeishuOutputMode))
async def test_progress_archives_the_previous_reply_only_when_the_next_reply_starts(monkeypatch, mode):
    bridge = bridge_with_channel(output_mode=mode)
    channel = bridge.channel
    channel.send = AsyncMock(return_value=SendResult(success=True))

    thinking_consumed = False

    async def thought():
        nonlocal thinking_consumed
        yield "初步计划"
        thinking_consumed = True

    async def final_reply():
        yield ""
        channel.replace_card_element.assert_not_awaited()
        yield "最终"
        assert "中间正文" in process_body(channel)
        channel.update_card_element_content.assert_awaited_with("card-1", "reply_2", "最终", sequence=3)
        yield "结果"

    async def events(*_args, **_kwargs):
        yield ChatEvent(event=ChatEventType.THINKING, context=thought())
        assert thinking_consumed
        yield ChatEvent(event=ChatEventType.ASSISTANT, context="中间正文")
        yield tool_event(ChatEventType.TOOL_CALL, [
            {"tool_call_id": "a", "name": "read_file", "arguments": {"path": "a.txt"}},
            {"tool_call_id": "b", "name": "read_file", "arguments": {"path": "b.txt"}},
        ])
        yield tool_event(ChatEventType.TOOL_CALL_RESULT, {
            "tool_call_id": "b", "name": "read_file", "result": "文件 B", "success": False,
        })
        yield tool_event(ChatEventType.TOOL_CALL_RESULT, {
            "tool_call_id": "a", "name": "read_file", "result": "文件 A", "success": True,
        })
        yield ChatEvent(event=ChatEventType.THINKING, context="整理结果")
        yield ChatEvent(event=ChatEventType.ASSISTANT, context="")
        assert "中间正文" not in process_body(channel)
        channel.replace_card_element.assert_not_awaited()
        yield ChatEvent(event=ChatEventType.ASSISTANT, context=final_reply())
        yield tool_event(ChatEventType.TOKEN_USAGE, {"总 Token": 1000})

    monkeypatch.setattr(conversation_module, "iter_chat_events", events)
    await bridge.consume([message()])

    assert channel.create_card_instance.await_count == 2
    process, reply = [call.args[0] for call in channel.create_card_instance.await_args_list]
    [panel] = process["body"]["elements"]
    assert panel["tag"] == "collapsible_panel" and panel["expanded"] is False
    assert reply["body"]["elements"][0]["element_id"] == "reply_1"
    assert channel.send_card_by_reference.await_args_list[1].kwargs == {"reply_to": "input"}
    [replacement] = channel.replace_card_element.await_args_list
    assert replacement.args[:2] == ("card-1", "reply_1")
    assert replacement.args[2]["content"] == ""
    assert replacement.args[2]["element_id"] == "reply_2"
    assert replacement.kwargs["sequence"] == 2
    assert [call.args for call in channel.update_card_element_content.await_args_list] == [
        ("card-1", "reply_1", "中间正文"), ("card-1", "reply_2", "最终"), ("card-1", "reply_2", "最终结果"),
    ]
    content = process_body(channel)
    details = ["初步计划", "文件 A", "文件 B", "整理结果"]
    if mode is FeishuOutputMode.DETAILED:
        labels = ["初步计划", "中间正文", "工具 · 成功", "文件 A", "工具 · 失败", "文件 B", "整理结果"]
        header_sequence = 7
    else:
        assert all(detail not in content for detail in details)
        labels = ["中间正文", "工具 · 成功", "a.txt", "工具 · 失败", "b.txt"]
        header_sequence = 5
    positions = [content.index(label) for label in labels]
    assert positions == sorted(positions)
    assert "最终结果" not in content
    channel.patch_card_element.assert_awaited_with(
        "card-0", "process", {"header": collapsible_header("已完成")}, sequence=header_sequence,
    )
    channel.finish_streaming_card.assert_any_await("card-1", sequence=5)
    channel.finish_streaming_card.assert_any_await("card-0", sequence=header_sequence + 1)
    assert channel.send_card_by_reference.await_count == 2
    channel.send.assert_awaited_once()
    [usage] = channel.send.await_args.kwargs["message"]["card"]["body"]["elements"]
    assert usage["content"] == "**[词元]** 总 Token：1k"


@pytest.mark.asyncio
async def test_progress_closes_both_cards_after_an_interrupted_tool(monkeypatch):
    bridge = bridge_with_channel(output_mode=FeishuOutputMode.DETAILED)
    channel = bridge.channel

    async def events(*_args, **_kwargs):
        yield ChatEvent(event=ChatEventType.ASSISTANT, context="我来检查")
        yield tool_event(ChatEventType.TOOL_CALL, [{"tool_call_id": "a", "name": "read_file", "arguments": {}}])

    monkeypatch.setattr(conversation_module, "iter_chat_events", events)
    await bridge.consume([message()])

    patches = channel.patch_card_element.await_args_list
    assert "工具 · 已中断" in process_body(channel)
    assert patches[-1].args[2]["header"]["title"]["content"] == "> 已中断"
    channel.replace_card_element.assert_not_awaited()
    channel.finish_streaming_card.assert_any_await("card-1", sequence=2)
    channel.finish_streaming_card.assert_any_await("card-0", sequence=4)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", list(FeishuOutputMode))
async def test_long_turn_keeps_one_timeline_one_reply_and_separate_usage(monkeypatch, mode):
    bridge = bridge_with_channel(output_mode=mode)
    channel = bridge.channel
    channel.send = AsyncMock(return_value=SendResult(success=True))

    async def chunks():
        yield "第一段"
        yield "正文" * 6_000
        yield "正文结尾"

    async def events(*_args, **_kwargs):
        yield ChatEvent(event=ChatEventType.ASSISTANT, context=chunks())
        calls = [
            {"tool_call_id": str(i), "name": f"tool_{i:02}", "arguments": {"path": "文档" * 200}}
            for i in range(46)
        ]
        yield tool_event(ChatEventType.TOOL_CALL, calls)
        for call in reversed(calls):
            yield tool_event(ChatEventType.TOOL_CALL_RESULT, {
                **call, "result": "结果" * 5_000, "success": True,
            })
        yield ChatEvent(event=ChatEventType.ASSISTANT, context="第二段" + "😃" * 10_000)
        yield ChatEvent(event=ChatEventType.ASSISTANT, context="最新正文")
        yield tool_event(ChatEventType.TOKEN_USAGE, {"总 Token": 2000})

    monkeypatch.setattr(conversation_module, "iter_chat_events", events)
    await bridge.consume([message()])

    assert channel.create_card_instance.await_count == channel.send_card_by_reference.await_count == 2
    channel.send.assert_awaited_once()
    [usage] = channel.send.await_args.kwargs["message"]["card"]["body"]["elements"]
    assert usage["content"] == "**[词元]** 总 Token：2k"
    updates = channel.update_card_element_content.await_args_list
    assert all(call.args[0] == "card-1" for call in updates)
    assert sum("正文过长，已截断" in call.args[2] for call in updates) == 2
    assert all(len(json.dumps(call.args[2], ensure_ascii=False).encode()) <= 28_000 for call in updates)
    assert updates[-1].args == ("card-1", "reply_3", "最新正文")
    assert channel.replace_card_element.await_count == 2
    assert channel.finish_streaming_card.await_count == 2

    for call in channel.patch_card_element.await_args_list:
        assert call.args[:2] == ("card-0", "process")
        if "elements" in call.args[2]:
            rows = call.args[2]["elements"]
            assert len(rows) <= 45
            assert len(json.dumps(rows, ensure_ascii=False).encode()) <= 28_000
    content = process_body(channel)
    assert content.index("第一段") < content.index("tool_00") < content.index("tool_45") < content.index("第二段")
    assert content.count("工具 · 成功") == 46
    assert "正文结尾" not in content and "最新正文" not in content
    assert ("结果" in content) == (mode is FeishuOutputMode.DETAILED)


@pytest.mark.asyncio
async def test_very_long_history_marks_omissions_and_preserves_recent_tool_status():
    bridge = bridge_with_channel(output_mode=FeishuOutputMode.BRIEF)
    channel = bridge.channel
    progress = FeishuProgress(channel, bridge.formatter, "chat", "input", mode=FeishuOutputMode.BRIEF)
    await progress.send_tool(tool_event(ChatEventType.TOOL_CALL, [
        {"tool_call_id": str(i), "name": f"tool_{i}", "arguments": "🙂" * 200} for i in range(200)
    ]))
    await progress.send_tool(tool_event(ChatEventType.TOOL_CALL_RESULT, {
        "tool_call_id": "199", "name": "tool_199", "result": "error", "success": False,
    }))
    assert channel.create_card_instance.await_count == 1
    content = process_body(channel)
    assert "已省略更早的" in content and "工具 · 失败 · tool_199" in content
    assert len(json.dumps(process_rows(channel), ensure_ascii=False).encode()) <= 28_000


def test_markdown_previews_preserve_entities_and_close_code_fences():
    escaped = "&lt;内容&gt;&amp;" * 200
    for budget in range(100, 130):
        text = _preview(escaped, budget, markdown=True)
        assert text.endswith("…")
        assert text.rfind("&") < text.rfind(";")
        assert len(json.dumps(text, ensure_ascii=False).encode()) <= budget

    code = "```xml\n" + "<tag>&</tag>" * 300
    text = _preview(code, 500, markdown=True)
    assert text.startswith("```xml\n<tag>&</tag>") and text.endswith("\n```\n…")
    assert len(json.dumps(text, ensure_ascii=False).encode()) <= 500

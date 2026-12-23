import asyncio
import json
from copy import deepcopy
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
            {"tool_call_id": "slow", "name": "shell", "arguments": {"command": "slow", "execution_title": "slow"}},
            {"tool_call_id": "fast", "name": "shell", "arguments": {"command": "fast", "execution_title": "fast"}},
        ])
        assert channel.create_card_instance.await_count == 2
        yield tool_event(ChatEventType.TOOL_CALL_RESULT, {
            "tool_call_id": "fast", "name": "shell", "result": "fast result", "success": True,
        })
        first = channel.update_card_element_content.await_args
        assert first.args == ("card-1", "main", "fast result")
        yield tool_event(ChatEventType.TOOL_CALL_RESULT, {
            "tool_call_id": "slow", "name": "shell", "result": "slow result", "success": True,
        })
        if with_assistant:
            yield ChatEvent(event=ChatEventType.ASSISTANT, context=assistant_text())
        yield tool_event(ChatEventType.TOOL_CALL, [
            {"tool_call_id": "fast", "name": "echo", "arguments": {"text": "second round"}},
        ])
        channel.finish_streaming_card.assert_any_await("card-0", sequence=3)
        channel.finish_streaming_card.assert_any_await("card-1", sequence=3)
        yield tool_event(ChatEventType.TOOL_CALL_RESULT, {
            "tool_call_id": "fast", "name": "echo", "result": "second result", "success": True,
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
        assert command in title and ("fast" if command == "slow" else "slow") not in title
        assert title == f'> 工具调用 · shell {{"command":"{command}","execution_title":"{command}"}}'
        assert panel["elements"][0]["content"] == "执行中…"
    second_card_id = "card-3" if with_assistant else "card-2"
    channel.update_card_element_content.assert_any_await(
        second_card_id, "main", "second result", sequence=1,
    )
    channel.finish_streaming_card.assert_any_await(second_card_id, sequence=3)
    assert channel.finish_streaming_card.await_count == (4 if with_assistant else 3)
    assert channel.patch_card_element.await_count == 3
    for patch in channel.patch_card_element.await_args_list:
        assert '<font color="green">' in patch.args[2]["header"]["title"]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mixed", [False, True])
async def test_fragment_uses_normal_feishu_tool_cards(monkeypatch, mixed):
    bridge = bridge_with_channel()
    channel = bridge.channel
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)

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

    assert channel.create_card_instance.await_count == 1 + int(mixed)
    assert channel.send_card_by_reference.await_count == 1 + int(mixed)
    assert channel.finish_streaming_card.await_count == 1 + int(mixed)
    card = channel.create_card_instance.await_args_list[0].args[0]
    title = card["body"]["elements"][0]["header"]["title"]["content"]
    assert title == '> 工具调用 · fragment {"text":"片段原文"}'
    assert channel.update_card_element_content.await_count == 1 + int(mixed)
    channel.update_card_element_content.assert_any_await("card-0", "main", "（无输出）", sequence=1)
    if mixed:
        channel.update_card_element_content.assert_any_await("card-1", "main", "ordinary result", sequence=1)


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
            {"tool_call_id": "id", "name": "echo", "result": "x" * 30, "duration_seconds": 0, "success": True},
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
                {"tool_call_id": str(i), "name": "web_fetch", "result": rss, "duration_seconds": 0, "success": True},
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
async def test_confirmation_cards_are_updated_by_tool_call_id_with_out_of_order_results(monkeypatch):
    bridge = bridge_with_channel()
    channel = bridge.channel
    channel.send = AsyncMock(side_effect=[
        SendResult(success=True, message_id="question-b"),
        SendResult(success=True, message_id="question-a"),
    ])
    channel.update_card = AsyncMock(return_value=SendResult(success=True))
    monkeypatch.setattr(delivery, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)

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
@pytest.mark.parametrize("mode", ["detailed", "brief"])
async def test_background_receipts_are_distinct_from_success_in_tool_and_confirmation_cards(monkeypatch, mode):
    bridge = bridge_with_channel()
    bridge.conversation.output_mode = mode
    channel = bridge.channel
    channel.send = AsyncMock(return_value=SendResult(success=True, message_id="confirm"))
    channel.update_card = AsyncMock(return_value=SendResult(success=True))
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)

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
    headers = [call.args[2]["header"]["title"]["content"] for call in channel.patch_card_element.await_args_list
               if call.args[1] == "panel"]
    if mode == "detailed":
        assert "已转入后台执行" in headers[0] and "仍在后台执行" in headers[1]
        assert all('color="blue"' in header for header in headers[:2])
        assert 'color="green"' in headers[2]
    else:
        assert headers == ["> 已中断"]  # 此处的事件流未发送词元统计。
        assert "后台任务回执" in json.dumps(card, ensure_ascii=False)
        assert brief_text(channel).splitlines() == [
            "• 工具 · 已转入后台执行 · shell · {}",
            "• 工具 · 仍在后台执行 · wait_tool · {}",
            "• 工具 · 成功 · wait_tool · {}",
        ]


def brief_text(channel):
    for call in reversed(channel.patch_card_element.await_args_list):
        if call.args[1] == "main":
            return call.args[2]["text"]["content"]
    [panel] = channel.create_card_instance.await_args.args[0]["body"]["elements"]
    return panel["elements"][0]["text"]["content"]


@pytest.mark.asyncio
async def test_brief_mode_marks_only_the_background_call_when_results_arrive_out_of_order(monkeypatch):
    bridge = bridge_with_channel()
    brief = tools.FeishuBriefTools(bridge.channel, bridge.tools.formatter)
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    await brief.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL, [
        {"tool_call_id": key, "name": "shell", "arguments": {"command": key}} for key in ("a", "b")
    ]))
    await brief.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL_RESULT, {
        "tool_call_id": "b", "name": "shell", "background_task_id": "b" * 32, "success": True,
    }))
    await brief.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL_RESULT, {
        "tool_call_id": "a", "name": "shell", "success": True,
    }))
    await brief.finish_tool_progress(completed=True)
    assert brief_text(bridge.channel).splitlines() == [
        '• 工具 · 成功 · shell · {"command":"a"}', '• 工具 · 已转入后台执行 · shell · {"command":"b"}',
    ]


@pytest.mark.asyncio
async def test_result_without_matching_call_does_not_create_a_card():
    bridge = bridge_with_channel()
    progress = ToolProgress()
    await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL_RESULT, {
        "tool_call_id": "unknown", "name": "shell", "result": "done", "success": True,
    }), progress)
    assert progress.cards == {}
    bridge.channel.create_card_instance.assert_not_awaited()
    bridge.channel.send_card_by_reference.assert_not_awaited()
    bridge.channel.update_card_element_content.assert_not_awaited()
    bridge.channel.patch_card_element.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_field", ["tool_call_id", "success"])
async def test_tool_results_require_current_protocol_fields(missing_field):
    bridge = bridge_with_channel()
    progress = ToolProgress()
    await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL, [
        {"tool_call_id": "a", "name": "shell", "arguments": {}},
    ]), progress)
    result = {"tool_call_id": "a", "name": "shell", "result": "done", "success": True}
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
            "tool_call_id": call_id, "name": "shell", "result": result, "duration_seconds": 0, "success": True,
        }), progress)
    content = bridge.channel.update_card_element_content.await_args.args[2]
    assert "new B" in content and "old B" not in content
    assert "A" not in content
    assert bridge.channel.update_card_element_content.await_args.args[0] == "card-1"
    bridge.channel.update_card_element_content.assert_any_await("card-0", "main", "A", sequence=1)


@pytest.mark.asyncio
@pytest.mark.parametrize("expanded", [False, True])
async def test_result_colors_matching_title_and_preserves_folded_values(monkeypatch, expanded):
    bridge = bridge_with_channel()
    monkeypatch.setattr(delivery, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    monkeypatch.setitem(OUTPUT_EVENT_TYPES, ChatEventType.TOOL_CALL, {
        **OUTPUT_EVENT_TYPES[ChatEventType.TOOL_CALL], "expanded": expanded, "expanded_title": "收起工具结果",
    })
    progress = ToolProgress()
    await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL, [
        {"tool_call_id": call_id, "name": "shell", "arguments": {
            "command": "<same>&", "execution_title": "相同标题", "execution_description": "相同说明",
        }} for call_id in ["a", "b"]
    ]), progress)
    original_cards = deepcopy([call.args[0] for call in bridge.channel.create_card_instance.await_args_list])
    for call_id, success in [("b", False), ("a", True)]:
        await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL_RESULT, {
            "tool_call_id": call_id, "name": "shell", "result": "<output>&", "success": success,
        }), progress)
    updates = bridge.channel.update_card_element_content.await_args_list
    assert [call.args[0] for call in updates] == ["card-1", "card-0"]
    assert updates[0].args[2] == updates[1].args[2]
    assert "&lt;output&gt;&amp;" in updates[0].args[2]
    assert '<font' not in updates[0].args[2]
    patches = bridge.channel.patch_card_element.await_args_list
    assert [patch.args[0] for patch in patches] == ["card-1", "card-0"]
    patch = patches[0]
    assert patch.args[:2] == ("card-1", "panel")
    assert patch.args[2] == {"header": {
        "title": {"tag": "markdown", "content": '<font color="red">&gt; 工具调用 · shell {"command":"&lt;same&gt;&amp;","execution_title":"相同标题","execution_description":"相同说明"}</font>'},
        "expanded_title": {"tag": "markdown", "content": '<font color="red">∨ 工具调用 · shell {"command":"&lt;same&gt;&amp;","execution_title":"相同标题","execution_description":"相同说明"}</font>'},
    }}
    assert patch.kwargs["sequence"] == 2
    assert [call.args[0] for call in bridge.channel.create_card_instance.await_args_list] == original_cards
    green_header = {name: {**heading, "content": heading["content"].replace('color="red"', 'color="green"')}
                    for name, heading in patch.args[2]["header"].items()}
    assert patches[1].args[2] == {"header": green_header}
    # 成功重试将对应标题改为绿色，不重建卡片或设置展开状态。
    await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL_RESULT, {
        "tool_call_id": "b", "name": "shell", "result": "recovered", "success": True,
    }), progress)
    assert bridge.channel.patch_card_element.await_args.args == (
        "card-1", "panel", {"header": green_header},
    )
    assert bridge.channel.update_card_element_content.await_args.args[2].endswith("recovered")
    assert bridge.channel.create_card_instance.await_count == 2


@pytest.mark.asyncio
async def test_failed_result_truncation_does_not_add_color_tags(monkeypatch):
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
        "tool_call_id": "a", "name": "shell", "result": "<&" * 20, "success": False,
    }), progress)
    assert bridge.channel.update_card_element_content.await_args.args[2] == "&lt;&amp;&lt;…"
    header = bridge.channel.patch_card_element.await_args.args[2]["header"]
    assert '<font color="red">' in header["title"]["content"]


@pytest.mark.asyncio
async def test_failed_tool_xml_code_keeps_fences_and_only_colors_its_title(monkeypatch):
    bridge = bridge_with_channel()
    monkeypatch.setattr(delivery, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    progress = ToolProgress()
    code = '```xml\n<root>&amp; <at id="all" /></root>\n```\n'
    await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL, [
        {"tool_call_id": call_id, "name": "shell", "arguments": {}} for call_id in ["a", "b"]
    ]), progress)
    for call_id, success in [("a", False), ("b", True)]:
        await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL_RESULT, {
            "tool_call_id": call_id, "name": "shell", "result": code + "正文 <outside/>", "success": success,
        }), progress)
    for update in bridge.channel.update_card_element_content.await_args_list:
        assert update.args[2] == code + "正文 &lt;outside/&gt;"
    headers = [call.args[2]["header"] for call in bridge.channel.patch_card_element.await_args_list]
    assert '<font color="red">' in headers[0]["title"]["content"]
    assert '<font color="green">' in headers[1]["title"]["content"]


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
    for call_id, result, success in [("a", code, True), ("b", "<error/>", False)]:
        await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL_RESULT, {
            "tool_call_id": call_id, "name": "shell", "result": result, "success": success,
        }), progress)
    updates = bridge.channel.update_card_element_content.await_args_list
    assert updates[0].args[2] == code[:19] + "…\n```"
    assert updates[1].args[2] == "&lt;error/&gt;"


@pytest.mark.asyncio
async def test_shell_command_results_color_matching_card_titles(tmp_path, monkeypatch):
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
    updates = {call.args[0]: call.args[2] for call in bridge.channel.update_card_element_content.await_args_list}
    assert "RuntimeError: STDERR:" in updates["card-0"]
    assert "Exit code: 127" in updates["card-0"]
    assert "Exit code: 0" in updates["card-1"]
    assert all('<font' not in content for content in updates.values())
    headers = {patch.args[0]: patch.args[2]["header"] for patch in bridge.channel.patch_card_element.await_args_list}
    assert set(headers) == {"card-0", "card-1"}
    assert '<font color="red">' in headers["card-0"]["title"]["content"]
    assert '<font color="green">' in headers["card-1"]["title"]["content"]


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
        "tool_call_id": "empty", "name": "shell", "result": "", "success": True,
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
        "execution_title": "创建 test 文件夹", "execution_description": "创建名为 test 的文件夹。",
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
    assert "execution_title" in title and "execution_description" in title

    await bridge.tools.send_tool_progress("chat", tool_event(ChatEventType.TOOL_CALL_RESULT, {
        "tool_call_id": "create-test", "name": tool_name, "result": "Exit code: 0", "success": True,
    }), progress)
    content = bridge.channel.update_card_element_content.await_args.args[2]
    assert content == "Exit code: 0"


@pytest.mark.asyncio
async def test_brief_shows_progress_in_one_timeline_then_sends_the_final_reply_before_usage(monkeypatch):
    bridge = bridge_with_channel()
    bridge.conversation.output_mode = "brief"
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    channel = bridge.channel
    channel.send = AsyncMock(return_value=SendResult(success=True))
    previews = []

    async def thinking():
        yield ""
        yield "查询"
        yield "\n资料"

    async def answer():
        yield ""
        yield "最终"
        previews.append(brief_text(channel))
        yield "正文 <ok> & **完成**"

    async def events(*_args, **_kwargs):
        yield ChatEvent(event=ChatEventType.THINKING, context=thinking())
        yield ChatEvent(event=ChatEventType.ASSISTANT, context="先查资料")
        yield tool_event(ChatEventType.TOOL_CALL, [{"tool_call_id": "a", "name": "read_file", "arguments": {}}])
        yield tool_event(ChatEventType.TOOL_CALL_RESULT, {
            "tool_call_id": "a", "name": "read_file", "success": True, "result": "内部输出",
        })
        yield ChatEvent(event=ChatEventType.ASSISTANT, context=answer())
        yield ChatEvent(event=ChatEventType.THINKING, context="核对结果")
        yield ChatEvent(event=ChatEventType.ASSISTANT, context="")
        previews.append(brief_text(channel))
        channel.send.assert_not_awaited()
        yield tool_event(ChatEventType.TOKEN_USAGE, {"总 Token": 1000})

    monkeypatch.setattr(conversation_module, "iter_chat_events", events)
    await bridge.consume([message()])

    assert previews[0].endswith("• 回复 · 最终")
    assert previews[1].endswith("• 回复 · 最终正文 <ok> & **完成**\n• 思考 · 核对结果")
    assert channel.create_card_instance.await_count == channel.send_card_by_reference.await_count == 1
    [panel] = channel.create_card_instance.await_args.args[0]["body"]["elements"]
    assert panel["tag"] == "collapsible_panel" and panel["expanded"] is False
    assert panel["header"]["title"]["content"] == "> 工作中…"
    assert panel["header"]["expanded_title"]["content"] == "∨ 工作中…"
    [main] = panel["elements"]
    assert main["tag"] == "div" and main["text"]["tag"] == "plain_text"
    assert main["text"]["content"] == "• 思考 · 查询"
    *updates, finish = channel.patch_card_element.await_args_list
    assert all(update.args[1] == "main" for update in updates)
    assert finish.args[1] == "panel" and set(finish.args[2]) == {"header"}
    assert finish.args[2]["header"]["title"]["content"] == "> 已完成"
    assert finish.args[2]["header"]["expanded_title"]["content"] == "∨ 已完成"
    channel.finish_streaming_card.assert_awaited_once()
    channel.update_card_element_content.assert_not_awaited()
    reply, usage = channel.send.await_args_list
    card = reply.kwargs["message"]["card"]
    assert not card.get("config", {}).get("streaming_mode")
    assert card["body"]["elements"][0]["content"] == "最终正文 &lt;ok&gt; &amp; **完成**"
    assert usage.kwargs["message"]["card"]["body"]["elements"][0]["content"] == "**[词元]** 总 Token：1k"
    content = brief_text(channel)
    assert content.splitlines() == [
        "• 思考 · 查询 资料", "• 回复 · 先查资料", "• 工具 · 成功 · read_file · {}", "• 思考 · 核对结果",
    ]
    assert "内部输出" not in str(channel.patch_card_element.await_args_list)


@pytest.mark.asyncio
async def test_brief_long_thinking_drains_stream_without_creating_a_reply(monkeypatch):
    bridge = bridge_with_channel()
    bridge.conversation.output_mode = "brief"
    channel = bridge.channel
    channel.send = AsyncMock(return_value=SendResult(success=True))
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    drained = False

    async def thinking():
        nonlocal drained
        yield "\n " * 200
        yield "长" * 500
        yield "后续内容"
        drained = True

    async def events(*_args, **_kwargs):
        yield ChatEvent(event=ChatEventType.THINKING, context="")
        yield ChatEvent(event=ChatEventType.THINKING, context=thinking())
        yield tool_event(ChatEventType.TOKEN_USAGE, {"总 Token": 1000})

    monkeypatch.setattr(conversation_module, "iter_chat_events", events)
    await bridge.consume([message()])

    assert drained
    channel.create_card_instance.assert_awaited_once()
    [line] = brief_text(channel).splitlines()
    assert line.startswith("• 思考 · 长") and line.endswith("…")
    assert len(line) == tools.BRIEF_PREVIEW_CHARS
    channel.send.assert_awaited_once()
    assert "词元" in channel.send.await_args.kwargs["message"]["card"]["body"]["elements"][0]["content"]


@pytest.mark.asyncio
async def test_brief_reply_only_clears_preview_inside_panel(monkeypatch):
    bridge = bridge_with_channel()
    channel = bridge.channel
    channel.send = AsyncMock(return_value=SendResult(success=True))
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    brief = tools.FeishuBriefTools(channel, bridge.tools.formatter)
    await brief.send_reply("chat", "唯一的回复")
    assert brief_text(channel) == "• 回复 · 唯一的回复"
    await brief.send_final_reply("chat")
    await brief.finish_tool_progress(completed=True)

    assert brief_text(channel) == "回复已单独发送"
    assert channel.patch_card_element.await_args.args[2]["header"]["title"]["content"] == "> 已完成"
    channel.finish_streaming_card.assert_awaited_once_with("card-0", sequence=3)


@pytest.mark.asyncio
async def test_brief_final_reply_follows_the_additional_message_receipt(monkeypatch):
    bridge = bridge_with_channel()
    bridge.conversation.output_mode = "brief"
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    channel = bridge.channel
    channel.send = AsyncMock(return_value=SendResult(success=True))
    followup = message().model_copy(update={"message_id": "followup"})

    async def events(messages, *_args, **_kwargs):
        if messages[0].message_id == "followup":
            yield tool_event(ChatEventType.COMMAND, {"type": "raw", "content": "已收到追加消息"})
            return
        yield ChatEvent(event=ChatEventType.ASSISTANT, context="正在整理")
        await bridge.consume([followup])
        yield ChatEvent(event=ChatEventType.ASSISTANT, context="已按补充要求整理完成")
        yield tool_event(ChatEventType.TOKEN_USAGE, {"总 Token": 1000})

    monkeypatch.setattr(conversation_module, "iter_chat_events", events)
    await bridge.consume([message()])

    channel.send_card_by_reference.assert_awaited_once()
    receipt, reply, usage = channel.send.await_args_list
    assert "已收到追加消息" in receipt.kwargs["message"]["card"]["body"]["elements"][0]["text"]["content"]
    assert reply.kwargs["message"]["card"]["body"]["elements"][0]["content"] == "已按补充要求整理完成"
    assert not reply.kwargs.get("opts")
    assert "词元" in usage.kwargs["message"]["card"]["body"]["elements"][0]["content"]
    assert brief_text(channel) == "• 回复 · 正在整理"


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["interrupted", "error", "send_failed", "tool_after_reply"])
async def test_brief_keeps_preview_if_no_final_reply_was_delivered(monkeypatch, outcome):
    bridge = bridge_with_channel()
    bridge.conversation.output_mode = "brief"
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    channel = bridge.channel
    channel.send = AsyncMock(return_value=SendResult(success=True))
    if outcome == "send_failed":
        channel.send.side_effect = [SendResult(success=False, error="send failed"), SendResult(success=True)]

    async def events(*_args, **_kwargs):
        yield ChatEvent(event=ChatEventType.ASSISTANT, context="阶段性回复")
        if outcome == "interrupted":
            return
        if outcome == "error":
            yield ChatEvent(event=ChatEventType.ERROR, context="失败")
        if outcome == "tool_after_reply":
            yield tool_event(ChatEventType.TOOL_CALL, [{"tool_call_id": "a", "name": "shell", "arguments": {}}])
            yield tool_event(ChatEventType.TOOL_CALL_RESULT, {
                "tool_call_id": "a", "name": "shell", "success": True, "result": "done",
            })
        yield tool_event(ChatEventType.TOKEN_USAGE, {"总 Token": 1000})

    monkeypatch.setattr(conversation_module, "iter_chat_events", events)
    await bridge.consume([message()])

    assert "• 回复 · 阶段性回复" in brief_text(channel)
    sent = [call.kwargs["message"]["card"]["body"]["elements"][0]["content"] for call in channel.send.await_args_list]
    assert ("阶段性回复" in sent) == (outcome == "send_failed")
    if outcome == "interrupted":
        assert not sent
    else:
        assert sent[-1] == "**[词元]** 总 Token：1k"


@pytest.mark.asyncio
async def test_brief_long_turn_uses_one_card_and_marks_unfinished_calls(monkeypatch):
    bridge = bridge_with_channel()
    bridge.conversation.output_mode = "brief"
    monkeypatch.setattr(tools, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)

    async def events(*_args, **_kwargs):
        yield tool_event(ChatEventType.TOOL_CALL, [
            {"tool_call_id": str(i), "name": f"tool_{i}", "arguments": "😃" * 300} for i in range(100)
        ])
        yield tool_event(ChatEventType.TOOL_CALL_RESULT, {
            "tool_call_id": "99", "name": "tool_99", "result": "隐藏内容", "success": False,
        })

    monkeypatch.setattr(conversation_module, "iter_chat_events", events)
    await bridge.consume([message()])
    channel = bridge.channel
    channel.create_card_instance.assert_awaited_once()
    channel.finish_streaming_card.assert_awaited_once()
    text = brief_text(channel)
    assert channel.patch_card_element.await_args.args[2]["header"]["title"]["content"] == "> 已中断"
    assert text.startswith("（已省略更早的")
    assert "• 工具 · 已中断 · tool_98" in text and "• 工具 · 失败 · tool_99" in text
    assert "隐藏内容" not in text and len(text) <= tools.BRIEF_TOOL_LIST_MAX_CHARS


@pytest.mark.parametrize("content", ["中文<&>" * 6000, "```xml\n" + "😃" * 10000], ids=["entities", "fence"])
def test_brief_final_reply_truncates_long_markdown(content):
    message = bridge_with_channel().formatter.format_final_reply(content)
    [element] = message["card"]["body"]["elements"]
    assert len(json.dumps(message, ensure_ascii=False).encode()) < 30_000
    assert element["content"].endswith("（正文过长，已截断）")
    if content.startswith("```"):
        assert element["content"].count("```") == 2
    else:
        assert "中文&lt;&amp;&gt;" in element["content"]

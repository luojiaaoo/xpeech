import asyncio
import json
from contextlib import AsyncExitStack, asynccontextmanager
from html import unescape
from io import BytesIO
from pathlib import Path
from time import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from zipfile import ZipFile

import httpx
import pytest
from lark_channel import (
    CardActionEvent,
    CardActionPayload,
    Conversation,
    EventOperator,
    FeishuChannel,
    FileContent,
    FolderContent,
    Identity,
    ImageContent,
    InboundMessage,
    MediaContent,
    MergeForwardContent,
    PostContent,
    ReplyRef,
    SendResult,
    TextContent,
)
from lark_channel.api.im.v1.model.get_message_response import GetMessageResponse
from lark_channel.channel.safety.pipeline import SafetyPipeline
from lark_channel.core import AccessTokenType, HttpMethod

import xpeech.subapp.channel.feishu.backend as feishu_backend
import xpeech.subapp.channel.feishu.bridge as feishu_bridge
import xpeech.subapp.channel.feishu.conversation as feishu_conversation
import xpeech.subapp.channel.feishu.delivery as feishu_delivery
import xpeech.subapp.channel.feishu.inbound.parser as feishu_parser
import xpeech.subapp.channel.feishu.interactions as feishu_interactions
from xpeech.subapp.channel.feishu.bridge import FeishuBridge
from xpeech.subapp.channel.feishu.cards import (
    build_feishu_background_task_card,
    build_feishu_interaction_card,
)
from xpeech.subapp.channel.feishu.channel import XpeechFeishuChannel
from xpeech.subapp.channel.feishu.config import DEFAULT_SESSION_ID
from xpeech.subapp.channel.feishu.formatting import FeishuEventFormatter
from xpeech.subapp.channel.feishu.inbound import FeishuInbound
from xpeech.subapp.channel.schema import ChatEvent, ChatEventType, FileData, Message, TextData
from xpeech.utils.answer import ExecutionConfirmationContext

CHOICE_QUESTION = {
    "question": "请选择？",
    "header": "测试",
    "options": [{"label": "A", "description": "选项 A"}, {"label": "B", "description": "选项 B"}],
}
QUESTION_FORM = {"interaction_id": "form-1", "questions": [CHOICE_QUESTION]}
CONFIRMATION = {
    "interaction_id": "form-1",
    "title": "执行确认",
    "description": "继续执行？",
    "tool_call_id": "call-1",
    "tool_name": "shell",
    "arguments": {},
    "timeout_seconds": 300,
}


def _inbound_message(
    content,
    *,
    message_id: str = "om_message",
    chat_type: str = "p2p",
) -> InboundMessage:
    return InboundMessage(
        id=message_id,
        create_time=123_000,
        conversation=Conversation(chat_id="oc_chat", chat_type=chat_type),
        sender=Identity(open_id="ou_sender", display_name="Alice"),
        content=content,
    )


def _bridge_with_channel(
    channel,
    *,
    employee_no: str = "E1001",
    email: str | None = "alice@example.com",
) -> FeishuBridge:
    channel.on = MagicMock()
    channel.block_batch_scope = MagicMock()
    channel.unblock_batch_scope = MagicMock()
    bridge = FeishuBridge("http://backend.test", "cli_test", "secret", channel=channel)
    bridge.inbound.get_user_identity = AsyncMock(return_value=(employee_no, email))
    return bridge


def _remember_interaction(bridge, message_id, payload, *, confirmation=False):
    card = feishu_interactions.InteractionCard(message_id, json.dumps(payload), confirmation=confirmation)
    bridge.interactions.interaction_cards[message_id] = card
    return card


def test_channel_uses_expected_compatibility_configuration():
    bridge = FeishuBridge(
        chat_url="http://backend.test",
        app_id="cli_test",
        app_secret="secret",
    )

    assert bridge.channel.config.policy.dm_policy == "open"
    assert bridge.channel.config.policy.group_policy == "open"
    assert bridge.channel.config.policy.require_mention is True
    assert bridge.channel.config.safety.dedup.ttl_seconds == 43_200
    assert bridge.channel.config.safety.chat_queue.enabled is False
    assert bridge.channel.config.outbound.retry.max_attempts == 5
    assert bridge.channel.config.security.mode == "compat"


@pytest.mark.asyncio
async def test_sdk_delivers_busy_messages_and_stop_without_waiting_for_the_original_reply(tmp_path, monkeypatch):
    bridge = FeishuBridge("http://backend.test", "cli_test", "secret")
    channel = bridge.channel
    channel._bg_loop = asyncio.get_running_loop()
    bridge.inbound.get_user_identity = AsyncMock(return_value=("E1001", "alice@example.com"))
    channel.download_resource_to_file = AsyncMock(return_value=tmp_path / "report.txt")
    channel.update_card = AsyncMock(return_value=SendResult(success=True, message_id="om_question"))
    channel.send = AsyncMock(return_value=SendResult(success=True, message_id="om_stop_reply"))
    stop_chat = AsyncMock(return_value=httpx.Response(
        200, json={"stopped": True}, request=httpx.Request("POST", "http://backend.test/chat/stop"),
    ))
    monkeypatch.setattr(feishu_bridge, "stop_chat", stop_chat)
    question_card = _remember_interaction(bridge, "om_question", QUESTION_FORM)
    first_started = asyncio.Event()
    answered = asyncio.Event()
    batches = []
    submitted = asyncio.Event()

    async def consume(messages):
        batches.append(messages)
        if len(batches) == 4:
            submitted.set()
        if len(batches) == 1:
            first_started.set()
            await answered.wait()

    async def answer(*_args, **_kwargs):
        answered.set()

    bridge.consume = consume
    deliver_answer = AsyncMock(side_effect=answer)
    monkeypatch.setattr(feishu_interactions, "deliver_answer", deliver_answer)
    safety = channel.config.safety
    pipeline = SafetyPipeline(
        loop=asyncio.get_running_loop(),
        on_message=bridge._on_message,
        policy=channel.config.policy,
        dedup_config=safety.dedup,
        batch_config=safety.text_batch,
        media_batch_config=safety.media_batch,
        queue_config=safety.chat_queue,
    )
    channel._safety = pipeline
    contents = [
        TextContent(text="first"),
        TextContent(text="second" * 1000),
        FileContent(file_key="file_report", file_name="report.txt"),
        TextContent(text="third"),
    ]
    messages = [_inbound_message(content, message_id=f"om_{index}") for index, content in enumerate(contents)]
    stop_message = _inbound_message(TextContent(text=" /stop\n"), message_id="om_stop")
    stop_message.create_time = int(time() * 1000)
    for message in messages:
        message.create_time = int(time() * 1000)
    action = SimpleNamespace(
        event=SimpleNamespace(
            context=SimpleNamespace(open_message_id="om_question", open_chat_id="oc_chat"),
            operator=SimpleNamespace(open_id="ou_sender"),
            action=SimpleNamespace(tag="button", value={}, form_value={"question_1_supplement": "yes"}),
        )
    )
    first = asyncio.create_task(pipeline.push_message(messages[0]))
    try:
        await asyncio.wait_for(first_started.wait(), timeout=2)
        for message in messages[1:]:
            await pipeline.push_message(message)
        await asyncio.wait_for(submitted.wait(), timeout=1)
        assert not first.done()
        await asyncio.wait_for(pipeline.push_message(stop_message), timeout=1)
        await pipeline.push_message(stop_message)
        stop_chat.assert_awaited_once_with(
            "E1001", bridge.chat_url, "feishu", session_id=DEFAULT_SESSION_ID,
        )
        assert not first.done()

        # These go through the real SDK card dispatcher, including its dedup gate.
        await channel._handle_interaction_event(action)
        await channel._handle_interaction_event(action)
        await asyncio.wait_for(answered.wait(), timeout=1)
        await asyncio.wait_for(first, timeout=1)
        await asyncio.wait_for(pipeline.dispose(), timeout=2)
    finally:
        answered.set()
        await first
        await pipeline.dispose()

    assert [[message.message_id for message in batch] for batch in batches] == [
        ["om_0"],
        ["om_1"], ["om_2"], ["om_3"],
    ]
    assert batches[1][0].content == [TextData(text="second" * 1000)]
    assert batches[2][0].content == [FileData(file=tmp_path / "report.txt")]
    assert batches[3][0].content == [TextData(text="third")]
    deliver_answer.assert_awaited_once_with(
        "E1001",
        '1. 请选择？ → {"choices":[],"supplement":"yes"}',
        bridge.chat_url,
        "feishu",
        session_id=DEFAULT_SESSION_ID, interaction_id="form-1", interaction_type="question",
        extra_data=None,
    )
    channel.update_card.assert_awaited_once_with(
        "om_question", build_feishu_interaction_card(
            question_card.context, disabled=True, answers={"question_1_supplement": "yes"},
        ),
    )


@pytest.mark.parametrize(
    ("event_id", "scope", "expected"),
    [
        ("card:answer", "oc_chat", "card-action:oc_chat"),
        ("card:answer", "", "card-action:card:answer"),
        ("comment:doc:comment", "doc", "doc"),
    ],
)
@pytest.mark.asyncio
async def test_card_queue_override_preserves_parent_safety(monkeypatch, event_id, scope, expected):
    parent_safety = AsyncMock()
    monkeypatch.setattr(FeishuChannel, "_through_action_safety", parent_safety)
    channel = XpeechFeishuChannel(app_id="cli_test", app_secret="secret")
    handler = AsyncMock()

    await channel._through_action_safety(event_id=event_id, queue_scope=scope, handler=handler)

    parent_safety.assert_awaited_once_with(
        event_id=event_id,
        queue_scope=expected,
        handler=handler,
    )


def test_background_task_card_contains_result_content():
    assert build_feishu_background_task_card(
        "**scheduled result**",
        schedule_type="cron",
        schedule_value="0 9 * * *",
    ) == {
        "schema": "2.0",
        "header": {
            "title": {"tag": "plain_text", "content": "定时任务执行结果"},
            "template": "blue",
            "padding": "12px 12px 12px 12px",
        },
        "body": {
            "elements": [
                {
                    "tag": "markdown",
                    "content": "**调度类型**：cron\n**调度表达式**：`0 9 * * *`",
                    "text_align": "left",
                    "text_size": "normal",
                    "margin": "0px 0px 0px 0px",
                },
                {
                    "tag": "markdown",
                    "content": "**scheduled result**",
                    "text_align": "left",
                    "text_size": "normal",
                    "margin": "0px 0px 0px 0px",
                },
            ]
        },
    }


def test_background_task_card_escapes_dynamic_markup():
    raw = '**结果**\n[链接](https://example.test)\n<rss>甲 &amp; 乙</rss>'
    card = build_feishu_background_task_card(raw, schedule_type="<cron>", schedule_value="<expression>")
    metadata, result = card["body"]["elements"]
    for element in (metadata, result):
        assert "<" not in element["content"] and ">" not in element["content"]
    assert unescape(result["content"]) == raw
    assert unescape(metadata["content"]) == "**调度类型**：<cron>\n**调度表达式**：`<expression>`"
    assert "**结果**" in result["content"] and "[链接](https://example.test)" in result["content"]










@pytest.mark.asyncio
async def test_get_user_identity_queries_contact_api_and_caches_result():
    response = SimpleNamespace(
        success=lambda: True,
        data=SimpleNamespace(user=SimpleNamespace(employee_no="E1001", email="alice@example.com")),
    )
    get_user = AsyncMock(return_value=response)
    client = SimpleNamespace(contact=SimpleNamespace(v3=SimpleNamespace(user=SimpleNamespace(aget=get_user))))
    bridge = SimpleNamespace(inbound=FeishuInbound(SimpleNamespace(client=client)))

    first = await bridge.inbound.get_user_identity("ou_sender")
    second = await bridge.inbound.get_user_identity("ou_sender")

    assert first == second == ("E1001", "alice@example.com")
    get_user.assert_awaited_once()
    request = get_user.await_args.args[0]
    assert request.user_id == "ou_sender"
    assert request.user_id_type == "open_id"


@pytest.mark.parametrize(
    ("response", "error_message"),
    [
        (
            SimpleNamespace(success=lambda: False, code=41050, msg="no user authority", data=None),
            "Failed to get Feishu user identity",
        ),
        (
            SimpleNamespace(
                success=lambda: True,
                code=0,
                msg="success",
                data=SimpleNamespace(user=SimpleNamespace(employee_no=None, email="alice@example.com")),
            ),
            "Feishu user has no employee_no",
        ),
    ],
)
@pytest.mark.asyncio
async def test_get_user_identity_rejects_api_failure_or_missing_fields(response, error_message: str):
    get_user = AsyncMock(return_value=response)
    client = SimpleNamespace(contact=SimpleNamespace(v3=SimpleNamespace(user=SimpleNamespace(aget=get_user))))
    bridge = SimpleNamespace(inbound=FeishuInbound(SimpleNamespace(client=client)))

    with pytest.raises(RuntimeError, match=error_message):
        await FeishuInbound.get_user_identity.__wrapped__(bridge.inbound, "ou_missing")


@pytest.mark.parametrize(
    ("email", "enterprise_email", "expected_email"),
    [
        ("alice@example.com", "alice@company.example", "alice@example.com"),
        (None, "alice@company.example", "alice@company.example"),
        (None, None, None),
    ],
)
@pytest.mark.asyncio
async def test_get_user_identity_supports_enterprise_or_missing_email(email, enterprise_email, expected_email):
    response = SimpleNamespace(
        success=lambda: True,
        data=SimpleNamespace(user=SimpleNamespace(employee_no="E1001", email=email, enterprise_email=enterprise_email)),
    )
    get_user = AsyncMock(return_value=response)
    client = SimpleNamespace(contact=SimpleNamespace(v3=SimpleNamespace(user=SimpleNamespace(aget=get_user))))
    bridge = SimpleNamespace(inbound=FeishuInbound(SimpleNamespace(client=client)))

    identity = await FeishuInbound.get_user_identity.__wrapped__(bridge.inbound, "ou_sender")

    assert identity == ("E1001", expected_email)


@pytest.mark.asyncio
async def test_parse_text_message_uses_employee_number_and_feishu_user_metadata():
    bridge = _bridge_with_channel(SimpleNamespace())

    async with AsyncExitStack() as resources:
        message = await bridge.inbound.parse_message(_inbound_message(TextContent(text="hello")), resources)

    assert message.message_id == "om_message"
    assert message.chat_id == "oc_chat"
    assert message.user_id == "E1001"
    assert message.sender_name == "Alice"
    assert message.timestamp == 123
    assert message.content == [TextData(text="hello")]
    assert message.session_metadata == {
        "open_id": "ou_sender",
        "email": "alice@example.com",
    }


@pytest.mark.asyncio
async def test_parse_text_message_allows_missing_email():
    bridge = _bridge_with_channel(SimpleNamespace(), email=None)

    async with AsyncExitStack() as resources:
        message = await bridge.inbound.parse_message(_inbound_message(TextContent(text="hello")), resources)

    assert message.user_id == "E1001"
    assert message.session_metadata == {
        "open_id": "ou_sender",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("wrap_card", [False, True])
async def test_on_message_forwards_quoted_card_to_backend(monkeypatch, wrap_card):
    channel = XpeechFeishuChannel(app_id="cli_test", app_secret="secret")
    bridge = _bridge_with_channel(channel)
    monkeypatch.setattr(channel._pipeline._deps, "resolve_names", AsyncMock(return_value={"ou_sender": "Alice"}))
    monkeypatch.setattr(channel, "add_reaction", AsyncMock())
    source = await channel._pipeline.normalize(
        message_event={
            "message_id": "om_message", "parent_id": "om_card", "root_id": "om_card",
            "chat_id": "oc_chat", "chat_type": "p2p", "create_time": "123000",
            "message_type": "text", "content": '{"text": "继续修改这份 PPT"}',
        },
        sender={"sender_id": {"open_id": "ou_sender"}, "sender_type": "user"},
    )
    assert source.reply is None
    card = {
        "schema": "2.0",
        "body": {"elements": [{"tag": "markdown", "content": "已重做 PPT\n共 10 页。", "element_id": "main"}]},
    }
    payload = {"user_dsl": json.dumps(card), "elements": []} if wrap_card else card
    get_message = AsyncMock(return_value={"code": 0, "data": {"items": [{
        "message_id": "om_card", "chat_id": "oc_chat", "msg_type": "interactive",
        "body": {"content": json.dumps(payload)},
    }]}})
    monkeypatch.setattr(channel.client.im.v1.message, "aget", get_message)
    forwarded = []

    async def events():
        yield {"event": "user", "context": ""}

    @asynccontextmanager
    async def open_chat_stream(_auth, _sender, content, _metadata, _url, *, session_id, files):
        forwarded.extend(json.loads(content))
        yield httpx.Response(200, request=httpx.Request("POST", "http://backend.test/chat")), events()

    monkeypatch.setattr(feishu_backend, "open_chat_stream", open_chat_stream)

    await bridge._on_message(source)

    request = get_message.await_args.args[0]
    assert request.paths["message_id"] == "om_card"
    assert ("card_msg_content_type", "user_card_content") in request.queries
    assert forwarded == [
        {"text": "引用的飞书消息\n> 已重做 PPT\n> 共 10 页。"},
        {"text": "继续修改这份 PPT"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("has_children", "has_attachment"), [(True, True), (True, False), (False, False)])
async def test_parse_quote_expands_merged_forward(has_children, has_attachment):
    channel = XpeechFeishuChannel(app_id="cli_test", app_secret="secret", name_lookup=AsyncMock(return_value={}))
    bridge = _bridge_with_channel(channel)
    source = _inbound_message(TextContent(text="请总结这段聊天记录"))
    source.reply = ReplyRef(message_id="om_forward")
    items = [{
        "message_id": "om_forward", "chat_id": "oc_chat", "msg_type": "merge_forward",
        "body": {"content": "Merged and Forwarded Message"},
    }]
    base_url = "https://example.feishu.cn/base/PROJECT"
    if has_attachment:
        items.append({
            "message_id": "om_image", "upper_message_id": "om_forward", "msg_type": "image",
            "body": {"content": '{"image_key": "img_forward"}'}, "create_time": "2000",
        })
    if has_children:
        items.append({
            "message_id": "om_post", "upper_message_id": "om_forward", "msg_type": "post",
            "body": {"content": json.dumps({"content_v2": [[{"tag": "a", "text": "项目记录", "href": base_url}]]})},
            "create_time": "1000",
        })
    channel.client.im.v1.message.aget = AsyncMock(return_value=GetMessageResponse({
        "code": 0, "data": {"items": items},
    }))
    channel.download_resource_to_file = AsyncMock()

    async with AsyncExitStack() as resources:
        message = await bridge.inbound.parse_message(source, resources)

    quote, current = message.content
    assert current == TextData(text="请总结这段聊天记录")
    if has_children:
        assert quote.text.startswith("引用的飞书消息\n> <forwarded_messages>\n")
        assert f"[项目记录]({base_url})" in quote.text
        assert "多维表格、在线文档" in quote.text
        assert "通过 `lark-cli` 主动获取内容" in quote.text
    else:
        assert quote == TextData(text="引用的飞书消息无法读取。")
    if has_attachment:
        assert quote.text.index(base_url) < quote.text.index("img_forward")
        assert "通过 `lark-cli` 主动下载" in quote.text
        assert json.loads(quote.text.splitlines()[-1].removeprefix("> ")) == [
            {"message_id": "om_forward", "file_key": "img_forward", "type": "image"},
        ]
    else:
        assert "飞书合并转发附件引用" not in quote.text
    channel.download_resource_to_file.assert_not_awaited()


@pytest.mark.asyncio
async def test_parse_quote_downloads_attachment_from_parent_message(tmp_path, monkeypatch):
    monkeypatch.setattr(feishu_parser, "FEISHU_CACHE_DIR", tmp_path)
    source = _inbound_message(TextContent(text="请解读这张图"))
    source.reply = ReplyRef(message_id="om_image")
    source.raw = {"parent_id": "om_image", "root_id": "om_older_message"}

    async def download(file_key, *, resource_type, message_id, dest_dir, file_name):
        assert (file_key, resource_type, message_id, file_name) == ("img_parent", "image", "om_image", None)
        saved_file = dest_dir / "parent.png"
        saved_file.write_bytes(b"original image")
        return saved_file

    bridge = _bridge_with_channel(SimpleNamespace(
        fetch_quoted_context=AsyncMock(return_value=SimpleNamespace(
            message_id="om_image", content_type="image",
            raw={"chat_id": "oc_chat", "body": {"content": '{"image_key": "img_parent"}'}},
        )),
        download_resource_to_file=download,
    ))

    async with AsyncExitStack() as resources:
        message = await bridge.inbound.parse_message(source, resources)
        saved_file = message.content[1].file
        assert saved_file.read_bytes() == b"original image"
        assert message.content[2] == TextData(text="请解读这张图")

    assert not saved_file.exists()
    bridge.channel.fetch_quoted_context.assert_awaited_once_with("om_image")


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_id, deleted", [("oc_other_chat", False), ("oc_chat", True)])
async def test_parse_message_keeps_reply_if_quote_is_unavailable(chat_id, deleted):
    channel = SimpleNamespace(fetch_quoted_context=AsyncMock(return_value=SimpleNamespace(
        message_id="om_parent", content_type="text",
        raw={"chat_id": chat_id, "deleted": deleted, "body": {"content": '{"text": "原消息"}'}},
    )))
    bridge = _bridge_with_channel(channel)
    source = _inbound_message(TextContent(text="继续"))
    source.reply = ReplyRef(message_id="om_parent")

    async with AsyncExitStack() as resources:
        message = await bridge.inbound.parse_message(source, resources)

    assert message.content == [TextData(text="引用的飞书消息无法读取。"), TextData(text="继续")]


@pytest.mark.asyncio
async def test_parse_message_keeps_slash_command_when_replying():
    bridge = _bridge_with_channel(SimpleNamespace(fetch_quoted_context=AsyncMock()))
    source = _inbound_message(TextContent(text="/schedule"))
    source.reply = ReplyRef(message_id="om_parent")

    async with AsyncExitStack() as resources:
        message = await bridge.inbound.parse_message(source, resources)

    assert message.content == [TextData(text="/schedule")]
    bridge.channel.fetch_quoted_context.assert_not_awaited()


@pytest.mark.parametrize("cancelled", [False, True])
@pytest.mark.asyncio
async def test_on_message_keeps_request_cleanup_with_its_owner_and_does_not_block_sdk_scope(cancelled):
    channel = SimpleNamespace(block_batch_scope=MagicMock(), unblock_batch_scope=MagicMock())
    bridge = _bridge_with_channel(channel)
    message = Message(
        message_id="om_message",
        chat_id="oc_chat",
        user_id="E1001",
        sender_name="Alice",
        content=[TextData(text="hello")],
        timestamp=123,
        session_metadata={},
    )
    bridge.inbound.parse_message = AsyncMock(return_value=message)
    started = asyncio.Event()
    release = asyncio.Event()

    async def consume(messages):
        assert messages == [message]
        started.set()
        await release.wait()

    bridge.consume = consume
    async with asyncio.TaskGroup() as tasks:
        task = tasks.create_task(bridge._on_message(_inbound_message(TextContent(text="hello"))))
        await asyncio.wait_for(started.wait(), timeout=1)
        assert not task.done()
        channel.block_batch_scope.assert_not_called()
        channel.unblock_batch_scope.assert_not_called()
        if cancelled:
            task.cancel()
        else:
            release.set()

    assert task.cancelled() is cancelled
    channel.unblock_batch_scope.assert_not_called()


@pytest.mark.asyncio
async def test_on_message_ignores_unsupported_message(monkeypatch: pytest.MonkeyPatch):
    bridge = _bridge_with_channel(SimpleNamespace())
    warning = MagicMock()
    monkeypatch.setattr(feishu_bridge, "logger", SimpleNamespace(warning=warning))
    inbound_message = _inbound_message(TextContent(text="hello"), chat_type="group")

    await bridge._on_message(inbound_message)

    bridge.channel.unblock_batch_scope.assert_not_called()
    warning.assert_called_once()
    args = warning.call_args.args
    assert str(args[1]) == "Unsupported Feishu message: chat_type=group, content_type=TextContent, message_id=om_message"
    assert json.loads(args[2]) == inbound_message.raw


@pytest.mark.asyncio
async def test_merge_forward_event_submits_one_ordered_transcript():
    channel = XpeechFeishuChannel(
        app_id="cli_test",
        app_secret="secret",
        name_lookup=AsyncMock(return_value={"ou_a": "张三", "ou_b": "李四", "ou_sender": "Alice"}),
    )
    bridge = FeishuBridge("http://backend.test", "cli_test", "secret", channel=channel)
    bridge.inbound.get_user_identity = AsyncMock(return_value=("E1001", "alice@example.com"))
    bridge.consume = AsyncMock()
    bridge._stop = AsyncMock()
    channel.download_resource_to_file = AsyncMock()

    def item(message_id, message_type, content, sender, time_ms, parent_id=None, mentions=None):
        return {
            "message_id": message_id,
            "upper_message_id": parent_id,
            "msg_type": message_type,
            "sender": {"id": sender, "id_type": "open_id", "sender_type": "user"},
            "create_time": str(time_ms),
            "body": {"content": json.dumps(content, ensure_ascii=False)},
            "mentions": mentions,
        }

    channel.client.im.v1.message.aget = get_message = AsyncMock(return_value=GetMessageResponse({
        "code": 0,
        "msg": "success",
        "data": {"items": [
            item("om_forward", "merge_forward", "Merged and Forwarded Message", "ou_sender", 123_000),
            item("om_nested", "merge_forward", "Merged and Forwarded Message", "ou_b", 5_000, "om_forward"),
            item("om_image", "image", {"image_key": "img_child"}, "ou_b", 4_000, "om_forward"),
            item("om_second", "text", {"text": "@_user_1 好的"}, "ou_b", 2_000, "om_forward", [
                {"key": "@_user_1", "id": "ou_a", "id_type": "open_id", "name": "张三"},
            ]),
            item("om_post", "post", {"content_v2": [[{"tag": "text", "text": "详细说明"}]]},
                 "ou_b", 3_000, "om_forward"),
            item("om_first", "text", {"text": "@_user_1 能看到吗？"}, "ou_a", 1_000, "om_forward", [
                {"key": "@_user_1", "id": "ou_b", "id_type": "open_id", "name": "李四"},
            ]),
            item("om_nested_text", "text", {"text": "/stop"}, "ou_a", 1_000, "om_nested"),
            item("om_nested_video", "media", {"file_key": "file_video", "file_name": "演示.mp4"},
                 "ou_a", 2_000, "om_nested"),
            item("om_sticker", "sticker", {"file_key": "file_sticker"}, "ou_b", 6_000, "om_forward"),
        ]},
    }))

    await channel._handle_message_event(SimpleNamespace(event=SimpleNamespace(
        message={
            "message_id": "om_forward",
            "chat_id": "oc_chat",
            "chat_type": "p2p",
            "create_time": "123000",
            "message_type": "merge_forward",
            "content": "Merged and Forwarded Message",
        },
        sender={"sender_id": {"open_id": "ou_sender"}, "sender_type": "user"},
    )))

    get_message.assert_awaited_once()
    assert get_message.await_args.args[0].paths == {"message_id": "om_forward"}
    bridge.inbound.get_user_identity.assert_awaited_once_with("ou_sender")
    bridge.consume.assert_awaited_once()
    [message], = bridge.consume.await_args.args
    assert (message.message_id, message.chat_id, message.user_id, message.sender_name) == (
        "om_forward", "oc_chat", "E1001", "Alice",
    )
    [part] = message.content
    assert isinstance(part, TextData)
    assert part.text.count("<forwarded_messages>") == 2
    assert "张三:\n    @李四 能看到吗？" in part.text
    assert "李四:\n    @张三 好的" in part.text
    ordered = ["能看到吗？", "好的", "详细说明", "img_child", "/stop"]
    assert [part.text.index(text) for text in ordered] == sorted(part.text.index(text) for text in ordered)
    transcript, _, attachment_refs = part.text.partition("\n\n飞书合并转发附件引用\n")
    assert "通过 `lark-cli` 主动获取内容" in transcript
    assert transcript.endswith("如果需要读取附件内容，请查阅 `lark-im` 技能，并通过 `lark-cli` 主动下载。")
    assert json.loads(attachment_refs) == [
        {"message_id": "om_forward", "file_key": "img_child", "type": "image"},
        {"message_id": "om_forward", "file_key": "file_video", "type": "file", "file_name": "演示.mp4"},
    ]
    bridge._stop.assert_not_awaited()
    channel.download_resource_to_file.assert_not_awaited()


@pytest.mark.asyncio
async def test_empty_merge_forward_logs_and_skips_message(monkeypatch):
    channel = SimpleNamespace(send=AsyncMock())
    bridge = _bridge_with_channel(channel)
    bridge.consume = AsyncMock()
    log_error = MagicMock()
    monkeypatch.setattr(feishu_parser, "logger", SimpleNamespace(error=log_error))
    inbound = _inbound_message(MergeForwardContent(error="empty_payload"), message_id="om_forward")

    await bridge._on_message(inbound)

    log_error.assert_called_once_with(
        "Feishu merged forward has no readable child messages message_id={}, error={}",
        "om_forward",
        "empty_payload",
    )
    channel.send.assert_not_awaited()
    bridge.consume.assert_not_awaited()


@pytest.mark.asyncio
async def test_on_message_logs_raw_json_when_post_parsing_fails(monkeypatch: pytest.MonkeyPatch):
    bridge = _bridge_with_channel(SimpleNamespace())
    log_exception = MagicMock()
    monkeypatch.setattr(feishu_bridge, "logger", SimpleNamespace(exception=log_exception))
    inbound = _inbound_message(PostContent(post={"content_v2": [[{"tag": "unknown"}]]}))
    inbound.raw = {"message": {"content": "原始内容", "type": "post"}}

    with pytest.raises(ValueError, match="Unknown tag: unknown"):
        await bridge._on_message(inbound)

    args = log_exception.call_args.args
    assert args[1] == inbound.message_id
    assert json.loads(args[2]) == inbound.raw


@pytest.mark.asyncio
async def test_parse_post_preserves_code_block_and_following_text():
    bridge = _bridge_with_channel(SimpleNamespace())
    code = "curl -sS -X POST 'http://example.com/upload' \\\n  -F 'file=@./customer-skill.zip'\n"
    post = PostContent(post={"content_v2": [
        [{"tag": "code_block", "language": "BASH", "text": code}],
        [{"tag": "text", "text": "这个是文件上传，你搞个skill上传测试下"}],
        [{"tag": "code_block", "text": "```nested```"}],
    ]})

    async with AsyncExitStack() as resources:
        message = await bridge.inbound.parse_message(_inbound_message(post), resources)

    assert message.content == [TextData(text=(
        f"```BASH\n{code}```\n这个是文件上传，你搞个skill上传测试下\n"
        "````\n```nested```\n````"
    ))]


@pytest.mark.asyncio
async def test_channel_send_logs_message_type(monkeypatch: pytest.MonkeyPatch):
    send_result = SendResult(success=True, message_id="om_sent")
    bridge = _bridge_with_channel(SimpleNamespace())
    bridge.delivery.send = AsyncMock(return_value=send_result)
    info = MagicMock()
    monkeypatch.setattr(feishu_delivery, "logger", SimpleNamespace(info=info))

    await bridge.delivery.channel_send(
        to="oc_chat",
        message={"text": "hello"},
        opts={"reply_to": "om_parent"},
        user_id="E1001",
        sender_name="Alice",
        message_type=ChatEventType.ASSISTANT,
        iter_content=None,
    )

    bridge.delivery.send.assert_awaited_once_with(
        to="oc_chat",
        message={"text": "hello"},
        iter_content=None,
        opts={"reply_to": "om_parent"},
    )
    info.assert_called_once_with(
        "Feishu message sending user_id={} sender_name={} message_type={}",
        "E1001",
        "Alice",
        ChatEventType.ASSISTANT,
    )


@pytest.mark.parametrize(
    ("content", "resource_type", "file_name", "downloaded_name"),
    [
        (ImageContent(image_key="img_key"), "image", None, "img_key.png"),
        (FileContent(file_key="file_key", file_name="report.pdf"), "file", "report.pdf", "report.pdf"),
        (MediaContent(file_key="video_key", file_name="demo.mp4"), "video", "demo.mp4", "demo.mp4"),
    ],
)
@pytest.mark.asyncio
async def test_parse_resource_message_uses_channel_download_helper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    content,
    resource_type: str,
    file_name: str | None,
    downloaded_name: str,
):
    monkeypatch.setattr(feishu_parser, "FEISHU_CACHE_DIR", tmp_path)
    downloaded_path = tmp_path / "E1001" / downloaded_name
    download_resource = AsyncMock(return_value=downloaded_path)
    bridge = _bridge_with_channel(SimpleNamespace(download_resource_to_file=download_resource))

    async with AsyncExitStack() as resources:
        message = await bridge.inbound.parse_message(_inbound_message(content), resources)

    expected_kwargs = {
        "resource_type": resource_type,
        "message_id": "om_message",
        "dest_dir": tmp_path / "E1001",
    }
    if file_name:
        expected_kwargs["file_name"] = file_name
    file_key = content.image_key if resource_type == "image" else content.file_key
    download_resource.assert_awaited_once_with(file_key, **expected_kwargs)
    assert message.content == [FileData(file=downloaded_path)]


@pytest.mark.asyncio
async def test_parse_post_reads_content_v2_document_and_preserves_attachment_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(feishu_parser, "FEISHU_CACHE_DIR", tmp_path)
    downloaded_path = tmp_path / "E1001" / "img_post.png"
    download_resource = AsyncMock(return_value=downloaded_path)
    bridge = _bridge_with_channel(SimpleNamespace(download_resource_to_file=download_resource))
    post = PostContent(
        post={
            "content_v2": [
                [
                    {"tag": "text", "text": "before"},
                    {"tag": "a", "text": "link", "href": "https://example.com"},
                ],
                [{"tag": "img", "image_key": "img_post"}],
                [{"tag": "text", "text": "after"}],
            ],
        }
    )

    async with AsyncExitStack() as resources:
        message = await bridge.inbound.parse_message(_inbound_message(post), resources)

    assert message.content == [
        TextData(text="before\n[link](https://example.com)"),
        TextData(text="[Attachment: img_post.png]"),
        FileData(file=downloaded_path),
        TextData(text="after"),
    ]
    download_resource.assert_awaited_once_with(
        "img_post",
        resource_type="image",
        message_id="om_message",
        dest_dir=tmp_path / "E1001",
    )


@pytest.mark.parametrize("as_post", [False, True])
@pytest.mark.asyncio
async def test_on_message_archives_feishu_folder(tmp_path, monkeypatch, as_post):
    monkeypatch.setattr(feishu_parser, "FEISHU_CACHE_DIR", tmp_path)
    channel = XpeechFeishuChannel(app_id="cli_test", app_secret="secret")
    bridge = _bridge_with_channel(channel)
    folders = {
        "root": [
            {"file_key": "root_file", "name": "同名.txt", "is_folder": False},
            {"file_key": "nested", "name": "子目录", "is_folder": True},
            {"file_key": "empty", "name": "空目录", "is_folder": True},
        ],
        "nested": [{"file_key": "nested_file", "name": "同名.txt", "is_folder": False}],
        "empty": [],
    }

    async def request(req):
        assert req.http_method == HttpMethod.GET
        assert req.uri == "/open-apis/im/v1/files/:file_key/folder"
        assert req.token_types == {AccessTokenType.TENANT}
        assert dict(req.queries) == {"srctype": "message", "srcid": "om_message", "recursive": "false"}
        items = folders[req.paths["file_key"]]
        return SimpleNamespace(
            success=lambda: True,
            raw=SimpleNamespace(content=json.dumps({"data": {"items": items, "all_count": len(items)}}).encode()),
        )

    async def download(file_key, *, resource_type, message_id, dest_dir, file_name):
        assert resource_type == "file"
        assert message_id == "om_message"
        path = dest_dir / file_name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(file_key.encode())
        return path

    monkeypatch.setattr(channel.client, "arequest", request)
    channel.download_resource_to_file = AsyncMock(side_effect=download)
    channel.add_reaction = AsyncMock()
    channel.send = AsyncMock()

    uploads = []

    async def events():
        yield {"event": "user"}

    @asynccontextmanager
    async def open_chat_stream(_auth, _sender, content, _metadata, url, *, session_id, files):
        uploads.append((url, json.loads(content), [(field, name, file.read()) for field, (name, file, _) in files]))
        yield httpx.Response(200, request=httpx.Request("POST", url)), events()

    monkeypatch.setattr(feishu_backend, "open_chat_stream", open_chat_stream)
    content = FolderContent(file_key="root", file_name="教程")
    if as_post:
        content = PostContent(post={
            "content_v2": [[{"tag": "text", "text": "嗨嗨"}]],
            "files": [
                {"file_key": "root", "file_name": "教程", "is_folder": True},
                {"file_key": "ordinary_file", "file_name": "普通.txt"},
            ],
        })

    await bridge._on_message(_inbound_message(content))

    ((url, text, files),) = uploads
    assert url == "http://backend.test/chat"
    if as_post:
        assert text == [{"text": "嗨嗨"}]
        assert files[1:] == [("files", "普通.txt", b"ordinary_file")]
    else:
        assert text == []
        assert len(files) == 1
    field, name, data = files[0]
    assert (field, name) == ("files", "教程.zip")
    with ZipFile(BytesIO(data)) as archive:
        assert set(archive.namelist()) == {
            "教程/", "教程/同名.txt", "教程/子目录/", "教程/子目录/同名.txt", "教程/空目录/",
        }
        assert archive.read("教程/同名.txt") == b"root_file"
        assert archive.read("教程/子目录/同名.txt") == b"nested_file"
    channel.send.assert_not_awaited()
    assert not list(tmp_path.glob("xpeech-feishu-folder-*"))


@pytest.mark.asyncio
async def test_list_message_folder_rejects_truncated_listing(monkeypatch):
    channel = XpeechFeishuChannel(app_id="cli_test", app_secret="secret")
    request = AsyncMock(return_value=SimpleNamespace(
        success=lambda: True,
        raw=SimpleNamespace(content=b'{"data": {"items": [], "all_count": 1}}'),
    ))
    monkeypatch.setattr(channel.client, "arequest", request)

    with pytest.raises(ValueError, match="incomplete folder listing"):
        await channel.list_message_folder("om_message", "folder_key")


@pytest.mark.parametrize("as_post", [False, True])
@pytest.mark.asyncio
async def test_on_message_reports_folder_download_failure(tmp_path, monkeypatch, as_post):
    monkeypatch.setattr(feishu_parser, "FEISHU_CACHE_DIR", tmp_path)
    channel = SimpleNamespace(
        list_message_folder=AsyncMock(return_value=[{"file_key": "child", "name": "child.txt"}]),
        download_resource_to_file=AsyncMock(side_effect=RuntimeError("child download failed")),
        send=AsyncMock(return_value=SendResult(success=True)),
    )
    bridge = _bridge_with_channel(channel)
    bridge.consume = AsyncMock()
    content = FolderContent(file_key="root", file_name="教程")
    if as_post:
        content = PostContent(post={
            "content_v2": [[{"tag": "text", "text": "嗨嗨"}]],
            "files": [{"file_key": "root", "file_name": "教程", "is_folder": True}],
        })

    await bridge._on_message(_inbound_message(content))

    channel.send.assert_awaited_once_with(
        to="oc_chat",
        message={"text": "读取飞书文件夹失败，请将文件夹压缩为 ZIP 后重新发送。"},
        opts={"reply_to": "om_message"},
    )
    if as_post:
        assert bridge.consume.await_args.args[0][0].content == [TextData(text="嗨嗨")]
    else:
        bridge.consume.assert_not_awaited()
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_feishu_form_submits_markdown_and_keeps_values_for_card_display(monkeypatch: pytest.MonkeyPatch):
    deliver_answer = AsyncMock()
    monkeypatch.setattr(feishu_interactions, "deliver_answer", deliver_answer)
    update_card = AsyncMock(return_value=SendResult(success=True, message_id="om_message"))
    bridge = _bridge_with_channel(SimpleNamespace(update_card=update_card))
    question_card = _remember_interaction(bridge, "om_message", {"interaction_id": "form-1", "questions": [
        CHOICE_QUESTION,
        {**CHOICE_QUESTION, "question": "请选择多项？", "multi_select": True, "options": [
            {"label": "A-B 带空格", "description": "选项 A"},
            {"label": "中文&符号", "description": "选项 B"},
        ]},
    ]})
    answers = {
        "extra_data": {"ids": [1, 2]},
        "question_1_supplement": "自定义答案",
        "question_2": ["option2_1", "option2_2"],
        "question_2_supplement": "第一行\n第二行",
    }
    event = CardActionEvent(
        message_id="om_message",
        chat_id="oc_chat",
        operator=EventOperator(open_id="ou_sender"),
        action=CardActionPayload(form_value=answers),
        raw={"event": {"action": {"form_value": {"answer": "raw"}}}},
    )

    await bridge.interactions.handle_action(event)

    deliver_answer.assert_awaited_once_with(
        "E1001",
        '1. 请选择？ → {"choices":[],"supplement":"自定义答案"}\n'
        '2. 请选择多项？ → {"choices":["A-B 带空格","中文&符号"],"supplement":"第一行\\n第二行"}',
        "http://backend.test",
        "feishu",
        session_id=DEFAULT_SESSION_ID, interaction_id="form-1", interaction_type="question",
        extra_data={"ids": [1, 2]},
    )
    bridge.inbound.get_user_identity.assert_awaited_once_with("ou_sender")
    update_card.assert_awaited_once_with(
        "om_message", build_feishu_interaction_card(question_card.context, disabled=True, answers=answers),
    )
    elements = update_card.await_args.args[1]["body"]["elements"][0]["elements"]
    fields = {element["name"]: element for element in elements if "name" in element}
    assert all(field["disabled"] for field in fields.values())
    assert fields["question_1_supplement"]["default_value"] == "自定义答案"
    assert fields["question_2_supplement"]["default_value"] == "第一行\n第二行"
    assert fields["question_2_supplement"]["placeholder"] == {"tag": "plain_text", "content": "其他补充..."}
    assert [element["tag"] for element in elements[:-1]] == [
        "markdown", "select_static", "input", "hr", "markdown", "multi_select_static", "input",
    ]
    assert fields["question_2"]["selected_values"] == ["option2_1", "option2_2"]
    submit = elements[-1]["columns"][0]["elements"][0]
    assert submit["disabled"] is True
    assert submit["text"]["content"] == "提交"
    assert submit["type"] == "primary_filled"


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["confirm", "cancel"])
async def test_confirmation_button_callback_submits_decision(monkeypatch, decision):
    deliver_answer = AsyncMock()
    monkeypatch.setattr(feishu_interactions, "deliver_answer", deliver_answer)
    update_card = AsyncMock(return_value=SendResult(success=True, message_id="om_message"))
    bridge = _bridge_with_channel(SimpleNamespace(update_card=update_card))
    confirmation_card = _remember_interaction(bridge, "om_message", CONFIRMATION, confirmation=True)
    event = CardActionEvent(
        message_id="om_message",
        chat_id="oc_chat",
        operator=EventOperator(open_id="ou_sender"),
        action=CardActionPayload(tag="button", value={
            "decision": decision, "tool_call_id": "call-1", "extra_data": {"source": "按钮"},
        }),
    )
    await bridge.interactions.handle_action(event)
    deliver_answer.assert_awaited_once_with(
        "E1001", decision, "http://backend.test", "feishu", session_id=DEFAULT_SESSION_ID,
        interaction_id="form-1", interaction_type="execution_confirmation",
        extra_data={"source": "按钮"},
    )
    update_card.assert_awaited_once_with(
        "om_message", build_feishu_interaction_card(confirmation_card.context, disabled=True, confirmation=True),
    )
    card = update_card.await_args.args[1]
    assert card["body"]["elements"][0]["text"]["content"] == "继续执行？"
    assert all(column["elements"][0]["disabled"] for column in card["body"]["elements"][-1]["columns"])
    await bridge.interactions.handle_action(event)
    assert deliver_answer.await_count == 1


@pytest.mark.parametrize("state", ["pending", "submitted", "finished"])
def test_execution_confirmation_uses_custom_copy_and_folds_function_and_arguments(state):
    context = ExecutionConfirmationContext(
        interaction_id="form-1",
        tool_name="shell", arguments={"command": "rm -rf test", "timeout_ms": 10000},
        description="先确认 test 文件夹存在，然后删除并验证。", tool_call_id="delete-test",
        title="删除 test 文件夹",
        timeout_seconds=300,
    ).model_dump_json()
    result = {"success": True, "result": "已删除"} if state == "finished" else None
    card = build_feishu_interaction_card(context, disabled=state == "submitted", tool_result=result, confirmation=True)
    assert card["header"]["title"]["content"] == "删除 test 文件夹"
    assert card["header"]["template"] == ("green" if state == "finished" else "blue")
    elements = card["body"]["elements"]
    assert elements[0]["text"]["content"] == "先确认 test 文件夹存在，然后删除并验证。"
    details = elements[1]
    assert details["tag"] == "collapsible_panel" and details["expanded"] is False
    assert details["header"]["title"]["content"] == "> 工具与参数"
    assert details["header"]["expanded_title"]["content"] == "∨ 工具与参数"
    assert "shell" in details["elements"][0]["content"]
    assert "rm -rf test" in details["elements"][0]["content"]
    buttons = [column["elements"][0] for column in elements[-1]["columns"]]
    assert [button["text"]["content"] for button in buttons] == ["确认", "取消"]
    assert all(button["disabled"] == (state != "pending") for button in buttons)
    assert ("请在 300 秒内确认" in json.dumps(elements, ensure_ascii=False)) == (state == "pending")
    if result:
        assert elements[-2]["header"]["title"]["content"] == "> 结果"
        assert elements[-2]["header"]["expanded_title"]["content"] == "∨ 结果"


@pytest.mark.parametrize("description", ["确认后执行。", "执行参数：\n这只是说明，不是参数 JSON"])
def test_structured_tool_details_do_not_depend_on_description_format(description):
    card = build_feishu_interaction_card(json.dumps({
        **CONFIRMATION, "description": description,
    }), confirmation=True)
    elements = card["body"]["elements"]
    assert elements.pop(0)["text"]["content"] == description
    details = elements[0]
    assert details["tag"] == "collapsible_panel" and details["expanded"] is False
    assert "shell" in details["elements"][0]["content"]
    assert "{}" in details["elements"][0]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [SendResult(success=False), RuntimeError("Feishu unavailable")])
async def test_card_update_failure_does_not_block_answer_submission(monkeypatch, failure):
    notify = AsyncMock()
    monkeypatch.setattr(feishu_interactions, "deliver_answer", notify)

    async def update(*_args, **_kwargs):
        notify.assert_awaited_once()
        if isinstance(failure, Exception):
            raise failure
        return failure

    update_card = AsyncMock(side_effect=update)
    bridge = _bridge_with_channel(SimpleNamespace(update_card=update_card))
    card = _remember_interaction(bridge, "om_message", CONFIRMATION, confirmation=True)
    event = CardActionEvent(
        message_id="om_message", chat_id="oc_chat", operator=EventOperator(open_id="ou_sender"),
        action=CardActionPayload(tag="button", value={"decision": "confirm"}),
    )

    await bridge.interactions.handle_action(event)
    await bridge.interactions.handle_action(event)

    notify.assert_awaited_once_with(
        "E1001", "confirm", bridge.chat_url, "feishu", session_id=DEFAULT_SESSION_ID,
        interaction_id="form-1", interaction_type="execution_confirmation",
        extra_data=None,
    )
    assert card.disabled is True
    assert update_card.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmation", [False, True])
@pytest.mark.parametrize("error_type", [RuntimeError, asyncio.CancelledError])
async def test_failed_answer_does_not_disable_card_and_allows_retry(monkeypatch, confirmation, error_type):
    update_card = AsyncMock(return_value=SendResult(success=True))
    bridge = _bridge_with_channel(SimpleNamespace(update_card=update_card))
    payload = CONFIRMATION if confirmation else QUESTION_FORM
    card = _remember_interaction(bridge, "om_message", payload, confirmation=confirmation)
    answers = {"decision": "confirm"} if confirmation else {"question_1_supplement": "保留我的回答"}
    error = error_type("submission interrupted")
    notify = AsyncMock(side_effect=[error, None])
    monkeypatch.setattr(feishu_interactions, "deliver_answer", notify)
    event = CardActionEvent(
        message_id="om_message", chat_id="oc_chat", operator=EventOperator(open_id="ou_sender"),
        action=CardActionPayload(form_value=answers),
    )

    with pytest.raises(error_type) as exc:
        await bridge.interactions.handle_action(event)
    assert exc.value is error
    assert card.disabled is False
    assert card.submitting is False
    update_card.assert_not_awaited()

    await bridge.interactions.handle_action(event)
    await bridge.interactions.handle_action(event)
    assert card.disabled is True
    assert notify.await_count == 2
    update_card.assert_awaited_once_with(
        "om_message", build_feishu_interaction_card(card.context, disabled=True, answers=answers, confirmation=confirmation),
    )


@pytest.mark.asyncio
async def test_pending_submission_ignores_duplicate_clicks_without_disabling_card(monkeypatch):
    update_card = AsyncMock(return_value=SendResult(success=True))
    bridge = _bridge_with_channel(SimpleNamespace(update_card=update_card))
    card = _remember_interaction(bridge, "om_message", CONFIRMATION, confirmation=True)
    started = asyncio.Event()
    release = asyncio.Event()

    async def submit(*_args, **_kwargs):
        update_card.assert_not_awaited()
        started.set()
        await release.wait()

    notify = AsyncMock(side_effect=submit)
    monkeypatch.setattr(feishu_interactions, "deliver_answer", notify)
    event = CardActionEvent(
        message_id="om_message", chat_id="oc_chat", operator=EventOperator(open_id="ou_sender"),
        action=CardActionPayload(tag="button", value={"decision": "confirm"}),
    )
    callback = asyncio.create_task(bridge.interactions.handle_action(event))
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        assert card.submitting is True
        assert card.disabled is False
        await asyncio.wait_for(bridge.interactions.handle_action(event), timeout=1)
        notify.assert_awaited_once()
        update_card.assert_not_awaited()
    finally:
        release.set()
        await asyncio.wait_for(callback, timeout=1)
    assert card.submitting is False
    assert card.disabled is True
    update_card.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_success", [False, True])
async def test_failed_submission_does_not_change_a_finished_confirmation(monkeypatch, finish_success):
    update_card = AsyncMock(return_value=SendResult(success=finish_success))
    bridge = _bridge_with_channel(SimpleNamespace(update_card=update_card))
    card = _remember_interaction(bridge, "om_message", CONFIRMATION, confirmation=True)
    tool_result = {"success": True, "result": "已执行"}

    async def notify(*_args, **_kwargs):
        await bridge.interactions.finish_confirmation(card, tool_result)
        raise RuntimeError("submission response lost")

    monkeypatch.setattr(feishu_interactions, "deliver_answer", notify)
    event = CardActionEvent(
        message_id="om_message", chat_id="oc_chat", operator=EventOperator(open_id="ou_sender"),
        action=CardActionPayload(tag="button", value={"decision": "confirm"}),
    )

    with pytest.raises(RuntimeError):
        await bridge.interactions.handle_action(event)
    assert card.disabled is True
    assert card.submitting is False
    assert update_card.await_count == 1
    assert update_card.await_args.args == (
        "om_message", build_feishu_interaction_card(card.context, tool_result=tool_result, confirmation=True),
    )


@pytest.mark.parametrize("event_type", [ChatEventType.ASSISTANT, ChatEventType.COMMAND, ChatEventType.TOKEN_USAGE])
@pytest.mark.asyncio
async def test_channel_send_reports_delivery_failure(event_type):
    send = AsyncMock(return_value=SendResult(success=False))
    bridge = _bridge_with_channel(SimpleNamespace(send=send))

    with pytest.raises(RuntimeError, match="Feishu send message"):
        await bridge.delivery.channel_send(
            to="oc_chat",
            message={"card": {}},
            opts=None,
            user_id="feishu_oc_chat",
            sender_name="Alice",
            message_type=event_type,
            iter_content=None,
        )


@pytest.mark.asyncio
async def test_channel_send_creates_independent_messages_for_the_same_user():
    send = AsyncMock(return_value=SendResult(success=True, message_id="om_sent"))
    update_card = AsyncMock()
    bridge = _bridge_with_channel(SimpleNamespace(send=send, update_card=update_card))

    messages = [{"card": {"body": {"elements": [{"tag": "markdown", "content": text}]}}}
                for text in ("first", "second")]
    for message in messages:
        await bridge.delivery.channel_send(
            to="oc_chat",
            message=message,
            opts=None,
            user_id="E1001",
            sender_name="Alice",
            message_type=ChatEventType.COMMAND,
            iter_content=None,
        )

    assert [call.kwargs["message"] for call in send.await_args_list] == messages
    update_card.assert_not_awaited()


def test_thinking_card_wraps_content_in_collapsible_panel():
    async def chunks():
        yield "thinking"

    content = chunks()
    bridge = SimpleNamespace(formatter=FeishuEventFormatter())

    message, iter_content = bridge.formatter._format_chat_event(ChatEvent(event=ChatEventType.THINKING, context=content))

    assert iter_content is content
    panel = message["card"]["body"]["elements"][0]
    assert panel == {
        "tag": "collapsible_panel",
        "element_id": "panel",
        "expanded": False,
        "header": {
            "title": {"tag": "plain_text", "content": "> 查看思考过程"},
            "expanded_title": {"tag": "plain_text", "content": "∨ 查看思考过程"},
        },
        "elements": [
            {
                "tag": "markdown",
                "margin": "0px 0px 0px 0px",
                "content": "思考中...",
                "text_size": "notation",
                "text_align": "left",
                "icon": {"tag": "standard_icon", "token": "tab-more_outlined", "color": "green"},
                "element_id": "main",
            }
        ],
    }


@pytest.mark.asyncio
async def test_streaming_thinking_uses_custom_card(monkeypatch: pytest.MonkeyPatch):
    async def chunks():
        yield "thinking"

    monkeypatch.setattr(feishu_delivery, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    card = {"schema": "2.0", "body": {"elements": [{"tag": "markdown", "element_id": "main"}]}}
    create_card_instance = AsyncMock(return_value="card_thinking")
    send_card_by_reference = AsyncMock(return_value=SendResult(success=True, message_id="om_stream"))
    update_card_element_content = AsyncMock()
    finish_streaming_card = AsyncMock()
    update_card = AsyncMock()
    bridge = _bridge_with_channel(
        SimpleNamespace(
            create_card_instance=create_card_instance,
            send_card_by_reference=send_card_by_reference,
            update_card_element_content=update_card_element_content,
            finish_streaming_card=finish_streaming_card,
            update_card=update_card,
        )
    )
    await bridge.delivery.channel_send(
        to="oc_chat",
        message={"card": card},
        opts=None,
        user_id="feishu_oc_chat",
        sender_name="Alice",
        message_type=ChatEventType.THINKING,
        iter_content=chunks(),
    )

    create_card_instance.assert_awaited_once_with(card)
    send_card_by_reference.assert_awaited_once_with("oc_chat", "card_thinking")
    update_card_element_content.assert_awaited_once_with(
        "card_thinking",
        "main",
        "thinking",
        sequence=1,
    )
    finish_streaming_card.assert_awaited_once_with("card_thinking", sequence=2)
    update_card.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("event_type", [ChatEventType.THINKING, ChatEventType.ASSISTANT])
@pytest.mark.parametrize("interval", [0, 60])
async def test_streaming_cards_escape_split_markup_in_updates_and_final_flush(monkeypatch, event_type, interval):
    tokens = ['**结果**\n[链接](https://example.test)\n<', 'rss>甲 &', 'amp; 乙</rss>']

    async def chunks():
        for token in tokens:
            yield token

    monkeypatch.setattr(feishu_delivery, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", interval)
    monkeypatch.setattr(feishu_delivery.asyncio, "sleep", AsyncMock())
    channel = SimpleNamespace(
        create_card_instance=AsyncMock(return_value="stream-card"),
        send_card_by_reference=AsyncMock(return_value=SendResult(success=True, message_id="stream-message")),
        update_card_element_content=AsyncMock(),
        finish_streaming_card=AsyncMock(),
    )
    bridge = _bridge_with_channel(channel)
    message, iter_content = bridge.formatter._format_chat_event(ChatEvent(event=event_type, context=chunks()))
    await bridge.delivery.send("oc_chat", message, iter_content)

    updates = [call.args[2] for call in channel.update_card_element_content.await_args_list]
    assert len(updates) == (len(tokens) if interval == 0 else 1)
    assert all("<" not in content and ">" not in content for content in updates)
    assert unescape(updates[-1]) == "".join(tokens)
    assert "**结果**" in updates[-1] and "[链接](https://example.test)" in updates[-1]
    if interval == 0:
        assert [unescape(content) for content in updates] == ["".join(tokens[:i]) for i in range(1, 4)]
    channel.finish_streaming_card.assert_awaited_once_with("stream-card", sequence=len(updates) + 1)


@pytest.mark.asyncio
async def test_consume_sends_one_sdk_batch_as_one_prompt(monkeypatch):
    messages = [
        Message(
            message_id=f"om_message_{index}",
            chat_id="oc_chat",
            user_id="E1001",
            sender_name="Alice",
            content=[TextData(text=text)],
            timestamp=0,
            session_metadata={},
        )
        for index, text in enumerate(("first", "second"), start=1)
    ]
    requests = []

    async def chat_events(request_messages, chat_url, *, session_id):
        requests.append((request_messages, chat_url, session_id))
        if False:
            yield

    monkeypatch.setattr(feishu_conversation, "iter_chat_events", chat_events)
    channel = SimpleNamespace(add_reaction=AsyncMock())
    bridge = _bridge_with_channel(channel)

    await bridge.consume(messages)

    assert requests == [
        (messages, "http://backend.test/chat", DEFAULT_SESSION_ID)
    ]
    assert [call.args[0] for call in channel.add_reaction.await_args_list] == [
        "om_message_1",
        "om_message_2",
    ]


@pytest.mark.asyncio
async def test_consume_streams_assistant_chunks_as_reply(monkeypatch: pytest.MonkeyPatch):
    async def chunks():
        for chunk in ["hello", " ", "world"]:
            yield chunk

    async def streaming_chat_events(*_args, **_kwargs):
        yield ChatEvent(event=ChatEventType.ASSISTANT, context=chunks())

    monkeypatch.setattr(feishu_conversation, "iter_chat_events", streaming_chat_events)
    monkeypatch.setattr(feishu_delivery, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)
    create_card_instance = AsyncMock(side_effect=["card_process", "card_assistant"])
    send_card_by_reference = AsyncMock(return_value=SendResult(success=True, message_id="om_stream"))
    update_card_element_content = AsyncMock()
    finish_streaming_card = AsyncMock()
    channel = SimpleNamespace(
        add_reaction=AsyncMock(),
        create_card_instance=create_card_instance,
        send_card_by_reference=send_card_by_reference,
        update_card_element_content=update_card_element_content,
        patch_card_element=AsyncMock(),
        finish_streaming_card=finish_streaming_card,
    )
    bridge = _bridge_with_channel(channel)
    message = Message(
        message_id="om_message",
        chat_id="oc_chat",
        user_id="E1001",
        sender_name="Alice",
        content=[TextData(text="hello")],
        timestamp=0,
        session_metadata={},
    )

    await bridge.consume([message])

    created_card = create_card_instance.await_args.args[0]
    assert created_card["body"]["elements"][0]["icon"] == {
        "tag": "standard_icon",
        "token": "robot_filled",
        "color": "red",
    }
    assert send_card_by_reference.await_count == 2
    send_card_by_reference.assert_awaited_with(
        "oc_chat",
        "card_assistant",
        reply_to="om_message",
    )
    assert [await_call.args[2] for await_call in update_card_element_content.await_args_list] == [
        "hello",
        "hello ",
        "hello world",
    ]
    finish_streaming_card.assert_any_await("card_assistant", sequence=4)
    finish_streaming_card.assert_any_await("card_process", sequence=2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "detail"),
    [
        (409, "Session 'E1001' already has an active chat request"),
        (500, "Backend unavailable"),
    ],
)
async def test_consume_returns_backend_http_error_to_user(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    detail: str,
):
    request = httpx.Request("POST", "http://backend.test/chat")
    response = httpx.Response(status_code, request=request, json={"detail": detail})

    async def busy_chat_events(*_args, **_kwargs):
        raise httpx.HTTPStatusError("Conflict", request=request, response=response)
        yield

    monkeypatch.setattr(feishu_conversation, "iter_chat_events", busy_chat_events)
    send = AsyncMock(return_value=SendResult(success=True, message_id="om_busy"))
    channel = SimpleNamespace(add_reaction=AsyncMock(), send=send)
    bridge = _bridge_with_channel(channel)
    message = Message(
        message_id="om_message",
        chat_id="oc_chat",
        user_id="E1001",
        sender_name="Alice",
        content=[TextData(text="hello")],
        timestamp=0,
        session_metadata={},
    )

    await bridge.consume([message])

    send.assert_awaited_once()
    assert send.await_args.kwargs["to"] == "oc_chat"
    assert send.await_args.kwargs["opts"] == {"reply_to": "om_message"}
    sent_message = send.await_args.kwargs["message"]
    assert isinstance(sent_message, dict)
    error_element = sent_message["card"]["body"]["elements"][0]
    assert error_element["content"] == f"**[错误]** {status_code}: {detail}"
    assert error_element["icon"] == {
        "tag": "standard_icon",
        "token": "warning_outlined",
        "color": "red",
    }
    assert "streaming_mode" not in sent_message["card"].get("config", {})


@pytest.mark.asyncio
async def test_execution_result_cannot_be_overwritten_by_submitted_confirmation_state(monkeypatch):
    update_card = AsyncMock(return_value=SendResult(success=True, message_id="om_message"))
    bridge = _bridge_with_channel(SimpleNamespace(update_card=update_card))
    confirmation_card = _remember_interaction(bridge, "om_message", CONFIRMATION, confirmation=True)
    tool_result = {"success": False, "result": "执行出错"}
    final_card = build_feishu_interaction_card(confirmation_card.context, tool_result=tool_result, confirmation=True)

    async def notify(*_args, **_kwargs):
        update_card.assert_not_awaited()
        await bridge.interactions.finish_confirmation(confirmation_card, tool_result)

    monkeypatch.setattr(feishu_interactions, "deliver_answer", notify)
    event = CardActionEvent(
        message_id="om_message", chat_id="oc_chat", operator=EventOperator(open_id="ou_sender"),
        action=CardActionPayload(tag="button", value={
            "decision": "confirm", "tool_call_id": "call-1",
        }),
    )
    await bridge.interactions.handle_action(event)
    update_card.assert_awaited_once_with("om_message", final_card)


@pytest.mark.asyncio
async def test_confirmation_timeout_before_identity_lookup_finishes_keeps_final_card(monkeypatch):
    update_card = AsyncMock(return_value=SendResult(success=True, message_id="om_message"))
    bridge = _bridge_with_channel(SimpleNamespace(update_card=update_card))
    confirmation_card = _remember_interaction(bridge, "om_message", CONFIRMATION, confirmation=True)
    identity_started = asyncio.Event()
    release_identity = asyncio.Event()

    async def identity(_open_id):
        identity_started.set()
        await release_identity.wait()
        return "E1001", None

    bridge.inbound.get_user_identity = identity
    notify = AsyncMock()
    monkeypatch.setattr(feishu_interactions, "deliver_answer", notify)
    event = CardActionEvent(
        message_id="om_message", chat_id="oc_chat", operator=EventOperator(open_id="ou_sender"),
        action=CardActionPayload(tag="button", value={"decision": "confirm"}),
    )
    callback = asyncio.create_task(bridge.interactions.handle_action(event))
    try:
        await asyncio.wait_for(identity_started.wait(), timeout=1)
        tool_result = {"success": False, "result": "用户确认超时，工具未执行。"}
        await bridge.interactions.finish_confirmation(confirmation_card, tool_result)
    finally:
        release_identity.set()
        await asyncio.wait_for(callback, timeout=1)
    update_card.assert_awaited_once_with(
        "om_message", build_feishu_interaction_card(confirmation_card.context, tool_result=tool_result, confirmation=True),
    )
    notify.assert_not_awaited()


@pytest.mark.asyncio
async def test_bridge_lifecycle_disconnects_on_cancellation():
    started = asyncio.Event()
    async def connect():
        started.set()
        await asyncio.Event().wait()
    bridge = _bridge_with_channel(SimpleNamespace(connect=connect, disconnect=AsyncMock()))
    task = asyncio.create_task(bridge.start())
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    bridge.channel.disconnect.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "payload", "expected"),
    [
        (200, {"stopped": True}, "已停止当前会话。"),
        (200, {"stopped": False}, "当前没有正在运行的会话。"),
        (503, {"detail": "unavailable"}, "停止失败，请稍后重试。"),
        (200, {}, "停止失败，请稍后重试。"),
    ],
)
async def test_stop_is_a_direct_channel_api_call_without_parsing_an_agent_message(monkeypatch, status, payload, expected):
    channel = SimpleNamespace(send=AsyncMock(return_value=SendResult(success=True, message_id="reply")))
    bridge = _bridge_with_channel(channel)
    bridge.inbound.parse_message = AsyncMock()
    bridge.consume = AsyncMock()
    request = httpx.Request("POST", "http://backend.test/chat/stop")
    stop_chat = AsyncMock(return_value=httpx.Response(status, request=request, json=payload))
    monkeypatch.setattr(feishu_bridge, "stop_chat", stop_chat)

    await bridge._on_message(_inbound_message(TextContent(text="  /stop\n")))

    stop_chat.assert_awaited_once_with("E1001", bridge.chat_url, "feishu", session_id=DEFAULT_SESSION_ID)
    bridge.inbound.parse_message.assert_not_awaited()
    bridge.consume.assert_not_awaited()
    command_message, _ = bridge.formatter._format_chat_event(
        ChatEvent(event=ChatEventType.COMMAND, context=expected),
    )
    channel.send.assert_awaited_once_with(
        to="oc_chat", message=command_message, opts={"reply_to": "om_message"},
    )
    element = channel.send.await_args.kwargs["message"]["card"]["body"]["elements"][0]
    assert element["text"]["content"] == f"[命令] {expected}"
    assert element["icon"]["token"] == "command_outlined"


@pytest.mark.asyncio
async def test_stop_identity_lookup_failure_never_calls_the_backend(monkeypatch):
    channel = SimpleNamespace(send=AsyncMock(return_value=SendResult(success=True, message_id="reply")))
    bridge = _bridge_with_channel(channel)
    bridge.inbound.get_user_identity.side_effect = RuntimeError("identity unavailable")
    stop_chat = AsyncMock()
    monkeypatch.setattr(feishu_bridge, "stop_chat", stop_chat)
    await bridge._on_message(_inbound_message(TextContent(text="/stop")))
    stop_chat.assert_not_awaited()
    element = channel.send.await_args.kwargs["message"]["card"]["body"]["elements"][0]
    assert element["text"]["content"] == "[命令] 停止失败，请稍后重试。"


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["请解释 /stop", "/schedule"])
async def test_non_control_text_is_forwarded_to_chat(monkeypatch, text):
    bridge = _bridge_with_channel(SimpleNamespace())
    bridge.consume = AsyncMock()
    stop_chat = AsyncMock()
    monkeypatch.setattr(feishu_bridge, "stop_chat", stop_chat)
    await bridge._on_message(_inbound_message(TextContent(text=text)))
    stop_chat.assert_not_awaited()
    assert bridge.consume.await_args.args[0][0].content == [TextData(text=text)]


@pytest.mark.asyncio
async def test_same_user_commands_and_streams_send_without_waiting_for_an_active_stream(monkeypatch):
    channel = SimpleNamespace(
        add_reaction=AsyncMock(),
        send=AsyncMock(return_value=SendResult(success=True, message_id="om_command")),
        create_card_instance=AsyncMock(side_effect=["process_later", "card_later", "process_first", "card_first"]),
        send_card_by_reference=AsyncMock(return_value=SendResult(success=True, message_id="om_stream")),
        update_card_element_content=AsyncMock(),
        patch_card_element=AsyncMock(),
        finish_streaming_card=AsyncMock(),
    )
    bridge = _bridge_with_channel(channel)
    started = asyncio.Event()
    release = asyncio.Event()
    bridge.interactions.send_interaction_card = AsyncMock(side_effect=lambda _to, context, *, confirmation:
        _remember_interaction(bridge, "question", json.loads(context), confirmation=confirmation))

    async def chunks(name):
        if name == "first":
            started.set()
            await release.wait()
        yield f"{name} reply"

    async def events(messages, *_args, **_kwargs):
        name = messages[0].content[0].text
        if name == "first":
            yield ChatEvent(event=ChatEventType.QUESTION, context=json.dumps(QUESTION_FORM))
        if name == "queued":
            yield ChatEvent(event=ChatEventType.COMMAND, context=json.dumps({
                "type": "raw", "content": "这条消息将用于引导后续回复：「**queued**」",
            }))
        else:
            yield ChatEvent(event=ChatEventType.ASSISTANT, context=chunks(name))

    monkeypatch.setattr(feishu_conversation, "iter_chat_events", events)
    monkeypatch.setattr(feishu_delivery, "FEISHU_STREAM_UPDATE_INTERVAL_SECONDS", 0)

    def message(text):
        return Message(message_id=text, chat_id="chat", user_id="E1001", sender_name="Alice",
                       content=[TextData(text=text)], timestamp=0, session_metadata={})

    first = asyncio.create_task(bridge.consume([message("first")]))
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        await asyncio.wait_for(bridge.consume([message("queued")]), timeout=1)
        element = channel.send.await_args.kwargs["message"]["card"]["body"]["elements"][0]
        assert element["tag"] == "div" and element["text"]["tag"] == "plain_text"
        assert element["text"]["content"] == "[命令] 这条消息将用于引导后续回复：「**queued**」"
        assert not first.done()
        assert "question" in bridge.interactions.interaction_cards

        await asyncio.wait_for(bridge.consume([message("later")]), timeout=1)
        assert not first.done()
        assert "question" in bridge.interactions.interaction_cards
        channel.update_card_element_content.assert_awaited_once_with(
            "card_later", "reply_1", "later reply", sequence=1,
        )
        channel.finish_streaming_card.assert_any_await("card_later", sequence=2)
    finally:
        release.set()
        await asyncio.wait_for(first, timeout=1)

    assert [call.args for call in channel.send_card_by_reference.await_args_list] == [
        ("chat", "process_later"), ("chat", "card_later"), ("chat", "process_first"), ("chat", "card_first"),
    ]
    assert [call.kwargs for call in channel.send_card_by_reference.await_args_list] == [
        {}, {"reply_to": "later"}, {}, {"reply_to": "first"},
    ]
    assert [call.args for call in channel.update_card_element_content.await_args_list] == [
        ("card_later", "reply_1", "later reply"), ("card_first", "reply_1", "first reply"),
    ]
    assert [call.kwargs["sequence"] for call in channel.update_card_element_content.await_args_list] == [1, 1]
    assert [call.args for call in channel.finish_streaming_card.await_args_list] == [
        ("card_later",), ("process_later",), ("card_first",), ("process_first",),
    ]
    assert [call.kwargs["sequence"] for call in channel.finish_streaming_card.await_args_list] == [2, 2, 2, 2]
    assert "question" not in bridge.interactions.interaction_cards

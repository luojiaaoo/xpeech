import asyncio
import json
from contextlib import AsyncExitStack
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

import xpeech.subapp.channel.helper as channel_helper
import xpeech.subapp.channel.feishu.bridge as feishu_bridge
import xpeech.subapp.channel.feishu.conversation as feishu_conversation
import xpeech.subapp.channel.feishu.delivery as feishu_delivery
import xpeech.subapp.channel.feishu.inbound.parser as feishu_parser
import xpeech.subapp.channel.feishu.questions as feishu_questions
from xpeech.subapp.channel.feishu.bridge import FeishuBridge
from xpeech.subapp.channel.feishu.cards import (
    FINISH_CARD_CONTENT,
    build_feishu_background_task_card,
    build_feishu_question_card,
)
from xpeech.subapp.channel.feishu.channel import XpeechFeishuChannel
from xpeech.subapp.channel.feishu.config import DEFAULT_SESSION_ID
from xpeech.subapp.channel.feishu.formatting import FeishuEventFormatter
from xpeech.subapp.channel.feishu.inbound import FeishuInbound
from xpeech.subapp.channel.schema import ChatEvent, ChatEventType, FileData, Message, TextData
from xpeech.utils.jwt_auth import VerifyChannelToken, verify_token
from xpeech.utils.question import build_execution_question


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
    channel.on_raw_event = MagicMock()
    channel.block_batch_scope = MagicMock()
    channel.unblock_batch_scope = MagicMock()
    bridge = FeishuBridge("http://backend.test", "cli_test", "secret", channel=channel)
    bridge.inbound.get_user_identity = AsyncMock(return_value=(employee_no, email))
    return bridge


def _remember_question(bridge, message_id, question):
    card = feishu_questions.QuestionCard(message_id, json.dumps(question))
    bridge.questions.question_cards[message_id] = card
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
    assert bridge.channel.config.outbound.retry.max_attempts == 5
    assert bridge.channel.config.security.mode == "compat"


@pytest.mark.asyncio
async def test_p2p_chat_entry_warms_mcp_for_resolved_user(monkeypatch):
    channel = SimpleNamespace()
    bridge = _bridge_with_channel(channel)
    warmup = AsyncMock(return_value=httpx.Response(204, request=httpx.Request("POST", "http://backend.test")))
    monkeypatch.setattr("xpeech.subapp.channel.feishu.bridge.warmup_mcp", warmup)
    event, handler = channel.on_raw_event.call_args.args
    assert event == "im.chat.access_event.bot_p2p_chat_entered_v1"
    await handler({"event": {"operator_id": {"open_id": "ou_alice"}}})
    bridge.inbound.get_user_identity.assert_awaited_once_with("ou_alice")
    identity, url = warmup.await_args.args
    assert (identity.user_id, identity.channel, url) == ("E1001", "feishu", "http://backend.test")


@pytest.mark.asyncio
async def test_sdk_batches_busy_messages_and_card_answer_unblocks_agent(tmp_path, monkeypatch):
    bridge = FeishuBridge("http://backend.test", "cli_test", "secret")
    channel = bridge.channel
    channel._bg_loop = asyncio.get_running_loop()
    bridge.inbound.get_user_identity = AsyncMock(return_value=("E1001", "alice@example.com"))
    channel.download_resource_to_file = AsyncMock(return_value=tmp_path / "report.txt")
    channel.update_card = AsyncMock(return_value=SendResult(success=True, message_id="om_question"))
    question_card = _remember_question(bridge, "om_question", {
        "type": "form", "fields": [{"type": "input", "name": "answer", "label": "回答"}],
    })
    first_started = asyncio.Event()
    answered = asyncio.Event()
    batches = []

    async def consume(messages):
        batches.append(messages)
        if len(batches) == 1:
            first_started.set()
            await answered.wait()

    async def answer(*_args, **_kwargs):
        answered.set()

    bridge.consume = consume
    notify_question = AsyncMock(side_effect=answer)
    monkeypatch.setattr(feishu_questions, "notify_question", notify_question)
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
    for message in messages:
        message.create_time = int(time() * 1000)
    action = SimpleNamespace(
        event=SimpleNamespace(
            context=SimpleNamespace(open_message_id="om_question", open_chat_id="oc_chat"),
            operator=SimpleNamespace(open_id="ou_sender"),
            action=SimpleNamespace(tag="button", value={}, form_value={"answer": "yes"}),
        )
    )
    try:
        await pipeline.push_message(messages[0])
        await asyncio.wait_for(first_started.wait(), timeout=2)
        for message in messages[1:]:
            await pipeline.push_message(message)
        assert len(batches) == 1

        # These go through the real SDK card dispatcher, including its dedup gate.
        await channel._handle_interaction_event(action)
        await channel._handle_interaction_event(action)
        await asyncio.wait_for(answered.wait(), timeout=1)
        await asyncio.wait_for(pipeline.dispose(), timeout=2)
    finally:
        answered.set()
        await pipeline.dispose()

    assert [[message.message_id for message in batch] for batch in batches] == [
        ["om_0"],
        ["om_1", "om_2", "om_3"],
    ]
    assert batches[1][0].content == [TextData(text="second" * 1000)]
    assert batches[1][1].content == [FileData(file=tmp_path / "report.txt")]
    assert batches[1][2].content == [TextData(text="third")]
    notify_question.assert_awaited_once_with(
        "E1001",
        {"answer": "yes"},
        bridge.chat_url,
        "feishu",
        session_id=DEFAULT_SESSION_ID,
    )
    channel.update_card.assert_awaited_once_with(
        "om_question", build_feishu_question_card(question_card.context, disabled=True, answers={"answer": "yes"}),
    )


@pytest.mark.asyncio
async def test_sdk_stop_reaches_backend_while_feishu_chat_is_busy(monkeypatch):
    bridge = FeishuBridge("http://backend.test", "cli_test", "secret")
    channel = bridge.channel
    channel._bg_loop = asyncio.get_running_loop()
    config = channel.config.safety
    pipeline = SafetyPipeline(
        loop=channel._bg_loop,
        on_message=channel._dispatch_inbound_to_user,
        policy=channel.config.policy,
        dedup_config=config.dedup,
        batch_config=config.text_batch,
        media_batch_config=config.media_batch,
        queue_config=config.chat_queue,
    )
    channel._safety = pipeline
    channel._build_dispatcher()
    bridge.inbound.get_user_identity = AsyncMock(return_value=("E1001", None))
    channel.send = AsyncMock(return_value=SendResult(success=True, message_id="om_reply"))
    started, stopped, followup = asyncio.Event(), asyncio.Event(), asyncio.Event()
    batches = []

    async def consume(messages):
        batches.append([message.message_id for message in messages])
        if len(batches) == 1:
            started.set()
            await stopped.wait()
        else:
            followup.set()

    def respond(request):
        assert request.method == "POST"
        assert request.url == "http://backend.test/chat/stop"
        assert request.headers["x-session-id"] == DEFAULT_SESSION_ID
        auth = verify_token(VerifyChannelToken(request.headers["authorization"].removeprefix("Bearer ")))
        assert (auth.channel, auth.user_id) == ("feishu", "E1001")
        assert not request.content
        assert batches == [["om_0"]]
        stopped.set()
        return httpx.Response(200, json={"stopped": True})

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **_kwargs: client)
    bridge.consume = consume
    messages = [
        _inbound_message(TextContent(text=content), message_id=f"om_{index}")
        for index, content in enumerate(("first", "请解释 /stop", "followup", " /stop\n"))
    ]
    for message in messages:
        message.create_time = int(time() * 1000)

    try:
        await pipeline.push_message(messages[0])
        await asyncio.wait_for(started.wait(), timeout=2)
        for message in messages[1:]:
            await pipeline.push_message(message)
        await pipeline.push_message(messages[-1])
        await asyncio.wait_for(followup.wait(), timeout=2)
    finally:
        stopped.set()
        await pipeline.dispose()
        await client.aclose()

    assert batches == [["om_0"], ["om_1", "om_2"]]
    assert channel.send.await_count == 1
    reply = channel.send.await_args.kwargs
    assert reply["opts"] == {"reply_to": "om_3"}
    assert reply["message"]["card"]["body"]["elements"][0]["text"]["content"] == "[命令]\n\n已停止当前会话。"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "payload", "expected"),
    [
        (200, {"stopped": False}, "当前没有正在运行的会话。"),
        (503, {"detail": "unavailable"}, "停止失败，请稍后重试。"),
        (200, {}, "停止失败，请稍后重试。"),
    ],
)
async def test_stop_replies_with_backend_outcome(monkeypatch, status, payload, expected):
    channel = SimpleNamespace(send=AsyncMock(return_value=SendResult(success=True, message_id="om_reply")))
    bridge = _bridge_with_channel(channel)
    bridge.inbound.parse_message = AsyncMock()
    bridge.consume = AsyncMock()
    request = httpx.Request("POST", "http://backend.test/chat/stop")
    monkeypatch.setattr(feishu_bridge, "stop_chat", AsyncMock(
        return_value=httpx.Response(status, request=request, json=payload),
    ))

    await bridge._on_message(_inbound_message(TextContent(text="/stop")))

    bridge.inbound.parse_message.assert_not_awaited()
    bridge.consume.assert_not_awaited()
    channel.block_batch_scope.assert_not_called()
    element = channel.send.await_args.kwargs["message"]["card"]["body"]["elements"][0]
    assert element["text"]["content"] == f"[命令]\n\n{expected}"
    assert element["icon"]["token"] == "command_outlined"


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

    async def open_chat_stream(_user, _sender, content, _metadata, _url, _channel, *, session_id, files):
        forwarded.extend(json.loads(content))
        return SimpleNamespace(
            response=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                request=httpx.Request("POST", "http://backend.test/chat"),
                content="",
            ),
            aclose=AsyncMock(),
        )

    monkeypatch.setattr(channel_helper, "open_chat_stream", open_chat_stream)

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
async def test_on_message_waits_for_consumption_and_releases_busy_scope(cancelled):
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
    cleanup = MagicMock()

    async def parse_message(_source, resources):
        resources.callback(cleanup)
        return message

    bridge.inbound.parse_message = parse_message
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
        channel.block_batch_scope.assert_called_once_with("oc_chat")
        channel.unblock_batch_scope.assert_not_called()
        cleanup.assert_not_called()
        bridge.delivery.session_update_message_id["E1001"] = "om_progress"
        if cancelled:
            task.cancel()
        else:
            release.set()

    assert task.cancelled() is cancelled
    cleanup.assert_called_once_with()
    channel.unblock_batch_scope.assert_called_once_with("oc_chat")
    assert bridge.delivery.session_update_message_id == {}


@pytest.mark.asyncio
async def test_on_message_ignores_unsupported_message(monkeypatch: pytest.MonkeyPatch):
    bridge = _bridge_with_channel(SimpleNamespace())
    warning = MagicMock()
    monkeypatch.setattr(feishu_bridge, "logger", SimpleNamespace(warning=warning))
    inbound_message = _inbound_message(TextContent(text="hello"), chat_type="group")

    await bridge._on_message(inbound_message)

    bridge.channel.unblock_batch_scope.assert_called_once_with("oc_chat")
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
    downloaded_path = tmp_path / "feishu-attachments" / "E1001" / downloaded_name
    download_resource = AsyncMock(return_value=downloaded_path)
    bridge = _bridge_with_channel(SimpleNamespace(download_resource_to_file=download_resource))

    async with AsyncExitStack() as resources:
        message = await bridge.inbound.parse_message(_inbound_message(content), resources)

    expected_kwargs = {
        "resource_type": resource_type,
        "message_id": "om_message",
        "dest_dir": tmp_path / "feishu-attachments" / "E1001",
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
    downloaded_path = tmp_path / "feishu-attachments" / "E1001" / "img_post.png"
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
        dest_dir=tmp_path / "feishu-attachments" / "E1001",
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

    async def open_chat_stream(_user, _sender, content, _metadata, url, _channel, *, session_id, files):
        uploads.append((url, json.loads(content), [(field, name, file.read()) for field, (name, file, _) in files]))
        return SimpleNamespace(
            response=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                request=httpx.Request("POST", url),
                content="",
            ),
            aclose=AsyncMock(),
        )

    monkeypatch.setattr(channel_helper, "open_chat_stream", open_chat_stream)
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
async def test_schedule_text_is_forwarded_to_chat():
    bridge = _bridge_with_channel(SimpleNamespace())
    bridge.consume = AsyncMock()

    await bridge._on_message(_inbound_message(TextContent(text="/schedule")))

    bridge.consume.assert_awaited_once()
    assert bridge.consume.await_args.args[0][0].content == [TextData(text="/schedule")]


@pytest.mark.asyncio
async def test_unknown_card_action_skips_identity_lookup():
    bridge = _bridge_with_channel(SimpleNamespace())
    event = CardActionEvent(
        message_id="om_unknown",
        chat_id="oc_chat",
        operator=EventOperator(open_id="ou_sender"),
        action=CardActionPayload(form_value={"answer": "yes"}),
    )

    await bridge.questions.handle_action(event)

    bridge.inbound.get_user_identity.assert_not_awaited()


@pytest.mark.asyncio
async def test_card_action_uses_typed_form_value(monkeypatch: pytest.MonkeyPatch):
    notify_question = AsyncMock()
    monkeypatch.setattr(feishu_questions, "notify_question", notify_question)
    update_card = AsyncMock(return_value=SendResult(success=True, message_id="om_message"))
    bridge = _bridge_with_channel(SimpleNamespace(update_card=update_card))
    question_card = _remember_question(bridge, "om_message", {
        "type": "form", "fields": [
            {"type": "input", "name": "answer", "label": "回答", "default_value": "initial"},
            {"type": "select", "name": "choice", "label": "单选", "options": [{"label": "A", "value": "a"}]},
            {"type": "multi_select", "name": "tags", "label": "多选", "options": [{"label": "B", "value": "b"}]},
            {"type": "date", "name": "day", "label": "日期"},
            {"type": "datetime", "name": "when", "label": "时间"},
        ],
    })
    answers = {
        "answer": "typed", "choice": "a", "tags": ["b"],
        "day": "2026-11-12 +0800", "when": "2026-11-12 09:30 +0800",
    }
    event = CardActionEvent(
        message_id="om_message",
        chat_id="oc_chat",
        operator=EventOperator(open_id="ou_sender"),
        action=CardActionPayload(form_value=answers),
        raw={"event": {"action": {"form_value": {"answer": "raw"}}}},
    )

    await bridge.questions.handle_action(event)

    notify_question.assert_awaited_once_with(
        "E1001",
        answers,
        "http://backend.test",
        "feishu",
        session_id=DEFAULT_SESSION_ID,
    )
    bridge.inbound.get_user_identity.assert_awaited_once_with("ou_sender")
    update_card.assert_awaited_once_with(
        "om_message", build_feishu_question_card(question_card.context, disabled=True, answers=answers),
    )
    elements = update_card.await_args.args[1]["body"]["elements"][0]["elements"]
    fields = {element["name"]: element for element in elements if "name" in element}
    assert all(field["disabled"] for field in fields.values())
    assert fields["answer"]["default_value"] == "typed"
    assert fields["choice"]["initial_option"] == "a"
    assert fields["tags"]["selected_values"] == ["b"]
    assert fields["day"]["initial_date"] == "2026-11-12"
    assert fields["when"]["initial_datetime"] == "2026-11-12 09:30"
    submit = elements[-1]["columns"][0]["elements"][0]
    assert submit["disabled"] is True
    assert submit["text"]["content"] == "提交"


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["confirm", "cancel"])
async def test_confirmation_button_callback_submits_decision(monkeypatch, decision):
    notify_question = AsyncMock()
    monkeypatch.setattr(feishu_questions, "notify_question", notify_question)
    update_card = AsyncMock(return_value=SendResult(success=True, message_id="om_message"))
    bridge = _bridge_with_channel(SimpleNamespace(update_card=update_card))
    question_card = _remember_question(bridge, "om_message", {"type": "confirm", "description": "继续执行？"})
    event = CardActionEvent(
        message_id="om_message",
        chat_id="oc_chat",
        operator=EventOperator(open_id="ou_sender"),
        action=CardActionPayload(tag="button", value={"decision": decision}),
    )
    await bridge.questions.handle_action(event)
    notify_question.assert_awaited_once_with(
        "E1001", {"decision": decision}, "http://backend.test", "feishu", session_id=DEFAULT_SESSION_ID,
    )
    update_card.assert_awaited_once_with(
        "om_message", build_feishu_question_card(question_card.context, disabled=True),
    )
    card = update_card.await_args.args[1]
    assert card == FINISH_CARD_CONTENT
    await bridge.questions.handle_action(event)
    assert notify_question.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [SendResult(success=False), RuntimeError("Feishu unavailable")])
async def test_card_update_failure_does_not_block_answer_submission(monkeypatch, failure):
    notify = AsyncMock()
    monkeypatch.setattr(feishu_questions, "notify_question", notify)

    async def update(*_args, **_kwargs):
        notify.assert_awaited_once()
        if isinstance(failure, Exception):
            raise failure
        return failure

    update_card = AsyncMock(side_effect=update)
    bridge = _bridge_with_channel(SimpleNamespace(update_card=update_card))
    card = _remember_question(bridge, "om_message", {"type": "confirm"})
    event = CardActionEvent(
        message_id="om_message", chat_id="oc_chat", operator=EventOperator(open_id="ou_sender"),
        action=CardActionPayload(tag="button", value={"decision": "confirm"}),
    )

    await bridge.questions.handle_action(event)
    await bridge.questions.handle_action(event)

    notify.assert_awaited_once_with(
        "E1001", {"decision": "confirm"}, bridge.chat_url, "feishu", session_id=DEFAULT_SESSION_ID,
    )
    assert card.disabled is True
    assert update_card.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmation", [False, True])
@pytest.mark.parametrize("error_type", [RuntimeError, asyncio.CancelledError])
async def test_failed_answer_does_not_disable_card_and_allows_retry(monkeypatch, confirmation, error_type):
    update_card = AsyncMock(return_value=SendResult(success=True))
    bridge = _bridge_with_channel(SimpleNamespace(update_card=update_card))
    question = {"type": "confirm"} if confirmation else {
        "type": "form", "fields": [{"type": "input", "name": "answer", "label": "回答"}],
    }
    card = _remember_question(bridge, "om_message", question)
    answers = {"decision": "confirm"} if confirmation else {"answer": "保留我的回答"}
    error = error_type("submission interrupted")
    notify = AsyncMock(side_effect=[error, None])
    monkeypatch.setattr(feishu_questions, "notify_question", notify)
    event = CardActionEvent(
        message_id="om_message", chat_id="oc_chat", operator=EventOperator(open_id="ou_sender"),
        action=CardActionPayload(form_value=answers),
    )

    with pytest.raises(error_type) as exc:
        await bridge.questions.handle_action(event)
    assert exc.value is error
    assert card.disabled is False
    assert card.submitting is False
    update_card.assert_not_awaited()

    await bridge.questions.handle_action(event)
    await bridge.questions.handle_action(event)
    assert card.disabled is True
    assert notify.await_count == 2
    update_card.assert_awaited_once_with(
        "om_message", build_feishu_question_card(card.context, disabled=True, answers=answers),
    )


@pytest.mark.asyncio
async def test_pending_submission_ignores_duplicate_clicks_without_disabling_card(monkeypatch):
    update_card = AsyncMock(return_value=SendResult(success=True))
    bridge = _bridge_with_channel(SimpleNamespace(update_card=update_card))
    card = _remember_question(bridge, "om_message", {"type": "confirm"})
    started = asyncio.Event()
    release = asyncio.Event()

    async def submit(*_args, **_kwargs):
        update_card.assert_not_awaited()
        started.set()
        await release.wait()

    notify = AsyncMock(side_effect=submit)
    monkeypatch.setattr(feishu_questions, "notify_question", notify)
    event = CardActionEvent(
        message_id="om_message", chat_id="oc_chat", operator=EventOperator(open_id="ou_sender"),
        action=CardActionPayload(tag="button", value={"decision": "confirm"}),
    )
    callback = asyncio.create_task(bridge.questions.handle_action(event))
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        assert card.submitting is True
        assert card.disabled is False
        await asyncio.wait_for(bridge.questions.handle_action(event), timeout=1)
        notify.assert_awaited_once()
        update_card.assert_not_awaited()
    finally:
        release.set()
        await asyncio.wait_for(callback, timeout=1)
    assert card.submitting is False
    assert card.disabled is True
    update_card.assert_awaited_once()


@pytest.mark.parametrize(
    "result",
    [
        SendResult(success=False),
        SendResult(success=True, message_id=None),
    ],
)
@pytest.mark.asyncio
async def test_failed_progress_send_does_not_cache_invalid_message_id(result: SendResult):
    send = AsyncMock(return_value=result)
    bridge = _bridge_with_channel(SimpleNamespace(send=send))

    with pytest.raises(RuntimeError, match="Feishu send progress card"):
        await bridge.delivery.channel_send(
            to="oc_chat",
            message={"card": {}},
            opts=None,
            user_id="feishu_oc_chat",
            sender_name="Alice",
            message_type=ChatEventType.TOOL_CALL,
            iter_content=None,
        )

    assert "feishu_oc_chat" not in bridge.delivery.session_update_message_id


@pytest.mark.asyncio
async def test_successful_progress_send_caches_message_id():
    send = AsyncMock(return_value=SendResult(success=True, message_id="om_progress"))
    bridge = _bridge_with_channel(SimpleNamespace(send=send))

    await bridge.delivery.channel_send(
        to="oc_chat",
        message={"card": {}},
        opts=None,
        user_id="feishu_oc_chat",
        sender_name="Alice",
        message_type=ChatEventType.TOOL_CALL,
        iter_content=None,
    )

    assert bridge.delivery.session_update_message_id == {"feishu_oc_chat": "om_progress"}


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
async def test_streaming_thinking_uses_custom_card():
    async def chunks():
        yield "thinking"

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
    assert "feishu_oc_chat" not in bridge.delivery.session_update_message_id


@pytest.mark.asyncio
@pytest.mark.parametrize("event_type", [ChatEventType.THINKING, ChatEventType.ASSISTANT])
async def test_streaming_cards_escape_split_markup_in_final_flush(event_type):
    tokens = ['**结果**\n[链接](https://example.test)\n<', 'rss>甲 &', 'amp; 乙</rss>']

    async def chunks():
        for token in tokens:
            yield token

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
    assert len(updates) == 1
    assert all("<" not in content and ">" not in content for content in updates)
    assert unescape(updates[-1]) == "".join(tokens)
    assert "**结果**" in updates[-1] and "[链接](https://example.test)" in updates[-1]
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

    async def chat_events(request_messages, chat_url, channel_name, *, session_id):
        requests.append((request_messages, chat_url, channel_name, session_id))
        if False:
            yield

    monkeypatch.setattr(feishu_conversation, "iter_chat_events", chat_events)
    channel = SimpleNamespace(add_reaction=AsyncMock())
    bridge = _bridge_with_channel(channel)

    await bridge.consume(messages)

    assert requests == [
        (messages, "http://backend.test/chat", "feishu", DEFAULT_SESSION_ID)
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
    create_card_instance = AsyncMock(return_value="card_assistant")
    send_card_by_reference = AsyncMock(return_value=SendResult(success=True, message_id="om_stream"))
    update_card_element_content = AsyncMock()
    finish_streaming_card = AsyncMock()
    channel = SimpleNamespace(
        add_reaction=AsyncMock(),
        create_card_instance=create_card_instance,
        send_card_by_reference=send_card_by_reference,
        update_card_element_content=update_card_element_content,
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
    bridge.delivery.session_update_message_id["E1001"] = "om_progress"

    await bridge.consume([message])

    created_card = create_card_instance.await_args.args[0]
    assert created_card["body"]["elements"][0]["icon"] == {
        "tag": "standard_icon",
        "token": "robot_filled",
        "color": "red",
    }
    send_card_by_reference.assert_awaited_once_with(
        "oc_chat",
        "card_assistant",
        reply_to="om_message",
    )
    update_card_element_content.assert_awaited_once_with("card_assistant", "main", "hello world", sequence=1)
    finish_streaming_card.assert_awaited_once_with("card_assistant", sequence=2)
    assert "E1001" not in bridge.delivery.session_update_message_id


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


def test_execution_confirmation_preserves_legacy_card_layout():
    context = build_execution_question("shell", {"command": "echo hello"}, "输出 hello")
    question = json.loads(context)
    assert set(question) == {"type", "title", "description"}
    card = build_feishu_question_card(context)
    assert card["header"]["title"]["content"] == "执行确认：shell"
    assert card["header"]["template"] == "blue"
    description, actions = card["body"]["elements"]
    assert description["text"]["content"] == question["description"]
    assert '"command": "echo hello"' in description["text"]["content"]
    assert "300 秒" in description["text"]["content"]
    buttons = [column["elements"][0] for column in actions["columns"]]
    assert [button["behaviors"][0]["value"] for button in buttons] == [
        {"decision": "confirm"}, {"decision": "cancel"},
    ]
    assert all("disabled" not in button for button in buttons)
    assert build_feishu_question_card(context, disabled=True) == FINISH_CARD_CONTENT

from __future__ import annotations

import json

from lark_channel import DedupConfig, Events, InboundMessage, OutboundConfig, PolicyConfig, RetryConfig, SafetyConfig
from loguru import logger

from ....agent.server.schema import CommandReply, CommandReplyType
from ....utils.helper import stack_ensure_aclosing
from ..helper import BackendUserParams, stop_chat, warmup_mcp
from ..schema import ChatEvent, ChatEventType, Message
from .channel import XpeechFeishuChannel, is_stop_command
from .config import DEFAULT_SESSION_ID
from .conversation import FeishuConversation
from .delivery import FeishuDelivery, ensure_send_success
from .formatting import FeishuEventFormatter
from .inbound import FeishuInbound, UnsupportedFeishuMessageError
from .questions import FeishuQuestions
from .tools import FeishuTools


class FeishuBridge:
    """组装飞书渠道组件，管理 SDK 消息入口和连接生命周期。"""

    def __init__(
        self,
        chat_url: str,
        app_id: str,
        app_secret: str,
        *,
        channel: XpeechFeishuChannel | None = None,
        output_mode: str = "detailed",
    ):
        self.chat_url = chat_url
        self.app_id = app_id
        self.app_secret = app_secret
        self.channel = (
            channel
            if channel is not None
            else XpeechFeishuChannel(
                app_id=self.app_id,
                app_secret=self.app_secret,
                policy=PolicyConfig(
                    dm_policy="open",
                    group_policy="open",
                    require_mention=True,
                ),
                safety=SafetyConfig(dedup=DedupConfig(ttl_seconds=43_200)),
                outbound=OutboundConfig(retry=RetryConfig(max_attempts=5)),
            )
        )
        self.inbound = FeishuInbound(self.channel)
        self.formatter = FeishuEventFormatter()
        self.delivery = FeishuDelivery(self.channel)
        self.tools = FeishuTools(self.channel, self.formatter)
        self.questions = FeishuQuestions(chat_url, self.channel, self.inbound)
        self.conversation = FeishuConversation(
            chat_url,
            self.channel,
            self.delivery,
            self.formatter,
            self.questions,
            self.tools,
            output_mode=output_mode,
        )
        self.channel.on(Events.MESSAGE, self._on_message)
        self.channel.on(Events.CARD_ACTION, self.questions.handle_action)

        self.channel.on_raw_event("im.chat.access_event.bot_p2p_chat_entered_v1", self._on_p2p_chat_entered)

    async def _on_p2p_chat_entered(self, payload: dict) -> None:
        try:
            open_id = payload["event"]["operator_id"]["open_id"]
            user_id, _ = await self.inbound.get_user_identity(open_id)
            response = await warmup_mcp(BackendUserParams(user_id, "feishu"), self.chat_url)
            response.raise_for_status()
        except Exception:
            logger.warning("飞书私聊 MCP 预热失败")

    async def _on_message(self, inbound_message: InboundMessage) -> None:
        if is_stop_command(inbound_message):
            await self._stop(inbound_message)
            return

        scope = inbound_message.chat_id or inbound_message.message_id
        self.channel.block_batch_scope(scope)
        messages: list[Message] = []
        try:
            async with stack_ensure_aclosing() as resources:
                for source in inbound_message.batched_sources or [inbound_message]:
                    try:
                        message = await self.inbound.parse_message(source, resources)
                        if message.content:
                            messages.append(message)
                    except UnsupportedFeishuMessageError as exc:
                        logger.warning("{}; raw_json={}", exc, json.dumps(source.raw, ensure_ascii=False, default=str))
                    except Exception:
                        logger.exception(
                            "Failed to parse Feishu message message_id={}; raw_json={}",
                            source.message_id,
                            json.dumps(source.raw, ensure_ascii=False, default=str),
                        )
                        raise
                if messages:
                    await self.consume(messages)
        finally:
            for message in messages:
                self.delivery.session_update_message_id.pop(message.user_id, None)
            self.channel.unblock_batch_scope(scope)

    async def _stop(self, source: InboundMessage) -> None:
        try:
            user_id, _ = await self.inbound.get_user_identity(source.sender_id)
            response = await stop_chat(
                BackendUserParams(user_id, "feishu"), self.chat_url, session_id=DEFAULT_SESSION_ID,
            )
            response.raise_for_status()
            stopped = response.json().get("stopped")
            if not isinstance(stopped, bool):
                raise TypeError("Backend did not acknowledge the stop request")
            text = "已停止当前会话。" if stopped else "当前没有正在运行的会话。"
        except Exception:  # noqa: BLE001 - 控制指令失败时需要向发送者反馈。
            logger.exception("Failed to stop Feishu chat message_id={}", source.message_id)
            text = "停止失败，请稍后重试。"

        reply = CommandReply(type=CommandReplyType.RAW, content=text)
        message, _ = self.formatter._format_chat_event(
            ChatEvent(event=ChatEventType.COMMAND, context=reply.model_dump_json()),
        )
        result = await self.channel.send(to=source.chat_id, message=message, opts={"reply_to": source.message_id})
        ensure_send_success(result, operation="send stop acknowledgement")

    async def consume(self, messages: list[Message]) -> None:
        await self.conversation.consume(messages)

    async def start(self) -> None:
        try:
            await self.channel.connect()
        finally:
            await self.channel.disconnect()

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable

from lark_channel import SendResult
from loguru import logger

from ..schema import ChatEventType
from .channel import XpeechFeishuChannel
from .config import FEISHU_STREAM_UPDATE_INTERVAL_SECONDS
from .formatting import ensure_markdown


def ensure_send_success(
    result: SendResult,
    *,
    operation: str,
    require_message_id: bool = False,
) -> SendResult:
    if not result.success:
        raise RuntimeError(f"Feishu {operation} failed: {result.error}")
    if require_message_id and not result.message_id:
        raise RuntimeError(f"Feishu {operation} succeeded without a message_id")
    return result


class FeishuStreamingCard:
    """Keep sequence numbers and update timing across several text streams."""

    def __init__(self, channel: XpeechFeishuChannel, card_id: str):
        self.channel = channel
        self.card_id = card_id
        self.sequence = 0
        self.next_update_at = 0.0

    async def next_sequence(self) -> int:
        loop = asyncio.get_running_loop()
        if (delay := self.next_update_at - loop.time()) > 0:
            await asyncio.sleep(delay)
        self.next_update_at = loop.time() + FEISHU_STREAM_UPDATE_INTERVAL_SECONDS
        self.sequence += 1
        return self.sequence

    async def stream(
        self,
        element_id: str,
        iter_content: AsyncIterator[str],
        format_content: Callable[[str], str] = ensure_markdown,
        *,
        first_chunk: str = "",
    ) -> str:
        accumulated = first_chunk
        last_sent = format_content(first_chunk)
        loop = asyncio.get_running_loop()
        if last_sent:
            await self._update_text(element_id, last_sent)
        else:
            self.next_update_at = max(
                self.next_update_at, loop.time() + FEISHU_STREAM_UPDATE_INTERVAL_SECONDS,
            )

        async for token in iter_content:
            accumulated += token
            if not token or loop.time() < self.next_update_at:
                continue
            content = format_content(accumulated)
            if content != last_sent:
                await self._update_text(element_id, content)
                last_sent = content

        content = format_content(accumulated)
        if content != last_sent:
            await self._update_text(element_id, content)
        return accumulated

    async def _update_text(self, element_id: str, content: str) -> None:
        await self.channel.update_card_element_content(
            self.card_id, element_id, content, sequence=await self.next_sequence(),
        )

    async def finish(self) -> None:
        await self.channel.finish_streaming_card(self.card_id, sequence=await self.next_sequence())


class FeishuDelivery:
    """直接发送独立消息和流式卡片。"""

    def __init__(self, channel: XpeechFeishuChannel):
        self.channel = channel

    async def send(
        self,
        to: str,
        message: dict | AsyncIterator[str],
        iter_content: AsyncIterator[str] | None,
        opts: dict | None = None,
    ) -> SendResult:
        if not iter_content:
            return await self.channel.send(to=to, message=message, opts=opts)

        card = FeishuStreamingCard(self.channel, await self.channel.create_card_instance(message["card"]))
        send_result = await self.channel.send_card_by_reference(to, card.card_id, **(opts or {}))
        if not send_result.success:
            raise RuntimeError(send_result.error)
        await card.stream("main", iter_content)
        await card.finish()
        return send_result

    async def channel_send(
        self,
        to: str,
        message: dict | AsyncIterator[str],
        opts: dict | None,
        user_id: str,
        sender_name: str,
        message_type: ChatEventType,
        iter_content: AsyncIterator[str] | None,
    ) -> None:
        logger.info(
            "Feishu message sending user_id={} sender_name={} message_type={}",
            user_id,
            sender_name,
            message_type,
        )
        result = await self.send(
            to=to,
            message=message,
            iter_content=iter_content,
            opts=opts,
        )
        ensure_send_success(result, operation="send message")

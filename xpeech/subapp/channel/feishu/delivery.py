from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from lark_channel import SendResult
from loguru import logger

from ..schema import ChatEventType
from .channel import XpeechFeishuChannel
from .config import FEISHU_STREAM_UPDATE_INTERVAL_SECONDS
from .formatting import close_markdown_fence, ensure_markdown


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
    def __init__(self, channel: XpeechFeishuChannel, card_id: str, send_result: SendResult):
        self.channel = channel
        self.card_id = card_id
        self.send_result = send_result
        self.sequence = 0
        self.content = ""
        self.next_update_at = asyncio.get_running_loop().time() + FEISHU_STREAM_UPDATE_INTERVAL_SECONDS

    async def append(self, iter_content: AsyncIterator[str], *, separator: str = "") -> None:
        loop = asyncio.get_running_loop()
        accumulated = self.content
        prefix = ""
        if separator and accumulated:
            prefix = close_markdown_fence(accumulated)[len(accumulated):] + separator
        async for token in iter_content:
            if token:
                accumulated += prefix + token
                prefix = ""
            if accumulated != self.content and loop.time() >= self.next_update_at:
                await self._update_content(accumulated)

        if accumulated != self.content:
            await asyncio.sleep(max(0, self.next_update_at - loop.time()))
            await self._update_content(accumulated)

    async def _update_content(self, content: str) -> None:
        self.sequence += 1
        await self.channel.update_card_element_content(
            self.card_id, "main", ensure_markdown(content), sequence=self.sequence,
        )
        self.content = content
        self.next_update_at = asyncio.get_running_loop().time() + FEISHU_STREAM_UPDATE_INTERVAL_SECONDS

    async def finish(self) -> None:
        self.sequence += 1
        await self.channel.finish_streaming_card(self.card_id, sequence=self.sequence)


class FeishuDelivery:
    """直接发送独立消息和流式卡片。"""

    def __init__(self, channel: XpeechFeishuChannel):
        self.channel = channel

    async def start_stream(self, to: str, card: dict, opts: dict | None = None) -> FeishuStreamingCard:
        card_id = await self.channel.create_card_instance(card)
        send_result = await self.channel.send_card_by_reference(to, card_id, **(opts or {}))
        if not send_result.success:
            raise RuntimeError(send_result.error)
        return FeishuStreamingCard(self.channel, card_id, send_result)

    async def send(
        self,
        to: str,
        message: dict | AsyncIterator[str],
        iter_content: AsyncIterator[str] | None,
        opts: dict | None = None,
    ) -> SendResult:
        if not iter_content:
            return await self.channel.send(to=to, message=message, opts=opts)

        stream = await self.start_stream(to, message["card"], opts)
        await stream.append(iter_content)
        await stream.finish()
        return stream.send_result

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

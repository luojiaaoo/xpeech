from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable

from lark_channel import SendResult
from lark_channel.channel.outbound.streaming import Throttle, UpdateQueue
from loguru import logger

from ..schema import ChatEventType
from .channel import XpeechFeishuChannel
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


class CardContentUpdates:
    """合并同一张卡的正文更新，收尾时等最后的内容送达。"""

    def __init__(
        self, send: Callable[[str, int], Awaitable[None]], *, initial: str = "",
    ) -> None:
        self._send = send
        self._content = self._sent = initial
        self._sequence = 0
        self._queue = UpdateQueue()
        self._throttle = Throttle(on_fire=self._enqueue)

    def update(self, content: str) -> None:
        if content != self._content:
            delta = len(content) - len(self._content)
            self._content = content
            self._throttle.note(max(1, delta))

    def next_sequence(self) -> int:
        self._sequence += 1
        return self._sequence

    def _enqueue(self) -> None:
        content = self._content
        self._queue.enqueue(lambda: self._send_if_changed(content))

    async def _send_if_changed(self, content: str) -> None:
        if content != self._sent:
            await self._send(content, self.next_sequence())
            self._sent = content

    async def flush(self) -> None:
        self._throttle.flush_now()
        await self._queue.drain()
        # SDK 会记录队列中的发送错误。最终内容仍有差异时重试，失败由调用方处理。
        await self._send_if_changed(self._content)


class FeishuDelivery:
    """发送普通卡片、流式卡片和会话进度卡片。"""

    def __init__(self, channel: XpeechFeishuChannel):
        self.channel = channel
        self.session_update_message_id: dict[str, str] = {}

    async def send(
        self,
        to: str,
        message: dict | AsyncIterator[str],
        iter_content: AsyncIterator[str] | None,
        opts: dict | None = None,
    ) -> SendResult:
        if not iter_content:
            return await self.channel.send(to=to, message=message, opts=opts)

        card_id = await self.channel.create_card_instance(message["card"])
        send_result = await self.channel.send_card_by_reference(
            to,
            card_id,
            **(opts or {}),
        )
        if not send_result.success:
            raise RuntimeError(send_result.error)

        async def send_content(content: str, sequence: int) -> None:
            await self.channel.update_card_element_content(
                card_id, "main", ensure_markdown(content), sequence=sequence,
            )

        updates = CardContentUpdates(send_content)
        accumulated = ""
        try:
            async for token in iter_content:
                accumulated += token
                updates.update(accumulated)
        finally:
            try:
                await updates.flush()
            finally:
                await self.channel.finish_streaming_card(card_id, sequence=updates.next_sequence())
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
        persistence_types = (
            ChatEventType.THINKING,
            ChatEventType.ASSISTANT,
            ChatEventType.ERROR,
            ChatEventType.COMMAND,
            ChatEventType.TOKEN_USAGE,
            ChatEventType.QUESTION,
        )
        logger.info(
            "Feishu message sending user_id={} sender_name={} message_type={}",
            user_id,
            sender_name,
            message_type,
        )
        if message_type in persistence_types:
            result = await self.send(
                to=to,
                message=message,
                iter_content=iter_content,
                opts=opts,
            )
            ensure_send_success(result, operation="send message")
            self.session_update_message_id.pop(user_id, None)
            return

        message_id = self.session_update_message_id.get(user_id)
        if message_id is None:
            send_result = await self.send(
                to=to,
                message=message,
                iter_content=iter_content,
                opts=opts,
            )
            ensure_send_success(
                send_result,
                operation="send progress card",
                require_message_id=True,
            )
            self.session_update_message_id[user_id] = send_result.message_id
            return

        if isinstance(message, AsyncIterator):
            raise TypeError("Cannot update progress card with streaming message")
        await asyncio.sleep(0.25)
        result = await self.channel.update_card(message_id, message["card"])
        ensure_send_success(result, operation="update progress card")

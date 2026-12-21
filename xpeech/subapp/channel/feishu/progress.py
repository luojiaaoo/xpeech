"""Per-request Feishu thinking and tool progress presentation."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Literal

from ..schema import ChatEvent, ChatEventType
from .delivery import FeishuDelivery
from .formatting import FeishuEventFormatter
from .tools import FeishuBriefTools, FeishuTools, ToolProgress


class FeishuProgress:
    def __init__(
        self,
        tools: FeishuTools,
        delivery: FeishuDelivery,
        formatter: FeishuEventFormatter,
        *,
        mode: Literal["detailed", "brief"] = "detailed",
    ) -> None:
        if mode not in {"detailed", "brief"}:
            raise ValueError("Invalid Feishu progress mode")
        self.tools = tools
        self.delivery = delivery
        self.formatter = formatter
        self.mode = mode
        self.progress = ToolProgress()
        self.brief_tools = FeishuBriefTools(tools.channel, formatter)

    async def send_thinking(self, to: str, event: ChatEvent, user_id: str, sender_name: str) -> None:
        if self.mode == "brief":
            # The iterator reads the shared backend stream through thinking_end.
            if isinstance(event.context, AsyncIterator):
                async for _ in event.context:
                    pass
            return
        formatted = self.formatter._format_chat_event(event)
        if formatted:
            message, content = formatted
            await self.delivery.channel_send(
                to=to, message=message, opts=None, user_id=user_id,
                sender_name=sender_name, message_type=event.event, iter_content=content,
            )

    async def send_tool(self, to: str, event: ChatEvent) -> None:
        if self.mode == "detailed":
            if event.event == ChatEventType.TOOL_CALL:
                await self.tools.finish_tool_progress(self.progress)
                self.progress = ToolProgress()
            await self.tools.send_tool_progress(to, event, self.progress)
            return
        await self.brief_tools.send_tool_progress(to, event)

    async def before_assistant_reply(self) -> None:
        if self.mode == "brief":
            await self.brief_tools.finish_tool_progress()

    async def finish(self) -> None:
        if self.mode == "detailed":
            await self.tools.finish_tool_progress(self.progress)
        else:
            await self.brief_tools.finish_tool_progress()

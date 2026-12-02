from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from html import escape
from typing import Any

from loguru import logger

from ..schema import ChatEvent, ChatEventType
from .channel import XpeechFeishuChannel
from .config import FEISHU_STREAM_UPDATE_INTERVAL_SECONDS
from .delivery import ensure_send_success
from .formatting import OUTPUT_EVENT_TYPES, FeishuEventFormatter, collapsible_header, plain_text


@dataclass
class ToolCardProgress:
    title: str
    card_id: str | None = None
    sequence: int = 0
    header: dict[str, Any] = field(default_factory=dict)
    success: bool | None = None


@dataclass
class ToolProgress:
    cards: dict[str, ToolCardProgress] = field(default_factory=dict)


class FeishuTools:
    """按工具调用 ID 管理进度、结果和流式卡片序号。"""

    def __init__(self, channel: XpeechFeishuChannel, formatter: FeishuEventFormatter):
        self.channel = channel
        self.formatter = formatter

    async def send_tool_progress(self, to: str, event: ChatEvent, progress: ToolProgress) -> None:
        """每个工具调用使用独立卡片，按调用 ID 更新结果和标题。"""
        if ChatEventType.TOOL_CALL not in OUTPUT_EVENT_TYPES:
            return
        payload = json.loads(event.context)
        if event.event == ChatEventType.TOOL_CALL:
            for entry in payload:
                call_id = entry["tool_call_id"]
                if call_id not in progress.cards:
                    await self._create_tool_progress(to, entry, progress)
            return

        call_id = payload["tool_call_id"]
        state = progress.cards.get(call_id)
        if state is None:
            return

        success = payload.get("success")
        text = self.formatter._format_tool_result(payload["result"])
        message, _ = self.formatter._format_chat_event(
            ChatEvent(event=ChatEventType.TOOL_CALL, context=text),
            title=state.title,
        )
        panel = message["card"]["body"]["elements"][0]
        await asyncio.sleep(FEISHU_STREAM_UPDATE_INTERVAL_SECONDS)
        state.sequence += 1
        await self.channel.update_card_element_content(
            state.card_id,
            "main",
            panel["elements"][0]["content"],
            sequence=state.sequence,
        )
        if isinstance(success, bool) and success != state.success:
            state.sequence += 1
            await self.channel.patch_card_element(
                state.card_id,
                "panel",
                {"header": self._tool_progress_header(state.header, success)},
                sequence=state.sequence,
            )
            state.success = success

    async def _create_tool_progress(
        self,
        to: str,
        call: dict[str, Any],
        progress: ToolProgress,
    ) -> None:
        state = ToolCardProgress(title=self.formatter._format_tool_title(call))
        progress.cards[call["tool_call_id"]] = state
        message, _ = self.formatter._format_chat_event(
            ChatEvent(event=ChatEventType.TOOL_CALL, context="执行中…"),
            title=state.title,
        )
        card = message["card"]
        panel = card["body"]["elements"][0]
        state.header = panel["header"]
        state.card_id = await self.channel.create_card_instance(card)
        send_result = await self.channel.send_card_by_reference(to, state.card_id)
        ensure_send_success(send_result, operation="send tool card")

    @staticmethod
    def _tool_progress_header(header: dict[str, Any], success: bool) -> dict[str, Any]:
        color = "green" if success else "red"
        result = dict(header)
        for name in ("title", "expanded_title"):
            if name in header:
                title = escape(header[name]["content"], quote=False)
                result[name] = {"tag": "markdown", "content": f'<font color="{color}">{title}</font>'}
        return result

    async def finish_tool_progress(self, progress: ToolProgress) -> None:
        """结束当前轮每张工具卡片的流式更新。"""
        for state in progress.cards.values():
            if state.card_id is not None:
                state.sequence += 1
                try:
                    await self.channel.finish_streaming_card(state.card_id, sequence=state.sequence)
                except Exception:  # noqa: BLE001 - 继续关闭其余工具卡片。
                    logger.exception("Failed to finish Feishu tool card card_id={}", state.card_id)


BRIEF_TOOL_LIST_MAX_CHARS = 3000


class FeishuBriefTools:
    """Maintain the single brief tool card for one request."""

    def __init__(self, channel: XpeechFeishuChannel):
        self.channel = channel
        self.card_id: str | None = None
        self.sequence = 0
        self.text = ""
        self.truncated = False
        self.pending: set[str] = set()
        self.in_progress = False

    async def send_tool_progress(self, to: str, event: ChatEvent) -> None:
        if event.event == ChatEventType.TOOL_CALL_RESULT:
            self.pending.discard(json.loads(event.context)["tool_call_id"])
            if self.card_id is not None and self.in_progress and not self.pending:
                await self._set_in_progress(False)
            return

        calls = json.loads(event.context)
        self.pending.update(call["tool_call_id"] for call in calls)
        new_text = self.text
        if not self.truncated:
            for call in calls:
                arguments = call["arguments"]
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
                arguments = arguments.replace("\r", "\\r").replace("\n", "\\n")
                name = str(call["name"]).replace("\r", "\\r").replace("\n", "\\n")
                line = f"{name} {arguments}"
                candidate = f"{new_text}\n{line}" if new_text else line
                if len(candidate) > BRIEF_TOOL_LIST_MAX_CHARS:
                    prefix = candidate[:BRIEF_TOOL_LIST_MAX_CHARS - 1]
                    new_text = prefix.removesuffix("\n") + "…"
                    self.truncated = True
                    break
                new_text = candidate
        changed = new_text != self.text
        self.text = new_text
        if not self.text:
            return
        if self.card_id is None:
            card = {
                "schema": "2.0",
                "config": {"streaming_mode": True, "summary": {"content": ""}},
                "body": {"elements": [{
                    "tag": "collapsible_panel", "element_id": "panel", "expanded": False,
                    "header": collapsible_header("调用工具中..."),
                    "elements": [{"tag": "div", "element_id": "main", "text": plain_text(self.text)}],
                }]},
            }
            self.card_id = await self.channel.create_card_instance(card)
            result = await self.channel.send_card_by_reference(to, self.card_id)
            ensure_send_success(result, operation="send brief tool card")
            self.in_progress = True
        else:
            if not self.in_progress and self.pending:
                await self._set_in_progress(True)
            if changed:
                await asyncio.sleep(FEISHU_STREAM_UPDATE_INTERVAL_SECONDS)
                self.sequence += 1
                await self.channel.patch_card_element(
                    self.card_id, "main", {"text": plain_text(self.text)}, sequence=self.sequence,
                )

    async def _set_in_progress(self, in_progress: bool) -> None:
        await asyncio.sleep(FEISHU_STREAM_UPDATE_INTERVAL_SECONDS)
        self.sequence += 1
        title = "调用工具中..." if in_progress else "完成工具调用"
        await self.channel.patch_card_element(
            self.card_id, "panel", {"header": collapsible_header(title)}, sequence=self.sequence,
        )
        self.in_progress = in_progress

    async def finish_tool_progress(self) -> None:
        if self.card_id is not None:
            self.sequence += 1
            try:
                await self.channel.finish_streaming_card(self.card_id, sequence=self.sequence)
            except Exception:  # noqa: BLE001 - best effort cleanup
                logger.exception("Failed to finish Feishu tool card card_id={}", self.card_id)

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


def _background_status(payload: dict[str, Any]) -> str:
    if not payload.get("background_task_id"):
        return ""
    return "仍在后台执行" if payload["name"] == "wait_tool" else "已转入后台执行"


@dataclass
class ToolCardProgress:
    title: str
    card_id: str | None = None
    sequence: int = 0
    header: dict[str, Any] = field(default_factory=dict)
    result_header: dict[str, Any] | None = None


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

        header = self._tool_progress_header(state.header, payload["success"], _background_status(payload))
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
        if header != state.result_header:
            state.sequence += 1
            await self.channel.patch_card_element(
                state.card_id,
                "panel",
                {"header": header},
                sequence=state.sequence,
            )
            state.result_header = header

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
    def _tool_progress_header(header: dict[str, Any], success: bool, background: str) -> dict[str, Any]:
        color = "blue" if background else "green" if success else "red"
        result = dict(header)
        for name in ("title", "expanded_title"):
            if name in header:
                title = header[name]["content"]
                if background:
                    arrow, _, label = title.partition(" ")
                    title = f"{arrow} {background} · {label}"
                title = escape(title, quote=False)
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
    """Append all tool calls for the request to one collapsible card."""

    def __init__(self, channel: XpeechFeishuChannel, formatter: FeishuEventFormatter):
        self.channel = channel
        self.formatter = formatter
        self.card_id: str | None = None
        self.sequence = 0
        self.text = ""
        self.truncated = False
        self.pending: dict[str, int | None] = {}
        self.batch_number = 0
        self.batch_total = 0
        self.batch_failed = 0
        self.batch_background = 0
        self.last_title = ""
        self.next_update_at = 0.0

    async def send_tool_progress(self, to: str, event: ChatEvent) -> None:
        if event.event == ChatEventType.TOOL_CALL_RESULT:
            payload = json.loads(event.context)
            call_id = payload["tool_call_id"]
            if call_id not in self.pending:
                return
            index = self.pending.pop(call_id)
            if status := _background_status(payload):
                self.batch_background += 1
                lines = self.text.split("\n")
                if index is not None and index < len(lines):
                    lines[index] = f"【{status}】{lines[index]}"
                    self.text = self._truncate("\n".join(lines))
                    await self._update_text()
            elif not payload["success"]:
                self.batch_failed += 1
            await self._update_title()
            return

        calls = json.loads(event.context)
        if not calls:
            return
        if not self.pending:
            self.batch_number += 1
            self.batch_total = 0
            self.batch_failed = 0
            self.batch_background = 0
        new_text = self.text
        next_line = len(self.text.split("\n")) if self.text else 0
        for call in calls:
            call_id = call["tool_call_id"]
            if call_id in self.pending:
                continue
            self.pending[call_id] = None if self.truncated else next_line
            self.batch_total += 1
            if not self.truncated:
                line = self.formatter._format_tool_title(call, single_line=True)
                new_text = self._truncate(f"{new_text}\n{line}" if new_text else line)
                next_line += 1
        changed = new_text != self.text
        self.text = new_text
        if not self.text:
            return
        if self.card_id is None:
            title = self._title()
            card = {
                "schema": "2.0",
                "config": {"streaming_mode": True, "summary": {"content": ""}},
                "body": {"elements": [{
                    "tag": "collapsible_panel", "element_id": "panel", "expanded": False,
                    "header": collapsible_header(title),
                    "elements": [{"tag": "div", "element_id": "main", "text": plain_text(self.text)}],
                }]},
            }
            self.card_id = await self.channel.create_card_instance(card)
            result = await self.channel.send_card_by_reference(to, self.card_id)
            ensure_send_success(result, operation="send brief tool card")
            self.last_title = title
            self.next_update_at = asyncio.get_running_loop().time() + FEISHU_STREAM_UPDATE_INTERVAL_SECONDS
            return
        if changed:
            await self._update_text()
        await self._update_title()

    def _truncate(self, text: str) -> str:
        if len(text) <= BRIEF_TOOL_LIST_MAX_CHARS:
            return text
        self.truncated = True
        return text[:BRIEF_TOOL_LIST_MAX_CHARS - 1].removesuffix("\n") + "…"

    async def _update_text(self) -> None:
        await self._patch_card("main", {"text": plain_text(self.text)})

    def _title(self, *, finished: bool = False) -> str:
        received = self.batch_total - len(self.pending)
        if not self.pending:
            status = "结果已收齐"
        elif finished:
            status = "本轮已结束"
        else:
            status = "调用工具中"
        title = f"第 {self.batch_number} 批 · {status}（{received}/{self.batch_total} 已返回）"
        if self.batch_failed:
            title += f" · {self.batch_failed} 项失败"
        if self.batch_background:
            title += f" · {self.batch_background} 项后台执行"
        return title

    async def _update_title(self, *, finished: bool = False) -> None:
        title = self._title(finished=finished)
        if title == self.last_title:
            return
        try:
            await self._patch_card("panel", {"header": collapsible_header(title)})
        except Exception:  # noqa: BLE001 - 标题更新失败不应中断事件投递。
            logger.exception("Failed to update Feishu tool card title card_id={}", self.card_id)
        else:
            self.last_title = title

    async def _patch_card(self, element_id: str, patch: dict[str, Any]) -> None:
        loop = asyncio.get_running_loop()
        remaining = self.next_update_at - loop.time()
        if remaining > 0:
            await asyncio.sleep(remaining)
        self.sequence += 1
        self.next_update_at = loop.time() + FEISHU_STREAM_UPDATE_INTERVAL_SECONDS
        await self.channel.patch_card_element(self.card_id, element_id, patch, sequence=self.sequence)

    async def finish_tool_progress(self) -> None:
        card_id = self.card_id
        if card_id is None:
            return

        await self._update_title(finished=True)
        self.sequence += 1
        try:
            await self.channel.finish_streaming_card(card_id, sequence=self.sequence)
        except Exception:  # noqa: BLE001 - 卡片清理失败不应中断正文发送。
            logger.exception("Failed to finish Feishu tool card card_id={}", card_id)
        finally:
            self.card_id = None
            self.sequence = 0
            self.text = ""
            self.truncated = False
            self.pending.clear()
            self.batch_number = 0
            self.last_title = ""
            self.next_update_at = 0.0

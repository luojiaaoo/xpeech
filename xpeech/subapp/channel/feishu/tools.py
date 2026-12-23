from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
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
BRIEF_PREVIEW_CHARS = 160
BRIEF_MAX_LINES = 60


class FeishuBriefTools:
    """一轮共用一张工具卡，正文先显示摘要，只有最后一段另发回复。"""

    def __init__(self, channel: XpeechFeishuChannel, formatter: FeishuEventFormatter):
        self.channel = channel
        self.formatter = formatter
        self.card_id: str | None = None
        self.sequence = 0
        self.next_update = 0.0
        self.lines: list[str] = []
        self.pending: dict[str, tuple[int, str]] = {}
        self.last_sent = ""
        self.last_reply: tuple[int, str] | None = None

    async def send_tool_progress(self, to: str, event: ChatEvent) -> None:
        payload = json.loads(event.context)
        if event.event == ChatEventType.TOOL_CALL_RESULT:
            pending = self.pending.pop(payload["tool_call_id"], None)
            if pending is None:
                return
            index, title = pending
            status = _background_status(payload) or ("成功" if payload["success"] else "失败")
            self.lines[index] = f"• 工具 · {status} · {title}"
        else:
            for call in payload:
                call_id = call["tool_call_id"]
                if call_id in self.pending:
                    continue
                self.last_reply = None  # 后续还有工具调用，上一段正文只留在时间线。
                title = self.formatter._format_tool_title(call, single_line=True)
                self.pending[call_id] = (len(self.lines), title)
                self.lines.append(f"• 工具 · 执行中 · {title}")
        if self.lines:
            await self._publish(to)

    async def send_reply(self, to: str, content: str | AsyncIterator[str]) -> None:
        reply = await self._send_preview(to, content, thinking=False)
        if reply:
            self.last_reply = (len(self.lines) - 1, reply)

    async def send_thinking(self, to: str, content: str | AsyncIterator[str]) -> None:
        await self._send_preview(to, content, thinking=True)

    async def _send_preview(self, to: str, content: str | AsyncIterator[str], *, thinking: bool) -> str:
        label = "思考" if thinking else "回复"
        text = ""
        if isinstance(content, str):
            if not content.strip():
                return ""
            text = content
            self.lines.append("")
        else:
            loop = asyncio.get_running_loop()
            async for chunk in content:
                if thinking:
                    # 思考只需预览，达到上限后继续消费共享事件流直到 thinking_end。
                    if len(text) >= BRIEF_PREVIEW_CHARS:
                        continue
                    chunk = re.sub(r"\s+", " ", chunk)
                    if not text or text.endswith(" "):
                        chunk = chunk.lstrip()
                    chunk = chunk[:BRIEF_PREVIEW_CHARS - len(text)]
                if not chunk:
                    continue
                if not text:
                    self.lines.append("")
                text += chunk
                if loop.time() >= self.next_update and len(self.lines[-1]) < BRIEF_PREVIEW_CHARS:
                    self.lines[-1] = self._preview_line(label, text)
                    await self._publish(to)
            if not text:
                return ""
        self.lines[-1] = self._preview_line(label, text)
        await self._publish(to)
        return text

    def _preview_line(self, label: str, text: str) -> str:
        return self.formatter._truncate(f"• {label} · " + " ".join(text.split()), BRIEF_PREVIEW_CHARS)

    async def send_final_reply(self, to: str) -> None:
        if self.last_reply is None or self.pending:
            return
        index, reply = self.last_reply
        message = self.formatter.format_final_reply(reply)
        result = await self.channel.send(to=to, message=message)
        ensure_send_success(result, operation="send final reply")
        self.lines.pop(index)
        self.last_reply = None

    def _summary(self) -> str:
        # 优先缩短各行，极长时间线保留近期记录，并标出省略条数。
        lines = self.lines[-BRIEF_MAX_LINES:]
        if not lines:
            return "回复已单独发送"
        omitted = len(self.lines) - len(lines)
        prefix = f"（已省略更早的 {omitted} 条记录）\n" if omitted else ""
        limit = (BRIEF_TOOL_LIST_MAX_CHARS - len(prefix)) // len(lines) - 1
        return prefix + "\n".join(self.formatter._truncate(line, limit) for line in lines)

    @staticmethod
    def _body(text: str) -> dict[str, Any]:
        return {"text": {**plain_text(text), "text_size": "notation"}}

    async def _publish(self, to: str) -> None:
        text = self._summary()
        if text == self.last_sent:
            return
        if self.card_id is None:
            card = {
                "schema": "2.0",
                "config": {"streaming_mode": True, "summary": {"content": ""}},
                "body": {"elements": [{
                    "tag": "collapsible_panel", "element_id": "panel", "expanded": False,
                    "header": collapsible_header("工作中…"),
                    "elements": [{"tag": "div", "element_id": "main", **self._body(text)}],
                }]},
            }
            self.card_id = await self.channel.create_card_instance(card)
            result = await self.channel.send_card_by_reference(to, self.card_id)
            ensure_send_success(result, operation="send brief tool card")
            self.next_update = asyncio.get_running_loop().time() + FEISHU_STREAM_UPDATE_INTERVAL_SECONDS
        else:
            await self._patch("main", self._body(text))
        self.last_sent = text

    async def _patch(self, element_id: str, changes: dict[str, Any]) -> None:
        if (delay := self.next_update - asyncio.get_running_loop().time()) > 0:
            await asyncio.sleep(delay)
        self.sequence += 1
        await self.channel.patch_card_element(self.card_id, element_id, changes, sequence=self.sequence)
        self.next_update = asyncio.get_running_loop().time() + FEISHU_STREAM_UPDATE_INTERVAL_SECONDS

    async def finish_tool_progress(self, *, completed: bool) -> None:
        if self.card_id is None:
            return
        for index, title in self.pending.values():
            self.lines[index] = f"• 工具 · 已中断 · {title}"
        text = self._summary()
        if text != self.last_sent:
            try:
                await self._patch("main", self._body(text))
            except Exception:  # noqa: BLE001 - 仍需更新折叠标题。
                logger.exception("Failed to finalize Feishu brief text card_id={}", self.card_id)
        status = "已完成" if completed and not self.pending else "已中断"
        try:
            await self._patch("panel", {"header": collapsible_header(status)})
        except Exception:  # noqa: BLE001 - 状态更新失败仍需关闭流式卡片。
            logger.exception("Failed to complete Feishu brief card card_id={}", self.card_id)
        self.sequence += 1
        try:
            await self.channel.finish_streaming_card(self.card_id, sequence=self.sequence)
        except Exception:  # noqa: BLE001
            logger.exception("Failed to finish Feishu brief card card_id={}", self.card_id)

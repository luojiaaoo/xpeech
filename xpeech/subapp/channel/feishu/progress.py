"""Render a turn as a folded process card and a reusable reply card."""

from __future__ import annotations

import json
from bisect import bisect_right
from collections.abc import AsyncIterator
from dataclasses import dataclass
from html import unescape

from loguru import logger

from ....config.settings import FeishuOutputMode
from ..schema import ChatEvent, ChatEventType
from .channel import XpeechFeishuChannel
from .delivery import FeishuStreamingCard, ensure_send_success
from .formatting import FeishuEventFormatter, _markdown_parts, collapsible_header, ensure_markdown, plain_text

# Reserve space for the surrounding card and for replacing a streaming reply element.
_CARD_BYTES = 28_000
_MAX_ROWS = 45
_ARCHIVE_BYTES = 6_000


def _json_size(value: str | dict | list) -> int:
    return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))


def _preview(content: str, budget: int, *, markdown: bool = False, suffix: str = "…") -> str:
    """Fit escaped text into a JSON byte budget without splitting entities or code fences."""
    if _json_size(content) <= budget:
        return content
    end = bisect_right(
        range(1, min(len(content), budget) + 1),
        budget - _json_size(suffix) - (8 if markdown else 0),
        key=lambda end: _json_size(content[:end]),
    )
    if not markdown:
        return content[:end] + suffix
    parts = list(_markdown_parts(content[:end], close_unfinished=True))
    if parts and not parts[-1][1]:
        for entity in ("&amp;", "&lt;", "&gt;"):
            start = content.rfind("&", max(0, end - len(entity) + 1), end)
            if start >= 0 and content.startswith(entity, start):
                return content[:start] + suffix
    if parts and parts[-1][1] and not suffix.startswith("\n"):
        suffix = "\n" + suffix
    text = "".join(part for part, _ in parts) + suffix
    if _json_size(text) > budget:  # An unusually long closing fence did not fit.
        return "".join(part for part, _ in parts[:-1]) + suffix
    return text


def _reply_text(content: str) -> str:
    return _preview(
        ensure_markdown(content[:_CARD_BYTES + 1]), _CARD_BYTES, markdown=True, suffix="\n\n…（正文过长，已截断）",
    )


def _archive_text(content: str) -> str:
    text = ensure_markdown(content[:_ARCHIVE_BYTES + 1], close_unfinished=True)
    return _preview(text, _ARCHIVE_BYTES, markdown=True)


async def _chunks(context: str | AsyncIterator[str]) -> AsyncIterator[str]:
    if isinstance(context, str):
        if context:
            yield context
    else:
        async for chunk in context:
            if chunk:
                yield chunk


@dataclass
class ProcessEntry:
    label: str
    content: str
    tool: bool = False
    result: str | None = None
    color: str = "grey"

    def row(self, budget: int) -> dict:
        if not self.tool:
            text = f"**{self.label}**\n\n{self.content}"
            return _markdown_row(_preview(text, budget - _json_size(_markdown_row("")), markdown=True))

        title = f"{self.label} · {self.content}"
        if self.result is None:
            row = {"tag": "div", "text": {**plain_text(""), "lines": 1, "text_size": "notation"}}
            row["text"]["content"] = _preview(f"• {title}", budget - _json_size(row))
            return row

        row = {
            "tag": "collapsible_panel",
            "expanded": False,
            "header": {
                "title": {**plain_text(""), "lines": 1},
                "icon": {"tag": "standard_icon", "token": "down-small-ccm_outlined", "color": self.color},
            },
            "elements": [_markdown_row("")],
        }
        available = budget - _json_size(row)
        title = _preview(title, available // 2)
        row["header"]["title"]["content"] = title
        row["elements"][0]["content"] = _preview(self.result, available - _json_size(title), markdown=True)
        return row


def _markdown_row(content: str) -> dict:
    return {"tag": "markdown", "text_size": "notation", "content": content}


def _compact_history(entries: list[ProcessEntry]) -> dict:
    """Group older steps in one plain-text component, keeping the newest lines if space runs out."""
    lines = []
    remaining = _ARCHIVE_BYTES
    for entry in reversed(entries):
        content = entry.content if entry.tool else unescape(entry.content)
        content = " ".join(content.splitlines())
        line = _preview(f"• {entry.label} · {content}", 160)
        remaining -= _json_size(line)
        if remaining < 0:
            lines.append(f"…（已省略更早的 {len(entries) - len(lines)} 条记录）")
            break
        lines.append(line)
    return {"tag": "div", "text": {**plain_text("\n".join(reversed(lines))), "text_size": "notation"}}


class FeishuProgress:
    def __init__(
        self,
        channel: XpeechFeishuChannel,
        formatter: FeishuEventFormatter,
        chat_id: str,
        reply_to: str,
        *,
        mode: FeishuOutputMode,
    ) -> None:
        self.channel = channel
        self.formatter = formatter
        self.chat_id = chat_id
        self.reply_to = reply_to
        self.mode = mode
        self.process_card: FeishuStreamingCard | None = None
        self.process_rows: list[dict] = []
        self.reply_card: FeishuStreamingCard | None = None
        self.entries: list[ProcessEntry] = []
        self.tool_entries: dict[str, ProcessEntry] = {}
        self.pending: set[str] = set()
        self.reply_number = 0
        self.reply_position = 0
        self.latest_reply = ""

    async def send_thinking(self, event: ChatEvent) -> None:
        if self.mode == FeishuOutputMode.BRIEF:
            # The thinking iterator advances the shared backend stream to thinking_end.
            async for _ in _chunks(event.context):
                pass
            return
        await self._publish_process()
        content = "".join([chunk async for chunk in _chunks(event.context)])
        if content:
            self.entries.append(ProcessEntry("思考", _archive_text(content)))
            await self._publish_process()

    async def send_tool(self, event: ChatEvent) -> None:
        payload = json.loads(event.context)
        if event.event == ChatEventType.TOOL_CALL:
            for call in payload:
                call_id = call["tool_call_id"]
                if call_id in self.pending:
                    continue
                title = self.formatter._format_tool_title(call, single_line=True)
                entry = ProcessEntry("工具 · 执行中", title, tool=True)
                self.entries.append(entry)
                self.tool_entries[call_id] = entry
                self.pending.add(call_id)
        else:
            call_id = payload["tool_call_id"]
            entry = self.tool_entries.get(call_id)
            if entry is None:
                return
            success = payload["success"]
            background = payload.get("background_task_id")
            if background:
                status = "仍在后台执行" if payload["name"] == "wait_tool" else "已转入后台执行"
            else:
                status = "成功" if success else "失败"
            entry.label = f"工具 · {status}"
            if self.mode == FeishuOutputMode.DETAILED:
                result = self.formatter._format_tool_result(payload["result"])
                entry.result = ensure_markdown(result or "（无输出）")
                entry.color = "blue" if background else "green" if success else "red"
            self.pending.discard(call_id)

        if self.entries:
            await self._publish_process()

    async def send_assistant(self, event: ChatEvent) -> None:
        # Wait for actual content before moving the previous reply into the process card.
        chunks = _chunks(event.context)
        first = await anext(chunks, None)
        if first is None:
            return

        previous_id = f"reply_{self.reply_number}"
        self.reply_number += 1
        element_id = f"reply_{self.reply_number}"
        message, _ = self.formatter._format_chat_event(event)
        card = message["card"]
        [element] = card["body"]["elements"]
        element.update(element_id=element_id, content="")

        if self.reply_card is None:
            await self._publish_process()
            self.reply_card = await self._open_card(card, reply_to=self.reply_to)
        else:
            # The reply began before the thinking and tools that followed it.
            self.entries.insert(
                self.reply_position,
                ProcessEntry("中间回复", _archive_text(self.latest_reply)),
            )
            await self._publish_process()
            await self.channel.replace_card_element(
                self.reply_card.card_id, previous_id, element, sequence=await self.reply_card.next_sequence(),
            )
        self.reply_position = len(self.entries)
        self.latest_reply = await self.reply_card.stream(element_id, chunks, _reply_text, first_chunk=first)

    async def _open_card(self, card: dict, **opts: str) -> FeishuStreamingCard:
        card_id = await self.channel.create_card_instance(card)
        result = await self.channel.send_card_by_reference(self.chat_id, card_id, **opts)
        ensure_send_success(result, operation="send turn card")
        return FeishuStreamingCard(self.channel, card_id)

    def _process_rows(self) -> list[dict]:
        if not self.entries:
            return [_markdown_row("暂无过程记录")]
        rows = []
        entries = self.entries
        if len(entries) > _MAX_ROWS:
            split = len(entries) - (_MAX_ROWS - 1)
            rows.append(_compact_history(entries[:split]))
            entries = entries[split:]
        # Include component metadata and JSON separators in each step's share.
        budget = (_CARD_BYTES - _json_size(rows)) // len(entries) - 2
        rows.extend(entry.row(budget) for entry in entries)
        return rows

    async def _publish_process(self) -> None:
        rows = self._process_rows()
        if self.process_card is None:
            self.process_card = await self._open_card({
                "schema": "2.0",
                "config": {"streaming_mode": True, "summary": {"content": ""}},
                "body": {"elements": [{
                    "tag": "collapsible_panel", "element_id": "process", "expanded": False,
                    "vertical_spacing": "4px",
                    "header": collapsible_header("工作中…"),
                    "elements": rows,
                }]},
            })
        elif rows != self.process_rows:
            await self.channel.patch_card_element(
                self.process_card.card_id, "process", {"elements": rows},
                sequence=await self.process_card.next_sequence(),
            )
        self.process_rows = rows

    async def finish(self, *, completed: bool) -> None:
        if self.process_card is not None:
            try:
                if self.pending:
                    for call_id in self.pending:
                        self.tool_entries[call_id].label = "工具 · 已中断"
                    await self._publish_process()
                await self.channel.patch_card_element(
                    self.process_card.card_id, "process",
                    {"header": collapsible_header("已完成" if completed and not self.pending else "已中断")},
                    sequence=await self.process_card.next_sequence(),
                )
            except Exception:  # noqa: BLE001 - A failed process update must still close both cards.
                logger.exception("Failed to finalize Feishu process card card_id={}", self.process_card.card_id)
        for card in (self.reply_card, self.process_card):
            if card is not None:
                try:
                    await card.finish()
                except Exception:  # noqa: BLE001 - A failed close must not leave the other card open.
                    logger.exception("Failed to close Feishu turn card card_id={}", card.card_id)

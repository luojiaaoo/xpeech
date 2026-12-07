from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Any

from lark_channel import CardActionEvent, InboundMessage
from loguru import logger
from pydantic import ValidationError

from ....agent.tools.schedule.tool_args import FeishuScheduleCronArgs
from ....config.settings import settings
from ....utils.answer import QuestionForm
from ....utils.helper import ensure_async, ensure_finish_async
from ..helper import format_form_answer, deliver_answer
from .cards import build_feishu_interaction_card, build_feishu_quick_schedule_card
from .channel import XpeechFeishuChannel
from .config import DEFAULT_SESSION_ID
from .delivery import ensure_send_success
from .inbound import FeishuInbound
from .schedule import get_background_scheduler, schedule_feishu_task


QUICK_SCHEDULE_CARD_TTL_SECONDS = 12 * 60 * 60
DAILY_TIME_PATTERN = re.compile(r"([01][0-9]|2[0-3]):([0-5][0-9])(?:\s*[+-][0-9]{2}:?[0-9]{2})?")


@dataclass
class InteractionCard:
    message_id: str
    context: str
    confirmation: bool = False
    disabled: bool = False
    submitting: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass
class QuickScheduleCard:
    open_id: str
    chat_id: str
    sender_name: str | None
    expiry: asyncio.TimerHandle
    submitting: bool = False


class FeishuInteractions:
    """管理交互卡片及提交、执行完成之间的并发状态。"""

    def __init__(self, chat_url: str, channel: XpeechFeishuChannel, inbound: FeishuInbound):
        self.chat_url = chat_url
        self.channel = channel
        self.inbound = inbound
        self.interaction_cards: dict[str, InteractionCard] = {}
        self.quick_schedule_cards: dict[str, QuickScheduleCard] = {}

    async def send_interaction_card(self, to: str, context: str, *, confirmation: bool = False) -> InteractionCard:
        card_content = build_feishu_interaction_card(context, confirmation=confirmation)
        result = await self.channel.send(to, {"card": card_content})
        ensure_send_success(result, operation="send interaction card", require_message_id=True)
        card = InteractionCard(result.message_id, context, confirmation=confirmation)
        self.interaction_cards[card.message_id] = card
        return card

    async def send_quick_schedule_card(self, source: InboundMessage) -> None:
        timezone_name = str(get_background_scheduler().timezone)
        result = await self.channel.send(
            to=source.chat_id,
            message={"card": build_feishu_quick_schedule_card(timezone_name)},
            opts={"reply_to": source.message_id},
        )
        ensure_send_success(result, operation="send quick schedule card", require_message_id=True)
        expiry = asyncio.get_running_loop().call_later(
            QUICK_SCHEDULE_CARD_TTL_SECONDS, self.quick_schedule_cards.pop, result.message_id, None,
        )
        self.quick_schedule_cards[result.message_id] = QuickScheduleCard(
            source.sender_id, source.chat_id, source.sender_name, expiry,
        )

    async def handle_action(self, card_action_event: CardActionEvent) -> None:
        message_id = card_action_event.message_id
        card = self.quick_schedule_cards.get(message_id) or self.interaction_cards.get(message_id)
        if card is None:
            return
        if isinstance(card, QuickScheduleCard):
            await self._handle_quick_schedule_action(card_action_event, card)
        elif isinstance(card, InteractionCard):
            await self._handle_interaction_action(card_action_event, card)
        else:
            raise ValueError(f"Unsupported Feishu interaction card type: {type(card).__name__}")

    async def _handle_interaction_action(self, card_action_event: CardActionEvent, card: InteractionCard) -> None:
        form_data = card_action_event.action.form_value
        user_id, _ = await self.inbound.get_user_identity(card_action_event.operator.open_id)
        async with card.lock:
            if card.disabled or card.submitting:
                return
            card.submitting = True
        try:
            if card.confirmation:
                decision_data = form_data if form_data is not None else card_action_event.action.value
                answer = decision_data.get("decision") if isinstance(decision_data, dict) else None
                if answer not in ("confirm", "cancel"):
                    return
            else:
                answer = format_form_answer(QuestionForm.model_validate_json(card.context), form_data or {})
            await deliver_answer(
                user_id,
                answer,
                self.chat_url,
                "feishu",
                session_id=DEFAULT_SESSION_ID,
            )
            async with card.lock:
                # 执行结果可能先于提交响应到达，保留已经完成的卡片。
                if card.disabled:
                    return
                card.disabled = True
                try:
                    result = await self.channel.update_card(
                        card.message_id,
                        build_feishu_interaction_card(
                            card.context, disabled=True, answers=form_data, confirmation=card.confirmation,
                        ),
                    )
                    ensure_send_success(result, operation="disable submitted interaction card")
                except Exception:  # noqa: BLE001 - 答案已提交，卡片刷新失败只记录日志。
                    logger.exception("Failed to disable Feishu interaction card message_id={}", card.message_id)
        finally:
            async with card.lock:
                card.submitting = False

    async def _handle_quick_schedule_action(self, event: CardActionEvent, card: QuickScheduleCard) -> None:
        if event.action.tag != "button" or event.operator.open_id != card.open_id or card.submitting:
            return
        card.submitting = True
        try:
            await ensure_finish_async(lambda: self._submit_quick_schedule(event, card))
        finally:
            card.submitting = False

    async def _submit_quick_schedule(self, event: CardActionEvent, card: QuickScheduleCard) -> None:
        message_id = event.message_id
        form = event.action.form_value
        if not isinstance(form, dict):
            return
        daily_time = form.get("daily_time")
        # Feishu may append the client's UTC offset. Cron uses the scheduler's wall clock.
        clock = DAILY_TIME_PATTERN.fullmatch(daily_time.strip()) if isinstance(daily_time, str) else None
        if clock is None:
            await self._reply_to_quick_schedule(card, message_id, "请选择每天的执行时间。")
            return
        hour, minute = clock.groups()
        try:
            args = FeishuScheduleCronArgs(prompt=form.get("prompt"), cron=f"{int(minute)} {int(hour)} * * *")
        except ValidationError:
            await self._reply_to_quick_schedule(card, message_id, "请填写提示词。")
            return

        try:
            user_id, email = await self.inbound.get_user_identity(card.open_id)
            metadata: dict[str, str | int] = {"email": email} if email else {}
            await settings.extra_user_info.merge_session_metadata(user_id, metadata)
            metadata["open_id"] = card.open_id
            job = await ensure_async(schedule_feishu_task)(
                prompt=args.prompt,
                run_at=None,
                cron=args.cron,
                user_id=user_id,
                sender_name=(card.sender_name or "").strip() or user_id,
                session_metadata={key: str(value) for key, value in metadata.items()},
            )
        except Exception:
            logger.exception("Failed to create Feishu quick schedule message_id={}", message_id)
            await self._reply_to_quick_schedule(card, message_id, "创建定时任务失败，请稍后重试。")
            return

        card.expiry.cancel()
        self.quick_schedule_cards.pop(message_id, None)
        timezone_name = str(job.trigger.timezone)
        text = f"每天 {hour}:{minute}（{timezone_name}）\n任务 ID：{job.id}"
        try:
            result = await self.channel.update_card(
                message_id, build_feishu_quick_schedule_card(timezone_name, confirmation=text),
            )
            ensure_send_success(result, operation="confirm quick schedule")
        except Exception:
            logger.exception("Failed to update Feishu quick schedule card message_id={}", message_id)
            await self._reply_to_quick_schedule(card, message_id, f"定时任务已创建。\n{text}")

    async def _reply_to_quick_schedule(self, card: QuickScheduleCard, message_id: str, text: str) -> None:
        result = await self.channel.send(to=card.chat_id, message={"text": text}, opts={"reply_to": message_id})
        ensure_send_success(result, operation="reply to quick schedule card")

    async def finish_confirmation(self, card: InteractionCard, tool_result: dict[str, Any]) -> None:
        async with card.lock:
            card.disabled = True
            result = await self.channel.update_card(
                card.message_id,
                build_feishu_interaction_card(card.context, tool_result=tool_result, confirmation=True),
            )
            ensure_send_success(result, operation="update execution confirmation card")
            self.interaction_cards.pop(card.message_id, None)

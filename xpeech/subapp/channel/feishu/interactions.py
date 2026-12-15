from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from lark_channel import CardActionEvent
from loguru import logger

from ....utils.answer import ExecutionConfirmationContext, QuestionContext
from ..helper import format_form_answer, deliver_answer
from .cards import build_feishu_interaction_card
from .channel import XpeechFeishuChannel
from .config import DEFAULT_SESSION_ID
from .delivery import ensure_send_success
from .inbound import FeishuInbound


@dataclass
class InteractionCard:
    message_id: str
    context: str
    confirmation: bool = False
    disabled: bool = False
    submitting: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class FeishuInteractions:
    """管理交互卡片及提交、执行完成之间的并发状态。"""

    def __init__(self, chat_url: str, channel: XpeechFeishuChannel, inbound: FeishuInbound):
        self.chat_url = chat_url
        self.channel = channel
        self.inbound = inbound
        self.interaction_cards: dict[str, InteractionCard] = {}

    async def send_interaction_card(self, to: str, context: str, *, confirmation: bool = False) -> InteractionCard:
        card_content = build_feishu_interaction_card(context, confirmation=confirmation)
        result = await self.channel.send(to, {"card": card_content})
        ensure_send_success(result, operation="send interaction card", require_message_id=True)
        card = InteractionCard(result.message_id, context, confirmation=confirmation)
        self.interaction_cards[card.message_id] = card
        return card

    async def handle_action(self, card_action_event: CardActionEvent) -> None:
        card = self.interaction_cards.get(card_action_event.message_id)
        if card is None:
            return
        form_data = card_action_event.action.form_value
        action_value = card_action_event.action.value
        extra_data = action_value.get("extra_data") if isinstance(action_value, dict) else None
        if extra_data is None and isinstance(form_data, dict):
            extra_data = form_data.get("extra_data")
        user_id, _ = await self.inbound.get_user_identity(card_action_event.operator.open_id)
        async with card.lock:
            if card.disabled or card.submitting:
                return
            card.submitting = True
        try:
            if card.confirmation:
                context = ExecutionConfirmationContext.model_validate_json(card.context)
                decision_data = form_data if form_data is not None else action_value
                answer = decision_data.get("decision") if isinstance(decision_data, dict) else None
                if answer not in ("confirm", "cancel"):
                    return
            else:
                context = QuestionContext.model_validate_json(card.context)
                answer = format_form_answer(context, form_data or {})
            await deliver_answer(
                user_id,
                answer,
                self.chat_url,
                "feishu",
                session_id=DEFAULT_SESSION_ID,
                interaction_id=context.interaction_id,
                interaction_type="execution_confirmation" if card.confirmation else "question",
                extra_data=extra_data,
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

    async def finish_confirmation(self, card: InteractionCard, tool_result: dict[str, Any]) -> None:
        async with card.lock:
            card.disabled = True
            result = await self.channel.update_card(
                card.message_id,
                build_feishu_interaction_card(card.context, tool_result=tool_result, confirmation=True),
            )
            ensure_send_success(result, operation="update execution confirmation card")
            self.interaction_cards.pop(card.message_id, None)

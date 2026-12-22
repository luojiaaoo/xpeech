from collections.abc import Awaitable, Callable
from datetime import timedelta
from typing import Any

from loguru import logger

from ..provider.schema import LLMParameters, LLMResponse
from ..utils._model_messages import (
    get_system_messages,
    remove_all_system_messages,
    split_fixed_system_message_prefix,
)
from ..utils.helper import token_counter
from .helper import is_timestamped_user_message
from .prompt.compress import SUMMARY_PROMPT

Message = dict[str, Any]


class ConversationCompressor:
    """负责执行对话压缩策略，不处理长期记忆。"""

    def __init__(
        self,
        *,
        chat: Callable[..., Awaitable[LLMResponse]],
        summary_tokens: int,
        max_accept_tokens: int,
        target_tokens: int,
        token_counter: Callable[..., Awaitable[int]] = token_counter,
        recent_turns_to_keep: int = 20,
    ) -> None:
        """初始化压缩器及各级压缩阈值。"""
        self._chat = chat
        self._summary_tokens = summary_tokens
        self._max_accept_tokens = max_accept_tokens
        self._target_tokens = target_tokens
        self._token_counter = token_counter
        self._recent_turns_to_keep = recent_turns_to_keep

    async def should_compress(self, messages: list[Message]) -> bool:
        """判断当前消息的上下文是否达到压缩阈值。"""
        total_tokens = await self._token_counter(messages=messages)
        return total_tokens >= self._max_accept_tokens

    async def _is_within_target(self, messages: list[Message]) -> bool:
        """判断当前消息的上下文是否已低于目标阈值。"""
        total_tokens = await self._token_counter(messages=messages)
        return total_tokens < self._target_tokens

    async def _summarize_messages(self, messages: list[Message]) -> Message:
        """调用模型总结历史消息。"""
        messages_for_summary = [
            {"role": "system", "content": SUMMARY_PROMPT},
            *remove_all_system_messages(messages),
            {"role": "user", "content": "Please summarize the history messages."},
        ]
        try:
            response = await self._chat(
                messages=messages_for_summary,
                parameters=LLMParameters(max_tokens=self._summary_tokens),
                remove_all_tools=True,
            )
            await response.flush()
            summary = response.content
        except Exception:
            logger.exception("Failed to summarize history")
            raise
        return {"role": "assistant", "content": summary or "(nothing)"}

    @staticmethod
    def _keep_messages_for_days(days: int, messages: list[Message]) -> tuple[list[Message], list[Message]]:
        """按指定天数切分历史消息，返回窗口前和窗口内的两段消息。"""
        last_timestamp = None
        split_index = 0
        for index in range(len(messages) - 1, -1, -1):
            if not is_timestamped_user_message(messages[index]):
                continue
            if last_timestamp is None:
                last_timestamp = messages[index]["timestamp"]
            timestamp = messages[index]["timestamp"]
            if last_timestamp - timestamp > timedelta(days=days).total_seconds():
                break
            split_index = index
        return messages[:split_index], messages[split_index:]

    @staticmethod
    def _turn_start_indexes(messages: list[Message]) -> list[int]:
        """返回可安全作为保留后缀起点的索引。

        一个原始用户消息及其后直到下一个原始用户消息前的所有内容视为一个
        完整回合。只从这种边界截断，避免留下没有对应 tool call 的 tool 消息。
        """
        return [index for index, message in enumerate(messages) if is_timestamped_user_message(message)]

    async def compress(self, messages: list[Message]) -> list[Message]:
        """压缩到目标大小，同时保留最长的、结构完整的最近对话后缀。"""
        logger.info("Compressing messages messages={}", len(messages))
        prefix, history_messages = split_fixed_system_message_prefix(messages)

        def retained_from(split_index: int) -> list[Message]:
            # 将切分点之前的系统消息放回保留后缀的开头。
            # 切分点落在最新用户消息上时，将动态提醒补回它的正前方。
            reminders = get_system_messages(history_messages[:split_index])
            return [*reminders, *history_messages[split_index:]]

        # 先按最近天数尝试，再按完整回合逐步缩小保留范围。
        day_indexes = [
            len(self._keep_messages_for_days(days, history_messages)[0])
            for days in range(7, 1, -1)
        ]
        turn_indexes = self._turn_start_indexes(history_messages)[-self._recent_turns_to_keep :]
        split_index = len(history_messages)
        for index in dict.fromkeys([*day_indexes, *turn_indexes]):
            retained = [*prefix, *retained_from(index)]
            if await self._is_within_target(retained):
                if retained == messages:
                    return messages
                split_index = index
                break

        summary = await self._summarize_messages(history_messages[:split_index])
        compressed_messages = [*prefix, summary, *retained_from(split_index)]
        logger.info("Compression finished summarized_messages={} messages={}", split_index, len(compressed_messages))
        return compressed_messages

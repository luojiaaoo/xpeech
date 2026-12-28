"""模型异常行为的非阻塞兜底。"""

import json
from typing import Any

from ..provider.schema import ToolCallRequest
from ..utils._model_messages import UserMessageType
from .prompt.helper import build_system_reminder


class ModelAnomalyGuard:
    """在一次 run 内跟踪模型异常行为，并生成模型可见的提醒。"""

    REPEATED_TOOL_CALL_THRESHOLD = 3
    REPEATED_TOOL_CALL_PROMPT = (
        "You have called {tool_name} with the same input {observed_count} times in a row.\n"
        "Do not repeat the exact same tool call again unless the user explicitly asked you to retry it unchanged.\n"
        "Use the existing result to take a different next step, explain the blocker, or ask the user for guidance."
    )

    def __init__(self) -> None:
        self._previous_tool_call: tuple[str, str] | None = None
        self._repeated_tool_call_count = 0
        self._pending_reminders: list[dict[str, Any]] = []

    def take_reminders(self) -> list[dict[str, Any]]:
        """取出待追加到会话的提醒。"""
        reminders = self._pending_reminders
        self._pending_reminders = []
        return reminders

    def observe_tool_calls(self, tool_calls: list[ToolCallRequest]) -> None:
        """跟踪调用并暂存下一次请求的提醒；无工具调用时清空状态。"""
        if not tool_calls:
            self._previous_tool_call = None
            self._repeated_tool_call_count = 0
            self._pending_reminders = []
            return

        for tool_call_request in tool_calls:
            # 连续等待是正常行为，也会打断其他工具的连续调用计数。
            if tool_call_request.name in {"sleep", "wait_tool"}:
                self._previous_tool_call = None
                self._repeated_tool_call_count = 0
                continue
            signature = (
                tool_call_request.name,
                json.dumps(tool_call_request.arguments, sort_keys=True, ensure_ascii=False),
            )
            if signature == self._previous_tool_call:
                self._repeated_tool_call_count += 1
            else:
                self._previous_tool_call = signature
                self._repeated_tool_call_count = 1

            if self._repeated_tool_call_count == self.REPEATED_TOOL_CALL_THRESHOLD:
                reminder = build_system_reminder(
                    self.REPEATED_TOOL_CALL_PROMPT.format(
                        tool_name=tool_call_request.name,
                        observed_count=self._repeated_tool_call_count,
                    ),
                    message_type=UserMessageType.REPEATED_TOOL_CALL_REMINDER,
                )
                self._pending_reminders.append(reminder)

"""跟踪连续重复的模型工具调用。"""

import json

from ..provider.schema import ToolCallRequest
from ..utils._model_messages import UserMessageType
from .prompt.helper import build_system_reminder


class ModelAnomalyGuard:
    """在本轮工具调用连续重复时生成会话提醒。"""

    REPEATED_TOOL_CALL_THRESHOLD = 3
    REPEATED_TOOL_CALL_PROMPT = (
        "You have called {tool_name} with the same input {observed_count} times in a row.\n"
        "Do not repeat the exact same tool call again unless the user explicitly asked you to retry it unchanged.\n"
        "Use the existing result to take a different next step, explain the blocker, or ask the user for guidance."
    )

    def __init__(self) -> None:
        self._previous_tool_call: tuple[str, str] | None = None
        self._repeated_tool_call_count = 0

    def observe_tool_calls(self, tool_calls: list[ToolCallRequest]) -> list[dict[str, str]]:
        reminders = []
        for tool_call_request in tool_calls:
            if tool_call_request.name in {"sleep", "wait_tool"}:
                self._previous_tool_call = None
                self._repeated_tool_call_count = 0
                continue

            signature = (tool_call_request.name, json.dumps(tool_call_request.arguments, sort_keys=True, ensure_ascii=False))
            if signature == self._previous_tool_call:
                self._repeated_tool_call_count += 1
            else:
                self._previous_tool_call = signature
                self._repeated_tool_call_count = 1

            if self._repeated_tool_call_count == self.REPEATED_TOOL_CALL_THRESHOLD:
                reminders.append(build_system_reminder(
                    self.REPEATED_TOOL_CALL_PROMPT.format(
                        tool_name=tool_call_request.name,
                        observed_count=self._repeated_tool_call_count,
                    ),
                    message_type=UserMessageType.REPEATED_TOOL_CALL_REMINDER,
                ))
        return reminders

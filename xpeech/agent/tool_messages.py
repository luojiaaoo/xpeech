"""将一批工具调用同步写入对话历史、本轮归档和客户端事件流。"""

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from ..provider.schema import ToolCallRequest
from ..utils._model_messages import UserMessageType, build_user_message
from .helper import append_turn_message
from .tools.postprocess import PostProcessRequest, SendFileRequest, ToolExecutionResult


def _prepend_text(content: Any, text: str) -> Any:
    if isinstance(content, str):
        return f"{text}\n\n{content}"
    if isinstance(content, list):
        return [{"type": "text", "text": text}, *content]
    return content


@dataclass
class ToolMessages:
    """先记录再推送，即使事件流在 yield 处关闭，已展示的消息也能保存。"""

    history: list[dict[str, Any]]
    turn: list[dict[str, Any]] | None
    _user_blocks: list[dict[str, Any]] = field(default_factory=list, init=False)

    def start(self, content: str | None, calls: list[ToolCallRequest]) -> dict[str, str]:
        message: dict[str, Any] = {"role": "assistant", "content": content or ""}
        if calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                }
                for call in calls
            ]
        append_turn_message(self.history, self.turn, message)
        return {
            "event": "tool_call",
            "context": json.dumps([
                {"tool_call_id": call.id, "name": call.name, "arguments": call.arguments}
                for call in calls
            ]),
        }

    def result(self, execution: ToolExecutionResult) -> Iterator[dict[str, str]]:
        call = execution.call
        content = execution.value
        if isinstance(content, SendFileRequest):
            logger.info("Sending file {}", content.source)
            content = f"文件已发送：{content.source}"
        elif isinstance(content, PostProcessRequest):
            raise TypeError(f"未处理的工具请求类型: {type(content).__name__} (tool={call.name})")

        if execution.confirmed:
            content = _prepend_text(content, "【用户确认后执行】用户已同意本次操作，工具随后才开始执行。")
        client_content = self._record_result(execution, content)

        if isinstance(execution.value, SendFileRequest):
            yield {"event": "send_file", "context": execution.value.source}
        payload = {
            "tool_call_id": call.id,
            "name": call.name,
            "result": client_content,
            "duration_seconds": execution.duration_seconds,
            "success": execution.succeeded,
        }
        if execution.background_task_id:
            payload["background_task_id"] = execution.background_task_id
        yield {"event": "tool_call_result", "context": json.dumps(payload)}

    def _record_result(self, execution: ToolExecutionResult, content: Any) -> Any:
        """记录带耗时的工具消息，返回客户端展示的正文。"""
        client_content = content
        if isinstance(content, list):
            client_content, content = self._split_blocks(content)
        if isinstance(content, (str, list)):
            timing = f"【工具调用】发起时间：{execution.started_at:%H:%M:%S}；耗时：{execution.duration_seconds:.2f} 秒"
            append_turn_message(self.history, self.turn, {
                "role": "tool",
                "tool_call_id": execution.call.id,
                "content": _prepend_text(content, timing),
            })
        # 客户端需要可解析的 JSON 回执，确认提示只写入历史。
        return execution.value if execution.background_task_id else client_content

    def _split_blocks(self, blocks: list[Any]) -> tuple[list[Any], list[Any]]:
        """客户端接收全部内容，带 _meta 的块在模型上下文中移至批末的 user 消息。"""
        client_blocks = []
        tool_blocks = []
        for block in blocks:
            if isinstance(block, dict) and "_meta" in block:
                block = block.copy()
                meta = block.pop("_meta")
                self._user_blocks.extend([{"type": "text", "text": meta}, block])
            else:
                tool_blocks.append(block)
            client_blocks.append(block)
        return client_blocks, tool_blocks

    def finish(self) -> None:
        if self._user_blocks:
            message = build_user_message(self._user_blocks, UserMessageType.TOOL_RESULT_BLOCKS)
            append_turn_message(self.history, self.turn, message)

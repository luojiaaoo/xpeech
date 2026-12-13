"""由 Agent 主循环二次处理的工具返回值。"""

import asyncio
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from ...provider.schema import ToolCallRequest
from ...utils.answer import QuestionForm


@dataclass(frozen=True)
class ToolExecutionResult:
    """记录一次工具调用的结果、状态与耗时。"""

    call: ToolCallRequest
    value: Any
    succeeded: bool
    duration_seconds: float
    started_at: datetime


class PostProcessRequest:
    """工具返回此类请求时，AgentLoop 完成后续操作后再记录工具结果。"""


@dataclass(frozen=True)
class YieldRequest(PostProcessRequest):
    """首次等待结束后，请求登记仍在执行的工具任务。"""

    task: asyncio.Task[ToolExecutionResult]


@dataclass(frozen=True)
class ExecutionRequest(PostProcessRequest):
    """请求用户确认后执行工具原函数（requires_confirmation 流程）。"""


@dataclass(frozen=True)
class SendFileRequest(PostProcessRequest):
    """请求把文件发送给用户。"""

    source: str


@dataclass(frozen=True)
class QuestionRequest(PostProcessRequest):
    """展示表单并等待用户回答。"""

    question: QuestionForm


def check_noninteractive_result(value: Any) -> None:
    """非交互模式下无法等待用户确认或回答。"""
    if isinstance(value, ExecutionRequest):
        raise PermissionError("非交互模式下无法获取用户确认，拒绝执行该工具。")
    if isinstance(value, QuestionRequest):
        raise PermissionError("非交互模式下无法等待用户回答，请根据已有信息继续。")

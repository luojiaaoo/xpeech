"""由 Agent 主循环二次处理的工具返回值。"""

import asyncio
from dataclasses import dataclass
from typing import Any

from ...utils.answer import QuestionForm


class PostProcessRequest:
    """工具返回此类请求时，AgentLoop 完成后续操作后再记录工具结果。"""


@dataclass(frozen=True)
class YieldRequest(PostProcessRequest):
    """首次等待结束后，请求登记仍在执行的工具任务。"""

    task: asyncio.Task[Any]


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

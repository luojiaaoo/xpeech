"""由 Agent 主循环二次处理的工具返回值。"""

import asyncio
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from ...provider.schema import ToolCallRequest
from ...utils.answer import ExecutionConfirmation, QuestionForm

if TYPE_CHECKING:
    from .wait_tool import WaitToolArgs


@dataclass(frozen=True)
class ToolExecutionResult:
    """记录一次工具调用的结果、状态与耗时。"""

    call: ToolCallRequest
    value: Any
    succeeded: bool
    duration_seconds: float
    started_at: datetime
    background_task_id: str | None = None
    confirmed: bool = False


class PostProcessRequest:
    """工具返回此类请求时，AgentLoop 完成后续操作后再记录工具结果。"""


class InteractivePostProcessRequest(PostProcessRequest):
    """需要等待用户答复，同一会话一次只允许一个待答请求。"""


class NonInteractivePostProcessRequest(PostProcessRequest):
    """无需用户答复，可在其他工具等待交互时处理。"""


@dataclass(frozen=True)
class YieldRequest(NonInteractivePostProcessRequest):
    """首次等待结束后，请求登记仍在执行的工具任务。"""

    task: asyncio.Task[ToolExecutionResult]


@dataclass(frozen=True)
class WaitRequest(NonInteractivePostProcessRequest):
    """请求主循环在当前用户和会话中等待已登记的任务。"""

    args: "WaitToolArgs"


@dataclass(frozen=True)
class ExecutionRequest(InteractivePostProcessRequest):
    """展示本次调用的确认表单，用户同意后按表单中的参数执行。"""

    confirmation: ExecutionConfirmation


@dataclass(frozen=True)
class SendFileRequest(NonInteractivePostProcessRequest):
    """请求把文件发送给用户。"""

    source: str


@dataclass(frozen=True)
class QuestionRequest(InteractivePostProcessRequest):
    """展示表单并等待用户回答。"""

    question: QuestionForm


def check_noninteractive_result(value: Any) -> None:
    """非交互模式下无法等待用户确认或回答。"""
    if isinstance(value, ExecutionRequest):
        raise PermissionError("非交互模式下无法获取用户确认，拒绝执行该工具。")
    if isinstance(value, QuestionRequest):
        raise PermissionError("非交互模式下无法等待用户回答，请根据已有信息继续。")
    if isinstance(value, InteractivePostProcessRequest):
        raise PermissionError("非交互模式下无法等待用户答复。")

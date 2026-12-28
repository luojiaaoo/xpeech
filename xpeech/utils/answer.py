"""提问表单、执行确认提示及等待回答的时限。"""

from math import ceil
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..provider.schema import ToolCallRequest

type InteractionType = Literal["question", "execution_confirmation"]

USER_TIMEOUT = 5 * 60
EXECUTION_DESCRIPTION = "execution_description"
EXECUTION_TITLE = "execution_title"
REQUEST_USER_CONFIRMATION = "request_user_confirmation"
EXECUTION_PARAMETERS = {EXECUTION_DESCRIPTION, EXECUTION_TITLE, REQUEST_USER_CONFIRMATION}
DEFAULT_EXECUTION_TITLE = "执行确认"


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class QuestionOption(_StrictModel):
    label: str = Field(min_length=1, description="用户选择时看到的简短选项名。")
    description: str = Field(description="说明选择此项的含义或后续影响。")

    @field_validator("label", "description")
    @classmethod
    def reject_surrounding_whitespace(cls, value: str) -> str:
        if value != value.strip():
            raise ValueError("选项文字不能有首尾空白")
        return value


class ChoiceQuestion(_StrictModel):
    question: str = Field(min_length=1, description="清晰具体的完整题干，以问号结尾。")
    header: str = Field(min_length=1, max_length=12, description="概括题干的简短标签，最多 12 个字符。")
    options: list[QuestionOption] = Field(min_length=2, max_length=4, description="供用户选择的 2 到 4 个选项。")
    multi_select: bool = Field(
        default=False, description="允许同时选择多个选项时设为 true，默认单选。",
    )

    @field_validator("options")
    @classmethod
    def validate_unique_option_labels(cls, options: list[QuestionOption]) -> list[QuestionOption]:
        if len({option.label for option in options}) != len(options):
            raise ValueError("同一道题的选项名称必须唯一")
        return options


class QuestionForm(_StrictModel):
    questions: list[ChoiceQuestion] = Field(min_length=1, max_length=4, description="一次询问的 1 到 4 道选择题。")


class ExecutionConfirmation(_StrictModel):
    """等待用户确认时要展示的执行说明和工具参数。"""

    title: str
    description: str
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any]
    timeout_seconds: int = Field(gt=0)


class QuestionContext(QuestionForm):
    interaction_id: str = Field(min_length=1)


class ExecutionConfirmationContext(ExecutionConfirmation):
    interaction_id: str = Field(min_length=1)


def build_execution_confirmation(tool_call_request: ToolCallRequest) -> ExecutionConfirmation:
    """从工具调用提取确认文案和原工具参数。"""
    arguments = tool_call_request.arguments
    return ExecutionConfirmation(
        title=arguments.get(EXECUTION_TITLE) or DEFAULT_EXECUTION_TITLE,
        description=arguments[EXECUTION_DESCRIPTION],
        tool_call_id=tool_call_request.id,
        tool_name=tool_call_request.name,
        arguments={key: value for key, value in arguments.items() if key not in EXECUTION_PARAMETERS},
        timeout_seconds=ceil(USER_TIMEOUT),
    )

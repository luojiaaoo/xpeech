from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, RootModel, ValidationError


class CommandReply(BaseModel):
    """JSON payload carried in the context string of a command event."""

    type: Literal["raw", "markdown"]
    content: str

    @classmethod
    def from_context(cls, context: str) -> "CommandReply":
        try:
            return cls.model_validate_json(context)
        except ValidationError:
            return cls(type="raw", content=context)


# ------------------ 输入内容块 ------------------
class InputText(BaseModel):
    """文本输入内容块。"""

    text: Annotated[str, Field(description="发送给模型的文本内容")]


class InputContent(RootModel[list[InputText]]):
    """输入内容块。"""


class InboundMessage(BaseModel):
    """请求的消息的 schema。"""

    user_id: Annotated[str, Field(description="用户 ID")]
    session_id: Annotated[str, Field(description="会话 ID")]
    sender_name: Annotated[str, Field(description="发送者用户名")]
    channel: Annotated[str, Field(description="渠道名称，取自 channel JWT 的 kid")]
    session_metadata: Annotated[dict[str, str], Field(description="会话元数据")]
    content: Annotated[list[InputText], Field(description="消息内容")]
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now().astimezone(),
        description="消息时间戳，服务端收到消息时的当前时间",
    )
    files: Annotated[list[Path], Field(description="消息附件")]
    json_output: bool = Field(
        default=False,
        description='是否为大模型请求添加 response_format={"type":"json_object"}，不修改提示词；模型不支持时返回 HTTP 400',
    )

    def inbox_context(self) -> dict[str, Any]:
        """返回 inbox 需要校验的上下文；user_id、session_id 由查找键保证一致。"""
        return self.model_dump(include={"sender_name", "channel", "session_metadata"})

    def command_text(self) -> str | None:
        """单个文本块以 / 开头时，返回去除首尾空白的命令文本。"""
        if len(self.content) != 1:
            return None
        text = self.content[0].text.strip()
        return text if text.startswith("/") else None

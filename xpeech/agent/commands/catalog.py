"""Built-in commands for interactive chat."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ...utils.filter_expr import FilterContext
from ..server.schema import CommandReply, CommandReplyType, InboundMessage
from .context import clear_context, new_session
from .feishu import authorize_feishu
from .mcp import authorize_mcp

if TYPE_CHECKING:
    from ..loop import AgentLoop


@dataclass(frozen=True)
class ChatCommand:
    description: str
    execute: Callable[["AgentLoop", InboundMessage], Awaitable[CommandReply]]
    accepts_prompt: bool = False
    help_description: str | None = None


async def show_help(_loop: "AgentLoop", _message: InboundMessage) -> CommandReply:
    content = "\n".join(
        f"{name} -> {command.help_description or command.description}"
        for name, command in CHAT_COMMANDS.items() if name != "/help"
    )
    return CommandReply(type=CommandReplyType.RAW, content=content)


async def _feishu_auth(_loop: "AgentLoop", message: InboundMessage) -> CommandReply:
    return await authorize_feishu(message.user_id)


async def _mcp_auth(loop: "AgentLoop", message: InboundMessage) -> CommandReply:
    filters = FilterContext(channel=message.channel, org=loop.user_organization, profile=loop.profile)
    return await authorize_mcp(message.user_id, filters)


CHAT_COMMANDS = {
    "/help": ChatCommand("查看可用指令", show_help),
    "/new": ChatCommand(
        "总结记忆并清空上下文，可在指令后继续提问", new_session,
        accepts_prompt=True, help_description="开始一个新会话",
    ),
    "/clear": ChatCommand(
        "清空上下文，不进行记忆总结，可在指令后继续提问", clear_context,
        accepts_prompt=True, help_description="清空上下文（不进行记忆总结）",
    ),
    "/feishu-auth": ChatCommand("一键申请全部预设飞书权限", _feishu_auth),
    "/mcp-auth": ChatCommand("查看 MCP 授权状态和链接", _mcp_auth),
}

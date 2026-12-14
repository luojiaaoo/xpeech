"""Commands that reset the conversation context."""

from typing import TYPE_CHECKING

from ..server.schema import CommandReply, InboundMessage
from ..tools.wrappers.background import close_session_tool_tasks

if TYPE_CHECKING:
    from ..loop import AgentLoop


async def new_session(loop: "AgentLoop", message: InboundMessage) -> CommandReply:
    messages = await loop.history.load(message.user_id, message.session_id, channel=message.channel)
    result = await loop.memory_consolidator.consolidate(messages)
    await clear_context(loop, message)
    return CommandReply(type="raw", content=f"新会话, {result.message}")


async def clear_context(loop: "AgentLoop", message: InboundMessage) -> CommandReply:
    await close_session_tool_tasks(message.user_id, message.session_id)
    await loop.history.delete(message.user_id, message.session_id, channel=message.channel)
    return CommandReply(type="raw", content="上下文已清空")

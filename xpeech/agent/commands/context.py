"""Commands that reset the conversation context."""

from typing import TYPE_CHECKING

from ..server.schema import CommandReply, CommandReplyType, InboundMessage

if TYPE_CHECKING:
    from ..loop import AgentLoop


async def new_session(loop: "AgentLoop", message: InboundMessage) -> CommandReply:
    messages = await loop.history.load(message.user_id, message.session_id, channel=message.channel)
    result = await loop.memory_consolidator.consolidate(messages)
    await loop.history.delete(message.user_id, message.session_id, channel=message.channel)
    return CommandReply(type=CommandReplyType.RAW, content=f"新会话, {result.message}")


async def clear_context(loop: "AgentLoop", message: InboundMessage) -> CommandReply:
    await loop.history.delete(message.user_id, message.session_id, channel=message.channel)
    return CommandReply(type=CommandReplyType.RAW, content="上下文已清空")

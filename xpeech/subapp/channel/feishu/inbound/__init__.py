"""飞书入站消息解析与发送者身份查询。"""

from __future__ import annotations

from contextlib import AsyncExitStack

from async_lru import alru_cache
from lark_channel import InboundMessage
from lark_channel.api.contact.v3.model.get_user_request import GetUserRequest
from loguru import logger

from ...schema import Message
from ..channel import XpeechFeishuChannel
from ..config import FEISHU_USER_CACHE_TTL_SECONDS
from .parser import UnsupportedFeishuMessageError, parse_message

__all__ = ["FeishuInbound", "UnsupportedFeishuMessageError", "parse_message"]


class FeishuInbound:
    """为入站解析和交互回调提供共享的身份缓存。"""

    def __init__(self, channel: XpeechFeishuChannel):
        self.channel = channel

    @alru_cache(maxsize=2048, ttl=FEISHU_USER_CACHE_TTL_SECONDS)
    async def get_user_identity(self, open_id: str) -> tuple[str, str | None]:
        """以飞书工号作为 Xpeech 用户 ID，并返回可读取的邮箱。"""
        if not open_id:
            raise RuntimeError("Cannot resolve Feishu user identity without an open_id")

        request = GetUserRequest.builder().user_id(open_id).user_id_type("open_id").build()
        response = await self.channel.client.contact.v3.user.aget(request)
        if not response.success():
            raise RuntimeError(
                f"Failed to get Feishu user identity: code={response.code}, msg={response.msg}, open_id={open_id}"
            )

        user = response.data.user if response.data else None
        employee_no = user.employee_no if user else None
        if not employee_no:
            raise RuntimeError(f"Feishu user has no employee_no: open_id={open_id}")
        email = getattr(user, "email", None) or getattr(user, "enterprise_email", None) if user else None
        if not email:
            logger.warning(
                "Feishu user has no readable email; grant the user email field permission: open_id={}",
                open_id,
            )
        return employee_no, email

    async def parse_message(self, inbound_msg: InboundMessage, resources: AsyncExitStack) -> Message:
        """用共享的身份缓存解析消息，临时文件交给调用方清理。"""
        return await parse_message(
            inbound_msg,
            resources,
            channel=self.channel,
            get_user_identity=self.get_user_identity,
        )

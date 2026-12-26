"""List the current user's pending MCP device authorizations."""

import asyncio
from typing import TYPE_CHECKING

import httpx
from loguru import logger

from ...config.settings import settings
from ...utils.filter_expr import FilterContext
from ..server.schema import CommandReply, InboundMessage
from ..tools.mcp_client import iter_visible_mcp_servers, mcp_token_client, resolve_mcp_token
from .authorization import authorization_link

if TYPE_CHECKING:
    from ..loop import AgentLoop


async def _resolve(client: httpx.AsyncClient, name: str) -> str | None:
    try:
        result = await resolve_mcp_token(client, name, start_authorization=True)
        if "access_token" in result:
            # The access token belongs to the backend and must never enter a chat event.
            return None
        link = authorization_link(f"授权 {name}", result)
        if link:
            return link
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
        logger.warning("MCP authorization failed for {} ({})", name, type(exc).__name__)
    return f"{name} 暂时无法获取授权链接，请稍后重试。"


async def authorize_mcp(loop: "AgentLoop", message: InboundMessage) -> CommandReply:
    context = FilterContext(channel=message.channel, org=loop.user_organization, user_id=message.user_id)
    names = [name for name, config in iter_visible_mcp_servers(settings.tool, context) if config.oauth2 is not None]
    if not names:
        return CommandReply(type="raw", content="当前没有可用的 OAuth2 MCP 服务。")

    client = mcp_token_client(message.user_id)
    if client is None:
        return CommandReply(type="raw", content="MCP 授权服务未配置，请联系管理员。")

    async with client:
        results = await asyncio.gather(*(_resolve(client, name) for name in names))
    lines = [line for line in results if line is not None]
    if not lines:
        return CommandReply(type="raw", content="当前可用的 OAuth2 MCP 服务均已授权。")
    return CommandReply(type="markdown", content="\n\n".join(lines))

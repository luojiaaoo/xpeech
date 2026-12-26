"""List the current user's pending MCP device authorizations."""

import asyncio
import os
from typing import TYPE_CHECKING

import httpx
from loguru import logger

from ...config.settings import settings
from ...utils.filter_expr import FilterContext
from ...utils.jwt_auth import InternalUserToken, MCP_TOKEN_MANAGER_AUDIENCE, create_token
from ..server.schema import CommandReply, InboundMessage
from ..tools.mcp_client import iter_visible_mcp_servers
from .authorization import authorization_link

if TYPE_CHECKING:
    from ..loop import AgentLoop


async def _resolve(client: httpx.AsyncClient, endpoint: str, name: str) -> str | None:
    try:
        response = await client.post(f"{endpoint}/v1/token/resolve", json={"mcp_name": name})
        if response.status_code == 200:
            # The access token belongs to the backend and must never enter a chat event.
            return None
        if response.status_code == 428:
            body = response.json()
            detail = body.get("detail") if isinstance(body, dict) else None
            if isinstance(detail, dict) and detail.get("type") == "authorization_required":
                link = authorization_link(f"授权 {name}", detail)
                if link:
                    return link
        logger.warning("Unexpected MCP authorization response for {} ({})", name, response.status_code)
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
        logger.warning("MCP authorization failed for {} ({})", name, type(exc).__name__)
    return f"{name} 暂时无法获取授权链接，请稍后重试。"


async def authorize_mcp(loop: "AgentLoop", message: InboundMessage) -> CommandReply:
    context = FilterContext(channel=message.channel, org=loop.user_organization, user_id=message.user_id)
    names = [name for name, config in iter_visible_mcp_servers(settings.tool, context) if config.oauth2 is not None]
    if not names:
        return CommandReply(type="raw", content="当前没有可用的 OAuth2 MCP 服务。")

    endpoint = os.environ.get("XPEECH_MCP_TOKEN_MANAGER_URL", "").strip().rstrip("/")
    if not endpoint:
        return CommandReply(type="raw", content="MCP 授权服务未配置，请联系管理员。")

    token = create_token(InternalUserToken(message.user_id, MCP_TOKEN_MANAGER_AUDIENCE))
    async with httpx.AsyncClient(timeout=35, headers={"Authorization": f"Bearer {token}"}) as client:
        results = await asyncio.gather(*(_resolve(client, endpoint, name) for name in names))
    lines = [line for line in results if line is not None]
    if not lines:
        return CommandReply(type="raw", content="当前可用的 OAuth2 MCP 服务均已授权。")
    return CommandReply(type="markdown", content="\n\n".join(lines))

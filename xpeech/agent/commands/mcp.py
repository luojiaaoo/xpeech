"""List the current user's pending MCP authorizations."""

import asyncio
from typing import TYPE_CHECKING

import httpx
from loguru import logger

from ...config.settings import settings
from ...utils.filter_expr import FilterContext
from ..server.schema import CommandReply, InboundMessage
from ..tools.mcp_client import MCPTokenResponseError, iter_visible_mcp_servers, mcp_token_client, resolve_mcp_token
from .authorization import authorization_link

if TYPE_CHECKING:
    from ..loop import AgentLoop


async def _resolve(client: httpx.AsyncClient, name: str) -> str | None:
    """为单个服务生成授权提示。已有有效令牌时省略该服务。"""
    try:
        result = await resolve_mcp_token(client, name, start_authorization=True)
        if "access_token" in result:
            # The access token belongs to the backend and must never enter a chat event.
            return None
        link = authorization_link(f"授权 {name}", result)
        if link:
            if result.get("grant_type") == "authorization_code" and not settings.tool.mcp.token_manager_callback_public:
                link += " 此连接仅支持内网授权，请连接内网后打开链接。"
            return link
        if result.get("reason") == "client_registration_required":
            return f"{name} 未取得动态客户端 ID，请配置 `client_id`。"
        if result.get("reason") == "client_auth_unsupported":
            return f"{name} 的客户端认证方式与授权服务不匹配，请核对 `client_secret` 和服务支持的认证方式。"
        if result.get("reason") == "client_issuer_changed":
            return f"{name} 的授权服务已变更，请联系管理员核对服务配置。"
        if result.get("reason") == "invalid_redirect_uri":
            return f"{name} 的回调地址被拒绝。"
    except MCPTokenResponseError as exc:
        logger.warning("MCP authorization failed for {} (HTTP {})", name, exc.status_code)
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
        logger.warning("MCP authorization failed for {} ({})", name, type(exc).__name__)
    return f"{name} 暂时无法获取授权链接，请稍后重试。"


async def authorize_mcp(loop: "AgentLoop", message: InboundMessage) -> CommandReply:
    """按当前用户的可见范围并发请求授权链接，汇总为一条聊天回复。"""
    context = FilterContext(channel=message.channel, org=loop.user_organization, user_id=message.user_id)
    names = [
        name for name, config in iter_visible_mcp_servers(settings.tool, context)
        if config.oauth2 is not None
    ]
    if not names:
        return CommandReply(type="raw", content="当前没有可用的 OAuth2 MCP 服务。")

    async with mcp_token_client(message.user_id) as client:
        results = await asyncio.gather(*(_resolve(client, name) for name in names))
    lines = [line for line in results if line is not None]
    if not lines:
        return CommandReply(type="raw", content="当前可用的 OAuth2 MCP 服务均已授权。")
    return CommandReply(type="markdown", content="\n\n".join(lines))

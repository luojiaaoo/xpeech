"""List the current user's MCP OAuth2 authorization statuses."""

import asyncio
from typing import TYPE_CHECKING

import httpx
from loguru import logger

from ...config.settings import settings
from ...utils.filter_expr import FilterContext
from ..server.schema import CommandReply, CommandReplyType, InboundMessage
from ..tools.mcp_client import MCPTokenResponseError, iter_visible_mcp_servers, mcp_token_client, resolve_mcp_token
from .authorization import authorization_link, markdown_inline_text

if TYPE_CHECKING:
    from ..loop import AgentLoop


_DESCRIPTION_LIMIT = 60


async def _resolve(client: httpx.AsyncClient, name: str) -> tuple[str, bool] | None:
    """返回待授权服务的链接或状态及内网要求，已授权时返回 None。"""
    try:
        result = await resolve_mcp_token(client, name, start_authorization=True)
        if "access_token" in result:
            # The access token belongs to the backend and must never enter a chat event.
            return None
        link = authorization_link("去授权", result)
        if link:
            requires_intranet = (
                result.get("grant_type") == "authorization_code"
                and not settings.tool.mcp.token_manager_callback_public
            )
            return link, requires_intranet
        if result.get("reason") == "client_registration_required":
            return "未取得动态客户端 ID，请配置 `client_id`。", False
        if result.get("reason") == "client_auth_unsupported":
            return "客户端认证方式与授权服务不匹配，请核对 `client_secret` 和服务支持的认证方式。", False
        if result.get("reason") == "client_issuer_changed":
            return "授权服务已变更，请联系管理员核对服务配置。", False
        if result.get("reason") == "invalid_redirect_uri":
            return "回调地址被拒绝。", False
    except MCPTokenResponseError as exc:
        logger.warning("MCP authorization failed for {} (HTTP {})", name, exc.status_code)
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
        logger.warning("MCP authorization failed for {} ({})", name, type(exc).__name__)
    return "暂时无法获取授权链接，请稍后重试。", False


async def authorize_mcp(loop: "AgentLoop", message: InboundMessage) -> CommandReply:
    """按当前用户的可见范围并发请求授权链接，汇总为一条聊天回复。"""
    context = FilterContext(channel=message.channel, org=loop.user_organization, user_id=message.user_id)
    servers = [
        (name, config) for name, config in iter_visible_mcp_servers(settings.tool, context)
        if config.oauth2 is not None
    ]
    if not servers:
        return CommandReply(type=CommandReplyType.RAW, content="当前没有可用的 OAuth2 MCP 服务。")

    async with mcp_token_client(message.user_id) as client:
        results = await asyncio.gather(*(_resolve(client, name) for name, _ in servers))

    lines = ["| MCP 名称 | 授权链接 | 描述 | 需要内网 |", "| --- | --- | --- | --- |"]
    rows = sorted(
        zip(servers, results, strict=True),
        key=lambda row: (row[1] is None, row[0][0].casefold()),
    )
    for (name, config), result in rows:
        authorization, requires_intranet = result if result is not None else ("已授权", False)
        description = " ".join(config.description.split())
        if len(description) > _DESCRIPTION_LIMIT:
            description = description[:_DESCRIPTION_LIMIT - 1].rstrip() + "…"
        description = markdown_inline_text(description) or "—"
        intranet = "✓" if requires_intranet else ""
        lines.append(f"| {markdown_inline_text(name)} | {authorization} | {description} | {intranet} |")
    return CommandReply(type=CommandReplyType.MARKDOWN, content="\n".join(lines))

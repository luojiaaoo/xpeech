"""Network URL validation utilities."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from urllib.parse import urlparse

import httpx


def validate_url_target(url: str) -> tuple[bool, str]:
    """Validate that a URL has an HTTP(S) scheme and hostname.

    Returns (ok, error_message).  When ok is True, error_message is empty.
    """
    try:
        p = urlparse(url)
    except ValueError as e:
        return False, str(e)

    if p.scheme not in ("http", "https"):
        return False, f"Only http/https allowed, got '{p.scheme or 'none'}'"
    if not p.netloc:
        return False, "Missing domain"

    hostname = p.hostname
    if not hostname:
        return False, "Missing hostname"

    return True, ""


def https_url(url: str) -> httpx.URL:
    """只接受带主机名的 HTTPS 地址，禁止内嵌凭据和片段。"""
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL:
        raise ValueError("Invalid HTTPS URL") from None
    if parsed.scheme != "https" or not parsed.host or parsed.userinfo or "#" in url:
        raise ValueError("An HTTPS URL without credentials or a fragment is required")
    return parsed


async def _addresses(url: httpx.URL) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    """解析域名的所有地址，避免只检查第一个 DNS 结果。"""
    records = await asyncio.get_running_loop().getaddrinfo(url.host, url.port or 443, type=socket.SOCK_STREAM)
    return [ipaddress.ip_address(record[4][0]) for record in records]


async def check_oauth_target(resource: str, target: str) -> None:
    """内网 MCP 信任其 OAuth 服务。公网 MCP 的发现地址和重定向必须指向公网。"""
    mcp = https_url(resource)
    url = https_url(target)
    if mcp.host == url.host:
        return
    addresses = await _addresses(mcp)
    if addresses and all(ip.is_private for ip in addresses):
        return
    targets = await _addresses(url)
    if not targets or any(not ip.is_global or ip.is_multicast for ip in targets):
        raise ValueError("Public MCP cannot access a private OAuth destination")

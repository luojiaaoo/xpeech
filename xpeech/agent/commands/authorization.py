"""Format OAuth authorization links for chat clients."""

import re

import httpx


def markdown_inline_text(value: str) -> str:
    """Escape inline formatting and table separators in one line of text."""
    return re.sub(r"([\\|`*_\[\]~])", r"\\\1", " ".join(value.split()))


def authorization_link(label: str, result: dict) -> str | None:
    address = result.get("authorization_url")
    if not isinstance(address, str):
        return None
    url = httpx.URL(address)
    if url.scheme != "https" or not url.host or url.userinfo:
        return None
    link_url = str(url).replace("(", "%28").replace(")", "%29").replace("|", "%7C")
    link = f"[{label}]({link_url})"
    user_code = result.get("user_code")
    if isinstance(user_code, str) and user_code:
        link += f" 请在授权页面输入用户码 {markdown_inline_text(user_code)}。"
    return link

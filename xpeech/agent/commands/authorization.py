"""Format device authorization links for chat clients."""

import httpx


def authorization_link(label: str, result: dict) -> str | None:
    address = result.get("authorization_url")
    if not isinstance(address, str):
        return None
    url = httpx.URL(address)
    if url.scheme != "https" or not url.host or url.userinfo:
        return None
    link_url = str(url).replace("(", "%28").replace(")", "%29")
    link = f"[{label}]({link_url})"
    user_code = result.get("user_code")
    if isinstance(user_code, str) and user_code:
        link += f" 请在授权页面输入用户码 {user_code}。"
    return link

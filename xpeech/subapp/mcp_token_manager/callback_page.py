"""Self-contained browser result page for MCP OAuth2 callbacks."""

from base64 import b64encode
from hashlib import sha256

from fastapi.responses import HTMLResponse

_STYLE = """
body {
    box-sizing: border-box;
    margin: 0;
    min-height: 100vh;
    min-height: 100svh;
    display: grid;
    place-items: center;
    padding: 24px;
    background: #fafaf9;
    color: #1c2420;
    font-family: system-ui, "PingFang SC", "Microsoft YaHei", sans-serif;
}

main { text-align: center; }

.status-icon {
    display: grid;
    place-items: center;
    width: 48px;
    height: 48px;
    margin: 0 auto 20px;
    border-radius: 50%;
    background: #e7f2eb;
    color: #25734d;
    font-size: 1.375rem;
    font-weight: 600;
    line-height: 1;
}

.status-icon.incomplete {
    background: #f8efdf;
    color: #8c571c;
}

h1 {
    margin: 0 0 8px;
    font-size: 1.625rem;
    font-weight: 650;
    line-height: 1.35;
}

p {
    margin: 0;
    color: #5c655f;
    font-size: 0.9375rem;
    line-height: 1.6;
}
"""
_STYLE_HASH = b64encode(sha256(_STYLE.encode()).digest()).decode("ascii")


def authorization_result_page(success: bool) -> HTMLResponse:
    """显示固定的授权结果和操作提示。"""
    if success:
        status_class, icon, title = "success", "✓", "授权成功"
    else:
        status_class, icon, title = "incomplete", "!", "授权未完成"

    return HTMLResponse(
        f"""<!doctype html>
<html lang="zh-CN">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>{title}</title>
    <style>{_STYLE}</style>
</head>
<body>
    <main>
        <div class="status-icon {status_class}" aria-hidden="true">{icon}</div>
        <h1>{title}</h1>
        <p>请返回原页面。</p>
    </main>
</body>
</html>""",
        status_code=200 if success else 400,
        headers={
            "Cache-Control": "no-store",
            "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": f"default-src 'none'; style-src 'sha256-{_STYLE_HASH}'",
        },
    )

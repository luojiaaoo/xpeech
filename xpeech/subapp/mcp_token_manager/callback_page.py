"""Self-contained browser result page for MCP OAuth2 callbacks."""

from base64 import b64encode
from hashlib import sha256

from fastapi.responses import HTMLResponse


_STYLE = """
* { box-sizing: border-box; }

body {
    --accent: #126752;
    --tint: #e2f5ed;
    --halo: #eff9f4;
    --glow: #d2eee2;
    margin: 0;
    min-height: 100vh;
    min-height: 100svh;
    display: grid;
    place-items: center;
    padding: 24px 16px;
    background:
        radial-gradient(ellipse at 50% 12%, var(--glow), transparent 65%),
        radial-gradient(#d6dce2 0.65px, transparent 0.65px) 0 0 / 18px 18px,
        #f5f7f9;
    color: #17212a;
    font-family: system-ui, "PingFang SC", "Microsoft YaHei", sans-serif;
}

body.incomplete {
    --accent: #92500e;
    --tint: #fff0d7;
    --halo: #fff8ed;
    --glow: #f8e7d2;
}

main { width: min(100%, 28rem); }

.brand {
    margin: 0 0 16px;
    color: #374651;
    font-size: 0.875rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-align: center;
}

.card {
    padding: clamp(24px, 7vw, 40px);
    border: 1px solid #dfe6eb;
    border-radius: 24px;
    background: #fff;
    box-shadow: 0 22px 60px -28px #182b4b4d, 0 4px 10px #182b4b08;
    text-align: center;
}

.status-icon {
    display: grid;
    place-items: center;
    width: 56px;
    height: 56px;
    margin: 5px auto 24px;
    border-radius: 50%;
    background: var(--tint);
    box-shadow: 0 0 0 6px var(--halo);
    color: var(--accent);
    font-size: 1.75rem;
    font-weight: 700;
    line-height: 1;
}

h1 {
    margin: 0 0 24px;
    font-size: clamp(1.5rem, 5vw, 1.875rem);
    line-height: 1.3;
}

.next-step {
    padding: 14px 16px;
    border-radius: 12px;
    background: #f4f6f8;
    color: #41505c;
    text-align: left;
    overflow-wrap: anywhere;
}

.next-step h2 {
    margin: 0 0 4px;
    color: #273642;
    font-size: 0.875rem;
    line-height: 1.5;
}

.next-step p { margin: 0; font-size: 0.9375rem; line-height: 1.7; }

code {
    padding: 2px 5px;
    border-radius: 4px;
    background: var(--tint);
    color: var(--accent);
    font-size: 0.9em;
}
"""
_STYLE_HASH = b64encode(sha256(_STYLE.encode()).digest()).decode("ascii")


def authorization_result_page(success: bool) -> HTMLResponse:
    """显示固定的授权结果和操作提示。"""
    if success:
        status_class, icon, title = "success", "✓", "MCP 授权成功"
        detail = "请返回原对话，重新发送刚才的消息。"
    else:
        status_class, icon, title = "incomplete", "!", "MCP 授权未完成"
        detail = "请返回原对话，发送 <code>/mcp-auth</code> 重新获取授权链接。"

    return HTMLResponse(
        f"""<!doctype html>
<html lang="zh-CN">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>{title} · Xpeech</title>
    <style>{_STYLE}</style>
</head>
<body class="{status_class}">
    <main>
        <p class="brand">Xpeech</p>
        <div class="card">
            <div class="status-icon" aria-hidden="true">{icon}</div>
            <h1>{title}</h1>
            <section class="next-step">
                <h2>下一步</h2>
                <p>{detail}</p>
            </section>
        </div>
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

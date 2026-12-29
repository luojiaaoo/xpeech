from .server import app
from . import api # noqa

import uvicorn


def run(host="0.0.0.0", port=7878, *, feishu_url: str, token_manager_url: str):
    app.state.feishu_url = feishu_url
    app.state.token_manager_url = token_manager_url
    uvicorn.run(
        app=app,
        host=host,
        port=port,
        reload=False,
        reload_includes=None,
        reload_excludes=None,
        workers=1,
        access_log=True,
        lifespan="on",
    )

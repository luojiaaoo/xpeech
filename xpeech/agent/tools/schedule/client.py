"""HTTP calls from Agent tools to the Feishu channel task API."""

from typing import Any

from httpx import AsyncClient

from ....utils.jwt_auth import FEISHU_SCHEDULE_AUDIENCE, InternalUserToken, create_token


async def feishu_request(
    method: str,
    path: str,
    *,
    user_id: str,
    payload: dict[str, Any] | None = None,
) -> Any:
    from ...server.server import app

    feishu_url = app.state.feishu_url
    token = create_token(InternalUserToken(user_id, FEISHU_SCHEDULE_AUDIENCE))
    headers = {"Authorization": f"Bearer {token}"}
    async with AsyncClient(timeout=60) as client:
        response = await client.request(
            method,
            f"{feishu_url}{path}",
            headers=headers,
            json=payload,
        )
    if response.status_code in {400, 404}:
        raise ValueError(response.json()["detail"])
    response.raise_for_status()
    return response.json() if response.content else None

"""HTTP client for the internal Mem0 service."""

import anyio
import httpx
from loguru import logger
from pydantic import TypeAdapter

from ..config.settings import Mem0Config
from ..utils.internal_jwt import create_internal_access_token

MEM0_TEXT_LIMIT = 4000
MEM0_SEARCH_LIMIT = 5
_memory_list = TypeAdapter(list[str])


class Mem0Client:
    def __init__(self, config: Mem0Config):
        self._config = config

    async def recall(self, user_id: str, text: str) -> list[str]:
        response = await self._post("search", user_id, text, timeout=self._config.search_timeout)
        if response is None:
            return []
        try:
            memories = _memory_list.validate_json(response.content)
        except ValueError:
            logger.warning("Mem0 search returned an invalid response")
            return []
        return [memory[:1000] for memory in memories[:MEM0_SEARCH_LIMIT] if memory.strip()]

    async def remember(self, user_id: str, text: str) -> None:
        await self._post("remember", user_id, text, timeout=self._config.write_timeout)

    async def _post(self, operation: str, user_id: str, text: str, *, timeout: float) -> httpx.Response | None:
        text = text.strip()[:MEM0_TEXT_LIMIT]
        if not text:
            return None
        try:
            with anyio.fail_after(timeout):
                async with httpx.AsyncClient(base_url=self._config.api_base, trust_env=False) as client:
                    response = await client.post(
                        f"/{operation}",
                        json={"user_id": user_id, "text": text},
                        headers={"Authorization": f"Bearer {create_internal_access_token()}"},
                        timeout=timeout,
                    )
                    response.raise_for_status()
                    return response
        except (httpx.HTTPError, TimeoutError) as exc:
            logger.warning("Mem0 {} failed ({})", operation, type(exc).__name__)
            return None

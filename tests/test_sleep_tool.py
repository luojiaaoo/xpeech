import asyncio
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from xpeech.agent.tools.helper import as_tool
from xpeech.agent.tools.sleep import SleepArgs, sleep


def test_sleep_schema_and_bounds():
    schema = as_tool(sleep)["function"]["parameters"]
    seconds = schema["properties"]["seconds"]
    assert seconds["type"] == "integer"
    assert seconds["minimum"] == 1
    assert seconds["maximum"] == 30
    assert schema["required"] == ["seconds"]
    for value in (0, 31):
        with pytest.raises(ValidationError):
            SleepArgs(seconds=value)
    assert SleepArgs(seconds=1).seconds == 1
    assert SleepArgs(seconds=30).seconds == 30


@pytest.mark.asyncio
async def test_sleep_waits_without_blocking(monkeypatch):
    wait = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", wait)
    assert await sleep(SleepArgs(seconds=3)) == "已等待 3 秒。"
    wait.assert_awaited_once_with(3)


@pytest.mark.asyncio
async def test_sleep_can_be_cancelled():
    task = asyncio.create_task(sleep(SleepArgs(seconds=30)))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

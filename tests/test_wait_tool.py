import asyncio
import json

import pytest
import pytest_asyncio
from pydantic import BaseModel

from xpeech.agent.model_anomaly import ModelAnomalyGuard
from xpeech.agent.tool_executor import ToolExecutor, ToolTasks
from xpeech.agent.tools.wrappers.background import build_yield_tool, wait_tool
from xpeech.agent.tools.helper import as_tool
from xpeech.provider.schema import ToolCallRequest


class Args(BaseModel):
    query: str


@pytest_asyncio.fixture
async def tasks():
    pool = ToolTasks()
    try:
        yield pool
    finally:
        await pool.close()


def invoke(executor, tasks, func, call_id="call", **args):
    return executor.execute_one(
        ToolCallRequest(id=call_id, name=func.__name__, arguments=args),
        tool_call_funcs={func.__name__: func}, tool_tasks=tasks,
    )


@pytest.mark.asyncio
async def test_initial_yield_repeated_wait_and_single_collection(tmp_path, tasks):
    executor = ToolExecutor(tmp_path, 1000)
    release = asyncio.Event()
    calls = []

    async def lookup(args: Args):
        """Find matches."""
        calls.append(args.model_dump())
        await release.wait()
        return "found"

    lookup = build_yield_tool(lookup)
    schema = as_tool(lookup)["function"]["parameters"]
    assert schema["properties"]["yield_time_ms"]["type"] == "integer"
    first = await asyncio.wait_for(invoke(executor, tasks, lookup, query="a", yield_time_ms=5), 1)
    receipt = json.loads(first.value)
    assert first.succeeded and receipt["status"] == "running"
    task_id = receipt["task_id"]
    waits = {"task_id": task_id, "yield_time_ms": 1}
    guard = ModelAnomalyGuard()
    for _ in range(4):
        pending = await invoke(executor, tasks, wait_tool, **waits)
        guard.observe_tool_calls([pending.call])
        assert json.loads(pending.value) == receipt
    assert guard.prepare_messages([]) == []
    other = await invoke(executor, ToolTasks(), wait_tool, **waits)
    assert not other.succeeded
    release.set()
    results = await asyncio.gather(*(
        invoke(executor, tasks, wait_tool, call_id=str(i), task_id=task_id) for i in range(2)
    ))
    [collected] = [result for result in results if result.succeeded]
    assert collected.call.name == "wait_tool" and collected.value == "found"
    assert not (await invoke(executor, tasks, wait_tool, **waits)).succeeded
    assert calls == [{"query": "a"}]


@pytest.mark.asyncio
async def test_fixed_wait_is_hidden_and_cannot_be_overridden(tmp_path, tasks):
    async def lookup(args: Args):
        """Find matches."""
        return args.query

    executor = ToolExecutor(tmp_path, 1000)
    fixed = build_yield_tool(lookup, yield_time_ms=0)
    assert "yield_time_ms" not in as_tool(fixed)["function"]["parameters"]["properties"]
    first = await invoke(executor, tasks, fixed, query="q", yield_time_ms=1000)
    final = await invoke(executor, tasks, wait_tool, task_id=json.loads(first.value)["task_id"])
    assert final.succeeded and final.value == "q"
    fast = await invoke(executor, tasks, build_yield_tool(lookup), query="q")
    assert fast.succeeded and fast.value == "q"


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [-1, True, 1.2, 300_001, "20"])
async def test_invalid_yield_does_not_start_work(tmp_path, tasks, invalid):
    calls = []

    async def tool():
        calls.append(1)
        return "ok"

    result = await invoke(ToolExecutor(tmp_path, 1000), tasks, build_yield_tool(tool), yield_time_ms=invalid)
    assert not result.succeeded and "yield_time_ms" in result.value
    assert not calls


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["error", "timeout", "large", "image"])
async def test_wait_preserves_timeout_errors_and_original_output(tmp_path, tasks, outcome):
    executor = ToolExecutor(tmp_path, 1000, max_tool_timeout=0.05 if outcome == "timeout" else 3)
    image = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AQ=="}, "_meta": "image"}]

    async def original():
        if outcome == "error":
            raise RuntimeError("failed action")
        if outcome == "timeout":
            await asyncio.Event().wait()
        return image if outcome == "image" else "x" * 1200

    first = await invoke(executor, tasks, build_yield_tool(original), yield_time_ms=0)
    task_id = json.loads(first.value)["task_id"]
    final = await asyncio.wait_for(invoke(executor, tasks, wait_tool, call_id="wait", task_id=task_id), 2)
    assert final.call.id == "wait"
    assert final.succeeded == (outcome in {"large", "image"})
    if outcome == "large":
        assert "Full result saved to:" in final.value
        [path] = (tmp_path / "tool-results").rglob("*.txt")
        assert path.name.startswith("original-") and path.read_text(encoding="utf8") == "x" * 1200
    elif outcome == "image":
        assert final.value == image
    else:
        assert ("timed out" if outcome == "timeout" else "failed action") in final.value

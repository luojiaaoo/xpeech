import asyncio
import json
from types import SimpleNamespace

import pytest
import pytest_asyncio
from pydantic import BaseModel

from xpeech.agent.loop import AgentLoop
from xpeech.agent.model_anomaly import ModelAnomalyGuard
from xpeech.agent.tool_executor import ToolExecutor
from xpeech.agent.tools.helper import as_tool, get_tool_model_cls
from xpeech.agent.tools.postprocess import PostProcessRequest, SendFileRequest, YieldRequest
from xpeech.agent.tools.wait_tool import ToolTasks, WaitToolArgs, wait_tool
from xpeech.agent.tools.wrappers import register_tool
from xpeech.agent.tools.wrappers.background import build_yield_tool
from xpeech.provider.openai_provider import OpenAIProvider
from xpeech.provider.schema import LLMParameters, ToolCallRequest


class Args(BaseModel):
    query: str


@pytest_asyncio.fixture
async def tasks():
    pool = ToolTasks()
    try:
        yield pool
    finally:
        await pool.close()


async def invoke(executor, tasks, func, call_id="call", **args):
    loop = AgentLoop.__new__(AgentLoop)
    loop.tool_executor = executor
    call = ToolCallRequest(id=call_id, name=func.__name__, arguments=args)
    response = SimpleNamespace(content="", tool_call_funcs={func.__name__: func}, tool_calls=[call])
    events = [
        event async for event in loop.tool_call(
            response, [], 0, "user", "session", "Alice", channel="test", tool_tasks=tasks,
        )
    ]
    [result] = [json.loads(event["context"]) for event in events if event["event"] == "tool_call_result"]
    return SimpleNamespace(call=call, succeeded=result["success"], value=result["result"], events=events)


@pytest.mark.asyncio
async def test_provider_preserves_postprocess_requests(tmp_path, tasks, make_openai_sdk_client):
    assert issubclass(YieldRequest, PostProcessRequest)
    assert not issubclass(WaitToolArgs, PostProcessRequest)

    async def lookup(args: Args):
        """Find matches."""
        return args.query

    provider = OpenAIProvider(client=make_openai_sdk_client(), default_model="test", parameters=LLMParameters())
    register_tool(provider, lookup, background=True)
    register_tool(provider, wait_tool)
    parameters = provider.default_tools["wait_tool"].tool_json["function"]["parameters"]
    assert set(parameters["properties"]) == {"task_id", "yield_time_ms"}
    executor = ToolExecutor(tmp_path, 1000)
    first = await invoke(executor, tasks, provider.default_tools["lookup"].func, query="found", yield_time_ms=0)
    assert first.succeeded
    task_id = json.loads(first.value)["task_id"]
    result = await invoke(executor, tasks, provider.default_tools["wait_tool"].func, task_id=task_id)
    assert result.succeeded and result.value == "found"


@pytest.mark.asyncio
async def test_executor_only_yields_when_first_wait_expires(tmp_path, tasks):
    executor = ToolExecutor(tmp_path, 1000)
    release = asyncio.Event()
    calls = []

    async def lookup(args: Args):
        calls.append(args.query)
        if args.query == "slow":
            await release.wait()
        return args.query

    wrapped = build_yield_tool(lookup)

    async def execute(query, ms):
        return await executor.execute_one(
            ToolCallRequest(id=query, name="lookup", arguments={"query": query, "yield_time_ms": ms}),
            tool_call_funcs={"lookup": wrapped}, tool_tasks=tasks,
        )

    fast = await execute("fast", 1000)
    assert fast.succeeded and fast.value == "fast"
    slow = await execute("slow", 5)
    assert slow.succeeded and isinstance(slow.value, YieldRequest)
    assert not slow.value.task.done()
    assert calls == ["fast", "slow"]
    receipt = json.loads(tasks.register(slow.value.task))
    release.set()
    assert await tasks.wait(receipt["task_id"], 1000) == "slow"
    assert calls == ["fast", "slow"]


@pytest.mark.asyncio
async def test_initial_waits_run_concurrently(tmp_path, tasks):
    agent = AgentLoop.__new__(AgentLoop)
    agent.tool_executor = ToolExecutor(tmp_path, 1000)
    both_started = asyncio.Barrier(2)

    async def lookup(args: Args):
        await both_started.wait()
        return args.query

    response = SimpleNamespace(
        content="", tool_call_funcs={"lookup": build_yield_tool(lookup)},
        tool_calls=[ToolCallRequest(id=q, name="lookup", arguments={"query": q}) for q in ("a", "b")],
    )
    async with asyncio.timeout(2):
        results = [
            json.loads(event["context"]) async for event in agent.tool_call(
                response, [], 0, "user", "session", "Alice", channel="test", tool_tasks=tasks,
            ) if event["event"] == "tool_call_result"
        ]
    assert {r["tool_call_id"]: r["result"] for r in results} == {"a": "a", "b": "b"}


@pytest.mark.asyncio
@pytest.mark.parametrize("yield_time_ms", [0, 10_000])
async def test_close_batch_cancels_work_before_handoff(tmp_path, tasks, yield_time_ms):
    started, stopped = asyncio.Event(), asyncio.Event()

    async def fast():
        return "ready"

    async def slow():
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    executions = ToolExecutor(tmp_path, 1000).execute(
        [
            ToolCallRequest(id="1", name="fast", arguments={}),
            ToolCallRequest(id="2", name="slow", arguments={"yield_time_ms": yield_time_ms}),
        ],
        tool_call_funcs={"fast": fast, "slow": build_yield_tool(slow)}, tool_tasks=tasks,
    )
    async with asyncio.timeout(2):
        assert (await anext(executions)).value == "ready"
        await started.wait()
        await executions.aclose()
    assert stopped.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred", [False, True])
async def test_yield_dispatches_file_request_on_collection(tmp_path, tasks, deferred):
    executor = ToolExecutor(tmp_path, 1000)
    release = asyncio.Event()

    async def export():
        if deferred:
            await release.wait()
        return SendFileRequest(source="report.pdf")

    first = await invoke(executor, tasks, build_yield_tool(export), yield_time_ms=0 if deferred else 1000)
    if deferred:
        assert [event["event"] for event in first.events] == ["tool_call", "tool_call_result"]
        release.set()
        task_id = json.loads(first.value)["task_id"]
        result = await invoke(executor, tasks, wait_tool, task_id=task_id)
    else:
        result = first
    assert [event["event"] for event in result.events] == ["tool_call", "send_file", "tool_call_result"]
    assert result.events[1]["context"] == "report.pdf"
    assert result.succeeded and result.value == "文件已发送：report.pdf"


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
async def test_wait_time_is_selected_per_call():
    async def lookup(args: Args):
        """Find matches."""
        return args.query

    wrapped = build_yield_tool(lookup)
    model = get_tool_model_cls(wrapped).model_cls
    immediate = await wrapped(model(query="a", yield_time_ms=0))
    default = await wrapped(model(query="b"))
    assert isinstance(immediate, YieldRequest)
    assert await immediate.task == "a"
    assert model(query="b").yield_time_ms == 10_000
    assert default == "b"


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

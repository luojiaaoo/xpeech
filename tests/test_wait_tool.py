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
from xpeech.agent.tools.wait_tool import ToolTaskError, ToolTasks, WaitToolArgs, wait_tool
from xpeech.agent.tools.wrappers import ExecutionConfirmationParam, ExecutionDecision, background, register_tool, wrap_tool
from xpeech.config.settings import settings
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

    release = asyncio.Event()

    async def lookup(args: Args):
        """Find matches."""
        await release.wait()
        return args.query

    provider = OpenAIProvider(client=make_openai_sdk_client(), default_model="test", parameters=LLMParameters())
    register_tool(provider, lookup, background=True)
    register_tool(provider, wait_tool)
    assert get_tool_model_cls(wait_tool).has_tool_tasks
    lookup_parameters = provider.default_tools["lookup"].tool_json["function"]["parameters"]
    assert set(lookup_parameters["properties"]) == {"query", "yield_time_seconds"}
    parameters = provider.default_tools["wait_tool"].tool_json["function"]["parameters"]
    assert set(parameters["properties"]) == {"task_id", "yield_time_seconds"}
    maximum = max(1, int(settings.tool.max_tool_timeout))
    for schema in (lookup_parameters, parameters):
        field = schema["properties"]["yield_time_seconds"]
        assert (field["minimum"], field["maximum"]) == (1, maximum)
    assert WaitToolArgs(task_id="test").yield_time_seconds == min(30, maximum)
    executor = ToolExecutor(tmp_path, 1000)
    first = await invoke(executor, tasks, provider.default_tools["lookup"].func, query="found", yield_time_seconds=1)
    assert first.succeeded
    task_id = json.loads(first.value)["task_id"]
    release.set()
    result = await invoke(executor, tasks, provider.default_tools["wait_tool"].func, task_id=task_id)
    assert result.succeeded and result.value == "found"


@pytest.mark.asyncio
async def test_yield_window_starts_after_approval(tmp_path, tasks, make_openai_sdk_client):
    async def approve(_):
        await asyncio.sleep(1.1)
        return ExecutionDecision.ALLOW

    async def lookup():
        """Find matches."""
        return "found"

    provider = OpenAIProvider(client=make_openai_sdk_client(), default_model="test", parameters=LLMParameters())
    register_tool(
        provider, lookup, background=True,
        requires_confirmation=ExecutionConfirmationParam(callback=approve),
    )
    executor = ToolExecutor(tmp_path, 1000)
    tool = provider.default_tools["lookup"]
    assert "tool_tasks" not in tool.tool_json["function"]["parameters"]["properties"]
    result = await invoke(executor, tasks, tool.func, execution_description="lookup", yield_time_seconds=1)
    assert result.succeeded and result.value == "found"


@pytest.mark.asyncio
async def test_same_task_id_in_two_sessions_is_isolated(tmp_path, monkeypatch):
    from uuid import UUID

    monkeypatch.setattr("xpeech.agent.tools.wait_tool.uuid4", lambda: UUID(int=1))
    executor = ToolExecutor(tmp_path, 1000)
    tasks = background.acquire_tool_tasks("alice", "first")
    other = background.acquire_tool_tasks("alice", "second")

    release = asyncio.Event()

    async def lookup(args: Args):
        await release.wait()
        return args.query

    wrapped = wrap_tool(lookup, background=True)
    try:
        first, second = await asyncio.gather(
            invoke(executor, tasks, wrapped, query="first", yield_time_seconds=1),
            invoke(executor, other, wrapped, query="second", yield_time_seconds=1),
        )
        task_id = json.loads(first.value)["task_id"]
        assert task_id == json.loads(second.value)["task_id"]
        release.set()
        assert (await invoke(executor, tasks, wait_tool, task_id=task_id)).value == "first"
        assert (await invoke(executor, other, wait_tool, task_id=task_id)).value == "second"
    finally:
        await background.close_all_tool_tasks()


@pytest.mark.asyncio
async def test_session_tasks_isolate_users_and_close_on_shutdown():
    tasks = []
    for user in ("alice", "bob"):
        task = asyncio.create_task(asyncio.Event().wait())
        tasks.append(task)
        pool = background.acquire_tool_tasks(user, "shared-id")
        pool.register(task)
        background.release_tool_tasks(user, "shared-id")
    assert background.SESSION_TOOL_TASKS["alice", "shared-id"] is not background.SESSION_TOOL_TASKS["bob", "shared-id"]
    await background.close_all_tool_tasks()
    assert all(task.cancelled() for task in tasks)
    assert not background.SESSION_TOOL_TASKS


def register_background_task(pool, release):
    async def run():
        await release.wait()
        return SimpleNamespace(succeeded=True, value="done")

    task = asyncio.create_task(run())
    task_id = json.loads(pool.register(task))["task_id"]
    return task_id, task


@pytest.mark.asyncio
@pytest.mark.parametrize(("completed_index", "evicted_index"), [(1, 1), (55, 55), (56, 0)])
async def test_session_capacity_prefers_completed_tasks_and_protects_latest_eight(tasks, completed_index, evicted_index):
    running = asyncio.Event()
    finished = asyncio.Event()
    entries = [
        register_background_task(tasks, finished if index in (completed_index, completed_index + 1, 63) else running)
        for index in range(64)
    ]
    finished.set()
    await entries[completed_index][1]
    assert all(tasks.is_registered(task) for _, task in entries)

    register_background_task(tasks, running)
    with pytest.raises(ToolTaskError, match="evicted"):
        await tasks.wait(entries[evicted_index][0], 1)
    await asyncio.sleep(0)
    assert entries[0][1].cancelled() == (evicted_index == 0)
    assert await tasks.wait(entries[63][0], 1) == "done"
    assert all(tasks.is_registered(task) for i, (_, task) in enumerate(entries) if i not in (evicted_index, 63))


@pytest.mark.asyncio
async def test_poll_refreshes_recency_across_turns():
    key = ("alice", "session")
    running = asyncio.Event()
    pool = background.acquire_tool_tasks(*key)
    try:
        entries = [register_background_task(pool, running) for _ in range(64)]
        background.release_tool_tasks(*key)
        assert background.acquire_tool_tasks(*key) is pool
        first_id, first = entries[0]
        assert json.loads(await pool.wait(first_id, 1))["status"] == "running"
        register_background_task(pool, running)
        with pytest.raises(ToolTaskError, match="evicted"):
            await pool.wait(entries[1][0], 1)
        running.set()
        assert await pool.wait(first_id, 1) == "done"
        assert not first.cancelled()
        assert entries[1][1].cancelled()
    finally:
        await background.close_session_tool_tasks(*key)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_wait", [False, True])
async def test_capacity_skips_tasks_with_active_waiters(tasks, cancel_wait):
    running = asyncio.Event()
    first_id, first = register_background_task(tasks, running)
    waiters = [asyncio.create_task(tasks.wait(first_id, 30)) for _ in range(2)]
    await asyncio.sleep(0)
    waiters[0].cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiters[0]
    if cancel_wait:
        waiters[1].cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiters[1]

    entries = [register_background_task(tasks, running) for _ in range(64)]
    running.set()
    await asyncio.gather(first, entries[0][1], return_exceptions=True)
    assert first.cancelled() == cancel_wait
    assert entries[0][1].cancelled() == (not cancel_wait)
    if not cancel_wait:
        assert await waiters[1] == "done"


@pytest.mark.asyncio
async def test_capacity_lets_waiter_collect_finished_task_before_cancelling_other_work(tasks):
    finished = asyncio.Event()
    running = asyncio.Event()
    task_id, first = register_background_task(tasks, finished)
    waiter = asyncio.create_task(tasks.wait(task_id, 30))
    await asyncio.sleep(0)
    entries = [register_background_task(tasks, running) for _ in range(63)]
    finished.set()
    await asyncio.sleep(0)
    assert first.done() and not waiter.done()
    register_background_task(tasks, running)
    assert await waiter == "done"
    assert all(not task.done() for _, task in entries)


@pytest.mark.asyncio
async def test_capacity_is_soft_when_all_candidates_are_in_use(tasks):
    running = asyncio.Event()
    entries = [register_background_task(tasks, running) for _ in range(64)]
    waiters = [asyncio.create_task(tasks.wait(task_id, 30)) for task_id, _ in entries]
    await asyncio.sleep(0)
    new_id, _ = register_background_task(tasks, running)
    running.set()
    assert await asyncio.gather(*waiters) == ["done"] * 64
    assert await tasks.wait(new_id, 1) == "done"


@pytest.mark.asyncio
async def test_wait_timeout_preserves_task_and_original_output(tmp_path, tasks, make_openai_sdk_client):
    provider = OpenAIProvider(client=make_openai_sdk_client(), default_model="test", parameters=LLMParameters())
    register_tool(provider, wait_tool)
    executor = ToolExecutor(tmp_path, 20, max_tool_timeout=0.05)
    release = asyncio.Event()

    async def original():
        await release.wait()
        return "x" * 100

    first = await invoke(ToolExecutor(tmp_path, 500), tasks, wrap_tool(original, background=True), yield_time_seconds=1)
    task_id = json.loads(first.value)["task_id"]
    wait = provider.default_tools["wait_tool"].func
    timed_out = await invoke(executor, tasks, wait, task_id=task_id, yield_time_seconds=1)
    assert not timed_out.succeeded and timed_out.value == "Tool call timed out after 0.05s"

    release.set()
    result = await invoke(executor, tasks, wait, task_id=task_id)
    assert result.succeeded and result.value == "x" * 100
    assert not (tmp_path / "tool-results").exists()


@pytest.mark.asyncio
async def test_executor_only_yields_when_first_wait_expires(tmp_path, tasks):
    executor = ToolExecutor(tmp_path, 1000)
    release = asyncio.Event()
    calls = []
    running = {}

    async def lookup(args: Args):
        running[args.query] = asyncio.current_task()
        calls.append(args.query)
        if args.query == "slow":
            await release.wait()
        return args.query

    wrapped = wrap_tool(lookup, background=True)

    calls_to_run = [
        ToolCallRequest(id=query, name="lookup", arguments={"query": query, "yield_time_seconds": 1})
        for query in ("fast", "slow")
    ]
    async for result in executor.execute(calls_to_run, tool_call_funcs={"lookup": wrapped}, tool_tasks=tasks):
        if result.call.id == "fast":
            assert result.succeeded and result.value == "fast"
        else:
            assert result.succeeded and isinstance(result.value, YieldRequest)
            assert result.duration_seconds >= 0.99
            assert result.value.task is running["slow"]
            assert result.value.task.get_coro().__name__ == "execute_one"
            assert not result.value.task.done()
            receipt = json.loads(tasks.register(result.value.task))
    release.set()
    assert await tasks.wait(receipt["task_id"], 1) == "slow"
    assert calls == ["fast", "slow"]


@pytest.mark.asyncio
async def test_direct_execution_without_task_table_waits_for_original_result(tmp_path):
    async def lookup():
        await asyncio.sleep(0)
        return "done"

    result = await ToolExecutor(tmp_path, 1000).execute_one(
        ToolCallRequest(id="1", name="lookup", arguments={"yield_time_seconds": 1}),
        tool_call_funcs={"lookup": wrap_tool(lookup, background=True)},
    )
    assert result.succeeded and result.value == "done"


@pytest.mark.asyncio
async def test_executor_passes_through_yield_request_unchanged(tmp_path, tasks):
    request = YieldRequest(asyncio.create_task(asyncio.sleep(0, result="found")))

    async def passthrough():
        return request

    result = await ToolExecutor(tmp_path, 1000).execute_one(
        ToolCallRequest(id="1", name="passthrough", arguments={}),
        tool_call_funcs={"passthrough": passthrough}, tool_tasks=tasks,
    )
    assert result.value is request
    assert await result.value.task == "found"


@pytest.mark.asyncio
async def test_closing_another_batch_preserves_pending_handoff(tmp_path, tasks):
    executor = ToolExecutor(tmp_path, 1000)
    release = asyncio.Event()

    async def slow():
        await release.wait()
        return "done"

    first = executor.execute(
        [ToolCallRequest(id="1", name="slow", arguments={"yield_time_seconds": 1})],
        tool_call_funcs={"slow": wrap_tool(slow, background=True)}, tool_tasks=tasks,
    )
    try:
        pending = (await anext(first)).value
        assert [item async for item in executor.execute([], tool_call_funcs={}, tool_tasks=tasks)] == []
        task_id = json.loads(tasks.register(pending.task))["task_id"]
    finally:
        await first.aclose()
    release.set()
    assert await tasks.wait(task_id, 1) == "done"


@pytest.mark.asyncio
async def test_initial_waits_run_concurrently(tmp_path, tasks):
    agent = AgentLoop.__new__(AgentLoop)
    agent.tool_executor = ToolExecutor(tmp_path, 1000)
    both_started = asyncio.Barrier(2)

    async def lookup(args: Args):
        await both_started.wait()
        return args.query

    response = SimpleNamespace(
        content="", tool_call_funcs={"lookup": wrap_tool(lookup, background=True)},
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
@pytest.mark.parametrize("yield_time_seconds", [1, 10])
async def test_close_batch_cancels_work_before_handoff(tmp_path, tasks, yield_time_seconds):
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
            ToolCallRequest(id="2", name="slow", arguments={"yield_time_seconds": yield_time_seconds}),
        ],
        tool_call_funcs={"fast": fast, "slow": wrap_tool(slow, background=True)}, tool_tasks=tasks,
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

    first = await invoke(executor, tasks, wrap_tool(export, background=True), yield_time_seconds=1)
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

    lookup = wrap_tool(lookup, background=True)
    schema = as_tool(lookup)["function"]["parameters"]
    assert schema["properties"]["yield_time_seconds"]["type"] == "integer"
    first = await asyncio.wait_for(invoke(executor, tasks, lookup, query="a", yield_time_seconds=1), 3)
    receipt = json.loads(first.value)
    assert first.succeeded and receipt["status"] == "running"
    task_id = receipt["task_id"]
    waits = {"task_id": task_id, "yield_time_seconds": 1}
    guard = ModelAnomalyGuard()
    started = asyncio.get_running_loop().time()
    for _ in range(4):
        pending = await invoke(executor, tasks, wait_tool, **waits)
        guard.observe_tool_calls([pending.call])
        assert json.loads(pending.value) == receipt
    assert asyncio.get_running_loop().time() - started >= 3.99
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
async def test_wrapped_tool_without_task_pool_returns_directly():
    async def lookup(args: Args):
        """Find matches."""
        return args.query

    wrapped = wrap_tool(lookup, background=True)
    model = get_tool_model_cls(wrapped).model_cls
    immediate = await wrapped(model(query="a", yield_time_seconds=1))
    default = await wrapped(model(query="b"))
    assert immediate == "a"
    assert model(query="b").yield_time_seconds == min(10, max(1, int(settings.tool.max_tool_timeout)))
    assert default == "b"


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [-1, 0, True, 0.5, 1.5, max(1, int(settings.tool.max_tool_timeout)) + 1, "1"])
async def test_invalid_yield_does_not_start_work(tmp_path, tasks, invalid):
    calls = []

    async def tool():
        calls.append(1)
        return "ok"

    executor = ToolExecutor(tmp_path, 1000)
    result = await invoke(executor, tasks, wrap_tool(tool, background=True), yield_time_seconds=invalid)
    assert not result.succeeded and "yield_time_seconds" in result.value
    assert not calls
    result = await invoke(executor, tasks, wait_tool, task_id="test", yield_time_seconds=invalid)
    assert not result.succeeded and "yield_time_seconds" in result.value


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["error", "timeout", "large", "image"])
async def test_wait_preserves_timeout_errors_and_original_output(tmp_path, tasks, outcome):
    executor = ToolExecutor(tmp_path, 1000, max_tool_timeout=2 if outcome == "timeout" else 3)
    image = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AQ=="}, "_meta": "image"}]

    release = asyncio.Event()

    async def original():
        await release.wait()
        if outcome == "error":
            raise RuntimeError("failed action")
        if outcome == "timeout":
            await asyncio.Event().wait()
        return image if outcome == "image" else "x" * 1200

    first = await invoke(executor, tasks, wrap_tool(original, background=True), yield_time_seconds=1)
    task_id = json.loads(first.value)["task_id"]
    release.set()
    final = await asyncio.wait_for(invoke(executor, tasks, wait_tool, call_id="wait", task_id=task_id), 3)
    assert final.call.id == "wait"
    assert final.succeeded == (outcome in {"large", "image"})
    if outcome == "large":
        assert "Full result saved to:" in final.value
        [path] = (tmp_path / "tool-results").rglob("*.txt")
        assert path.name.startswith("original-") and path.read_text(encoding="utf8") == "x" * 1200
    elif outcome == "image":
        assert final.value == image
    elif outcome == "timeout":
        assert final.value == "Tool call timed out after 2s"
    else:
        assert final.value == "RuntimeError: failed action"

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel

from xpeech.agent.loop import AgentLoop
from xpeech.agent.model_anomaly import ModelAnomalyGuard
from xpeech.agent.tool_executor import ToolExecutor
from xpeech.agent.tools.helper import as_tool, get_tool_model_cls
from xpeech.agent.tools.postprocess import (
    ExecutionRequest,
    PostProcessRequest,
    QuestionRequest,
    SendFileRequest,
    WaitRequest,
    YieldRequest,
)
from xpeech.agent.tools.wait_tool import (
    RunningTask,
    StoredResult,
    ToolTaskError,
    WaitToolArgs,
    result_dir,
    running_receipt,
    wait_for_task,
    wait_tool,
)
from xpeech.agent.tools.wrappers import (
    ExecutionConfirmationParam,
    ExecutionDecision,
    background,
    register_tool,
    wrap_tool,
)
from xpeech.config.settings import settings
from xpeech.provider.openai_provider import OpenAIProvider
from xpeech.provider.schema import LLMParameters, ToolCallRequest
from xpeech.utils.answer import QuestionForm, build_execution_confirmation
from xpeech.utils.file_io import LockedFile


class Args(BaseModel):
    query: str


@pytest.fixture(autouse=True)
def session_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(settings.path, "cache_path", tmp_path / "cache")


async def read_result(task_id, wait_ms=1000, user="user", session="session"):
    args = WaitToolArgs(task_id=task_id, yield_time_ms=wait_ms)
    return await wait_for_task(args, user_id=user, session_id=session)


async def invoke(executor, func, call_id="call", session="session", **args):
    loop = AgentLoop.__new__(AgentLoop)
    loop.tool_executor = executor
    call = ToolCallRequest(id=call_id, name=func.__name__, arguments=args)
    response = SimpleNamespace(content="", tool_call_funcs={func.__name__: func}, tool_calls=[call])
    events = [
        event async for event in loop.tool_call(
            response, [], 0, "user", session, "Alice", channel="test",
            not_interactive=False,
        )
    ]
    [result] = [json.loads(event["context"]) for event in events if event["event"] == "tool_call_result"]
    return SimpleNamespace(call=call, succeeded=result["success"], value=result["result"], events=events, payload=result)


@pytest.mark.asyncio
async def test_provider_preserves_postprocess_requests(tmp_path, make_openai_sdk_client):
    assert issubclass(YieldRequest, PostProcessRequest)
    assert issubclass(WaitRequest, PostProcessRequest)
    assert not issubclass(WaitToolArgs, PostProcessRequest)

    release = asyncio.Event()

    async def lookup(args: Args):
        """Find matches."""
        await release.wait()
        return args.query

    provider = OpenAIProvider(client=make_openai_sdk_client(), default_model="test", parameters=LLMParameters())
    register_tool(provider, lookup, background=True)
    register_tool(provider, wait_tool)
    args = WaitToolArgs(task_id="a" * 32)
    assert await wait_tool(args) == WaitRequest(args)
    lookup_parameters = provider.default_tools["lookup"].tool_json["function"]["parameters"]
    assert set(lookup_parameters["properties"]) == {"query", "yield_time_ms"}
    parameters = provider.default_tools["wait_tool"].tool_json["function"]["parameters"]
    assert set(parameters["properties"]) == {"task_id", "yield_time_ms"}
    maximum = max(1000, int(settings.tool.max_tool_timeout * 1000))
    for schema in (lookup_parameters, parameters):
        field = schema["properties"]["yield_time_ms"]
        assert (field["minimum"], field["maximum"]) == (1000, maximum)
    assert WaitToolArgs(task_id="0" * 32).yield_time_ms == min(30_000, maximum)
    executor = ToolExecutor(tmp_path, 1000)
    first = await invoke(executor, provider.default_tools["lookup"].func, query="found", yield_time_ms=1000)
    assert first.succeeded
    task_id = json.loads(first.value)["task_id"]
    pending = await invoke(executor, provider.default_tools["wait_tool"].func, task_id=task_id, yield_time_ms=1000)
    assert pending.payload["background_task_id"] == task_id
    assert pending.value == first.value
    release.set()
    result = await invoke(executor, provider.default_tools["wait_tool"].func, task_id=task_id)
    assert result.succeeded and result.value == "found"


@pytest.mark.asyncio
async def test_yield_window_starts_after_approval(tmp_path, make_openai_sdk_client):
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
    result = await invoke(executor, tool.func, execution_description="lookup", yield_time_ms=1000)
    assert result.succeeded and result.value == "found"


@pytest.mark.asyncio
async def test_same_task_id_in_two_sessions_is_isolated(tmp_path, monkeypatch):
    from uuid import UUID

    monkeypatch.setattr("xpeech.agent.tools.wrappers.background.uuid4", lambda: UUID(int=1))
    executor = ToolExecutor(tmp_path, 1000)

    release = asyncio.Event()

    async def lookup(args: Args):
        await release.wait()
        return args.query

    wrapped = wrap_tool(lookup, background=True)
    first, second = await asyncio.gather(
        invoke(executor, wrapped, query="first", yield_time_ms=1000),
        invoke(executor, wrapped, session="second", query="second", yield_time_ms=1000),
    )
    task_id = json.loads(first.value)["task_id"]
    assert task_id == json.loads(second.value)["task_id"]
    release.set()
    assert (await invoke(executor, wait_tool, task_id=task_id)).value == "first"
    assert (await invoke(executor, wait_tool, session="second", task_id=task_id)).value == "second"


async def register_background_task(release):
    async def run():
        await release.wait()
        return SimpleNamespace(succeeded=True, value="done")

    task = asyncio.create_task(run())
    task_id = await background.save_background_task("user", "session", task)
    return task_id, task


@pytest.mark.asyncio
async def test_results_have_no_capacity_limit_and_are_isolated_by_user_and_session():
    release = asyncio.Event()
    entries = await asyncio.gather(*(register_background_task(release) for _ in range(80)))
    assert all(not task.done() for _, task in entries)
    release.set()
    assert await asyncio.gather(*(read_result(task_id, 5000) for task_id, _ in entries)) == ["done"] * len(entries)
    directory = settings.path.cache_path / "background-tool-results" / "user" / "session=session"
    assert {path.stem for path in directory.glob("*.json")} == {task_id for task_id, _ in entries}
    assert await read_result(entries[0][0]) == "done"
    for user, session in (("user", "other"), ("bob", "session")):
        with pytest.raises(ToolTaskError, match="Unknown"):
            await read_result(entries[0][0], user=user, session=session)


@pytest.mark.asyncio
async def test_background_results_are_local_to_the_backend_cache(tmp_path, monkeypatch):
    release = asyncio.Event()
    task_id, _ = await register_background_task(release)
    release.set()
    assert await read_result(task_id) == "done"

    with monkeypatch.context() as other:
        other.setattr(settings.path, "cache_path", tmp_path / "other-cache")
        with pytest.raises(ToolTaskError, match="Unknown"):
            await read_result(task_id)
    assert await read_result(task_id) == "done"


@pytest.mark.asyncio
async def test_wait_polling_backoff_respects_remaining_time(monkeypatch):
    task_id = "b" * 32
    directory = result_dir("user", "session")
    directory.mkdir(parents=True)
    file = LockedFile(directory / f"{task_id}.json")
    await file.write_text(RunningTask(deadline=time.time() + 60).model_dump_json())
    delays = []

    async def sleep(delay):
        delays.append(delay)

    clock = SimpleNamespace(monotonic=lambda: sum(delays), time=time.time)
    monkeypatch.setattr("xpeech.agent.tools.wait_tool.time", clock)
    monkeypatch.setattr("xpeech.agent.tools.wait_tool.asyncio", SimpleNamespace(sleep=sleep))
    assert isinstance(await read_result(task_id, wait_ms=3500), RunningTask)
    assert delays == pytest.approx([0.16, 0.32, 0.64, 1.0, 1.0, 0.38])


@pytest.mark.asyncio
async def test_wait_reads_external_file_transitions_without_a_local_task():
    task_id = "a" * 32
    directory = result_dir("user", "session")
    directory.mkdir(parents=True)
    file = LockedFile(directory / f"{task_id}.json")
    await file.write_text(RunningTask(deadline=time.time() + 60).model_dump_json())
    reader = asyncio.create_task(read_result(task_id))
    await asyncio.sleep(0.1)
    assert not reader.done()
    await file.write_text(StoredResult(succeeded=True, value="external result").model_dump_json())
    assert await reader == "external result"
    await file.write_text(RunningTask(deadline=0).model_dump_json())
    with pytest.raises(ToolTaskError, match="deadline"):
        await read_result(task_id)


@pytest.mark.asyncio
async def test_wait_cancellation_does_not_interrupt_atomic_save(monkeypatch):
    writing, publish = asyncio.Event(), asyncio.Event()
    write = LockedFile.write_text

    async def delayed_write(file, content):
        writing.set()
        await publish.wait()
        await write(file, content)

    monkeypatch.setattr(LockedFile, "write_text", delayed_write)
    release = asyncio.Event()
    task_id, task = await register_background_task(release)
    release.set()
    await writing.wait()
    try:
        path = result_dir("user", "session") / f"{task_id}.json"
        assert task.done() and json.loads(path.read_text())["status"] == "running"
        waiter = asyncio.create_task(read_result(task_id, 30_000))
        await asyncio.sleep(0)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert isinstance(await read_result(task_id), RunningTask)
    finally:
        publish.set()
    assert await read_result(task_id) == "done"


@pytest.mark.asyncio
async def test_marker_failure_returns_original_result_without_restarting(tmp_path, monkeypatch):
    release = asyncio.Event()
    calls = []

    async def failed_create(file, content):
        release.set()
        raise OSError("disk full")

    async def slow():
        calls.append(1)
        await release.wait()
        return "done"

    monkeypatch.setattr(LockedFile, "create_text", failed_create)
    result = await invoke(ToolExecutor(tmp_path, 1000), wrap_tool(slow, background=True), yield_time_ms=1000)
    assert result.succeeded and result.value == "done"
    assert calls == [1]


@pytest.mark.asyncio
async def test_failed_write_preserves_marker_and_reports_missing_result(monkeypatch):
    failed = asyncio.Event()

    async def failed_write(file, content):
        failed.set()
        raise OSError("disk full")

    monkeypatch.setattr(LockedFile, "write_text", failed_write)
    release = asyncio.Event()
    task_id, _ = await register_background_task(release)
    release.set()
    await asyncio.wait_for(failed.wait(), 2)
    monkeypatch.setattr(time, "time", lambda: 10**10)
    with pytest.raises(ToolTaskError, match="deadline"):
        await read_result(task_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", [
    PostProcessRequest(),
    WaitRequest(WaitToolArgs(task_id="a" * 32)),
    ExecutionRequest(
        confirmation=build_execution_confirmation(
            ToolCallRequest(id="nested", name="run", arguments={"execution_description": "嵌套确认"})
        ),
        execution_function=AsyncMock(),
    ),
    SendFileRequest(source="report.pdf"),
    QuestionRequest(QuestionForm(questions=[{
        "question": "继续吗？", "header": "确认",
        "options": [{"label": "是", "description": "继续"}, {"label": "否", "description": "暂停"}],
    }])),
])
async def test_background_actions_are_saved_as_repeatable_errors(action):
    result = SimpleNamespace(succeeded=True, value=action)
    task = asyncio.create_task(asyncio.sleep(0, result=result))
    task_id = await background.save_background_task("user", "session", task)
    error = f"TypeError: 后台任务不允许返回 {type(action).__name__}"
    for _ in range(2):
        with pytest.raises(ToolTaskError, match=error):
            await read_result(task_id)
    [path] = result_dir("user", "session").iterdir()
    assert json.loads(path.read_text()) == {"succeeded": False, "value": error}


@pytest.mark.asyncio
async def test_wait_rejects_legacy_action_file(tmp_path):
    path = result_dir("user", "session") / f"{'a' * 32}.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"succeeded": True, "value": {"source": "report.pdf"}}))
    result = await invoke(ToolExecutor(tmp_path, 1000), wait_tool, task_id=path.stem)
    assert not result.succeeded and "Unable to read" in result.value
    assert [event["event"] for event in result.events] == ["tool_call", "tool_call_result"]
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.asyncio
async def test_running_deadline_does_not_expire_cached_results(monkeypatch):
    release = asyncio.Event()
    task_id, _ = await register_background_task(release)
    release.set()
    assert await read_result(task_id) == "done"
    monkeypatch.setattr(time, "time", lambda: 10**10)
    assert await read_result(task_id) == "done"


@pytest.mark.asyncio
async def test_invalid_id_and_corrupt_result_are_tool_errors():
    with pytest.raises(ValueError, match="task_id"):
        await read_result("../other")
    release = asyncio.Event()
    task_id, _ = await register_background_task(release)
    release.set()
    assert await read_result(task_id) == "done"
    path = result_dir("user", "session") / f"{task_id}.json"
    path.write_text("not valid JSON")
    with pytest.raises(ToolTaskError, match="Unable to read"):
        await read_result(task_id)


@pytest.mark.asyncio
async def test_wait_timeout_preserves_task_and_original_output(tmp_path, make_openai_sdk_client):
    provider = OpenAIProvider(client=make_openai_sdk_client(), default_model="test", parameters=LLMParameters())
    register_tool(provider, wait_tool)
    executor = ToolExecutor(tmp_path, 20, max_tool_timeout=0.05)
    release = asyncio.Event()

    async def original():
        await release.wait()
        return "x" * 100

    first = await invoke(ToolExecutor(tmp_path, 500), wrap_tool(original, background=True), yield_time_ms=1000)
    task_id = json.loads(first.value)["task_id"]
    wait = provider.default_tools["wait_tool"].func
    timed_out = await invoke(executor, wait, task_id=task_id, yield_time_ms=1000)
    assert not timed_out.succeeded and timed_out.value == "Tool call timed out after 0.05s"

    release.set()
    result = await invoke(executor, wait, task_id=task_id)
    assert result.succeeded and result.value == "x" * 100
    assert not (tmp_path / "tool-results").exists()


@pytest.mark.asyncio
async def test_executor_only_yields_when_first_wait_expires(tmp_path):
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
        ToolCallRequest(id=query, name="lookup", arguments={"query": query, "yield_time_ms": 1250})
        for query in ("fast", "slow")
    ]
    async for result in executor.execute(
        calls_to_run, tool_call_funcs={"lookup": wrapped}, allow_background=True,
        not_interactive=False,
    ):
        if result.call.id == "fast":
            assert result.succeeded and result.value == "fast"
        else:
            assert result.succeeded and isinstance(result.value, YieldRequest)
            assert result.duration_seconds >= 1.24
            assert result.value.task is running["slow"]
            assert result.value.task.get_coro().__name__ == "execute_one"
            assert not result.value.task.done()
            task_id = await background.save_background_task("user", "session", result.value.task)
    release.set()
    assert await read_result(task_id) == "slow"
    assert calls == ["fast", "slow"]


@pytest.mark.asyncio
async def test_batch_requires_explicit_background_opt_in_even_with_session(tmp_path):
    async def lookup():
        await asyncio.sleep(1.1)
        return "done"

    executor = ToolExecutor(tmp_path, 1000)
    wrapped = wrap_tool(lookup, background=True)
    call = ToolCallRequest(id="1", name="lookup", arguments={"yield_time_ms": 1000})
    [result] = [item async for item in executor.execute(
        [call], tool_call_funcs={"lookup": wrapped}, user_id="user", session_id="session",
        not_interactive=False, allow_background=False,
    )]
    assert result.succeeded and result.value == "done"


@pytest.mark.asyncio
async def test_confirmed_function_can_yield_without_session_ids(tmp_path):
    release = asyncio.Event()

    async def lookup():
        await release.wait()
        return "done"

    executor = ToolExecutor(tmp_path, 1000)
    wrapped = wrap_tool(lookup, background=True)
    call = ToolCallRequest(id="1", name="lookup", arguments={"yield_time_ms": 1000})
    try:
        async with asyncio.timeout(3):
            result = await executor.execute_function(call, wrapped, call.arguments, channel="test")
            assert isinstance(result.value, YieldRequest)
    finally:
        release.set()
    assert (await result.value.task).value == "done"


@pytest.mark.asyncio
async def test_direct_execution_without_session_waits_for_original_result(tmp_path):
    async def lookup():
        await asyncio.sleep(0)
        return "done"

    result = await ToolExecutor(tmp_path, 1000).execute_one(
        ToolCallRequest(id="1", name="lookup", arguments={"yield_time_ms": 1000}),
        tool_call_funcs={"lookup": wrap_tool(lookup, background=True)},
        not_interactive=False,
    )
    assert result.succeeded and result.value == "done"


@pytest.mark.asyncio
async def test_executor_passes_through_yield_request_unchanged(tmp_path):
    request = YieldRequest(asyncio.create_task(asyncio.sleep(0, result="found")))

    async def passthrough():
        return request

    result = await ToolExecutor(tmp_path, 1000).execute_one(
        ToolCallRequest(id="1", name="passthrough", arguments={}),
        tool_call_funcs={"passthrough": passthrough}, user_id="user", session_id="session",
        not_interactive=False,
    )
    assert result.value is request
    assert await result.value.task == "found"


@pytest.mark.asyncio
async def test_closing_another_batch_preserves_pending_handoff(tmp_path):
    executor = ToolExecutor(tmp_path, 1000)
    release = asyncio.Event()

    async def slow():
        await release.wait()
        return "done"

    first = executor.execute(
        [ToolCallRequest(id="1", name="slow", arguments={"yield_time_ms": 1000})],
        tool_call_funcs={"slow": wrap_tool(slow, background=True)}, allow_background=True,
        not_interactive=False,
    )
    try:
        pending = (await anext(first)).value
        assert [item async for item in executor.execute(
            [], tool_call_funcs={}, allow_background=True,
            not_interactive=False,
        )] == []
        task_id = await background.save_background_task("user", "session", pending.task)
    finally:
        await first.aclose()
    release.set()
    assert await read_result(task_id) == "done"


@pytest.mark.asyncio
async def test_initial_waits_run_concurrently(tmp_path):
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
                response, [], 0, "user", "session", "Alice", channel="test",
                not_interactive=False,
            ) if event["event"] == "tool_call_result"
        ]
    assert {r["tool_call_id"]: r["result"] for r in results} == {"a": "a", "b": "b"}


@pytest.mark.asyncio
@pytest.mark.parametrize("yield_time_ms", [1000, 10_000])
async def test_close_batch_cancels_work_before_handoff(tmp_path, yield_time_ms):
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
        tool_call_funcs={"fast": fast, "slow": wrap_tool(slow, background=True)}, allow_background=True,
        not_interactive=False,
    )
    async with asyncio.timeout(2):
        assert (await anext(executions)).value == "ready"
        await started.wait()
        await executions.aclose()
    assert stopped.is_set()


@pytest.mark.asyncio
async def test_deferred_file_request_cannot_dispatch_on_collection(tmp_path):
    executor = ToolExecutor(tmp_path, 1000)
    release = asyncio.Event()

    async def export():
        await release.wait()
        return SendFileRequest(source="report.pdf")

    first = await invoke(executor, wrap_tool(export, background=True), yield_time_ms=1000)
    release.set()
    assert [event["event"] for event in first.events] == ["tool_call", "tool_call_result"]
    result = await invoke(executor, wait_tool, task_id=json.loads(first.value)["task_id"])
    assert not result.succeeded and "后台任务不允许返回 SendFileRequest" in result.value
    assert [event["event"] for event in result.events] == ["tool_call", "tool_call_result"]


@pytest.mark.asyncio
async def test_foreground_file_request_is_dispatched_by_loop(tmp_path):
    async def export():
        return SendFileRequest(source="report.pdf")

    result = await invoke(ToolExecutor(tmp_path, 1000), export)
    assert [event["event"] for event in result.events] == ["tool_call", "send_file", "tool_call_result"]
    assert result.events[1]["context"] == "report.pdf"
    assert result.succeeded and result.value == "文件已发送：report.pdf"


@pytest.mark.asyncio
async def test_initial_yield_repeated_wait_and_concurrent_reads(tmp_path):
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
    assert schema["properties"]["yield_time_ms"]["type"] == "integer"
    first = await asyncio.wait_for(invoke(executor, lookup, query="a", yield_time_ms=1000), 3)
    receipt = json.loads(first.value)
    assert first.succeeded and receipt["status"] == "running"
    task_id = receipt["task_id"]
    assert first.payload["background_task_id"] == task_id
    waits = {"task_id": task_id, "yield_time_ms": 1000}
    guard = ModelAnomalyGuard()
    started = asyncio.get_running_loop().time()
    for _ in range(4):
        pending = await asyncio.wait_for(invoke(executor, wait_tool, **waits), 3)
        guard.observe_tool_calls([pending.call])
        assert json.loads(pending.value) == receipt
        assert pending.payload["background_task_id"] == task_id
    assert asyncio.get_running_loop().time() - started >= 3.99
    assert guard.take_reminders() == []
    other = await invoke(executor, wait_tool, session="other", **waits)
    assert not other.succeeded
    release.set()
    results = await asyncio.gather(*(
        invoke(executor, wait_tool, call_id=str(i), task_id=task_id) for i in range(2)
    ))
    assert all(result.succeeded and result.call.name == "wait_tool" and result.value == "found" for result in results)
    assert (await invoke(executor, wait_tool, **waits)).value == "found"
    assert calls == [{"query": "a"}]


@pytest.mark.asyncio
async def test_wait_requests_in_one_batch_run_concurrently(tmp_path, monkeypatch):
    both_started = asyncio.Barrier(2)
    ids = ["a" * 32, "b" * 32]

    async def query(args, *, user_id, session_id):
        assert (user_id, session_id) == ("user", "session")
        await both_started.wait()
        return args.task_id

    monkeypatch.setattr("xpeech.agent.tool_batch.wait_for_task", query)
    agent = AgentLoop.__new__(AgentLoop)
    agent.tool_executor = ToolExecutor(tmp_path, 1000)
    response = SimpleNamespace(
        content="", tool_call_funcs={"wait_tool": wait_tool},
        tool_calls=[ToolCallRequest(id=i, name="wait_tool", arguments={"task_id": i}) for i in ids],
    )
    async with asyncio.timeout(2):
        results = [
            json.loads(event["context"])
            async for event in agent.tool_call(
                response, [], 0, "user", "session", "Alice", channel="test",
                not_interactive=False,
            )
            if event["event"] == "tool_call_result"
        ]
    assert {r["tool_call_id"]: r["result"] for r in results} == {i: i for i in ids}


@pytest.mark.asyncio
async def test_ordinary_json_output_cannot_mark_a_tool_as_background(tmp_path):
    async def lookup():
        return running_receipt("a" * 32)

    result = await invoke(ToolExecutor(tmp_path, 1000), wrap_tool(lookup, background=True))
    assert result.succeeded and "background_task_id" not in result.payload


@pytest.mark.asyncio
async def test_wrapped_tool_called_directly_waits_for_completion():
    async def lookup(args: Args):
        """Find matches."""
        return args.query

    wrapped = wrap_tool(lookup, background=True)
    model = get_tool_model_cls(wrapped).model_cls
    immediate = await wrapped(model(query="a", yield_time_ms=1000))
    default = await wrapped(model(query="b"))
    assert immediate == "a"
    assert model(query="b").yield_time_ms == min(10_000, max(1000, int(settings.tool.max_tool_timeout * 1000)))
    assert default == "b"


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [
    -1, 0, 999, True, 1000.0, 1000.5, max(1000, int(settings.tool.max_tool_timeout * 1000)) + 1, "1000",
])
async def test_invalid_yield_does_not_start_work(tmp_path, invalid):
    calls = []

    async def tool():
        calls.append(1)
        return "ok"

    executor = ToolExecutor(tmp_path, 1000)
    result = await invoke(executor, wrap_tool(tool, background=True), yield_time_ms=invalid)
    assert not result.succeeded and "yield_time_ms" in result.value
    assert not calls
    result = await invoke(executor, wait_tool, task_id="0" * 32, yield_time_ms=invalid)
    assert not result.succeeded and "yield_time_ms" in result.value


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["error", "timeout", "large", "image"])
async def test_wait_preserves_timeout_errors_and_original_output(tmp_path, outcome):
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

    first = await invoke(executor, wrap_tool(original, background=True), yield_time_ms=1000)
    task_id = json.loads(first.value)["task_id"]
    release.set()
    final = await asyncio.wait_for(invoke(executor, wait_tool, call_id="wait", task_id=task_id), 3)
    repeated = await invoke(executor, wait_tool, task_id=task_id)
    assert "background_task_id" not in final.payload and "background_task_id" not in repeated.payload
    assert (repeated.succeeded, repeated.value) == (final.succeeded, final.value)
    assert final.call.id == "wait"
    assert final.succeeded == (outcome in {"large", "image"})
    if outcome == "large":
        assert "Full result saved to:" in final.value
        [path] = (tmp_path / "tool-results").rglob("*.txt")
        assert path.name.startswith("original-") and path.read_text(encoding="utf8") == "x" * 1200
    elif outcome == "image":
        # 主循环将 _meta 分离到 user 消息，落盘副本保留原有元数据。
        assert final.value == [{"type": "image_url", "image_url": image[0]["image_url"]}]
        assert await read_result(task_id) == image
    elif outcome == "timeout":
        assert final.value == "Tool call timed out after 2s"
    else:
        assert final.value == "RuntimeError: failed action"

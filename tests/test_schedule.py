"""Channel-owned scheduling: real persistence, management HTTP, and sync execution."""

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from urllib.parse import parse_qs

import httpx
import pytest
import pytest_asyncio
from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from lark_channel import (
    CardActionEvent,
    CardActionPayload,
    Conversation,
    EventOperator,
    Identity,
    InboundMessage,
    SendResult,
    TextContent,
)
from pydantic import ValidationError
from sqlalchemy import create_engine, inspect, text

from xpeech.agent.server.api import app as backend_app
from xpeech.agent.tools.schedule import client as tool_client
from xpeech.agent.tools.schedule.schema import FeishuScheduleCreateRequest
from xpeech.agent.tools.schedule.tool import (
    feishu_schedule_cancel,
    feishu_schedule_cron,
    feishu_schedule_list,
    feishu_schedule_once,
)
from xpeech.agent.tools.schedule.tool_args import (
    FeishuScheduleArgs,
    FeishuScheduleCancelArgs,
    FeishuScheduleCronArgs,
    FeishuScheduleOnceArgs,
)
from xpeech.subapp.channel.feishu import app as service
from xpeech.subapp.channel.feishu import schedule
from xpeech.subapp.channel.feishu.bridge import FeishuBridge
from xpeech.utils.channel_jwt import UserJWTAuth, UserTokenParams, create_token
from xpeech.utils.internal_jwt import create_internal_access_token


def headers(user="alice"):
    return {"Authorization": f"Bearer {create_internal_access_token()}", "x-user-id": user}


def payload(**updates):
    return {
        "prompt": "task",
        "run_at": None,
        "cron": "0 9 * * *",
        "sender_name": "Alice",
        "session_metadata": {"open_id": "ou_alice"},
        **updates,
    }


def stored_task(engine, job_id):
    with engine.connect() as connection:
        return connection.execute(
            text(
                "SELECT user_id, sender_name, schedule_value, prompt "
                "FROM feishu_scheduled_jobs WHERE id = :job_id"
            ),
            {"job_id": job_id},
        ).mappings().one_or_none()


@pytest_asyncio.fixture
async def running(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'jobs.db'}", connect_args={"check_same_thread": False})
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=[{"event": "assistant", "context": "result"}])
        )
    )
    channel = SimpleNamespace(send=AsyncMock(return_value=SimpleNamespace(success=True)))
    runtime = schedule.FeishuScheduleRuntime("http://backend.test", client, channel)
    schedule.start_background_scheduler(engine, runtime=runtime)
    monkeypatch.setattr(schedule.random, "uniform", lambda *_: 0)
    try:
        yield SimpleNamespace(engine=engine, client=client, channel=channel, runtime=runtime)
    finally:
        await schedule.stop_background_scheduler()
        await client.aclose()
        engine.dispose()


@pytest_asyncio.fixture
async def api(running):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=service.app), base_url="http://feishu.test"
    ) as client:
        yield client


@pytest.mark.parametrize(
    "values",
    [{}, {"run_at": "2099-01-01", "cron": "0 9 * * *"}, {"run_at": "invalid"}, {"prompt": " ", "cron": "0 9 * * *"}],
)
def test_trigger_validation(values):
    with pytest.raises(ValidationError):
        FeishuScheduleCreateRequest(**{
            "prompt": "task", "run_at": None, "cron": None,
            "sender_name": "Alice", "session_metadata": {"open_id": "ou_alice"}, **values,
        })


@pytest.mark.asyncio
async def test_management_json_and_ownership(api, running):
    created = await api.post("/schedules", headers=headers(), json=payload(sender_name="张三", prompt="提醒我提交周报"))
    assert created.status_code == 200
    task = created.json()["task"]
    assert task["prompt"] == "提醒我提交周报"
    assert stored_task(running.engine, task["job_id"]) == {
        "user_id": "alice", "sender_name": "张三", "schedule_value": "0 9 * * *", "prompt": "提醒我提交周报",
    }
    assert datetime.fromisoformat(task["next_run_time"]).tzinfo is not None
    assert (await api.get("/schedules", headers=headers())).json() == {"tasks": [task]}
    assert (await api.get("/schedules", headers=headers("bob"))).json() == {"tasks": []}
    url = f"/schedules/{task['job_id']}"
    assert (await api.delete(url, headers=headers("bob"))).status_code == 404
    cancelled = await api.delete(url, headers=headers())
    assert cancelled.json() == {"job_id": task["job_id"], "cancelled": True}
    assert stored_task(running.engine, task["job_id"]) is None
    assert (await api.delete(url, headers=headers())).status_code == 404
    assert (await api.get("/schedules", headers=headers())).json() == {"tasks": []}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "auth",
    [
        {},
        {"Authorization": "Bearer invalid"},
        {"Authorization": "Bearer " + create_token(UserTokenParams("feishu", user_id="alice"))},
    ],
)
async def test_management_requires_internal_jwt(api, auth):
    for method, path in [("GET", "/schedules"), ("POST", "/schedules"), ("DELETE", "/schedules/missing")]:
        assert (await api.request(method, path, headers=auth, json=payload())).status_code == 401


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "updates,status",
    [
        ({"session_metadata": {}}, 422),
        ({"sender_name": " "}, 422),
        ({"run_at": "2000-01-01T00:00:00Z", "cron": None}, 400),
        ({"cron": "* * * * *"}, 422),
        ({"cron": "15,44 9 * * *"}, 422),
        ({"cron": "*/30 * * * *"}, 422),
        ({"cron": "invalid"}, 422),
        ({"run_at": "2099-01-01"}, 422),
        ({"channel": "web_client"}, 422),
    ],
)
async def test_management_validation(api, updates, status):
    assert (await api.post("/schedules", headers=headers(), json=payload(**updates))).status_code == status
    assert (await api.get("/schedules", headers=headers())).json() == {"tasks": []}


@pytest.mark.asyncio
async def test_concurrent_creation_enforces_limit(api):
    results = await asyncio.gather(*(api.post("/schedules", headers=headers(), json=payload()) for _ in range(8)))
    assert sorted(r.status_code for r in results) == [200] * 4 + [400] * 4
    assert (await api.post("/schedules", headers=headers("bob"), json=payload())).status_code == 200


@pytest.mark.asyncio
async def test_persistence_skips_downtime_and_ignores_old_table(running):
    scheduler = schedule.get_background_scheduler()
    now = datetime.now(scheduler.timezone)
    common = {"prompt": "task", "user_id": "alice", "sender_name": "Alice", "session_metadata": {"open_id": "ou_alice"}}
    once = schedule.schedule_feishu_task(run_at=now + timedelta(hours=1), cron=None, **common)
    recurring = schedule.schedule_feishu_task(run_at=None, cron="0 9 * * *", **common)
    assert recurring.max_instances == 1
    await schedule.stop_background_scheduler()
    future = now + timedelta(days=2)
    restored = schedule.start_background_scheduler(running.engine, runtime=running.runtime, now=future)
    assert restored.get_job(once.id) is None
    assert restored.get_job(recurring.id).next_run_time > future
    assert inspect(running.engine).get_table_names() == ["feishu_scheduled_jobs"]


@pytest.mark.asyncio
@pytest.mark.parametrize("database", ["sqlite", "postgres"])
async def test_upgrade_backfills_readable_details_from_legacy_jobs(database, request, tmp_path):
    if database == "postgres":
        request.getfixturevalue("postgres_database")
        from xpeech.utils.database import get_database_engine

        engine = get_database_engine()
    else:
        engine = create_engine(f"sqlite:///{tmp_path / 'legacy.db'}")

    legacy_scheduler = AsyncIOScheduler(jobstores={
        "default": SQLAlchemyJobStore(engine=engine, tablename="feishu_scheduled_jobs"),
    })
    legacy_scheduler.start(paused=True)
    run_at = datetime.now(legacy_scheduler.timezone) + timedelta(days=1)
    details = {
        "user_id": "00042", "sender_name": "张三", "schedule_value": run_at.isoformat(), "prompt": "明天提醒我\n提交周报",
    }
    kwargs = {"job_id": "legacy-job", "session_metadata": {"open_id": "ou_alice"}, "schedule_type": "run_at", **details}
    try:
        legacy_scheduler.add_job(
            schedule.run_feishu_background_task, "date", run_date=run_at, id="legacy-job",
            kwargs=kwargs,
        )
    finally:
        legacy_scheduler.shutdown(wait=False)
        await asyncio.sleep(0)

    async with httpx.AsyncClient() as client:
        runtime = schedule.FeishuScheduleRuntime("http://backend.test", client, SimpleNamespace())
        try:
            restored = schedule.start_background_scheduler(engine, runtime=runtime).get_job("legacy-job")
            assert restored.next_run_time == run_at
            assert restored.kwargs == kwargs
            assert stored_task(engine, "legacy-job") == details
            assert set(details) | {"id", "next_run_time", "job_state"} == {
                column["name"] for column in inspect(engine).get_columns("feishu_scheduled_jobs")
            }
        finally:
            await schedule.stop_background_scheduler()
            engine.dispose()


@pytest.mark.asyncio
async def test_tools_query_then_cancel(api, monkeypatch):
    monkeypatch.setattr(backend_app.state, "feishu_url", "http://feishu.test", raising=False)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        tool_client, "AsyncClient", lambda **kw: real_client(transport=httpx.ASGITransport(app=service.app), **kw)
    )
    created = json.loads(
        await feishu_schedule_cron(
            FeishuScheduleCronArgs(prompt="task", cron="0 9 * * *"), {"open_id": "ou_alice"}, "Alice", "alice", "feishu"
        )
    )
    tasks = json.loads(await feishu_schedule_list("alice"))["tasks"]
    assert tasks == [created["task"]]
    result = json.loads(await feishu_schedule_cancel(FeishuScheduleCancelArgs(job_id=tasks[0]["job_id"]), "alice"))
    assert result["cancelled"] is True
    with pytest.raises(ValueError):
        await feishu_schedule_cancel(FeishuScheduleCancelArgs(job_id=tasks[0]["job_id"]), "alice")


async def execute():
    await schedule.run_feishu_background_task(
        job_id="job-1",
        prompt="original task",
        user_id="alice",
        sender_name="张三",
        session_metadata={"open_id": "ou_alice"},
        schedule_type="cron",
        schedule_value="0 9 * * *",
    )


@pytest.mark.asyncio
async def test_sync_execution_identity_and_result(running):
    requests = []

    async def respond(request):
        requests.append(request)
        auth = UserJWTAuth(request.headers["authorization"].removeprefix("Bearer "))
        assert auth.user_id == "alice" and auth.channel == "feishu"
        assert str(request.url) == "http://backend.test/chat_sync"
        data = parse_qs(request.content.decode())
        prompt = json.loads(data["content"][0])[0]["text"]
        assert "memory/HISTORY.md" in prompt and prompt.endswith("original task")
        assert json.loads(data["session_metadata"][0]) == {"open_id": "ou_alice", "source": "scheduled_task"}
        return httpx.Response(
            200, json=[{"event": "assistant", "context": "first"}, {"event": "assistant", "context": "final result"}]
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        schedule._runtime = schedule.FeishuScheduleRuntime("http://backend.test", client, running.channel)
        await execute()
    assert len(requests) == 1
    args = running.channel.send.await_args.kwargs
    assert args["to"] == "ou_alice"
    assert "final result" in str(args["message"])


@pytest.mark.asyncio
async def test_quick_schedule_card_creates_daily_job_and_only_contacts_backend_when_due(running, monkeypatch):
    delay = Mock(return_value=0)
    monkeypatch.setattr(schedule.random, "uniform", delay)
    bridge = FeishuBridge("http://backend.test", "cli_test", "secret")
    bridge.channel.send = AsyncMock(return_value=SendResult(success=True, message_id="om_card"))
    bridge.channel.update_card = AsyncMock(return_value=SendResult(success=True))
    bridge.inbound.get_user_identity = AsyncMock(return_value=("alice", "alice@example.com"))
    bridge.inbound.parse_message = AsyncMock(side_effect=AssertionError("Unexpected chat message"))
    bridge.consume = AsyncMock(side_effect=AssertionError("Unexpected backend chat"))
    requests = []
    delivered = asyncio.Event()

    async def respond(request):
        requests.append(request)
        return httpx.Response(200, json=[{"event": "assistant", "context": "已完成"}])

    async def send_result(**kwargs):
        delivered.set()
        return SendResult(success=True)

    running.channel.send.side_effect = send_result
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(
            schedule, "_runtime", schedule.FeishuScheduleRuntime("http://backend.test", client, running.channel),
        )
        await bridge._on_message(InboundMessage(
            id="om_command", create_time=0, conversation=Conversation(chat_id="oc_chat", chat_type="p2p"),
            sender=Identity(open_id="ou_alice", display_name="Alice"), content=TextContent(text="  /schedule\n"),
        ))
        bridge.inbound.get_user_identity.assert_not_awaited()
        scheduler = schedule.get_background_scheduler()
        form = bridge.channel.send.await_args.kwargs["message"]["card"]["body"]["elements"][0]
        assert [element["name"] for element in form["elements"]] == ["daily_time", "prompt", "submit_schedule"]
        assert form["elements"][0]["tag"] == "picker_time"
        assert str(scheduler.timezone) in form["elements"][0]["placeholder"]["content"]
        assert bridge.channel.send.await_args.kwargs["opts"] == {"reply_to": "om_command"}

        action = CardActionPayload(tag="button", form_value={"daily_time": "24:00", "prompt": "任务"})
        event = CardActionEvent("om_card", "oc_chat", EventOperator(open_id="ou_alice"), action)
        await bridge.interactions.handle_action(event)
        assert bridge.channel.send.await_args.kwargs["message"] == {"text": "请选择每天的执行时间。"}
        assert schedule.list_scheduled_tasks("alice") == []

        action.form_value = {"daily_time": "09:07 +0800", "prompt": "任务\n第二行"}
        await bridge.interactions.handle_action(
            CardActionEvent("om_card", "oc_chat", EventOperator(open_id="ou_other"), action),
        )
        assert schedule.list_scheduled_tasks("alice") == []
        await asyncio.gather(*(bridge.interactions.handle_action(event) for _ in range(2)))
        await bridge.interactions.handle_action(event)
        bridge.inbound.get_user_identity.assert_awaited_once_with("ou_alice")
        bridge.channel.update_card.assert_awaited_once()
        assert requests == []
        task, = schedule.list_scheduled_tasks("alice")
        assert (task.schedule_type, task.schedule_value) == ("cron", "7 9 * * *")
        next_run = datetime.fromisoformat(task.next_run_time).astimezone(scheduler.timezone)
        assert next_run.strftime("%H:%M") == "09:07"
        assert stored_task(running.engine, task.job_id)["prompt"] == "任务\n第二行"

        scheduler.modify_job(task.job_id, next_run_time=datetime.now(timezone.utc))
        await asyncio.wait_for(delivered.wait(), timeout=2)
        assert scheduler.get_job(task.job_id).next_run_time > datetime.now(timezone.utc)
        delay.assert_called_once_with(0, schedule.MAX_BACKGROUND_TASK_DELAY_SECONDS)
        request, = requests
        assert request.url.path == "/chat_sync"
        auth = UserJWTAuth(request.headers["authorization"].removeprefix("Bearer "))
        assert (auth.user_id, auth.channel) == ("alice", "feishu")
        data = parse_qs(request.content.decode())
        assert json.loads(data["content"][0])[0]["text"].endswith("任务\n第二行")
        assert running.channel.send.await_args.kwargs["to"] == "ou_alice"
        bridge.consume.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["http", "timeout", "error", "empty", "invalid"])
async def test_execution_failure_delivers_notice_without_retry(running, failure):
    requests = []

    async def respond(request):
        requests.append(request)
        if failure == "timeout":
            raise httpx.ReadTimeout("timeout", request=request)
        if failure == "http":
            return httpx.Response(503)
        events = {
            "error": [{"event": "error", "context": "failed"}],
            "empty": [{"event": "assistant", "context": " "}],
            "invalid": {"unexpected": True},
        }
        return httpx.Response(200, json=events[failure])

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        schedule._runtime = schedule.FeishuScheduleRuntime("http://backend.test", client, running.channel)
        await execute()
    assert len(requests) == 1
    assert schedule.BACKGROUND_TASK_FAILURE_MESSAGE in str(running.channel.send.await_args)


@pytest.mark.asyncio
async def test_delivery_failure_does_not_escape(running):
    running.channel.send.side_effect = RuntimeError("send failed")
    await execute()
    assert not schedule._running_tasks


@pytest.mark.asyncio
async def test_shutdown_cancels_inflight_execution(running):
    started = asyncio.Event()

    async def respond(request):
        started.set()
        await asyncio.Event().wait()

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        schedule._runtime = schedule.FeishuScheduleRuntime("http://backend.test", client, running.channel)
        task = asyncio.create_task(execute())
        await started.wait()
        await schedule.stop_background_scheduler()
        assert task.cancelled()
        assert not schedule._running_tasks
        running.channel.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_channel_lifespan_owns_connection_and_scheduler(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'lifecycle.db'}", connect_args={"check_same_thread": False})
    started, stopped = asyncio.Event(), asyncio.Event()

    async def start():
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    def make_bridge(_chat_url, _app_id, _app_secret, *, output_mode):
        assert output_mode == "brief"
        return SimpleNamespace(start=start, channel=SimpleNamespace())

    monkeypatch.setattr(service.settings.feishu, "output_mode", "brief")
    monkeypatch.setattr(service, "FeishuBridge", make_bridge)
    monkeypatch.setattr(service, "get_database_engine", lambda: engine)
    monkeypatch.setattr(service.app.state, "chat_url", "http://backend.test", raising=False)
    try:
        async with service.lifespan(service.app):
            await started.wait()
            assert schedule.get_background_scheduler().running
            assert (await service.health())["status"] == "ok"
        assert stopped.is_set() and schedule._scheduler is None
        assert (await service.health()).status_code == 503
    finally:
        engine.dispose()


@pytest.mark.parametrize("path,method", [("/background_message", "GET"), ("/internal/scheduled-run", "POST")])
def test_old_backend_routes_removed(path, method):
    from fastapi.testclient import TestClient

    assert TestClient(backend_app).request(method, path).status_code == 404


@pytest.mark.asyncio
async def test_one_time_job_actually_runs_and_is_removed(running):
    sent = asyncio.Event()

    async def send(**kwargs):
        sent.set()
        return SimpleNamespace(success=True)

    running.channel.send.side_effect = send
    scheduler = schedule.get_background_scheduler()
    job = schedule.schedule_feishu_task(
        prompt="run now",
        run_at=datetime.now(scheduler.timezone) + timedelta(milliseconds=150),
        cron=None,
        user_id="alice",
        sender_name="Alice",
        session_metadata={"open_id": "ou_alice"},
    )
    await asyncio.wait_for(sent.wait(), timeout=5)
    assert scheduler.get_job(job.id) is None
    assert stored_task(running.engine, job.id) is None
    assert "result" in str(running.channel.send.await_args)


@pytest.mark.asyncio
async def test_postgres_persistence(postgres_database):
    from xpeech.utils.database import get_database_engine

    engine = get_database_engine()
    async with httpx.AsyncClient() as client:
        runtime = schedule.FeishuScheduleRuntime("http://backend.test", client, SimpleNamespace())
        try:
            schedule.start_background_scheduler(engine, runtime=runtime)
            job = schedule.schedule_feishu_task(
                prompt="postgres task",
                run_at=None,
                cron="0 9 * * *",
                user_id="alice",
                sender_name="Alice",
                session_metadata={"open_id": "ou_alice"},
            )
            await schedule.stop_background_scheduler()
            restored = schedule.start_background_scheduler(engine, runtime=runtime)
            assert restored.get_job(job.id).kwargs["prompt"] == "postgres task"
            assert "feishu_scheduled_jobs" in inspect(engine).get_table_names()
        finally:
            await schedule.stop_background_scheduler()


@pytest.mark.parametrize("value", ["2099-01-01", 4070908800, "4070908800", "明天9点", None, ""])
def test_once_rejects_ambiguous_time(value):
    with pytest.raises(ValidationError):
        FeishuScheduleOnceArgs(prompt="task", run_at=value)


@pytest.mark.parametrize("value", ["0 0 9 * * *", "*/15 * * * *", "0 25 * * *", "0 9 * * 7", ""])
def test_cron_rejects_invalid_expression(value):
    with pytest.raises(ValidationError):
        FeishuScheduleCronArgs(prompt="task", cron=value)


@pytest.mark.parametrize("tool,trigger", [
    (feishu_schedule_cron, "cron"),
    (feishu_schedule_once, "run_at"),
])
def test_creation_tool_schema(tool, trigger):
    from xpeech.agent.tools.helper import as_tool

    parameters = as_tool(tool)["function"]["parameters"]
    assert set(parameters["properties"]) == {"prompt", trigger}
    assert set(parameters["required"]) == {"prompt", trigger}
    assert parameters["properties"][trigger]["type"] == "string"
    assert parameters["additionalProperties"] is False


@pytest.mark.parametrize("values", [
    {"run_at": None, "cron": None},
    {"run_at": "2099-01-01T09:00:00+08:00", "cron": "0 9 * * *"},
])
def test_creation_requires_exactly_one_trigger(values):
    with pytest.raises(ValidationError, match="exactly one"):
        FeishuScheduleArgs(prompt="task", **values)


def test_trigger_whitespace_and_weekday_semantics():
    from zoneinfo import ZoneInfo

    from xpeech.agent.tools.schedule.tool_args import parse_schedule_cron

    assert FeishuScheduleCreateRequest(**payload(run_at=" ", cron=" 0  9 * * mon-fri ")).cron == "0 9 * * mon-fri"
    assert FeishuScheduleCreateRequest(**payload(run_at="2099-01-01T09:00:00", cron=" ")).cron is None
    timezone = ZoneInfo("Asia/Shanghai")
    now = datetime(2099, 1, 1, tzinfo=timezone)
    for weekday in ("mon", "0"):
        next_run = parse_schedule_cron(f"0 9 * * {weekday}", timezone=timezone).get_next_fire_time(None, now)
        assert next_run.weekday() == 0 and next_run.hour == 9


@pytest.mark.asyncio
@pytest.mark.parametrize("tool,args,expected_type,expected_value", [
    (
        feishu_schedule_once,
        FeishuScheduleOnceArgs(prompt="task", run_at="2099-01-01T09:00:00+08:00"),
        "run_at", "2099-01-01T09:00:00+08:00",
    ),
    (
        feishu_schedule_cron,
        FeishuScheduleCronArgs(prompt="task", cron=" 0  9 * * mon-fri "),
        "cron", "0 9 * * mon-fri",
    ),
])
async def test_creation_tools(api, monkeypatch, tool, args, expected_type, expected_value):
    monkeypatch.setattr(backend_app.state, "feishu_url", "http://feishu.test", raising=False)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        tool_client, "AsyncClient", lambda **kw: real_client(transport=httpx.ASGITransport(app=service.app), **kw)
    )
    created = json.loads(await tool(args, {"open_id": "ou_alice"}, "Alice", "alice", "feishu"))
    assert created["task"]["schedule_type"] == expected_type
    assert created["task"]["schedule_value"] == expected_value
    assert created["task"]["prompt"] == "task"
    assert len(json.loads(await feishu_schedule_list("alice"))["tasks"]) == 1


@pytest.mark.parametrize("minute", ["0", "1", "11", "15", "30", "59", "0,30", "11,41", "15,45", "29,59", "41,11"])
def test_cron_allows_single_minute_or_half_hour_pair(minute):
    from xpeech.agent.tools.schedule.tool_args import parse_schedule_cron

    expression = f"{minute} * * * *"
    assert FeishuScheduleCronArgs(prompt="task", cron=expression).cron == expression
    trigger = parse_schedule_cron(expression)
    now = datetime(2099, 1, 1, tzinfo=trigger.timezone)
    first = trigger.get_next_fire_time(None, now)
    assert first.minute == min(int(value) for value in minute.split(","))
    if "," in minute:
        second = trigger.get_next_fire_time(first, first + timedelta(seconds=1))
        third = trigger.get_next_fire_time(second, second + timedelta(seconds=1))
        assert second - first == third - second == timedelta(minutes=30)


@pytest.mark.parametrize("minute", ["*", "*/30", "0,15,30,45", "0-30", "0/30", "00", "60", "-1", "11,40", "15,46", "0,59", "15,15", "0,30,30", "11,", ",41"])
def test_cron_rejects_other_minute_syntax(minute):
    from xpeech.agent.tools.schedule.tool_args import parse_schedule_cron

    expression = f"{minute} * * * *"
    with pytest.raises(ValidationError, match="minute field must be a single minute"):
        FeishuScheduleCronArgs(prompt="task", cron=expression)
    with pytest.raises(ValueError, match="minute field must be a single minute"):
        parse_schedule_cron(expression)


@pytest.mark.asyncio
@pytest.mark.parametrize("minute", ["17", "59", "0,30", "11,41", "15,45", "29,59"])
async def test_management_accepts_single_minute_or_half_hour_pair(api, minute):
    expression = f"{minute} * * * *"
    response = await api.post("/schedules", headers=headers(), json=payload(cron=expression))
    assert response.status_code == 200
    task = response.json()["task"]
    assert task["schedule_value"] == expression
    assert datetime.fromisoformat(task["next_run_time"]).minute in {int(value) for value in minute.split(",")}


@pytest.mark.parametrize("values,missing", [
    ({}, {"run_at", "cron"}),
    ({"run_at": "2099-01-01T09:00:00+08:00"}, {"cron"}),
    ({"cron": "0 9 * * *"}, {"run_at"}),
])
def test_creation_rejects_omitted_trigger_fields(values, missing):
    with pytest.raises(ValidationError) as exc:
        FeishuScheduleArgs(prompt="task", **values)
    assert {error["loc"][0] for error in exc.value.errors() if error["type"] == "missing"} == missing


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["run_at", "cron"])
async def test_management_requires_explicit_trigger_fields(api, field):
    data = payload()
    del data[field]
    response = await api.post("/schedules", headers=headers(), json=data)
    assert response.status_code == 422
    assert any(error["loc"] == ["body", field] and error["type"] == "missing" for error in response.json()["detail"])
    assert (await api.get("/schedules", headers=headers())).json() == {"tasks": []}


@pytest.mark.parametrize("model,trigger,other_trigger,value", [
    (FeishuScheduleCronArgs, "cron", "run_at", "0 9 * * *"),
    (FeishuScheduleOnceArgs, "run_at", "cron", "2099-01-01T09:00:00+08:00"),
])
def test_creation_tool_args_require_only_their_trigger(model, trigger, other_trigger, value):
    for invalid in ({}, {trigger: None}, {trigger: value, other_trigger: None}):
        with pytest.raises(ValidationError):
            model(prompt="task", **invalid)
    with pytest.raises(ValidationError, match="prompt must be a non-empty string"):
        model(prompt=" ", **{trigger: value})


@pytest.mark.asyncio
@pytest.mark.parametrize("tool,args", [
    (feishu_schedule_cron, FeishuScheduleCronArgs(prompt="task", cron="0 9 * * *")),
    (feishu_schedule_once, FeishuScheduleOnceArgs(prompt="task", run_at="2099-01-01T09:00:00+08:00")),
])
@pytest.mark.parametrize("updates,error", [
    ({"channel": "web_client"}, "only available"),
    ({"session_metadata": {}}, "session_metadata.open_id"),
    ({"sender_name": " "}, "sender_name"),
    ({"user_id": None}, "user_id"),
])
async def test_creation_tools_require_feishu_context(monkeypatch, tool, args, updates, error):
    request = AsyncMock()
    monkeypatch.setattr("xpeech.agent.tools.schedule.tool.feishu_request", request)
    context = {
        "session_metadata": {"open_id": "ou_alice"},
        "sender_name": "Alice", "user_id": "alice", "channel": "feishu", **updates,
    }
    with pytest.raises(ValueError, match=error):
        await tool(args, **context)
    request.assert_not_awaited()

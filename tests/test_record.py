import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from sqlalchemy import inspect
from sqlmodel import SQLModel, select
from sqlmodel.ext.asyncio.session import AsyncSession

import xpeech.agent.loop as loop_module
from xpeech.agent.history import YamlHistoryRepository
from xpeech.agent.loop import AgentLoop
from xpeech.agent.record import (
    TABLE_NAME,
    ConversationRecord,
    ConversationRecordRepository,
    create_db_and_tables,
)
from xpeech.agent.server.schema import InboundMessage, InputText
from xpeech.provider.schema import LLMResponse, ToolCallChunk, ToolCallRequest, ToolFunc
from xpeech.utils.database import get_async_database_engine

pytestmark = pytest.mark.usefixtures("postgres_database")


def make_response(
    tool_call_funcs: dict[str, ToolFunc],
    content: str | None = None,
    tool_calls: list[ToolCallRequest] | None = None,
    usage=None,
) -> LLMResponse:
    async def chunks():
        if content is not None:
            yield "content", content
        for index, tool_call in enumerate(tool_calls or []):
            yield (
                "tool_calls",
                ToolCallChunk(
                    index=index,
                    id=tool_call.id,
                    name=tool_call.name,
                    arguments=json.dumps(tool_call.arguments, ensure_ascii=False),
                ),
            )

    response = LLMResponse(
        iter_mix_chunks=chunks(),
        tool_call_funcs=tool_call_funcs,
    )
    response.usage.update(usage or {})
    return response


class TestConversationRecordRepository:
    @pytest.mark.asyncio
    async def test_appends_all_session_records_to_one_database(self, tmp_path: Path):
        engine = get_async_database_engine()
        await create_db_and_tables(engine)
        repository = ConversationRecordRepository(engine)
        first_created_at = datetime(2026, 8, 19, 1, 2, 3, tzinfo=UTC)
        second_created_at = datetime(2026, 8, 19, 1, 3, 4, tzinfo=UTC)
        record = ConversationRecord(
            user_id="user-1",
            channel="test",
            session_id="00000000-0000-7000-8000-000000000000",
            request_id="00000000-0000-4000-8000-000000000001",
            sender_name="张三",
            user_question="你好",
            model_response="你好！",
            input_tokens=12,
            output_tokens=4,
            model_call_count=1,
            created_at=first_created_at,
            duration_s=1.25,
        )
        second_record = ConversationRecord(
            user_id="user-1",
            channel="test",
            session_id="018f0000-0000-7000-8000-000000000001",
            request_id="00000000-0000-4000-8000-000000000002",
            sender_name="张三",
            user_question="再见",
            model_response="再见！",
            input_tokens=8,
            output_tokens=3,
            model_call_count=1,
            created_at=second_created_at,
            duration_s=2.5,
        )

        await repository.append(record)
        await repository.append(second_record)

        try:
            async with engine.connect() as connection:
                columns, indexes = await connection.run_sync(
                    lambda sync_connection: (
                        tuple(column["name"] for column in inspect(sync_connection).get_columns(TABLE_NAME)),
                        {index["name"] for index in inspect(sync_connection).get_indexes(TABLE_NAME)},
                    )
                )
            async with AsyncSession(engine) as session:
                records = list((await session.exec(select(ConversationRecord).order_by(ConversationRecord.id))).all())
        finally:
            await engine.dispose()
        assert columns == tuple(ConversationRecord.model_fields)
        assert {
            "ix_conversation_records_sender_session_record",
            "ix_conversation_records_created_sender_session",
            "ix_conversation_records_session_id",
            "ix_conversation_records_request_id",
        } <= indexes
        assert ConversationRecord.metadata is not SQLModel.metadata
        assert records == [
            ConversationRecord(
                id=1,
                user_id="user-1",
                channel="test",
                session_id="00000000-0000-7000-8000-000000000000",
                request_id="00000000-0000-4000-8000-000000000001",
                sender_name="张三",
                user_question="你好",
                model_response="你好！",
                input_tokens=12,
                output_tokens=4,
                model_call_count=1,
                created_at=first_created_at,
                duration_s=1.25,
            ),
            ConversationRecord(
                id=2,
                user_id="user-1",
                channel="test",
                session_id="018f0000-0000-7000-8000-000000000001",
                request_id="00000000-0000-4000-8000-000000000002",
                sender_name="张三",
                user_question="再见",
                model_response="再见！",
                input_tokens=8,
                output_tokens=3,
                model_call_count=1,
                created_at=second_created_at,
                duration_s=2.5,
            ),
        ]


@pytest.mark.asyncio
async def test_chat_warns_when_provider_does_not_return_token_usage(monkeypatch):
    class Provider:
        async def chat(self, **_kwargs):
            return make_response(
                tool_call_funcs={},
                content="answer",
                usage={"prompt_tokens": 0, "completion_tokens": None, "total_tokens": None},
            )

    warnings = []
    monkeypatch.setattr(loop_module.logger, "warning", lambda message, *args: warnings.append((message, args)))

    agent_loop = AgentLoop.__new__(AgentLoop)
    agent_loop.provider = Provider()
    agent_loop._model_call_count = 0
    agent_loop._input_tokens = 0
    agent_loop._output_tokens = 0

    response = await agent_loop.chat([{"role": "user", "content": "question"}])
    await response.flush()

    assert warnings == [("Provider response missing completion_tokens", ())]
    assert agent_loop._input_tokens == 0
    assert agent_loop._output_tokens == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(("usages", "expected"), [
    ([{"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
      {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}], (30, 7, 37)),
    ([{"prompt_tokens": None, "completion_tokens": None}, {}], (0, 0, 0)),
    ([{"prompt_tokens": 10, "completion_tokens": 2}, {}], (10, 2, 12)),
    ([{}, {"prompt_tokens": 20, "completion_tokens": 5}], (20, 5, 25)),
    ([{"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
      {"prompt_tokens": 20, "total_tokens": 25}], (30, 2, 32)),
    ([{"total_tokens": 12}, {"total_tokens": 25}], (0, 0, 0)),
    ([{"prompt_tokens": 10, "completion_tokens": 2},
      {"prompt_tokens": 20, "completion_tokens": 5}], (30, 7, 37)),
    ([{"prompt_tokens": 0, "completion_tokens": 0},
      {"prompt_tokens": 0, "completion_tokens": 0}], (0, 0, 0)),
    ([{"prompt_tokens": 1_234_000, "completion_tokens": 1_000},
      {"prompt_tokens": 1_000, "completion_tokens": 234}], (1_235_000, 1_234, 1_236_234)),
    *[
        ([{"prompt_tokens": value, "completion_tokens": 0, "total_tokens": value},
          dict.fromkeys(("prompt_tokens", "completion_tokens", "total_tokens"), 0)], (value, 0, value))
        for value in (999, 1_000, 1_234, 999_994, 999_995, 1_000_000, 1_234_567)
    ],
])
async def test_agent_loop_records_final_response_and_aggregated_usage(tmp_path: Path, monkeypatch, usages, expected):
    async def fake_tool():
        return "tool result"

    tool_call = ToolCallRequest(id="call-1", name="fake_tool", arguments={})
    responses = iter(
        [
            make_response(
                content="working",
                tool_calls=[tool_call],
                tool_call_funcs={"fake_tool": fake_tool},
                usage=usages[0],
            ),
            make_response(
                tool_call_funcs={},
                content="final answer",
                usage=usages[1],
            ),
        ]
    )

    class Provider:
        default_context_token = 100_000
        default_model = "test"

        def __init__(self):
            self.deferred_mcp_tools = {}

        async def chat(self, **_kwargs):
            return next(responses)

        async def chat_count_tool_tokens(self, **_kwargs):
            return {"system_tools": 0, "mcp_tools": 0}

        def add_active_mcp_tools_changed_callback(self, callback):
            pass

        def set_active_mcp_tools(self, names):
            return tuple(names)

    async def build_test_context_messages(
        workspace: Path, *, user_id, channel, user_organization, not_interactive, token_counts
    ):
        assert workspace == tmp_path / "workspace"
        assert user_id == "session"
        assert channel == "crm"
        assert user_organization is None
        assert not_interactive is False
        return []

    async def count_test_tokens(self, messages):
        return 10

    monkeypatch.setattr(loop_module, "get_request_id", lambda: "00000000-0000-4000-8000-000000000003")
    monkeypatch.setattr(loop_module, "build_context_messages", build_test_context_messages)
    monkeypatch.setattr(loop_module, "build_system_prompt", AsyncMock(return_value={"role": "system", "content": "system"}))
    monkeypatch.setattr(AgentLoop, "_count_context_tokens", count_test_tokens)

    agent_loop = AgentLoop(
        provider=Provider(),
        workspace=tmp_path / "workspace",
        channel="crm",
    )
    agent_loop.history = YamlHistoryRepository(tmp_path / "history")
    engine = get_async_database_engine()
    await create_db_and_tables(engine)
    agent_loop.records = ConversationRecordRepository(engine)
    message = InboundMessage(
        user_id="session",
        session_id="018f0000-0000-7000-8000-000000000001",
        sender_name="alice",
        channel="test",
        session_metadata={},
        content=[InputText(text="first question"), InputText(text="second line")],
        timestamp=datetime.now(UTC),
        files=[],
    )

    await agent_loop.history.save(
        message.user_id, message.session_id,
        [{"role": "user", "content": "previous question"}, {"role": "assistant", "content": "previous answer"}],
        channel=message.channel,
    )
    started_at = datetime.now(UTC)
    events = [event async for event in agent_loop.run(message)]
    completed_at = datetime.now(UTC)

    tool_result_event = next(event for event in events if event["event"] == "tool_call_result")
    tool_result = json.loads(tool_result_event["context"])
    assert (tool_result["tool_call_id"], tool_result["name"], tool_result["result"]) == (
        "call-1", "fake_tool", "tool result"
    )
    assert tool_result["duration_seconds"] >= 0
    assert {"event": "assistant", "context": "final answer"} in events
    assert {"event": "assistant_end", "context": ""} in events
    assert events[-1]["event"] == "token_usage"
    metrics = json.loads(events[-1]["context"])
    assert metrics["大模型请求次数"] == 2
    assert (metrics["输入 Token"], metrics["输出 Token"], metrics["总 Token"]) == expected
    try:
        async with AsyncSession(engine) as session:
            records = list((await session.exec(select(ConversationRecord))).all())
    finally:
        await engine.dispose()
    assert len(records) == 1
    record = records[0]
    assert record.id == 1
    assert record.user_id == "session"
    assert record.request_id == "00000000-0000-4000-8000-000000000003"
    archive_path = tmp_path / "record" / f"{record.request_id}.yaml"
    archive = yaml.safe_load(archive_path.read_text())
    assert [item["role"] for item in archive] == ["user", "assistant", "tool", "assistant"]
    assert "first question" in str(archive[0]["content"])
    assert archive[1]["tool_calls"][0]["function"]["name"] == "fake_tool"
    assert archive[2] == {"role": "tool", "tool_call_id": "call-1", "content": "tool result"}
    assert archive[3] == {"role": "assistant", "content": "final answer"}
    assert "previous question" not in archive_path.read_text()
    assert "previous answer" not in archive_path.read_text()
    assert record.session_id == message.session_id
    assert record.channel == "test"
    assert record.sender_name == "alice"
    assert record.user_question == "first question\nsecond line"
    assert record.model_response == "final answer"
    assert record.input_tokens == sum(usage.get("prompt_tokens") or 0 for usage in usages)
    assert record.output_tokens == sum(usage.get("completion_tokens") or 0 for usage in usages)
    assert record.model_call_count == 2
    assert started_at <= record.created_at <= completed_at
    assert record.duration_s is not None
    assert record.duration_s >= 0

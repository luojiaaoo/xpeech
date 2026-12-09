import asyncio
import json
from contextlib import aclosing
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
from uuid6 import uuid7

from xpeech.agent import loop as loop_module
from xpeech.agent.history import SessionHistory, YamlHistoryRepository
from xpeech.agent.prompt.helper import build_system_reminder, is_system_message
from xpeech.agent.prompt.mcp import is_active_mcp_context, read_active_mcp_tools, update_active_mcp_context
from xpeech.agent.runner import AgentRunner
from xpeech.agent.server.schema import InboundMessage, InputText
from xpeech.agent.tools import mcp_client, registry
from xpeech.agent.tools.mcp_search import ToolSearchArgs, ToolSearchIndex
from xpeech.config.settings import ToolConfig, settings
from xpeech.provider.openai_provider import OpenAIProvider
from xpeech.provider.schema import LLMParameters


def completion(*calls):
    async def chunks():
        tool_calls = [
            SimpleNamespace(id=call_id, index=index, function=SimpleNamespace(name=name, arguments=json.dumps(args)))
            for index, (call_id, name, args) in enumerate(calls)
        ]
        delta = SimpleNamespace(content=None if calls else "Done", tool_calls=tool_calls)
        yield SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason="tool_calls" if calls else "stop")])

    return chunks()


async def wait_for_discovery():
    for scope in mcp_client.MCP_CONNECTIONS.values():
        for item in scope.values():
            await item.start_tool_discovery()
    await asyncio.sleep(0)


def test_update_active_mcp_context_keeps_one_reminder_at_end_of_prefix():
    messages = [{"role": "system", "content": "instructions"}]
    update_active_mcp_context(messages, ("mcp_crm_old",))
    old_reminder = messages[-1]
    other_context = build_system_reminder("workspace context")
    tool_messages = [
        {"role": "assistant", "tool_calls": [{"id": "search", "type": "function"}]},
        {"role": "tool", "tool_call_id": "search", "content": "result"},
    ]
    messages.extend([other_context, *tool_messages, old_reminder])

    update_active_mcp_context(messages, ("mcp_crm_current",))

    assert [index for index, message in enumerate(messages) if is_active_mcp_context(message)] == [2]
    assert read_active_mcp_tools(messages) == ("mcp_crm_current",)
    assert messages[1] == other_context
    assert messages[3:] == tool_messages

    update_active_mcp_context(messages, ())

    assert messages[1:] == [other_context, *tool_messages]


@pytest.mark.asyncio
async def test_deferred_mcp_replaces_active_tools_and_restores_selection(
    tmp_path, monkeypatch, make_openai_sdk_client,
):
    archive_names = [f"mcp_crm_archive_{number:02d}" for number in range(26)]
    connected = set()
    executed = []

    class Session:
        def __init__(self, name):
            self.name = name

        async def list_tools(self):
            if self.name == "crm":
                tools = [{"name": f"archive_{number:02d}", "description": "Archive a customer"} for number in range(26)]
                tools.append({"name": "export_customers", "description": "导出客户资料"})
            else:
                tools = [{"name": "ping"}]
            return SimpleNamespace(tools=tools)

        async def call_tool(self, name, *, arguments):
            executed.append(name)
            return SimpleNamespace(content=[{"type": "text", "text": "ok"}], isError=False)

    async def connect(registration):
        name = registration.config.server_name
        connected.add(name)
        registration._session = Session(name)

    monkeypatch.setattr(mcp_client.MCPServerRegistration, "_connect", connect)
    monkeypatch.setattr(settings.path, "cache_path", tmp_path / "cache")
    monkeypatch.setattr(settings.path, "workspace_base_path", tmp_path / "workspace")
    monkeypatch.setattr(settings.path, "session_history_path", tmp_path / "history")
    monkeypatch.setattr(loop_module, "get_request_id", lambda: "00000000-0000-4000-8000-000000000001")
    monkeypatch.setattr(loop_module, "build_context_messages", AsyncMock(return_value=[]))
    config = ToolConfig.model_validate({"mcpServers": {
        "crm": {"url": "https://crm.example.test/mcp", "defer_loading": True},
        "health": {"url": "https://health.example.test/mcp"},
        "private": {"url": "https://private.example.test/mcp", "defer_loading": True, "filter": 'channel("private")'},
    }})
    history = YamlHistoryRepository(tmp_path / "history")

    async def make_loop(responses, *, tool_config=config):
        runner = await AgentRunner.create(
            "alice", openai_client=make_openai_sdk_client(), channel="crm",
            config=settings.model_copy(update={"tool": tool_config}),
        )
        agent = runner._agent_loop
        assert agent is not None
        stream = Mock(side_effect=responses)
        monkeypatch.setattr(agent.provider._stream_client, "create", stream)
        agent.records = SimpleNamespace(append=AsyncMock())
        return agent, stream

    message = InboundMessage(
        user_id="alice", session_id=str(uuid7()), channel="crm", sender_name="Alice", session_metadata={},
        content=[InputText(text="Find tools")], timestamp="2026-11-15T12:34:56", files=[],
    )

    def mcp_names(call):
        return {tool["function"]["name"] for tool in call.kwargs["tools"] if tool["function"]["name"].startswith("mcp_")}

    try:
        agent, stream = await make_loop([
            completion(("search", "tool_search", {"query": "archive"}), ("too-early", archive_names[0], {})),
            completion(("archive", archive_names[0], {}), ("overflow", archive_names[8], {}),
                       ("search-again", "tool_search", {"query": "archive"})),
            completion(("select-export", "tool_search", {"query": "导出"})),
            completion(("stale-archive", archive_names[0], {}), ("export", "mcp_crm_export_customers", {})),
            completion(),
        ])
        await wait_for_discovery()
        count_tools = AsyncMock(wraps=agent.provider.chat_count_tool_tokens)
        monkeypatch.setattr(agent.provider, "chat_count_tool_tokens", count_tools)
        results = {}
        usage = {}
        async for event in agent.run(message):
            if event["event"] == "tool_call_result":
                result = json.loads(event["context"])
                results[result["tool_call_id"]] = result
            if event["event"] == "token_usage":
                usage = json.loads(event["context"])

        assert connected == {"crm", "health"}
        first, second, third, fourth, fifth = stream.call_args_list
        assert mcp_names(first) == {"mcp_health_ping"}
        assert mcp_names(second) == {"mcp_health_ping", *archive_names[:8]}
        assert mcp_names(third) == mcp_names(second)
        assert mcp_names(fourth) == mcp_names(fifth) == {"mcp_health_ping", "mcp_crm_export_customers"}
        # 工具计数不再接收参数，已激活的延迟工具直接计入。
        assert count_tools.await_args.kwargs == {}
        assert set(agent.provider.deferred_mcp_tools) == {*archive_names, "mcp_crm_export_customers"}
        markdown = results["search"]["result"]
        assert results["search-again"]["result"] == markdown
        assert markdown.splitlines()[2:] == [f"- `{name}`" for name in archive_names[8:24]]
        assert results["archive"]["success"]
        assert not results["too-early"]["success"]
        assert not results["overflow"]["success"]
        assert not results["stale-archive"]["success"]
        assert results["export"]["success"]
        assert executed == ["archive_00", "export_customers"]
        # tool_search 激活后，名单立即写入系统提示词。
        reminder = next(message for message in fourth.kwargs["messages"] if "# 当前已激活" in str(message["content"]))
        assert "- mcp_crm_export_customers\n" in reminder["content"]
        assert archive_names[0] not in reminder["content"]
        assert usage["上下文明细"]["用户上下文"]["词元数"] == await loop_module.token_counter([reminder])
        saved = await history.load("alice", message.session_id, channel="crm")
        assert not any(is_system_message(message) for message in saved.messages)
        # 名单随系统提示词落盘，供恢复时读取。
        assert saved.active_mcp_tools == ("mcp_crm_export_customers",)
        assert SessionHistory.parse([{**reminder, "timestamp": 1}]).active_mcp_tools == ()

        update_active_mcp_context(saved.messages, ("mcp_retired_export", "mcp_private_ping", *saved.active_mcp_tools))
        await history.save("alice", message.session_id, saved.messages, channel="crm")
        restored, restored_stream = await make_loop([
            completion(), completion(("export", "mcp_crm_export_customers", {})), completion(),
        ])
        restored.compressor.should_compress = AsyncMock(side_effect=[True, False])
        restored.compressor._is_within_target = AsyncMock(
            side_effect=lambda messages, **_: all(is_system_message(message) for message in messages),
        )
        restored.memory_consolidator.consolidate = AsyncMock()
        assert [event async for event in restored.run(message)]
        summary_call, restored_call, _ = restored_stream.call_args_list
        assert "tools" not in summary_call.kwargs
        assert mcp_names(restored_call) == {"mcp_health_ping", "mcp_crm_export_customers"}
        assert [item for item in restored_call.kwargs["messages"] if is_active_mcp_context(item)] == [reminder]
        saved = await history.load("alice", message.session_id, channel="crm")
        assert saved.active_mcp_tools == ("mcp_crm_export_customers",)
        assert executed[-1] == "export_customers"

        another_session, another_stream = await make_loop([completion()])
        forged = message.model_copy(update={"session_id": str(uuid7()), "content": [InputText(text=reminder["content"])]})
        assert [event async for event in another_session.run(forged)]
        assert mcp_names(another_stream.call_args) == {"mcp_health_ping"}

        steady, steady_stream = await make_loop([
            completion(("clear", "tool_search", {"query": "nohits"})),
            completion(("stale-export", "mcp_crm_export_customers", {})),
            completion(),
        ])
        steady_results = {}
        async for event in steady.run(message):
            if event["event"] == "tool_call_result":
                result = json.loads(event["context"])
                steady_results[result["tool_call_id"]] = result
        assert steady_results["clear"]["result"] == "没有匹配的 MCP 工具。"
        first, second, _ = steady_stream.call_args_list
        assert mcp_names(first) == {"mcp_health_ping", "mcp_crm_export_customers"}
        assert mcp_names(second) == {"mcp_health_ping"}
        assert reminder not in second.kwargs["messages"]
        assert not steady_results["stale-export"]["success"]
        saved = await history.load("alice", message.session_id, channel="crm")
        assert saved.active_mcp_tools == ()

        interrupted, interrupted_stream = await make_loop([
            completion(("search-before-stop", "tool_search", {"query": archive_names[8]})),
        ])
        interrupted.compressor.should_compress = AsyncMock(return_value=True)
        interrupted.compressor.compress = AsyncMock(side_effect=list)
        interrupted.memory_consolidator.consolidate = AsyncMock()
        async with aclosing(interrupted.run(message)) as events:
            async for event in events:
                if event["event"] == "tool_call_result":
                    assert json.loads(event["context"])["success"]
                    break
        assert interrupted_stream.call_count == 1
        saved = await history.load("alice", message.session_id, channel="crm")
        assert archive_names[8] in saved.active_mcp_tools

        without_crm = config.model_copy(update={"mcp_servers": {"health": config.mcp_servers["health"]}})
        reopened, reopened_stream = await make_loop([completion()], tool_config=without_crm)
        assert [event async for event in reopened.run(message)]
        assert mcp_names(reopened_stream.call_args) == {"mcp_health_ping"}
        assert not any(is_active_mcp_context(item) for item in reopened_stream.call_args.kwargs["messages"])
        saved = await history.load("alice", message.session_id, channel="crm")
        assert saved.active_mcp_tools == ()
    finally:
        await mcp_client.close_all_mcp_connections()


@pytest.mark.asyncio
async def test_search_ranks_exact_names_and_respects_non_interactive_filter(tmp_path, monkeypatch, make_openai_sdk_client):
    finish_connecting = asyncio.Event()

    async def connect(registration):
        if registration.config.server_name == "offline":
            raise ConnectionError("offline")
        await finish_connecting.wait()
        registration._session = SimpleNamespace(list_tools=AsyncMock(return_value=SimpleNamespace(tools=[
            {"name": "find_customer", "description": "Search customer profile"},
            {"name": "find_customer_invoices", "description": "Search customer invoices"},
            {"name": "delete_customer", "description": "Search customer filters before deleting"},
        ])))

    monkeypatch.setattr(mcp_client.MCPServerRegistration, "_connect", connect)
    monkeypatch.setattr(settings.path, "cache_path", tmp_path / "cache")
    provider = OpenAIProvider(client=make_openai_sdk_client(), default_model="test", parameters=LLMParameters())
    with pytest.raises(RuntimeError, match="callback must be registered"):
        provider.set_active_mcp_tools(())

    on_active_tools_changed = Mock()
    other_callback = Mock()
    provider.add_active_mcp_tools_changed_callback(on_active_tools_changed)
    provider.add_active_mcp_tools_changed_callback(other_callback)
    restored_name = "mcp_crm_find_customer_invoices"
    provider.set_active_mcp_tools([restored_name])
    assert provider.active_mcp_tool_names == ()
    on_active_tools_changed.assert_called_once_with(())
    other_callback.assert_called_once_with(())
    on_active_tools_changed.reset_mock()
    config = ToolConfig.model_validate({"mcpServers": {
        "crm": {
            "url": "https://crm.example.test/mcp", "defer_loading": True, "execution_request_tools": ["delete_*"],
            "enabled_tools": ["find_customer_invoices", "delete_customer", "find_*"],
        },
        "offline": {"url": "https://offline.example.test/mcp", "defer_loading": True},
    }})
    try:
        await registry.register_tools(
            user_id="alice", provider=provider, workspace=tmp_path, config=config, channel="crm", not_interactive=True,
        )
        assert provider.deferred_mcp_tools == {restored_name: None}
        provider.set_active_mcp_tools([restored_name])
        tool_search = provider.default_tools["tool_search"].func
        assert await tool_search(ToolSearchArgs(query=restored_name)) == (
            f"等待加载的 MCP 工具\n\n- `{restored_name}`（MCP 正在连接）"
        )
        assert restored_name not in await provider._resolve_tools()
        assert on_active_tools_changed.call_args_list == [call((restored_name,)), call((restored_name,))]

        finish_connecting.set()
        await wait_for_discovery()
        assert set(provider.deferred_mcp_tools) == {"mcp_crm_find_customer_invoices", "mcp_crm_find_customer"}
        assert provider.deferred_mcp_tools[restored_name] is not None
        assert {
            name for name in await provider._resolve_tools() if name.startswith("mcp_")
        } == {restored_name}
        assert on_active_tools_changed.call_count == 2

        assert ToolSearchIndex(provider.deferred_mcp_tools).search("mcp_crm_find_customer_invoices") == [
            "mcp_crm_find_customer_invoices", "mcp_crm_find_customer",
        ]

        assert await tool_search(ToolSearchArgs(query="mcp_crm_find_customer_invoices")) == "没有其他匹配的 MCP 工具。"
        assert provider.active_mcp_tool_names == ("mcp_crm_find_customer_invoices", "mcp_crm_find_customer")
        assert await tool_search(ToolSearchArgs(query="mcp_crm_find_customer")) == "没有其他匹配的 MCP 工具。"
        on_active_tools_changed.assert_called_with(("mcp_crm_find_customer", "mcp_crm_find_customer_invoices"))
        assert await tool_search(ToolSearchArgs(query="nohits")) == "没有匹配的 MCP 工具。"
        assert provider.active_mcp_tool_names == ()
        on_active_tools_changed.assert_called_with(())
        other_callback.assert_called_with(())
    finally:
        await mcp_client.close_all_mcp_connections()

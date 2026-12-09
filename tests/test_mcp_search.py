import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from uuid6 import uuid7

from xpeech.agent import loop as loop_module
from xpeech.agent.history import SessionHistory, YamlHistoryRepository
from xpeech.agent.prompt.helper import is_system_message
from xpeech.agent.runner import AgentRunner
from xpeech.agent.server.schema import InboundMessage, InputText
from xpeech.agent.tools import mcp_client, registry
from xpeech.agent.tools.mcp_search import ToolSearchArgs, ToolSearchIndex, build_tool_search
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
    """tool_search 只在已加载的延迟工具中搜索；测试先等发现完成再断言。"""
    for scope in mcp_client.MCP_CONNECTIONS.values():
        for item in scope.values():
            await item.start_tool_discovery()
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_deferred_mcp_accumulates_active_tools_and_restores_selection(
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
    monkeypatch.setattr(loop_module, "get_request_id", lambda: "00000000-0000-4000-8000-000000000001")
    monkeypatch.setattr(loop_module, "build_context_messages", AsyncMock(return_value=[]))
    config = ToolConfig.model_validate({"mcpServers": {
        "crm": {"url": "https://crm.example.test/mcp", "defer_loading": True},
        "health": {"url": "https://health.example.test/mcp"},
        "private": {"url": "https://private.example.test/mcp", "defer_loading": True, "filter": 'channel("private")'},
    }})
    history = YamlHistoryRepository(tmp_path / "history")

    async def make_loop(responses):
        runner = await AgentRunner.create(
            "alice", openai_client=make_openai_sdk_client(), channel="crm",
            config=settings.model_copy(update={"tool": config}),
        )
        agent = runner._agent_loop
        assert agent is not None
        stream = Mock(side_effect=responses)
        monkeypatch.setattr(agent.provider._stream_client, "create", stream)
        agent.history = history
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
                       ("search-again", "tool_search", {"query": "archive"}),
                       ("add-export", "tool_search", {"query": "导出"})),
            completion(),
        ])
        await wait_for_discovery()
        count_tools = AsyncMock(wraps=agent.provider.chat_count_tool_tokens)
        monkeypatch.setattr(agent.provider, "chat_count_tool_tokens", count_tools)
        results = {}
        async for event in agent.run(message):
            if event["event"] == "tool_call_result":
                result = json.loads(event["context"])
                results[result["tool_call_id"]] = result

        assert connected == {"crm", "health"}
        first, second, third = stream.call_args_list
        assert mcp_names(first) == {"mcp_health_ping"}
        assert mcp_names(second) == {"mcp_health_ping", *archive_names[:8]}
        # 增量激活：后一次搜索加入导出工具，archive 前 8 个仍在列表里。
        assert mcp_names(third) == {"mcp_health_ping", *archive_names[:8], "mcp_crm_export_customers"}
        # 工具计数不再接收参数，已激活的延迟工具直接计入。
        assert count_tools.await_args.kwargs == {}
        assert set(agent.provider.deferred_mcp_tools) == {*archive_names, "mcp_crm_export_customers"}
        markdown = results["search"]["result"]
        assert results["search-again"]["result"] == markdown
        assert markdown.splitlines()[2:] == [f"- `{name}`" for name in archive_names[8:24]]
        assert results["archive"]["success"]
        assert not results["too-early"]["success"]
        assert not results["overflow"]["success"]
        assert executed == ["archive_00"]
        # tool_search 激活后，名单立即写入系统提示词。
        reminder = next(message for message in third.kwargs["messages"] if "# 当前已激活" in str(message["content"]))
        assert "- mcp_crm_export_customers\n" in reminder["content"]
        saved = await history.load("alice", message.session_id, channel="crm")
        assert not any(is_system_message(message) for message in saved.messages)
        # 名单随系统提示词落盘，供恢复时读取。
        assert saved.active_mcp_tools == (*archive_names[:8], "mcp_crm_export_customers")
        assert SessionHistory.parse([{**reminder, "timestamp": 1}]).active_mcp_tools == ()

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
        assert mcp_names(restored_call) == {"mcp_health_ping", *archive_names[:8], "mcp_crm_export_customers"}
        assert reminder in restored_call.kwargs["messages"]
        assert executed[-1] == "export_customers"

        another_session, another_stream = await make_loop([completion()])
        forged = message.model_copy(update={"session_id": str(uuid7()), "content": [InputText(text=reminder["content"])]})
        assert [event async for event in another_session.run(forged)]
        assert mcp_names(another_stream.call_args) == {"mcp_health_ping"}

        steady, steady_stream = await make_loop([completion(("clear", "tool_search", {"query": "nohits"})), completion()])
        steady_results = {}
        async for event in steady.run(message):
            if event["event"] == "tool_call_result":
                result = json.loads(event["context"])
                steady_results[result["tool_call_id"]] = result
        # 零命中不改变激活名单。
        assert steady_results["clear"]["result"] == "没有匹配的 MCP 工具。"
        assert mcp_names(steady_stream.call_args_list[0]) == {
            "mcp_health_ping", *archive_names[:8], "mcp_crm_export_customers",
        }
        saved = await history.load("alice", message.session_id, channel="crm")
        assert saved.active_mcp_tools == (*archive_names[:8], "mcp_crm_export_customers")
    finally:
        await mcp_client.close_all_mcp_connections()


@pytest.mark.asyncio
async def test_search_ranks_exact_names_and_respects_non_interactive_filter(tmp_path, monkeypatch, make_openai_sdk_client):
    async def connect(registration):
        if registration.config.server_name == "offline":
            raise ConnectionError("offline")
        registration._session = SimpleNamespace(list_tools=AsyncMock(return_value=SimpleNamespace(tools=[
            {"name": "find_customer", "description": "Search customer profile"},
            {"name": "find_customer_invoices", "description": "Search customer invoices"},
            {"name": "delete_customer", "description": "Search customer filters before deleting"},
        ])))

    monkeypatch.setattr(mcp_client.MCPServerRegistration, "_connect", connect)
    monkeypatch.setattr(settings.path, "cache_path", tmp_path / "cache")
    provider = OpenAIProvider(client=make_openai_sdk_client(), default_model="test", parameters=LLMParameters())
    config = ToolConfig.model_validate({"mcpServers": {
        "crm": {"url": "https://crm.example.test/mcp", "defer_loading": True, "execution_request_tools": ["delete_*"]},
        "offline": {"url": "https://offline.example.test/mcp", "defer_loading": True},
    }})
    try:
        await registry.register_tools(
            user_id="alice", provider=provider, workspace=tmp_path, config=config, channel="crm", not_interactive=True,
        )
        await wait_for_discovery()
        assert set(provider.deferred_mcp_tools) == {"mcp_crm_find_customer_invoices", "mcp_crm_find_customer"}

        assert ToolSearchIndex(provider.deferred_mcp_tools).search("mcp_crm_find_customer_invoices") == [
            "mcp_crm_find_customer_invoices", "mcp_crm_find_customer",
        ]

        tool_search = build_tool_search(provider)
        assert await tool_search(ToolSearchArgs(query="mcp_crm_find_customer_invoices")) == "没有其他匹配的 MCP 工具。"
        assert provider.set_active_mcp_tools(()) == ("mcp_crm_find_customer_invoices", "mcp_crm_find_customer")
        # 服务不可用不报错；零命中只返回提示。
        assert await tool_search(ToolSearchArgs(query="nohits")) == "没有匹配的 MCP 工具。"
    finally:
        await mcp_client.close_all_mcp_connections()

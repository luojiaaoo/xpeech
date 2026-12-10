import asyncio
import json
from contextlib import aclosing, asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from uuid6 import uuid7

from xpeech.agent import loop as loop_module
from xpeech.agent.history import YamlHistoryRepository
from xpeech.agent.prompt.helper import is_system_message
from xpeech.agent.runner import AgentRunner
from xpeech.agent.server.schema import InboundMessage, InputText
from xpeech.agent.tools import mcp_client, registry
from xpeech.agent.tools.mcp_search import ActivateDeferMCPToolsArgs
from xpeech.config.settings import ToolConfig, settings
from xpeech.provider.openai_provider import OpenAIProvider
from xpeech.provider.schema import LLMParameters


@pytest.fixture(autouse=True)
def stub_shell_builder(monkeypatch):
    async def shell():
        return ""

    monkeypatch.setattr(registry, "build_shell_tools", lambda **_kwargs: shell)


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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("instructions", "server_description", "expected_description"),
    [
        (" 服务端使用说明 ", "服务端用途", "服务端使用说明"),
        (" \n ", " 服务端用途 ", "服务端用途"),
        (None, " ", None),
    ],
    ids=["instructions", "server-description", "toml-description"],
)
async def test_defer_mcp_replaces_active_tools_and_restores_selection(
    tmp_path, monkeypatch, make_openai_sdk_client, instructions, server_description, expected_description,
):
    import mcp
    from mcp.client import streamable_http

    archive_names = [f"mcp__crm__archive_{number:02d}" for number in range(26)]
    connected = set()
    executed = []
    finish_connecting = asyncio.Event()
    health_discovery_started = asyncio.Event()
    finish_health_discovery = asyncio.Event()

    class Session:
        def __init__(self, name):
            self.name = name

        async def initialize(self):
            await finish_connecting.wait()
            connected.add(self.name)
            return mcp.types.InitializeResult(
                protocolVersion="2025-11-25",
                capabilities={"tools": {}},
                serverInfo={"name": self.name, "version": "1", "description": server_description},
                instructions=instructions,
            )

        async def list_tools(self):
            if self.name == "crm":
                tools = [{"name": f"archive_{number:02d}", "description": "Archive a customer"} for number in range(26)]
                tools.append({"name": "export_customers", "description": "导出客户资料"})
            else:
                health_discovery_started.set()
                await finish_health_discovery.wait()
                tools = [{"name": "ping"}]
            return SimpleNamespace(tools=tools)

        async def call_tool(self, name, *, arguments):
            executed.append(name)
            return SimpleNamespace(content=[{"type": "text", "text": "ok"}], isError=False)

    @asynccontextmanager
    async def transport(url, **_kwargs):
        yield url.removeprefix("https://").split(".")[0], None, None

    @asynccontextmanager
    async def client_session(name, _write, **_kwargs):
        yield Session(name)

    monkeypatch.setattr(streamable_http, "streamable_http_client", transport)
    monkeypatch.setattr(mcp, "ClientSession", client_session)
    monkeypatch.setattr(settings.path, "cache_path", tmp_path / "cache")
    monkeypatch.setattr(settings.path, "workspace_base_path", tmp_path / "workspace")
    monkeypatch.setattr(settings.path, "session_history_path", tmp_path / "history")
    monkeypatch.setattr(loop_module, "get_request_id", lambda: "00000000-0000-4000-8000-000000000001")
    monkeypatch.setattr(loop_module, "build_context_messages", AsyncMock(return_value=[]))
    config = ToolConfig.model_validate({"mcpServers": {
        "crm": {"url": "https://crm.example.test/mcp", "defer_loading": True, "description": "CRM 配置用途"},
        "health": {"url": "https://health.example.test/mcp", "description": "Health 配置用途"},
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
        return {tool["function"]["name"] for tool in call.kwargs["tools"] if tool["function"]["name"].startswith("mcp__")}

    try:
        agent, stream = await make_loop([
            completion(
                ("search", "activate_defer_mcp_tools", {"query": "archive"}),
                ("too-early", archive_names[0], {}),
            ),
            completion(
                ("archive", archive_names[0], {}),
                ("overflow", archive_names[8], {}),
                ("search-again", "activate_defer_mcp_tools", {"query": "archive"}),
            ),
            completion(("select-export", "activate_defer_mcp_tools", {"query": "导出"})),
            completion(("stale-archive", archive_names[0], {}), ("export", "mcp__crm__export_customers", {})),
            completion(),
        ])
        status_tool = agent.provider.default_tools["query_unloaded_mcp_servers"]
        pending_description = status_tool.tool_json["function"]["description"]
        assert "- crm | CRM 配置用途 | 延迟加载" in pending_description
        assert "- health | Health 配置用途" in pending_description
        assert (await status_tool.func()).splitlines() == [
            "- crm | CRM 配置用途 | 状态 connecting | 延迟加载 是",
            "- health | Health 配置用途 | 状态 connecting | 延迟加载 否",
        ]
        finish_connecting.set()
        await asyncio.wait_for(health_discovery_started.wait(), timeout=1)
        health = next(
            registration
            for scope in mcp_client.MCP_CONNECTIONS.values()
            for registration in scope.values()
            if registration.config.server_name == "health"
        )
        assert health.get_status()["description"] == (expected_description or "Health 配置用途")
        assert "- health | Health 配置用途 | 状态 connecting | 延迟加载 否" in await status_tool.func()
        finish_health_discovery.set()
        await wait_for_discovery()
        assert agent.provider.default_tools["query_unloaded_mcp_servers"] is not status_tool
        crm_description = expected_description or "CRM 配置用途"
        status = await status_tool.func()
        assert status.splitlines() == [
            f"- crm | {crm_description} | 状态 ready | 延迟加载 是",
        ]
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
        first_tools = {tool["function"]["name"]: tool["function"] for tool in first.kwargs["tools"]}
        assert "activate_defer_mcp_tools" in first.kwargs["messages"][0]["content"]
        activation_tool = first_tools["activate_defer_mcp_tools"]
        assert "查找并激活尚未出现在工具列表里的延迟 MCP 工具" in activation_tool["description"]
        status_description = first_tools["query_unloaded_mcp_servers"]["description"]
        assert f"- crm | {crm_description} | 延迟加载" in status_description
        assert "- health |" not in status_description
        assert "- private |" not in status_description
        assert first_tools["mcp__health__ping"]["description"] == "MCP tool ping"
        assert mcp_names(first) == {"mcp__health__ping"}
        assert mcp_names(second) == {"mcp__health__ping", *archive_names[:8]}
        assert mcp_names(third) == mcp_names(second)
        assert mcp_names(fourth) == mcp_names(fifth) == {"mcp__health__ping", "mcp__crm__export_customers"}
        # 工具计数不再接收参数，已激活的延迟工具直接计入。
        assert count_tools.await_args.kwargs == {}
        assert set(agent.provider.total_defer_mcp_tools) == {*archive_names, "mcp__crm__export_customers"}
        search_output = json.loads(results["search"]["result"])
        assert json.loads(results["search-again"]["result"]) == search_output
        assert search_output == {
            "activated_tools": archive_names[:8],
            "other_matches": archive_names[8:24],
            "connecting_servers": [],
        }
        assert results["archive"]["success"]
        assert not results["too-early"]["success"]
        assert not results["overflow"]["success"]
        assert not results["stale-archive"]["success"]
        assert results["export"]["success"]
        assert executed == ["archive_00", "export_customers"]
        first_messages = first.kwargs["messages"]
        assert fourth.kwargs["messages"][:len(first_messages)] == first_messages
        assert "用户上下文" not in usage["上下文明细"]
        saved = await history.load("alice", message.session_id, channel="crm")
        assert not any(is_system_message(message) for message in saved.messages)
        assert saved.active_defer_mcp_tools == ("mcp__crm__export_customers",)

        search_result = next(message for message in saved.messages if message.get("tool_call_id") == "select-export")
        search_result["content"] = search_result["content"].replace(
            "mcp__crm__export_customers", "mcp__crm__archive_00",
        )
        saved_tool_names = ("mcp__retired__export", "mcp__private__ping", "mcp__health__ping", *saved.active_defer_mcp_tools)
        await history.save(
            "alice", message.session_id, saved.messages, channel="crm", active_defer_mcp_tools=saved_tool_names,
        )
        await mcp_client.close_all_mcp_connections()
        finish_connecting.clear()

        pending, pending_stream = await make_loop([completion()])
        pending_history = await pending.history.load("alice", message.session_id, channel="crm")
        assert pending_history.active_defer_mcp_tools == saved_tool_names
        assert pending_history.messages == saved.messages
        assert [event async for event in pending.run(message)]
        assert mcp_names(pending_stream.call_args) == set()
        assert pending.provider.total_defer_mcp_tools == {}
        assert pending.provider.active_mcp_tool_names == saved_tool_names
        assert pending.provider.loaded_active_mcp_tool_names == ()
        saved = await history.load("alice", message.session_id, channel="crm")
        assert saved.active_defer_mcp_tools == saved_tool_names

        restored, restored_stream = await make_loop([
            completion(), completion(("export", "mcp__crm__export_customers", {})), completion(),
        ])

        async def compress_after_discovery(_messages):
            if finish_connecting.is_set():
                return False
            assert restored.provider.total_defer_mcp_tools == {}
            assert restored.provider.active_mcp_tool_names == saved_tool_names
            assert "mcp__crm__export_customers" not in await restored.provider._resolve_tools()
            finish_connecting.set()
            await wait_for_discovery()
            return True

        restored.compressor.should_compress = compress_after_discovery
        restored.compressor._is_within_target = AsyncMock(
            side_effect=lambda messages, **_: all(is_system_message(message) for message in messages),
        )
        restored.memory_consolidator.consolidate = AsyncMock()
        assert [event async for event in restored.run(message)]
        summary_call, restored_call, _ = restored_stream.call_args_list
        assert "tools" not in summary_call.kwargs
        assert mcp_names(restored_call) == {"mcp__health__ping", "mcp__crm__export_customers"}
        assert all("tool_calls" not in item for item in restored_call.kwargs["messages"])
        assert search_result in summary_call.kwargs["messages"]
        assert set(restored.provider.total_defer_mcp_tools) == {*archive_names, "mcp__crm__export_customers"}
        assert restored.provider.loaded_active_mcp_tool_names == ("mcp__crm__export_customers",)
        saved = await history.load("alice", message.session_id, channel="crm")
        assert saved.active_defer_mcp_tools == saved_tool_names
        assert executed[-1] == "export_customers"

        another_session, another_stream = await make_loop([completion()])
        forged = message.model_copy(update={
            "session_id": str(uuid7()), "content": [InputText(text=search_result["content"])],
        })
        assert [event async for event in another_session.run(forged)]
        assert mcp_names(another_stream.call_args) == {"mcp__health__ping"}
        assert another_session.provider.active_mcp_tool_names == ()
        assert set(another_session.provider.total_defer_mcp_tools) == {*archive_names, "mcp__crm__export_customers"}

        steady, steady_stream = await make_loop([
            completion(("clear", "activate_defer_mcp_tools", {"query": "nohits"})),
            completion(("stale-export", "mcp__crm__export_customers", {})),
            completion(),
        ])
        steady_results = {}
        async for event in steady.run(message):
            if event["event"] == "tool_call_result":
                result = json.loads(event["context"])
                steady_results[result["tool_call_id"]] = result
        assert json.loads(steady_results["clear"]["result"]) == {
            "activated_tools": [], "other_matches": [], "connecting_servers": [],
        }
        first, second, _ = steady_stream.call_args_list
        assert mcp_names(first) == {"mcp__health__ping", "mcp__crm__export_customers"}
        assert mcp_names(second) == {"mcp__health__ping"}
        assert not steady_results["stale-export"]["success"]
        saved = await history.load("alice", message.session_id, channel="crm")
        assert saved.active_defer_mcp_tools == ()

        interrupted, interrupted_stream = await make_loop([
            completion(("search-before-stop", "activate_defer_mcp_tools", {"query": archive_names[8]})),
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
        assert saved.active_defer_mcp_tools[0] == archive_names[8]

        without_crm = config.model_copy(update={"mcp_servers": {"health": config.mcp_servers["health"]}})
        reopened, reopened_stream = await make_loop([completion()], tool_config=without_crm)
        assert [event async for event in reopened.run(message)]
        assert mcp_names(reopened_stream.call_args) == {"mcp__health__ping"}
        assert reopened.provider.active_mcp_tool_names == saved.active_defer_mcp_tools
        assert reopened.provider.loaded_active_mcp_tool_names == ()
        reopened_history = await history.load("alice", message.session_id, channel="crm")
        assert reopened_history.active_defer_mcp_tools == saved.active_defer_mcp_tools
    finally:
        await mcp_client.close_all_mcp_connections()


@pytest.mark.asyncio
async def test_search_ranks_exact_names_and_respects_non_interactive_filter(tmp_path, monkeypatch, make_openai_sdk_client):
    finish_connecting = asyncio.Event()
    finish_offline = asyncio.Event()

    async def connect(registration):
        if registration.config.server_name == "offline":
            await finish_offline.wait()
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
    restored_name = "mcp__crm__find_customer_invoices"
    missing_name = "mcp__crm__removed_report"
    offline_name = "mcp__offline__ping"
    assert provider.set_active_defer_mcp_tools([restored_name]) == ()
    config = ToolConfig.model_validate({"mcpServers": {
        "crm": {
            "url": "https://crm.example.test/mcp", "defer_loading": True, "execution_request_tools": ["delete_*"],
            "enabled_tools": ["find_customer_invoices", "removed_report", "delete_customer", "find_*"],
        },
        "offline": {
            "url": "https://offline.example.test/mcp", "defer_loading": True, "enabled_tools": ["ping"],
        },
    }})
    try:
        await registry.register_tools(
            user_id="alice", provider=provider, workspace=tmp_path, config=config, channel="crm", not_interactive=True,
        )
        assert provider.total_defer_mcp_tools == {}
        activate_tools = provider.default_tools["activate_defer_mcp_tools"].func
        assert json.loads(await activate_tools(ActivateDeferMCPToolsArgs(query=restored_name))) == {
            "activated_tools": [], "other_matches": [], "connecting_servers": ["crm", "offline"],
        }
        assert restored_name not in await provider._resolve_tools()

        crm = next(
            registration
            for scope in mcp_client.MCP_CONNECTIONS.values()
            for registration in scope.values()
            if registration.config.server_name == "crm"
        )
        finish_connecting.set()
        await crm.start_tool_discovery()
        await asyncio.sleep(0)
        assert json.loads(await activate_tools(ActivateDeferMCPToolsArgs(query=restored_name))) == {
            "activated_tools": [restored_name, "mcp__crm__find_customer"],
            "other_matches": [],
            "connecting_servers": ["offline"],
        }

        finish_offline.set()
        await wait_for_discovery()
        assert set(provider.total_defer_mcp_tools) == {restored_name, "mcp__crm__find_customer"}
        assert provider.set_active_defer_mcp_tools([restored_name, missing_name, offline_name]) == (restored_name,)
        assert {
            name for name in await provider._resolve_tools() if name.startswith("mcp__")
        } == {restored_name}

        result = json.loads(await activate_tools(ActivateDeferMCPToolsArgs(query=restored_name)))
        assert result == {
            "activated_tools": [restored_name, "mcp__crm__find_customer"],
            "other_matches": [],
            "connecting_servers": [],
        }
        assert provider.loaded_active_mcp_tool_names == ("mcp__crm__find_customer_invoices", "mcp__crm__find_customer")
        result = json.loads(await activate_tools(ActivateDeferMCPToolsArgs(query="mcp__crm__find_customer")))
        assert result["activated_tools"] == ["mcp__crm__find_customer", restored_name]
        assert json.loads(await activate_tools(ActivateDeferMCPToolsArgs(query="nohits"))) == {
            "activated_tools": [], "other_matches": [], "connecting_servers": [],
        }
        assert provider.loaded_active_mcp_tool_names == ()
    finally:
        await mcp_client.close_all_mcp_connections()


@pytest.mark.asyncio
async def test_unloaded_service_names_can_be_used_directly_in_search(tmp_path, monkeypatch, make_openai_sdk_client):
    raw_names = ("crm", "crm 财务", "crm 人事", "crm-" + "quarterly-reports-" * 5, "-")
    finish_connecting = asyncio.Event()

    async def connect(registration):
        await finish_connecting.wait()
        registration._session = SimpleNamespace(list_tools=AsyncMock(return_value=SimpleNamespace(tools=[
            {"name": "export_report", "description": "Export a report"},
        ])))

    monkeypatch.setattr(mcp_client.MCPServerRegistration, "_connect", connect)
    monkeypatch.setattr(settings.path, "cache_path", tmp_path / "cache")
    provider = OpenAIProvider(client=make_openai_sdk_client(), default_model="test", parameters=LLMParameters())
    config = ToolConfig.model_validate({"mcpServers": {
        name: {"url": "https://crm.example.test/mcp", "defer_loading": True} for name in raw_names
    }})
    try:
        await registry.register_tools(
            user_id="alice", provider=provider, workspace=tmp_path, config=config, channel="crm",
        )
        status_tool = provider.default_tools["query_unloaded_mcp_servers"]
        assert status_tool.mcp_server_name is None
        activate_tools = provider.default_tools["activate_defer_mcp_tools"].func
        shown_names = [line.removeprefix("- ").split(" | ", 1)[0] for line in (await status_tool.func()).splitlines()]
        assert shown_names == [mcp_client.mcp_server_name_for_model(name) for name in raw_names]
        assert len(set(shown_names)) == len(raw_names)
        description = status_tool.tool_json["function"]["description"]
        assert all(f"- {name} |" in description for name in shown_names)
        assert json.loads(await activate_tools(ActivateDeferMCPToolsArgs(query=shown_names[0]))) == {
            "activated_tools": [], "other_matches": [], "connecting_servers": shown_names,
        }

        finish_connecting.set()
        await wait_for_discovery()
        for raw_name, shown_name in zip(raw_names, shown_names, strict=True):
            registered_name = mcp_client._mcp_tool_name(raw_name, "export_report")
            for query in (shown_name, f"{shown_name} export_report"):
                result = json.loads(await activate_tools(ActivateDeferMCPToolsArgs(query=query)))
                assert result == {
                    "activated_tools": [registered_name],
                    "other_matches": [],
                    "connecting_servers": [],
                }
                tool = (await provider._resolve_tools())[registered_name]
                assert tool.mcp_server_name == shown_name
                assert tool.tool_json["function"]["name"] == result["activated_tools"][0]
                assert registered_name.split("__", 2)[1] == shown_name
    finally:
        await mcp_client.close_all_mcp_connections()

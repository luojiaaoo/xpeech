import asyncio
import json
from contextlib import aclosing, asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from pydantic import ValidationError
from uuid6 import uuid7

from xpeech.agent import loop as loop_module
from xpeech.agent.history import YamlHistoryRepository
from xpeech.agent.runner import AgentRunner
from xpeech.agent.server.api import app
from xpeech.agent.server.schema import InboundMessage, InputText
from xpeech.agent.tool_executor import ToolExecutor
from xpeech.agent.tools import mcp_client, registry
from xpeech.agent.tools.mcp_search import ToolSearchArgs
from xpeech.config.settings import ToolConfig, settings
from xpeech.provider.litellm_provider import LiteLLMProvider
from xpeech.provider.schema import LLMParameters, ToolCallRequest
from xpeech.utils._model_messages import get_system_messages
from xpeech.utils.jwt_auth import ChannelToken, create_token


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


def search_names(result):
    return [tool["name"] for tool in json.loads(result)["tools"]]


def deferred_call(call_id, name, arguments=None):
    return call_id, "tool_call", {"name": name, "arguments": arguments or {}}


@pytest.mark.parametrize("limit", [0, -1, 9, 1.5, True, "2"])
def test_deferred_search_requires_limit_between_one_and_eight(limit):
    with pytest.raises(ValidationError):
        ToolSearchArgs.model_validate({"query": "crm", "limit": limit})


async def wait_for_discovery():
    for scope in mcp_client.MCP_CONNECTIONS.values():
        for item in scope.values():
            await item.start_tool_discovery()
    await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("instructions", "server_description", "expected_description"),
    [
        (" 服务端使用说明\n\n- 查询客户\n- 导出资料 ", "服务端用途", "服务端使用说明\n\n- 查询客户\n- 导出资料"),
        (" \n ", " 服务端用途 ", "服务端用途"),
        (None, " ", None),
    ],
    ids=["instructions", "server-description", "toml-description"],
)
async def test_deferred_mcp_schema_stays_in_search_results(
    tmp_path, monkeypatch, instructions, server_description, expected_description,
):
    import mcp
    from mcp.client import streamable_http

    archive_names = [f"mcp__crm__archive_{number:02d}" for number in range(26)]
    export_name = "mcp__crm__export_customers"
    default_name = "mcp__health__ping"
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
    config = ToolConfig.model_validate({"mcp": {"token_manager_callback_url": "http://manager:7884/mcp/oauth2/callback"}, "mcp_servers": {
        "crm": {"transport": "streamable-http", "url": "https://crm.example.test/mcp", "defer_loading": True, "description": "CRM 配置用途"},
        "health": {"transport": "streamable-http", "url": "https://health.example.test/mcp", "description": "Health 配置用途"},
        "private": {"transport": "streamable-http", "url": "https://private.example.test/mcp", "defer_loading": True, "filter": 'profile("private")'},
    }})
    monkeypatch.setattr(settings.path, "workspace_base_path", tmp_path / "workspace")
    monkeypatch.setattr(settings.path, "session_history_path", tmp_path / "history")
    monkeypatch.setattr(loop_module, "get_request_id", lambda: "00000000-0000-4000-8000-000000000001")
    monkeypatch.setattr("xpeech.provider.litellm_provider.token_counter", AsyncMock(return_value=10))
    history = YamlHistoryRepository(tmp_path / "history")

    async def make_loop(responses, *, tool_config=config):
        runner = await AgentRunner.create(
            "alice", channel="crm",
            config=settings.model_copy(update={"tool": tool_config}),
            not_interactive=False,
        )
        agent = runner._agent_loop
        assert agent is not None
        stream = Mock(side_effect=responses)
        monkeypatch.setattr(agent.provider._retry_client, "acompletion", stream)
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
                ("search", "tool_search", {"query": "archive"}),
                ("select-export", "tool_search", {"query": "导出"}),
                ("direct", archive_names[0], {}),
                deferred_call("without-search", archive_names[20]),
            ),
            completion(
                deferred_call("archive", archive_names[7]),
                deferred_call("overflow", archive_names[8]),
                ("search-again", "tool_search", {"query": "archive", "limit": 2}),
            ),
            completion(("select-exact", "tool_search", {"query": archive_names[8], "limit": 8})),
            completion(deferred_call("prior-archive", archive_names[0]), deferred_call("export", export_name)),
            completion(),
        ])
        status_tool = agent.provider.default_tools["list_deferred_or_unready_mcp_servers"]
        pending_description = status_tool.tool_json["function"]["description"]
        assert "## crm（延迟加载）\nCRM 配置用途" in pending_description
        assert "## health\nHealth 配置用途" in pending_description
        health_status = "## health（状态 connecting，延迟加载 否）\nHealth 配置用途"
        assert await status_tool.func() == (
            "## crm（状态 connecting，延迟加载 是）\nCRM 配置用途\n\n" + health_status
        )
        finish_connecting.set()
        await asyncio.wait_for(health_discovery_started.wait(), timeout=1)
        health = next(
            registration
            for scope in mcp_client.MCP_CONNECTIONS.values()
            for registration in scope.values()
            if registration.config.server_name == "health"
        )
        assert health.get_status()["description"] == (expected_description or "Health 配置用途")
        assert health_status in await status_tool.func()
        finish_health_discovery.set()
        await wait_for_discovery()
        assert agent.provider.default_tools["list_deferred_or_unready_mcp_servers"] is not status_tool
        crm_description = expected_description or "CRM 配置用途"
        status = await status_tool.func()
        assert status == f"## crm（状态 ready，延迟加载 是）\n{crm_description}"
        agent.tool_executor = ToolExecutor(agent.workspace, max_result_chars=100)
        results = {}
        async for event in agent.run(message, not_interactive=False):
            if event["event"] == "tool_call_result":
                result = json.loads(event["context"])
                results[result["id"]] = result

        assert connected == {"crm", "health"}
        first, second, _, fourth, _ = stream.call_args_list
        first_tools = {tool["function"]["name"]: tool["function"] for tool in first.kwargs["tools"]}
        assert "tool_search" in first.kwargs["messages"][0]["content"]
        assert set(first_tools["tool_call"]["parameters"]["required"]) == {"name", "arguments"}
        limit_schema = first_tools["tool_search"]["parameters"]["properties"]["limit"]
        assert {"type": "null"} in limit_schema["anyOf"]
        status_description = first_tools["list_deferred_or_unready_mcp_servers"]["description"]
        assert f"## crm（延迟加载）\n{crm_description}" in status_description
        assert "## health\n" not in status_description
        assert "## private（" not in status_description
        assert first_tools["mcp__health__ping"]["description"] == "MCP tool ping"
        assert all(mcp_names(call) == {default_name} for call in stream.call_args_list)
        assert all(call.kwargs["tools"] == first.kwargs["tools"] for call in stream.call_args_list)
        catalog = agent.provider.total_defer_mcp_tools
        assert set(catalog) == {*archive_names, export_name}
        assert search_names(results["select-exact"]["result"]) == [archive_names[8]]
        search_output = json.loads(results["search"]["result"])
        assert search_output == {
            "tools": [catalog[name].tool_json["function"] for name in archive_names[:8]],
            "other_matches": archive_names[8:16],
            "connecting_servers": [],
        }
        assert search_names(results["search-again"]["result"]) == archive_names[:2]
        search = agent.provider.default_tools["tool_search"].func
        for query in ("crm", "crm archive", "archive"):
            assert json.loads(await search(ToolSearchArgs(query=query, limit=None))) == search_output
            assert search_names(await search(ToolSearchArgs(query=query, limit=6))) == archive_names[:6]
        assert "not registered" in results["direct"]["result"]
        for call_id in ("without-search", "archive", "overflow", "prior-archive", "export"):
            assert "not registered" not in results[call_id]["result"]
            assert results[call_id]["name"] == "tool_call"
        assert sorted(executed) == ["archive_00", "archive_07", "archive_08", "archive_20", "export_customers"]
        first_messages = first.kwargs["messages"]
        assert fourth.kwargs["messages"][:len(first_messages)] == first_messages
        saved = await history.load("alice", message.session_id, channel="crm")
        assert not get_system_messages(saved)

        search_result = next(message for message in saved if message.get("tool_call_id") == "select-export")
        assert search_result in second.kwargs["messages"]
        assert json.loads(search_result["content"])["tools"] == [
            catalog[export_name].tool_json["function"],
        ]
        steady, steady_stream = await make_loop([
            completion(("no-match", "tool_search", {"query": "nohits"})),
            completion(deferred_call("prior-export", export_name)),
            completion(),
        ])
        steady_results = {}
        async for event in steady.run(message, not_interactive=False):
            if event["event"] == "tool_call_result":
                result = json.loads(event["context"])
                steady_results[result["id"]] = result
        assert search_names(steady_results["no-match"]["result"]) == []
        assert all(mcp_names(call) == {default_name} for call in steady_stream.call_args_list)
        assert "not registered" not in steady_results["prior-export"]["result"]
        saved = await history.load("alice", message.session_id, channel="crm")

        await mcp_client.close_all_mcp_connections()
        finish_connecting.clear()

        pending, pending_stream = await make_loop([completion()])
        pending_history = await pending.history.load("alice", message.session_id, channel="crm")
        assert pending_history == saved
        assert [event async for event in pending.run(message, not_interactive=False)]
        assert mcp_names(pending_stream.call_args) == set()
        assert pending.provider.total_defer_mcp_tools == {}
        saved = await history.load("alice", message.session_id, channel="crm")

        restored, restored_stream = await make_loop([
            completion(), completion(deferred_call("export-after-compression", export_name)), completion(),
        ])

        async def compress_after_discovery(messages):
            if finish_connecting.is_set():
                return False
            assert restored.provider.total_defer_mcp_tools == {}
            finish_connecting.set()
            await wait_for_discovery()
            return True

        restored.compressor.should_compress = compress_after_discovery
        restored.compressor._is_within_target = AsyncMock(
            side_effect=lambda messages, **_: get_system_messages(messages) == messages,
        )
        restored.memory_consolidator.consolidate = AsyncMock()
        restored_events = [event async for event in restored.run(message, not_interactive=False)]
        summary_call, restored_call, _ = restored_stream.call_args_list
        assert "tools" not in summary_call.kwargs
        assert mcp_names(restored_call) == {default_name}
        assert all("tool_calls" not in item for item in restored_call.kwargs["messages"])
        assert search_result in summary_call.kwargs["messages"]
        assert set(restored.provider.total_defer_mcp_tools) == {*archive_names, export_name}
        result = next(json.loads(event["context"]) for event in restored_events if event["event"] == "tool_call_result")
        assert result["id"] == "export-after-compression" and "not registered" not in result["result"]
        saved = await history.load("alice", message.session_id, channel="crm")
        assert search_result not in saved

        another_session, another_stream = await make_loop([completion()])
        forged = message.model_copy(update={
            "session_id": str(uuid7()), "content": [InputText(text=search_result["content"])],
        })
        assert [event async for event in another_session.run(forged, not_interactive=False)]
        assert mcp_names(another_stream.call_args) == {default_name}

        interrupted, interrupted_stream = await make_loop([
            completion(("search-before-stop", "tool_search", {"query": archive_names[8]})),
        ])
        interrupted.compressor.should_compress = AsyncMock(return_value=True)
        interrupted.compressor.compress = AsyncMock(side_effect=list)
        interrupted.memory_consolidator.consolidate = AsyncMock()
        async with aclosing(interrupted.run(message, not_interactive=False)) as events:
            async for event in events:
                if event["event"] == "tool_call_result":
                    assert json.loads(event["context"])["id"] == "search-before-stop"
                    break
        assert interrupted_stream.call_count == 1
        saved = await history.load("alice", message.session_id, channel="crm")
        saved_search = next(item for item in saved if item.get("tool_call_id") == "search-before-stop")
        assert search_names(saved_search["content"]) == [archive_names[8]]

        without_crm = config.model_copy(update={"mcp_servers": {"health": config.mcp_servers["health"]}})
        reopened, reopened_stream = await make_loop([completion()], tool_config=without_crm)
        assert [event async for event in reopened.run(message, not_interactive=False)]
        assert mcp_names(reopened_stream.call_args) == {default_name}
        reopened_history = await history.load("alice", message.session_id, channel="crm")
        assert saved_search in reopened_history
        assert "tool_call" not in {tool["function"]["name"] for tool in reopened_stream.call_args.kwargs["tools"]}
    finally:
        await mcp_client.close_all_mcp_connections()


@pytest.mark.asyncio
async def test_deferred_search_keeps_registered_tools_callable_after_disconnect(
    tmp_path, monkeypatch,
):
    list_tools = AsyncMock(return_value=SimpleNamespace(tools=[{"name": "archive"}, {"name": "report"}]))
    call_tool = AsyncMock(side_effect=[
        ConnectionError("connection closed"),
        {"content": [{"type": "text", "text": "ok"}]},
    ])
    attempts = 0

    async def run_connection(registration, ready, close_event):
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            ready.set_exception(ConnectionError("reconnect failed"))
            return
        registration._session = SimpleNamespace(list_tools=list_tools, call_tool=call_tool)
        ready.set_result(None)
        await close_event.wait()

    monkeypatch.setattr(mcp_client.MCPServerRegistration, "_run_connection", run_connection)
    monkeypatch.setattr(settings.path, "cache_path", tmp_path / "cache")
    config = ToolConfig.model_validate({"mcp": {"token_manager_callback_url": "http://manager:7884/mcp/oauth2/callback"}, "mcp_servers": {
        "crm": {"transport": "streamable-http", "url": "https://crm.example.test/mcp", "defer_loading": True},
    }})
    provider = LiteLLMProvider(api_key="test", api_base="https://example.test", default_model="test", parameters=LLMParameters())
    monkeypatch.setattr(provider._retry_client, "acompletion", lambda **_kwargs: completion())
    executor = ToolExecutor(tmp_path, max_result_chars=1000)

    async def execute(name, response):
        call = ToolCallRequest(id=name, name="tool_call", arguments={"name": name, "arguments": {}})
        return await executor.execute_one(call, tool_call_funcs=response.tool_call_funcs, not_interactive=False)

    try:
        await registry.register_tools(
            user_id="alice", provider=provider, workspace=tmp_path, config=config, channel="crm",
        )
        await wait_for_discovery()
        search = provider.default_tools["tool_search"].func
        status_tool = provider.default_tools["list_deferred_or_unready_mcp_servers"].func
        response = await provider.chat(messages=[])
        assert "temporarily unavailable" in (await execute("mcp__crm__archive", response)).value

        result = await search(ToolSearchArgs(query="crm report"))
        assert search_names(result) == ["mcp__crm__report"]
        assert attempts == 1
        failed = await execute("mcp__crm__report", response)
        assert "temporarily unavailable" in failed.value
        assert "状态 unavailable，延迟加载 是" in await status_tool()
        assert attempts == 2

        retried = await execute("mcp__crm__report", response)
        assert retried.succeeded and retried.value == "ok"
        assert "状态 connected，延迟加载 是" in await status_tool()
        assert attempts == 3
        list_tools.assert_awaited_once()
    finally:
        await mcp_client.close_all_mcp_connections()


@pytest.mark.asyncio
async def test_search_ranks_exact_names_and_includes_confirmation_tools(tmp_path, monkeypatch):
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
    provider = LiteLLMProvider(api_key="test", api_base="https://example.test", default_model="test", parameters=LLMParameters())
    restored_name = "mcp__crm__find_customer_invoices"
    missing_name = "mcp__crm__removed_report"
    config = ToolConfig.model_validate({"mcp": {"token_manager_callback_url": "http://manager:7884/mcp/oauth2/callback"}, "mcp_servers": {
        "crm": {
            "transport": "streamable-http",
            "url": "https://crm.example.test/mcp", "defer_loading": True, "execution_request_tools": ["delete_*"],
            "enabled_tools": ["find_customer_invoices", "removed_report", "delete_customer", "find_*"],
        },
        "offline": {
            "transport": "streamable-http",
            "url": "https://offline.example.test/mcp", "defer_loading": True, "enabled_tools": ["ping"],
        },
    }})
    try:
        await registry.register_tools(
            user_id="alice", provider=provider, workspace=tmp_path, config=config, channel="crm",
        )
        assert provider.total_defer_mcp_tools == {}
        search = provider.default_tools["tool_search"].func
        assert json.loads(await search(ToolSearchArgs(query=restored_name))) == {
            "tools": [], "other_matches": [], "connecting_servers": ["crm", "offline"],
        }

        crm = next(
            registration
            for scope in mcp_client.MCP_CONNECTIONS.values()
            for registration in scope.values()
            if registration.config.server_name == "crm"
        )
        finish_connecting.set()
        await crm.start_tool_discovery()
        await asyncio.sleep(0)
        assert json.loads(await search(ToolSearchArgs(query=restored_name))) == {
            "tools": [provider.total_defer_mcp_tools[restored_name].tool_json["function"]],
            "other_matches": [],
            "connecting_servers": ["offline"],
        }

        finish_offline.set()
        await wait_for_discovery()
        assert set(provider.total_defer_mcp_tools) == {
            restored_name, "mcp__crm__find_customer", "mcp__crm__delete_customer",
        }
        result = await search(ToolSearchArgs(query=restored_name))
        assert json.loads(result) == {
            "tools": [provider.total_defer_mcp_tools[restored_name].tool_json["function"]],
            "other_matches": [],
            "connecting_servers": [],
        }
        result = await search(ToolSearchArgs(query="mcp__crm__find_customer"))
        assert search_names(result) == ["mcp__crm__find_customer"]
        for query in ("nohits", missing_name):
            assert json.loads(await search(ToolSearchArgs(query=query))) == {
                "tools": [], "other_matches": [], "connecting_servers": [],
            }
    finally:
        await mcp_client.close_all_mcp_connections()


@pytest.mark.asyncio
async def test_deferred_service_names_can_be_used_directly_in_search(tmp_path, monkeypatch):
    raw_names = ("crm", "crm_ops", "_-crm__hr-_", "automotive-intelligence-research")
    finish_connecting = asyncio.Event()

    async def connect(registration):
        await finish_connecting.wait()
        registration._session = SimpleNamespace(list_tools=AsyncMock(return_value=SimpleNamespace(tools=[
            {"name": "export_report", "description": "Export a report"},
            {"name": "_find__customer_", "description": "Search customer profile"},
        ])))

    monkeypatch.setattr(mcp_client.MCPServerRegistration, "_connect", connect)
    monkeypatch.setattr(settings.path, "cache_path", tmp_path / "cache")
    provider = LiteLLMProvider(api_key="test", api_base="https://example.test", default_model="test", parameters=LLMParameters())
    config = ToolConfig.model_validate({"mcp": {"token_manager_callback_url": "http://manager:7884/mcp/oauth2/callback"}, "mcp_servers": {
        name: {"transport": "streamable-http", "url": "https://crm.example.test/mcp", "defer_loading": True} for name in raw_names
    }})
    try:
        await registry.register_tools(
            user_id="alice", provider=provider, workspace=tmp_path, config=config, channel="crm",
        )
        status_tool = provider.default_tools["list_deferred_or_unready_mcp_servers"]
        assert status_tool.mcp_server_name is None
        search = provider.default_tools["tool_search"].func
        shown_names = [
            line.removeprefix("## ").split("（", 1)[0]
            for line in (await status_tool.func()).splitlines()
            if line.startswith("## ")
        ]
        assert shown_names == ["crm", "crm-ops", "crm--hr", "automotive-intelligence-research"]
        description = status_tool.tool_json["function"]["description"]
        assert all(f"## {name}（延迟加载）" in description for name in shown_names)
        assert json.loads(await search(ToolSearchArgs(query=shown_names[0]))) == {
            "tools": [], "other_matches": [], "connecting_servers": shown_names,
        }

        finish_connecting.set()
        await wait_for_discovery()
        for shown_name in shown_names:
            registered_name = mcp_client._mcp_tool_name(shown_name, "export_report")
            find_name = f"mcp__{shown_name}___find__customer_"
            for query, expected in (
                (shown_name, [find_name, registered_name]),
                (find_name, [find_name]),
                (registered_name, [registered_name]),
                (f"{shown_name}\t export_report", [registered_name]),
                (f"{shown_name} nonexistent", []),
            ):
                result = await search(ToolSearchArgs(query=query))
                assert json.loads(result) == {
                    "tools": [provider.total_defer_mcp_tools[name].tool_json["function"] for name in expected],
                    "other_matches": [],
                    "connecting_servers": [],
                }
                tools = provider.total_defer_mcp_tools
                for name in expected:
                    assert tools[name].mcp_server_name == shown_name
                    assert tools[name].tool_json["function"]["name"] == name
                    assert name.split("__", 2)[1] == shown_name
    finally:
        await mcp_client.close_all_mcp_connections()


@pytest.mark.asyncio
async def test_search_uses_mcp_original_name_with_execution_confirmation(tmp_path, monkeypatch):
    remote_call = AsyncMock(return_value={"content": [{"type": "text", "text": "ok"}]})

    async def connect(registration):
        registration._session = SimpleNamespace(
            call_tool=remote_call,
            list_tools=AsyncMock(return_value=SimpleNamespace(tools=[
                {
                    "name": "导出客户", "description": "Data operation",
                    "inputSchema": {
                        "type": "object", "properties": {"customer_id": {"type": "string"}},
                        "required": ["customer_id"],
                    },
                },
                {"name": "list_records", "description": "List records"},
            ])),
        )

    monkeypatch.setattr(mcp_client.MCPServerRegistration, "_connect", connect)
    monkeypatch.setattr(settings.path, "cache_path", tmp_path / "cache")
    provider = LiteLLMProvider(api_key="test", api_base="https://example.test", default_model="test", parameters=LLMParameters())
    config = ToolConfig.model_validate({"mcp": {"token_manager_callback_url": "http://manager:7884/mcp/oauth2/callback"}, "mcp_servers": {"crm": {
        "transport": "streamable-http",
        "url": "https://crm.example.test/mcp", "defer_loading": True, "execution_request_tools": ["导出客户"],
    }}})
    try:
        await registry.register_tools(
            user_id="alice", provider=provider, workspace=tmp_path, config=config, channel="crm",
        )
        await wait_for_discovery()
        name = mcp_client._mcp_tool_name("crm", "导出客户")
        search = provider.default_tools["tool_search"].func
        for query in ("导出客户", "crm 导出客户", "crm customer_id"):
            result = await search(ToolSearchArgs(query=query))
            tool = provider.total_defer_mcp_tools[name]
            assert tool.func.mcp_original_name == "导出客户"
            assert json.loads(result)["tools"] == [tool.tool_json["function"]]
            assert tool.tool_json["function"]["parameters"]["required"] == ["customer_id", "execution_description"]

        executor = ToolExecutor(tmp_path, max_result_chars=1000)
        functions = {key: item.func for key, item in provider.default_tools.items()}
        arguments = {"customer_id": "42", "execution_description": "导出客户资料"}
        call = ToolCallRequest(id="export", name="tool_call", arguments={"name": name, "arguments": arguments})
        for invalid in (
            {"name": "read_file", "arguments": {}},
            {"name": "mcp__private__export", "arguments": arguments},
            {"name": name, "arguments": {"customer_id": "42"}},
            {"name": name, "arguments": {"execution_description": "导出"}},
            {"name": name, "arguments": []},
        ):
            failed = await executor.execute_one(
                call.model_copy(update={"arguments": invalid}), tool_call_funcs=functions, not_interactive=False,
            )
            assert not failed.succeeded
        denied = await executor.execute_one(call, tool_call_funcs=functions, not_interactive=True)
        assert not denied.succeeded and "拒绝执行" in denied.value
        remote_call.assert_not_awaited()

        monkeypatch.setattr(settings.path, "workspace_base_path", tmp_path)
        monkeypatch.setattr(settings.path, "session_history_path", tmp_path / "history")
        monkeypatch.setattr("xpeech.provider.litellm_provider.token_counter", AsyncMock(return_value=10))
        runner = AgentRunner("alice", config=settings, channel="web_client")
        agent = loop_module.AgentLoop(
            provider=provider, workspace=runner.workspace, tools=[], summary_tokens=10,
            max_iterations=3, channel="web_client",
        )
        agent.records = SimpleNamespace(append=AsyncMock())
        runner._agent_loop = agent
        monkeypatch.setattr(AgentRunner, "create", AsyncMock(return_value=runner))
        monkeypatch.setattr(provider._retry_client, "acompletion", Mock(side_effect=[
            completion(deferred_call(call.id, name, arguments)), completion(),
        ]))
        session_id = str(uuid7())
        token = create_token(ChannelToken("web_client", user_id="alice"))
        headers = {"Authorization": f"Bearer {token}", "x-session-id": session_id, "x-sender-name": "Alice"}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            task = asyncio.create_task(client.post("/chat", headers=headers, data={"content": '[{"text":"export"}]'}))
            try:
                async with asyncio.timeout(5):
                    while ("alice", session_id) not in agent.SESSION_QUESTION_EVENT:
                        if task.done():
                            pytest.fail(f"Chat ended before confirmation: {task.result().text}")
                        await asyncio.sleep(0)
                    remote_call.assert_not_awaited()
                    answer = await client.post("/answer_question", headers=headers, data={"answer": "confirm"})
                    assert answer.status_code == 200
                    response = await task
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        assert all(set(event) == {"event", "context"} and isinstance(event["context"], str) for event in events)
        assert [event["event"] for event in events] == [
            "tool_call", "question", "tool_call_result", "assistant", "assistant_end", "token_usage",
        ]
        assert json.loads(events[0]["context"]) == [[call.id, "tool_call", call.arguments]]
        question = json.loads(events[1]["context"])
        assert question["type"] == "confirm" and name in question["title"] and "42" in question["description"]
        result = json.loads(events[2]["context"])
        assert set(result) == {"id", "name", "result", "duration_seconds"}
        assert result["id"] == call.id and result["name"] == "tool_call"
        assert events[3:5] == [{"event": "assistant", "context": "Done"}, {"event": "assistant_end", "context": ""}]
        assert set(json.loads(events[5]["context"])) == {
            "上下文使用率", "输入 Token", "输出 Token", "总 Token", "会话时长", "大模型请求次数",
        }
        history = await agent.history.load("alice", session_id, channel="web_client")
        history = [item for item in history if item["role"] in {"assistant", "tool"}]
        remote_call.assert_awaited_once_with("导出客户", arguments={"customer_id": "42"})
        assert history[0]["tool_calls"][0]["function"]["name"] == "tool_call"
        assert history[1]["tool_call_id"] == call.id
    finally:
        await mcp_client.close_all_mcp_connections()

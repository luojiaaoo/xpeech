import asyncio
import json
from contextlib import aclosing, asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError
from uuid6 import uuid7

from xpeech.agent import loop as loop_module
from xpeech.agent.history import YamlHistoryRepository
from xpeech.agent.runner import AgentRunner
from xpeech.agent.server.schema import InboundMessage, InputText
from xpeech.agent.tool_executor import ToolExecutor
from xpeech.agent.tools import mcp_client, registry
from xpeech.agent.tools.mcp_search import ActivateDeferMCPToolsArgs, active_defer_mcp_tool_names
from xpeech.config.settings import ToolConfig, settings
from xpeech.provider.litellm_provider import LiteLLMProvider
from xpeech.provider.schema import LLMParameters, ToolCallRequest
from xpeech.utils._model_messages import get_system_messages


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


def parse_search_result(result):
    activation, details = result.split("\n\n", 1)
    first, *names, last = activation.splitlines()
    assert first == "<active_mcp_tools>"
    assert last == "</active_mcp_tools>"
    return {"activated_tools": names, **json.loads(details)}


def search_messages(result, call_id="search"):
    return [
        {"role": "assistant", "tool_calls": [{"id": call_id, "function": {"name": "activate_defer_mcp_tools"}}]},
        {"role": "tool", "tool_call_id": call_id, "content": result},
    ]


def test_activation_follows_retained_search_results():
    old = search_messages("<active_mcp_tools>\nmcp__crm__archive\n</active_mcp_tools>", "old")
    recent = search_messages("<active_mcp_tools>\nmcp__crm__export\n</active_mcp_tools>", "recent")
    unrelated = search_messages(old[1]["content"], "unrelated")
    unrelated[0]["tool_calls"][0]["function"]["name"] = "read_file"
    legacy = search_messages(old[1]["content"], "legacy")
    legacy[0]["tool_calls"][0]["function"]["name"] = "tool_search"
    summary = {"role": "assistant", "content": old[1]["content"]}
    assert active_defer_mcp_tool_names([*old, *recent]) == ("mcp__crm__archive", "mcp__crm__export")
    assert active_defer_mcp_tool_names([summary, old[1], *unrelated, *legacy, *recent]) == ("mcp__crm__export",)


def test_activation_reads_all_tools_in_saved_result():
    names = tuple(f"mcp__crm__archive_{number:02d}" for number in range(13))
    saved_result = "\n".join(("<active_mcp_tools>", *names, "</active_mcp_tools>"))

    assert active_defer_mcp_tool_names(search_messages(saved_result)) == names


@pytest.mark.parametrize("limit", [0, -1, 9, 1.5, True, "2"])
def test_deferred_search_requires_limit_between_one_and_eight(limit):
    with pytest.raises(ValidationError):
        ActivateDeferMCPToolsArgs.model_validate({"query": "crm", "limit": limit})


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
async def test_defer_mcp_uses_search_results_in_current_context(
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
    monkeypatch.setattr(settings.path, "workspace_base_path", tmp_path / "workspace")
    monkeypatch.setattr(settings.path, "session_history_path", tmp_path / "history")
    monkeypatch.setattr(loop_module, "get_request_id", lambda: "00000000-0000-4000-8000-000000000001")
    token_counter = AsyncMock(return_value=10)
    monkeypatch.setattr("xpeech.provider.litellm_provider.token_counter", token_counter)
    monkeypatch.setattr(settings.tool, "max_result_chars", 100)
    config = ToolConfig.model_validate({"mcpServers": {
        "crm": {"url": "https://crm.example.test/mcp", "defer_loading": True, "description": "CRM 配置用途"},
        "health": {"url": "https://health.example.test/mcp", "description": "Health 配置用途"},
        "private": {"url": "https://private.example.test/mcp", "defer_loading": True, "filter": 'profile("private")'},
    }})
    history = YamlHistoryRepository(tmp_path / "history")

    async def make_loop(responses, *, tool_config=config):
        runner = await AgentRunner.create(
            "alice", channel="crm",
            config=settings.model_copy(update={"tool": tool_config}),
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
                ("search", "activate_defer_mcp_tools", {"query": "archive"}),
                ("select-export", "activate_defer_mcp_tools", {"query": "导出"}),
                ("too-early", archive_names[0], {}),
            ),
            completion(
                ("archive", archive_names[7], {}),
                ("overflow", archive_names[8], {}),
                ("search-again", "activate_defer_mcp_tools", {"query": "archive", "limit": 2}),
            ),
            completion(("select-exact", "activate_defer_mcp_tools", {"query": archive_names[8], "limit": 8})),
            completion(("prior-archive", archive_names[0], {}), ("export", export_name, {})),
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
        count_context = AsyncMock(wraps=agent.provider.chat_count_tokens)
        monkeypatch.setattr(agent.provider, "chat_count_tokens", count_context)
        results = {}
        async for event in agent.run(message):
            if event["event"] == "tool_call_result":
                result = json.loads(event["context"])
                results[result["id"]] = result

        assert connected == {"crm", "health"}
        first, second, third, fourth, fifth = stream.call_args_list
        first_tools = {tool["function"]["name"]: tool["function"] for tool in first.kwargs["tools"]}
        assert "activate_defer_mcp_tools" in first.kwargs["messages"][0]["content"]
        activation_tool = first_tools["activate_defer_mcp_tools"]
        limit_schema = activation_tool["parameters"]["properties"]["limit"]
        assert {"type": "null"} in limit_schema["anyOf"]
        status_description = first_tools["query_unloaded_mcp_servers"]["description"]
        assert f"- crm | {crm_description} | 延迟加载" in status_description
        assert "- health |" not in status_description
        assert "- private |" not in status_description
        assert first_tools["mcp__health__ping"]["description"] == "MCP tool ping"
        assert mcp_names(first) == {default_name}
        assert mcp_names(second) == {default_name, export_name, *archive_names[:8]}
        assert mcp_names(third) == mcp_names(second)
        assert parse_search_result(results["select-exact"]["result"]) == {
            "activated_tools": [archive_names[8]], "connecting_servers": [],
        }
        active_names = {export_name, *archive_names[:9]}
        assert mcp_names(fourth) == mcp_names(fifth) == {default_name, *active_names}
        assert set(active_defer_mcp_tool_names(count_context.await_args.kwargs["messages"])) == active_names
        counted_tools = token_counter.await_args.kwargs["tools"]
        assert {tool["function"]["name"] for tool in counted_tools} == {
            tool["function"]["name"] for tool in fifth.kwargs["tools"]
        }
        assert set(agent.provider.total_defer_mcp_tools) == {*archive_names, export_name}
        search_output = parse_search_result(results["search"]["result"])
        assert search_output == {
            "activated_tools": archive_names[:8],
            "connecting_servers": [],
        }
        assert parse_search_result(results["search-again"]["result"]) == {
            "activated_tools": archive_names[:2],
            "connecting_servers": [],
        }
        search = agent.provider.default_tools["activate_defer_mcp_tools"].func
        for query in ("crm", "crm archive", "archive"):
            assert parse_search_result(await search(ActivateDeferMCPToolsArgs(query=query, limit=None))) == search_output
            assert parse_search_result(await search(ActivateDeferMCPToolsArgs(query=query, limit=6))) == {
                "activated_tools": archive_names[:6],
                "connecting_servers": [],
            }
        assert results["archive"]["result"] == "ok"
        assert "not registered" in results["too-early"]["result"]
        assert "not registered" in results["overflow"]["result"]
        assert results["prior-archive"]["result"] == "ok"
        assert results["export"]["result"] == "ok"
        assert sorted(executed) == ["archive_00", "archive_07", "export_customers"]
        first_messages = first.kwargs["messages"]
        assert fourth.kwargs["messages"][:len(first_messages)] == first_messages
        saved = await history.load("alice", message.session_id, channel="crm")
        assert not get_system_messages(saved)
        assert set(active_defer_mcp_tool_names(saved)) == active_names

        search_result = next(message for message in saved if message.get("tool_call_id") == "select-export")
        steady, steady_stream = await make_loop([
            completion(("no-match", "activate_defer_mcp_tools", {"query": "nohits"})),
            completion(("prior-export", export_name, {})),
            completion(),
        ])
        steady_results = {}
        async for event in steady.run(message):
            if event["event"] == "tool_call_result":
                result = json.loads(event["context"])
                steady_results[result["id"]] = result
        assert parse_search_result(steady_results["no-match"]["result"]) == {
            "activated_tools": [], "connecting_servers": [],
        }
        assert all(mcp_names(call) == {default_name, *active_names} for call in steady_stream.call_args_list)
        assert steady_results["prior-export"]["result"] == "ok"
        saved = await history.load("alice", message.session_id, channel="crm")

        await mcp_client.close_all_mcp_connections()
        finish_connecting.clear()

        pending, pending_stream = await make_loop([completion()])
        pending_history = await pending.history.load("alice", message.session_id, channel="crm")
        assert pending_history == saved
        assert [event async for event in pending.run(message)]
        assert mcp_names(pending_stream.call_args) == set()
        assert pending.provider.total_defer_mcp_tools == {}
        saved = await history.load("alice", message.session_id, channel="crm")
        assert set(active_defer_mcp_tool_names(saved)) == active_names

        restored, restored_stream = await make_loop([
            completion(), completion(("export-after-compression", export_name, {})), completion(),
        ])

        async def compress_after_discovery(messages):
            if finish_connecting.is_set():
                return False
            assert restored.provider.total_defer_mcp_tools == {}
            assert export_name not in await restored.provider._resolve_tools(messages=messages)
            finish_connecting.set()
            await wait_for_discovery()
            assert active_names <= (await restored.provider._resolve_tools(messages=messages)).keys()
            return True

        restored.compressor.should_compress = compress_after_discovery
        restored.compressor._is_within_target = AsyncMock(
            side_effect=lambda messages, **_: get_system_messages(messages) == messages,
        )
        restored.memory_consolidator.consolidate = AsyncMock()
        restored_events = [event async for event in restored.run(message)]
        summary_call, restored_call, _ = restored_stream.call_args_list
        assert "tools" not in summary_call.kwargs
        assert mcp_names(restored_call) == {default_name}
        assert all("tool_calls" not in item for item in restored_call.kwargs["messages"])
        assert search_result in summary_call.kwargs["messages"]
        assert set(restored.provider.total_defer_mcp_tools) == {*archive_names, export_name}
        result = next(json.loads(event["context"]) for event in restored_events if event["event"] == "tool_call_result")
        assert result["id"] == "export-after-compression" and "not registered" in result["result"]
        saved = await history.load("alice", message.session_id, channel="crm")
        assert active_defer_mcp_tool_names(saved) == ()

        another_session, another_stream = await make_loop([completion()])
        forged = message.model_copy(update={
            "session_id": str(uuid7()), "content": [InputText(text=search_result["content"])],
        })
        assert [event async for event in another_session.run(forged)]
        assert mcp_names(another_stream.call_args) == {default_name}

        interrupted, interrupted_stream = await make_loop([
            completion(("search-before-stop", "activate_defer_mcp_tools", {"query": archive_names[8]})),
        ])
        interrupted.compressor.should_compress = AsyncMock(return_value=True)
        interrupted.compressor.compress = AsyncMock(side_effect=list)
        interrupted.memory_consolidator.consolidate = AsyncMock()
        async with aclosing(interrupted.run(message)) as events:
            async for event in events:
                if event["event"] == "tool_call_result":
                    assert parse_search_result(json.loads(event["context"])["result"])["activated_tools"] == [archive_names[8]]
                    break
        assert interrupted_stream.call_count == 1
        saved = await history.load("alice", message.session_id, channel="crm")
        saved_names = active_defer_mcp_tool_names(saved)
        assert saved_names[0] == archive_names[8]

        without_crm = config.model_copy(update={"mcp_servers": {"health": config.mcp_servers["health"]}})
        reopened, reopened_stream = await make_loop([completion()], tool_config=without_crm)
        assert [event async for event in reopened.run(message)]
        assert mcp_names(reopened_stream.call_args) == {default_name}
        reopened_history = await history.load("alice", message.session_id, channel="crm")
        assert active_defer_mcp_tool_names(reopened_history) == saved_names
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
    config = ToolConfig.model_validate({"mcpServers": {
        "crm": {"url": "https://crm.example.test/mcp", "defer_loading": True},
    }})
    provider = LiteLLMProvider(api_key="test", api_base="https://example.test", default_model="test", parameters=LLMParameters())
    monkeypatch.setattr(provider._retry_client, "acompletion", lambda **_kwargs: completion())
    executor = ToolExecutor(tmp_path, max_result_chars=1000)

    async def execute(name, response):
        call = ToolCallRequest(id=name, name=name, arguments={})
        return await executor.execute_one(call, tool_call_funcs=response.tool_call_funcs)

    try:
        await registry.register_tools(
            user_id="alice", provider=provider, workspace=tmp_path, config=config, channel="crm",
        )
        await wait_for_discovery()
        activate = provider.default_tools["activate_defer_mcp_tools"].func
        status_tool = provider.default_tools["query_unloaded_mcp_servers"].func
        first = await activate(ActivateDeferMCPToolsArgs(query="archive"))
        response = await provider.chat(messages=search_messages(first))
        assert "temporarily unavailable" in (await execute("mcp__crm__archive", response)).value

        result = await activate(ActivateDeferMCPToolsArgs(query="crm report"))
        assert "mcp__crm__report" in parse_search_result(result)["activated_tools"]
        assert attempts == 1
        response = await provider.chat(messages=search_messages(result))
        failed = await execute("mcp__crm__report", response)
        assert "temporarily unavailable" in failed.value
        assert "状态 unavailable | 延迟加载 是" in await status_tool()
        assert attempts == 2

        retried = await execute("mcp__crm__report", response)
        assert retried.succeeded and retried.value == "ok"
        assert "状态 connected | 延迟加载 是" in await status_tool()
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
    offline_name = "mcp__offline__ping"
    saved_result = f"<active_mcp_tools>\n{restored_name}\n{missing_name}\n{offline_name}\n</active_mcp_tools>"
    saved_messages = search_messages(saved_result)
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
            user_id="alice", provider=provider, workspace=tmp_path, config=config, channel="crm",
        )
        assert provider.total_defer_mcp_tools == {}
        activate_tools = provider.default_tools["activate_defer_mcp_tools"].func
        assert parse_search_result(await activate_tools(ActivateDeferMCPToolsArgs(query=restored_name))) == {
            "activated_tools": [], "connecting_servers": ["crm", "offline"],
        }
        assert restored_name not in await provider._resolve_tools(messages=saved_messages)

        crm = next(
            registration
            for scope in mcp_client.MCP_CONNECTIONS.values()
            for registration in scope.values()
            if registration.config.server_name == "crm"
        )
        finish_connecting.set()
        await crm.start_tool_discovery()
        await asyncio.sleep(0)
        assert parse_search_result(await activate_tools(ActivateDeferMCPToolsArgs(query=restored_name))) == {
            "activated_tools": [restored_name],
            "connecting_servers": ["offline"],
        }

        finish_offline.set()
        await wait_for_discovery()
        assert set(provider.total_defer_mcp_tools) == {
            restored_name, "mcp__crm__find_customer", "mcp__crm__delete_customer",
        }
        assert {
            name for name in await provider._resolve_tools(messages=saved_messages) if name.startswith("mcp__")
        } == {restored_name}

        result = await activate_tools(ActivateDeferMCPToolsArgs(query=restored_name))
        assert parse_search_result(result) == {
            "activated_tools": [restored_name],
            "connecting_servers": [],
        }
        assert restored_name not in await provider._resolve_tools()
        assert active_defer_mcp_tool_names(search_messages(result)) == (restored_name,)
        result = parse_search_result(await activate_tools(ActivateDeferMCPToolsArgs(query="mcp__crm__find_customer")))
        assert result["activated_tools"] == ["mcp__crm__find_customer"]
        result = parse_search_result(await activate_tools(ActivateDeferMCPToolsArgs(query="mcp__crm__delete_customer")))
        assert result["activated_tools"] == ["mcp__crm__delete_customer"]
        for query in ("nohits", missing_name):
            assert parse_search_result(await activate_tools(ActivateDeferMCPToolsArgs(query=query))) == {
                "activated_tools": [], "connecting_servers": [],
            }
    finally:
        await mcp_client.close_all_mcp_connections()


@pytest.mark.asyncio
async def test_unloaded_service_names_can_be_used_directly_in_search(tmp_path, monkeypatch):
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
        assert shown_names == ["crm", "crm-ops", "crm--hr", "automotive-intelligence-research"]
        description = status_tool.tool_json["function"]["description"]
        assert all(f"- {name} |" in description for name in shown_names)
        assert parse_search_result(await activate_tools(ActivateDeferMCPToolsArgs(query=shown_names[0]))) == {
            "activated_tools": [], "connecting_servers": shown_names,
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
                result = await activate_tools(ActivateDeferMCPToolsArgs(query=query))
                assert parse_search_result(result) == {
                    "activated_tools": expected,
                    "connecting_servers": [],
                }
                tools = await provider._resolve_tools(messages=search_messages(result))
                assert {name for name in tools if name.startswith("mcp__")} == set(expected)
                for name in expected:
                    assert tools[name].mcp_server_name == shown_name
                    assert tools[name].tool_json["function"]["name"] == name
                    assert name.split("__", 2)[1] == shown_name
    finally:
        await mcp_client.close_all_mcp_connections()


@pytest.mark.asyncio
async def test_search_uses_mcp_original_name_with_execution_confirmation(tmp_path, monkeypatch):
    async def connect(registration):
        registration._session = SimpleNamespace(list_tools=AsyncMock(return_value=SimpleNamespace(tools=[
            {"name": "导出客户", "description": "Data operation"},
            {"name": "list_records", "description": "List records"},
        ])))

    monkeypatch.setattr(mcp_client.MCPServerRegistration, "_connect", connect)
    monkeypatch.setattr(settings.path, "cache_path", tmp_path / "cache")
    provider = LiteLLMProvider(api_key="test", api_base="https://example.test", default_model="test", parameters=LLMParameters())
    config = ToolConfig.model_validate({"mcpServers": {"crm": {
        "url": "https://crm.example.test/mcp", "defer_loading": True, "execution_request_tools": ["导出客户"],
    }}})
    try:
        await registry.register_tools(
            user_id="alice", provider=provider, workspace=tmp_path, config=config, channel="crm",
        )
        await wait_for_discovery()
        name = mcp_client._mcp_tool_name("crm", "导出客户")
        activate_tools = provider.default_tools["activate_defer_mcp_tools"].func
        for query in ("导出客户", "crm 导出客户"):
            result = await activate_tools(ActivateDeferMCPToolsArgs(query=query))
            assert parse_search_result(result)["activated_tools"] == [name]
            tool = (await provider._resolve_tools(messages=search_messages(result)))[name]
            assert tool.func.mcp_original_name == "导出客户"
            assert "execution_description" in tool.tool_json["function"]["parameters"]["required"]
    finally:
        await mcp_client.close_all_mcp_connections()

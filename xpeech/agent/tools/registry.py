from functools import partial
from pathlib import Path
from typing import Any

from ...config.settings import ToolConfig, settings
from ...utils.filter_expr import FilterContext
from ...utils.security.dcg import shell_requires_confirmation
from ..skills.skill import SkillsLoader
from .ask_user_question import ask_user_question
from .browser_preview import build_browser_preview_tool
from .document import build_document_tool
from .execution_request import build_execution_request_tool
from .file_message import build_file_message_tools
from .filesystem import build_file_tools
from .mcp_client import (
    MCPServerRegistration,
    build_mcp_server_status_tool,
    get_session_mcp_registration_from_config,
    iter_visible_mcp_servers,
    register_mcp_bindings,
)
from .mcp_search import build_tool_call, build_tool_search
from .research import build_research_tools
from .schedule import feishu_schedule_cancel, feishu_schedule_cron, feishu_schedule_list, feishu_schedule_once
from .sessions import build_session_tools
from .shell import build_shell_tools
from .skills import build_read_skill_tool
from .sleep import sleep
from .web import baidu_search, bing_search, web_fetch


async def get_visible_mcp_registrations(
    config: ToolConfig,
    user_id: str,
    workspace: Path,
    skills_loader: SkillsLoader,
) -> dict[str, MCPServerRegistration]:
    """聊天和预热共用同一套资源过滤及连接缓存。"""
    registrations: dict[str, MCPServerRegistration] = {}
    filter_context = FilterContext(
        channel=skills_loader.channel, org=skills_loader.user_organization, profile=skills_loader.profile,
    )
    for server_name, server_config in iter_visible_mcp_servers(config, filter_context):
        registration = await get_session_mcp_registration_from_config(
            user_id,
            server_name,
            server_config,
            workspace=workspace,
            skills_loader=skills_loader,
        )
        registrations[server_name] = registration
    return registrations


async def register_tools(
    *,
    user_id: str,
    provider: Any,
    workspace: Path,
    config: ToolConfig,
    channel: str,
    user_organization: str | None = None,
    profile: str | None = None,
) -> None:
    """向模型提供方注册内置工具及配置中的 MCP 工具。"""
    workspace = workspace.resolve()
    skills_loader = SkillsLoader(
        workspace, channel=channel, user_organization=user_organization,
        profile=profile,
    )
    read_image, read_video, read_file, write_file, edit_file = build_file_tools(
        workspace=workspace,
        max_result_chars=config.max_result_chars,
    )
    if provider.support_image:
        provider.register_function_tool(read_image)
    if provider.support_video:
        provider.register_function_tool(read_video)
    for tool in (read_file, write_file, edit_file):
        provider.register_function_tool(tool)

    # skill 加载专属技能
    provider.register_function_tool(build_read_skill_tool(skills_loader=skills_loader))

    # Shell 命令在执行前经过安全检查，需要确认时走用户确认流程。
    provider.register_function_tool(
        build_execution_request_tool(
            build_shell_tools(workspace=workspace, skills_loader=skills_loader),
            requires_confirmation=partial(shell_requires_confirmation, workspace=workspace),
        )
    )
    provider.register_function_tool(web_fetch)
    for tool in (baidu_search, bing_search):
        provider.register_function_tool(tool)
    for tool in build_research_tools(workspace=workspace):
        provider.register_function_tool(tool)

    browser_preview = config.browser_preview
    provider.register_function_tool(
        build_browser_preview_tool(
            workspace=workspace,
            browser_preview_path=browser_preview.browser_preview_path,
            browser_preview_base_url=browser_preview.browser_preview_base_url,
        )
    )
    provider.register_function_tool(build_document_tool(workspace=workspace))
    provider.register_function_tool(build_file_message_tools(workspace=workspace))
    provider.register_function_tool(sleep)
    provider.register_function_tool(ask_user_question)
    for tool in build_session_tools(
        user_id=user_id,
        history_path=settings.path.session_history_path,
        max_history_days=settings.llm.max_history_days,
    ):
        provider.register_function_tool(tool)
    if channel == "feishu":
        for tool in (feishu_schedule_cron, feishu_schedule_once, feishu_schedule_list, feishu_schedule_cancel):
            provider.register_function_tool(tool)

    registrations = await get_visible_mcp_registrations(config, user_id, workspace, skills_loader)

    def register_mcp_server_status_tool(_task=None):
        provider.register_function_tool(build_mcp_server_status_tool(registrations=registrations))

    if registrations:
        register_mcp_server_status_tool()

    # 不等待 MCP 工具发现；发现结束后再将工具注册给提供方。
    for server_name, registration in registrations.items():
        server_config = config.mcp_servers[server_name]
        task = registration.start_tool_discovery()
        register_bindings = partial(
            register_mcp_bindings,
            registration=registration,
            provider=provider,
            execution_request_tools=server_config.execution_request_tools,
        )
        if task.done():
            register_bindings(task)
        else:
            task.add_done_callback(register_bindings)
            task.add_done_callback(register_mcp_server_status_tool)

    defer_registrations = [registration for registration in registrations.values() if registration.defer_loading]
    if defer_registrations:
        provider.register_function_tool(
            build_tool_search(provider.total_defer_mcp_tools, registrations=defer_registrations)
        )
        provider.register_function_tool(build_tool_call(provider.total_defer_mcp_tools))

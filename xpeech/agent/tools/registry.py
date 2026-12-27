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
from .file_message import build_file_message_tools
from .filesystem import build_file_tools
from .fragment import fragment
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
from .sleep import sleep
from .skills import build_read_skill_tool
from .wait_tool import wait_tool
from .web import baidu_search, bing_search, web_fetch
from .wrappers import ExecutionConfirmationParam, register_tool


async def get_visible_mcp_registrations(
    config: ToolConfig,
    workspace: Path,
    skills_loader: SkillsLoader,
) -> dict[str, MCPServerRegistration]:
    """预热和聊天使用同一份用户上下文及连接池。"""
    context = FilterContext(
        channel=skills_loader.channel,
        org=skills_loader.user_organization,
        user_id=skills_loader.user_id,
    )
    registrations = {}
    for name, server in iter_visible_mcp_servers(config, context):
        registrations[name] = await get_session_mcp_registration_from_config(
            skills_loader.user_id, name, server, workspace=workspace, skills_loader=skills_loader,
        )
    return registrations


async def register_tools(
    *,
    user_id: str,
    provider: Any,
    workspace: Path,
    config: ToolConfig,
    channel: str,
    user_organization: str | None = None,
) -> None:
    """向模型提供方注册内置工具及配置中的 MCP 工具。"""
    workspace = workspace.resolve()
    register = partial(register_tool, provider)
    skills_loader = SkillsLoader(
        workspace, user_id=user_id, channel=channel, user_organization=user_organization,
    )

    # 文本文件工具始终注册；图片和视频读取取决于模型能力。
    read_image, read_video, read_file, write_file, edit_file = build_file_tools(
        workspace=workspace,
        max_result_chars=config.max_result_chars,
    )
    if provider.support_image:
        register(read_image)
    if provider.support_video:
        register(read_video)
    for tool in (read_file, write_file, edit_file):
        register(tool)

    # skill 加载专属技能
    register(build_read_skill_tool(skills_loader=skills_loader))

    # Shell 命令在执行前经过安全检查，需要确认时走用户确认流程。
    register(
        build_shell_tools(workspace=workspace, skills_loader=skills_loader),
        background=True,
        requires_confirmation=ExecutionConfirmationParam(
            callback=partial(shell_requires_confirmation, workspace=workspace),
            prompt="危险操作、大批量不可恢复的操作或覆盖重要数据时需要用户确认；仅读取的命令无需确认。",
        ),
    )

    register(web_fetch)
    for tool in (baidu_search, bing_search, *build_research_tools(workspace=workspace)):
        register(tool, background=True)

    # 工作区内容的预览、文档读取和文件发送。
    browser_preview = config.browser_preview
    register(
        build_browser_preview_tool(
            workspace=workspace,
            browser_preview_path=browser_preview.browser_preview_path,
            browser_preview_base_url=browser_preview.browser_preview_base_url,
        )
    )
    register(build_document_tool(workspace=workspace))
    register(build_file_message_tools(workspace=workspace))
    register(sleep)
    register(wait_tool)

    # fragment 是空操作；由工具描述要求模型只在用户明确请求时调用。
    register(fragment)

    register(ask_user_question)
    for tool in build_session_tools(
        user_id=user_id,
        history_path=settings.path.session_history_path,
        max_history_days=settings.llm.max_history_days,
    ):
        register(tool)

    # 定时任务工具只开放给飞书通道。
    if channel == "feishu":
        for tool in (feishu_schedule_cron, feishu_schedule_once, feishu_schedule_list, feishu_schedule_cancel):
            register(tool)

    # 按当前用户、渠道和组织筛选允许接入的 MCP 服务。
    registrations = await get_visible_mcp_registrations(config, workspace, skills_loader)

    def register_mcp_server_status_tool(_task=None):
        register(build_mcp_server_status_tool(registrations=registrations))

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
            execution_request_tool_prompts=server_config.execution_request_tool_prompts,
        )
        if task.done():
            register_bindings(task)
        else:
            task.add_done_callback(register_bindings)
            task.add_done_callback(register_mcp_server_status_tool)

    defer_registrations = [registration for registration in registrations.values() if registration.defer_loading]
    if defer_registrations:
        register(build_tool_search(provider.total_defer_mcp_tools, registrations=defer_registrations))
        register(build_tool_call(provider.total_defer_mcp_tools))

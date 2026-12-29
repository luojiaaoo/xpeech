"""User-bound chat and question-answer endpoints."""

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, Response, UploadFile
from fastapi.sse import EventSourceResponse

from ....config.settings import settings
from ....utils.jwt_auth import JWTAuth
from ...execute import execute_chat, execute_chat_stream
from ...loop import AgentLoop, QuestionEvent
from ...skills.skill import SkillsLoader
from ...tools.registry import get_visible_mcp_registrations
from ..auth import require_user_jwt
from ..chat_streams import CHAT_STREAMS
from ..dependencies import (
    CHAT_GUARD,
    acquire_chat_session,
    authenticated_user_id,
    authenticated_workspace,
    content,
    json_output_enabled,
    lark_user_access_token,
    sender_name_header,
    session_id_header,
    session_metadata,
)
from ..schema import (
    InputContent,
)

router = APIRouter()

ChatProfile = Annotated[
    str | None,
    Form(description="本次聊天选择的资源配置名称，供 MCP 和内置 Skill 的过滤表达式匹配"),
]


@router.post("/mcp/warmup", status_code=204)
async def warmup_mcp(
    auth: Annotated[JWTAuth, Depends(require_user_jwt)],
    user_id: Annotated[str, Depends(authenticated_user_id)],
    profile: ChatProfile = None,
) -> None:
    """启动当前用户可见的 MCP 工具发现，连接在后台完成。"""
    if not settings.tool.mcp_servers:
        return
    workspace = Path(await authenticated_workspace(user_id))
    organization = await settings.organization.resolve_user_organization(user_id)
    skills_loader = SkillsLoader(
        workspace, channel=auth.channel, user_organization=organization, profile=profile,
    )
    registrations = await get_visible_mcp_registrations(settings.tool, user_id, workspace, skills_loader)
    for registration in registrations.values():
        registration.start_tool_discovery()


@router.get("/chat/status")
async def chat_status(
    response: Response,
    user_id: Annotated[str, Depends(authenticated_user_id)],
    session_id: Annotated[str, Depends(session_id_header)],
) -> dict[str, bool]:
    """查询会话是否仍被请求占用，包括生成结束后的响应清理阶段。"""
    response.headers["Cache-Control"] = "no-store"
    return {"active": await CHAT_GUARD.is_active(user_id, session_id)}


@router.post("/chat/stop")
async def stop_chat(
    user_id: Annotated[str, Depends(authenticated_user_id)],
    session_id: Annotated[str, Depends(session_id_header)],
) -> dict[str, bool]:
    """停止当前用户指定会话的 SSE 生成任务，等待模型并发名额归还。"""
    return {"stopped": await CHAT_STREAMS.stop(user_id, session_id)}


@router.post("/answer_question")
async def answer_question(
    user_id: Annotated[str, Depends(authenticated_user_id)],
    session_id: Annotated[str, Depends(session_id_header)],
    answer: Annotated[str, Form(description="回答内容")],
):
    """提交用户答案并唤醒正在等待的 Agent 循环。"""
    question_event: QuestionEvent | None = AgentLoop.SESSION_QUESTION_EVENT.get(
        (user_id, session_id)
    )
    if question_event is not None:
        question_event.answer = answer
        question_event.event.set()
        return {"message": "Answer received"}
    return {"message": "Question event not found"}


async def chat_events(
    auth: Annotated[JWTAuth, Depends(require_user_jwt)],
    user_id: Annotated[str, Depends(authenticated_user_id)],
    session_id: Annotated[str, Depends(session_id_header)],
    sender_name: Annotated[str, Depends(sender_name_header)],
    session_metadata: Annotated[dict[str, str], Depends(session_metadata)],
    content: Annotated[InputContent, Depends(content)],
    files: Annotated[list[UploadFile], File(default_factory=list, description="消息附件列表")],
    json_output: Annotated[bool, Depends(json_output_enabled)],
    profile: ChatProfile = None,
) -> AsyncIterator[AsyncIterator[dict[str, Any]]]:
    """在发送 SSE 响应前准备工作区，并在请求结束时关闭事件流。"""
    async with execute_chat_stream(
        user_id,
        content=content,
        sender_name=sender_name,
        channel=auth.channel,
        session_id=session_id,
        session_metadata=session_metadata,
        files=files,
        json_output=json_output,
        profile=profile,
    ) as events:
        yield events


@router.post(
    "/chat",
    response_class=EventSourceResponse,
    responses={400: {"description": "The configured model does not support the requested JSON output mode"}},
    dependencies=[
        Depends(acquire_chat_session, scope="request"),
        Depends(lark_user_access_token, scope="request"),
    ],
)
async def chat(
    events: Annotated[AsyncIterator[dict[str, Any]], Depends(chat_events)],
):
    """接收用户消息，并以 SSE 流持续返回 Agent 事件。"""
    async for event in events:
        yield event


@router.post(
    "/chat_sync",
    responses={400: {"description": "The configured model does not support the requested JSON output mode"}},
    dependencies=[Depends(lark_user_access_token, scope="request")],
)
async def chat_sync(
    auth: Annotated[JWTAuth, Depends(require_user_jwt)],
    user_id: Annotated[str, Depends(authenticated_user_id)],
    session_id: Annotated[str, Depends(session_id_header)],
    sender_name: Annotated[str, Depends(sender_name_header)],
    session_metadata: Annotated[dict[str, str], Depends(session_metadata)],
    content: Annotated[InputContent, Depends(content)],
    files: Annotated[list[UploadFile], File(default_factory=list, description="消息附件列表")],
    json_output: Annotated[bool, Depends(json_output_enabled)],
    profile: ChatProfile = None,
) -> list[dict[str, Any]]:
    """接收用户消息，阻塞运行 Agent，并一次性返回合并后的全部事件。

    调用方每次应传入新的 UUIDv7。同步调用从空历史开始，按传入的会话 ID 保存结果，不占用会话并发锁。
    """
    result = await execute_chat(
        user_id,
        content=content,
        sender_name=sender_name,
        channel=auth.channel,
        session_id=session_id,
        session_metadata=session_metadata,
        files=files,
        json_output=json_output,
        profile=profile,
    )
    return result

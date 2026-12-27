"""User-bound chat and interaction answer endpoints."""

from collections.abc import AsyncGenerator, AsyncIterator
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.sse import EventSourceResponse
from pydantic import Json

from ....config.settings import settings
from ....utils.answer import InteractionType
from ....utils.jwt_auth import JWTAuth
from ...execute import execute_chat, execute_chat_stream
from ...loop import AgentLoop, PendingAnswer
from ...skills.skill import SkillsLoader
from ...tools.registry import get_visible_mcp_registrations
from ..auth import require_user_jwt
from ..chat_streams import CHAT_STREAMS
from ..dependencies import (
    authenticated_user_id,
    authenticated_workspace,
    content,
    json_output_enabled,
    sender_name_header,
    session_id_header,
    session_metadata,
)
from ..schema import (
    InputContent,
)
from ..session_guard import CHAT_GUARD

router = APIRouter()


@router.post("/mcp/warmup", status_code=204)
async def warmup_mcp(
    auth: Annotated[JWTAuth, Depends(require_user_jwt)],
    user_id: Annotated[str, Depends(authenticated_user_id)],
) -> None:
    """提前启动当前用户可见的 MCP 连接和工具发现，立即返回。"""
    if not settings.tool.mcp_servers:
        return
    workspace = Path(await authenticated_workspace(user_id))
    organization = await settings.extra_user_info.resolve_user_organization(user_id)
    skills_loader = SkillsLoader(
        workspace, user_id=user_id, channel=auth.channel, user_organization=organization,
    )
    registrations = await get_visible_mcp_registrations(settings.tool, workspace, skills_loader)
    for registration in registrations.values():
        registration.start_tool_discovery()


@router.get("/chat/status")
async def chat_status(
    response: Response,
    user_id: Annotated[str, Depends(authenticated_user_id)],
    session_id: Annotated[str, Depends(session_id_header)],
) -> dict[str, bool]:
    """查询会话是否仍有执行中的 loop，包括历史保存等清理阶段。"""
    response.headers["Cache-Control"] = "no-store"
    return {"active": await CHAT_GUARD.is_active(user_id, session_id)}


@router.post("/chat/stop")
async def stop_chat(
    user_id: Annotated[str, Depends(authenticated_user_id)],
    session_id: Annotated[str, Depends(session_id_header)],
) -> dict[str, bool]:
    """停止当前用户指定会话的 SSE 生成任务，等待模型并发名额归还。"""
    return {"stopped": await CHAT_STREAMS.stop(user_id, session_id)}


# Preserve the OpenAPI operation ID used by existing clients.
@router.post(
    "/answer", operation_id="answer_question_answer_post",
    responses={409: {"description": "交互已结束或与当前等待的交互不匹配"}},
)
async def submit_answer(
    user_id: Annotated[str, Depends(authenticated_user_id)],
    session_id: Annotated[str, Depends(session_id_header)],
    answer: Annotated[str, Form(description="表单回答的 Markdown 原文，或执行确认的纯文本 confirm / cancel")],
    interaction_id: Annotated[str, Form(min_length=1, description="交互事件 context 中的 interaction_id")],
    interaction_type: Annotated[InteractionType, Form(description="原交互事件的 event 字段值")],
    extra_data: Annotated[Json[dict[str, Any]] | None, Form(description="通道附加数据，JSON 对象字符串，仅在接口层校验")] = None,
):
    """提交用户答复并唤醒正在等待的 Agent 循环。"""
    pending_answer: PendingAnswer | None = AgentLoop.PENDING_ANSWERS.get(
        (user_id, session_id)
    )
    if (
        pending_answer is None
        or pending_answer.interaction_id != interaction_id
        or pending_answer.interaction_type != interaction_type
        or pending_answer.event.is_set()
    ):
        raise HTTPException(status_code=409, detail="该交互已结束或与当前等待的交互不匹配")
    pending_answer.answer = answer
    pending_answer.event.set()
    return {"message": "Answer received"}


async def chat_events(
    request: Request,
    auth: Annotated[JWTAuth, Depends(require_user_jwt)],
    user_id: Annotated[str, Depends(authenticated_user_id)],
    session_id: Annotated[str, Depends(session_id_header)],
    sender_name: Annotated[str, Depends(sender_name_header)],
    session_metadata: Annotated[dict[str, str], Depends(session_metadata)],
    content: Annotated[InputContent, Depends(content)],
    files: Annotated[list[UploadFile], File(default_factory=list, description="消息附件列表")],
    json_output: Annotated[bool, Depends(json_output_enabled)],
) -> AsyncIterator[AsyncGenerator[dict[str, Any], None]]:
    """在请求结束时关闭 SSE 数据源，包括断连时暂停在 yield 的情况。"""
    async with execute_chat_stream(
        user_id,
        openai_client=request.app.state.openai_client,
        content=content,
        sender_name=sender_name,
        channel=auth.channel,
        session_id=session_id,
        session_metadata=session_metadata,
        files=files,
        json_output=json_output,
    ) as events:
        yield events


@router.post(
    "/chat",
    response_class=EventSourceResponse,
    responses={
        400: {"description": "The configured model does not support the requested JSON output mode"},
        409: {"description": "Request identity or session context differs from the active session"},
    },
)
async def chat(
    events: Annotated[AsyncGenerator[dict[str, Any], None], Depends(chat_events)],
):
    """启动会话或插入活跃 loop，返回带 turn_id 的 user 事件。

    插入请求随后返回 command 确认，输出沿原 SSE 返回。
    """
    async for event in events:
        yield event


@router.post(
    "/chat_sync",
    responses={400: {"description": "The configured model does not support the requested JSON output mode"}},
)
async def chat_sync(
    request: Request,
    auth: Annotated[JWTAuth, Depends(require_user_jwt)],
    user_id: Annotated[str, Depends(authenticated_user_id)],
    session_id: Annotated[str, Depends(session_id_header)],
    sender_name: Annotated[str, Depends(sender_name_header)],
    session_metadata: Annotated[dict[str, str], Depends(session_metadata)],
    content: Annotated[InputContent, Depends(content)],
    files: Annotated[list[UploadFile], File(default_factory=list, description="消息附件列表")],
    json_output: Annotated[bool, Depends(json_output_enabled)],
) -> list[dict[str, Any]]:
    """接收用户消息，阻塞运行 Agent，并一次性返回合并后的全部事件。

    调用方每次应传入新的 UUIDv7。同步调用从空历史开始，按传入的会话 ID 保存结果，不占用会话并发锁。
    """
    return await execute_chat(
        user_id,
        openai_client=request.app.state.openai_client,
        content=content,
        sender_name=sender_name,
        channel=auth.channel,
        session_id=session_id,
        session_metadata=session_metadata,
        files=files,
        json_output=json_output,
    )

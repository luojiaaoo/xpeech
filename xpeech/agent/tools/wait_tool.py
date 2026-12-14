"""通过用户缓存目录中的状态文件等待和读取后台工具结果。"""

import asyncio
import json
import time
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import quote

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from ...config.settings import settings
from ...utils.file_io import LockedFile
from ...utils.ids import validate_user_id
from .postprocess import WaitRequest

# 等待参数只接受整秒。全局超时不足一秒时，执行器仍按实际配置提前终止调用。
YieldTime = Annotated[int, Field(strict=True, ge=1, le=max(1, int(settings.tool.max_tool_timeout)))]


def yield_default(seconds: int) -> int:
    return max(1, min(seconds, int(settings.tool.max_tool_timeout)))


class WaitToolArgs(BaseModel):
    task_id: str = Field(pattern=r"^[0-9a-f]{32}$", description="Task ID returned by a tool in this session")
    yield_time_seconds: YieldTime = Field(
        default=yield_default(30), description="Wait up to this many seconds for completion. Return sooner if ready.",
    )


class ToolTaskError(Exception):
    """已由执行器格式化的任务错误。"""


class RunningTask(BaseModel):
    status: Literal["running"] = "running"
    deadline: float


def running_receipt(task_id: str) -> str:
    """生成首次转入后台和再次等待超时共用的回执。"""
    return json.dumps({
        "status": "running",
        "task_id": task_id,
        "message": "Call wait_tool with this task_id in the same session. Do not restart the tool.",
    })


class StoredResult(BaseModel):
    """只保存执行器处理过的结果，不保存原始参数或可执行对象。"""

    succeeded: bool
    value: str | list[dict[str, Any]]


_STATE = TypeAdapter(RunningTask | StoredResult)


def result_dir(user_id: str, session_id: str) -> Path:
    base = settings.path.cache_path / "background-tool-results" / validate_user_id(user_id)
    return base / f"session={quote(session_id, safe='')}"


async def wait_tool(args: WaitToolArgs) -> WaitRequest:
    """Read a prior task's saved result, or return running with the same task_id. Never restarts the tool.

    Prefer a long wait when no independent work remains. Wait again if still running. Independent tasks can be waited on in parallel.
    Saved outputs can be read again in later turns of this session.
    """
    return WaitRequest(args)


async def wait_for_task(
    args: WaitToolArgs, *, user_id: str, session_id: str,
) -> str | list[dict[str, Any]] | RunningTask:
    """等待已登记的任务，等待窗口结束时返回当前运行状态。"""
    if not user_id or not session_id:
        raise ToolTaskError("Waiting for a tool requires a user and session.")
    path = result_dir(user_id, session_id) / f"{args.task_id}.json"
    file = LockedFile(path)
    wait_until = time.monotonic() + args.yield_time_seconds
    delay = 0.01
    while True:
        try:
            state = _STATE.validate_json(await file.read_bytes())
        except FileNotFoundError:
            raise ToolTaskError("Unknown task_id or result unavailable for this session.") from None
        except (OSError, ValidationError) as exc:
            raise ToolTaskError("Unable to read the saved tool result.") from exc
        if isinstance(state, StoredResult):
            break
        # 异常退出可能留下 running 文件，避免后续查询一直等待。
        if time.time() >= state.deadline:
            raise ToolTaskError("Background task did not publish a result before its deadline.")
        remaining = wait_until - time.monotonic()
        if remaining <= 0:
            return state
        await asyncio.sleep(min(delay, remaining))
        delay = min(delay * 2, 0.5)

    if not state.succeeded:
        raise ToolTaskError(state.value)
    return state.value

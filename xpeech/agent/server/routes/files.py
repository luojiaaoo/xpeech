from datetime import UTC, datetime
from pathlib import Path
from stat import S_ISDIR, S_ISREG
from typing import Annotated

import anyio
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse

from ....exceptions import PathProtectionError
from ...tools.helper import safe_resolve_workspace_path
from ..dependencies import authenticated_user_id, user_workspace

router = APIRouter()


async def authenticated_workspace(user_id: str) -> anyio.Path:
    workspace = anyio.Path(await anyio.to_thread.run_sync(user_workspace, user_id))
    await workspace.mkdir(parents=True, exist_ok=True)
    return workspace


async def _workspace_entry(path: anyio.Path, workspace: anyio.Path) -> dict | None:
    try:
        info = await path.stat()
    except (OSError, RuntimeError):
        return None
    is_directory = S_ISDIR(info.st_mode)
    if not is_directory and not S_ISREG(info.st_mode):
        return None
    return {
        "name": path.name,
        "path": path.relative_to(workspace).as_posix(),
        "is_directory": is_directory,
        "modified_at": datetime.fromtimestamp(info.st_mtime, UTC).isoformat(),
        "size": None if is_directory else info.st_size,
    }


@router.get("/files/list")
async def list_workspace_files(
    user_id: Annotated[str, Depends(authenticated_user_id)],
    path: str = "",
    query: Annotated[str, Query(max_length=255)] = "",
    offset: Annotated[int, Query(ge=0)] = 0,
):
    """Browse only the authenticated user's workspace; never follow escaping links."""
    workspace = await authenticated_workspace(user_id)
    try:
        directory = await (workspace / path).resolve()
    except (OSError, RuntimeError, ValueError):
        raise HTTPException(422, "Invalid directory path") from None
    if not directory.is_relative_to(workspace):
        raise HTTPException(403, "Directory is outside the workspace")

    if not await directory.is_dir():
        raise HTTPException(404, "Directory not found")
    entries = []
    try:
        async for child in directory.iterdir():
            if not child.name.casefold().startswith(query.casefold()):
                continue
            try:
                resolved = await child.resolve()
            except (OSError, RuntimeError):
                continue
            if not resolved.is_relative_to(workspace):
                continue
            entry = await _workspace_entry(child, workspace)
            if entry is None:
                continue
            entries.append(entry)
    except OSError:
        raise HTTPException(403, "Directory cannot be read") from None
    entries.sort(key=lambda item: (not item["is_directory"], item["name"].casefold()))
    return {"entries": entries[offset:offset + 100], "truncated": len(entries) > offset + 100}


@router.get("/files")
async def download_session_file(
    user_id: Annotated[str, Depends(authenticated_user_id)],
    path: Annotated[str, Query(description="File path returned by a send_file event.")],
):
    """下载指定会话工作区内的文件。"""
    workspace = user_workspace(user_id)
    try:
        file_path = safe_resolve_workspace_path(
            Path(path),
            workspace,
            protect_read_only_file=False,
        )
    except PathProtectionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from None
    if not file_path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="File not found")

    return FileResponse(file_path, filename=file_path.name)

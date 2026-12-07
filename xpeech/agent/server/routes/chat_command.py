"""User-scoped choices for web chat commands and skills."""

from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from ....utils.channel_jwt import UserJWTAuth
from ...commands import CHAT_COMMANDS
from ..auth import require_user_jwt
from ..dependencies import authenticated_user_id
from .skills import list_skills

router = APIRouter()


@router.get("/chat_command")
async def chat_command_choices(
    auth: Annotated[UserJWTAuth, Depends(require_user_jwt)],
    user_id: Annotated[str, Depends(authenticated_user_id)],
):
    skills = await list_skills(auth, user_id)
    return JSONResponse({
        "commands": [
            {"name": name.removeprefix("/"), "description": command.description}
            for name, command in CHAT_COMMANDS.items()
        ],
        "skills": [
            {"name": skill.metadata.name, "description": skill.metadata.description, "sandbox_filepath": skill.sandbox_filepath}
            for skill in skills if not skill.metadata.internal
        ],
    }, headers={"Cache-Control": "no-store"})

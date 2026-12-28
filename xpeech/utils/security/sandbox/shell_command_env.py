"""Per-command Shell environment variables and their user credentials."""

from datetime import timedelta

from ....agent.server.context import get_lark_user_access_token
from ...jwt_auth import InternalUserToken, SHELL_USER_AUDIENCE, create_token


def build_shell_command_env(user_id: str) -> dict[str, str | None]:
    # JWT 固定有效 2 小时，供继承它的后台进程在沙盒存活期间调用飞书。
    return {
        "LARKSUITE_CLI_USER_ACCESS_TOKEN": get_lark_user_access_token(),
        "SHELL_USER_JWT": create_token(InternalUserToken(user_id, SHELL_USER_AUDIENCE, lifetime=timedelta(hours=2))),
    }

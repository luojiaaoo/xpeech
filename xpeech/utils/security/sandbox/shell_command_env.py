"""Per-command Shell environment variables and their user credentials."""

from datetime import timedelta

from ...jwt_auth import InternalUserToken, SHELL_USER_AUDIENCE, create_token


def build_shell_command_env(user_id: str) -> dict[str, str]:
    # JWT 固定有效 2 小时，供继承它的后台进程在沙盒存活期间调用飞书。
    token = create_token(InternalUserToken(user_id, SHELL_USER_AUDIENCE, lifetime=timedelta(hours=2)))
    return {"SHELL_USER_JWT": token}

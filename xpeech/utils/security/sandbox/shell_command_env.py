"""Per-command Shell environment variables and their user credentials."""

from datetime import timedelta

from ...internal_jwt import ShellUserJWT


def build_shell_command_env(user_id: str) -> dict[str, str]:
    # JWT 固定有效 2 小时，供继承它的后台进程在沙盒存活期间调用飞书。
    return {"SHELL_USER_JWT": ShellUserJWT.create(user_id, lifetime=timedelta(hours=2))}

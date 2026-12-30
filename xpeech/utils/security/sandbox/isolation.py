"""Shared bubblewrap isolation for Shell and stdio MCP processes."""

import json
import os
import shlex
import sys
from hashlib import sha256
from pathlib import Path

import anyio

from ....agent.server.context import get_user_id
from ....agent.skills.skill import SkillsLoader
from ....config.settings import settings
from ...file_io import ensure_path
from ...ids import validate_user_id
from .schema import SandboxCommand

_DEFAULT_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
SANDBOX_EXECUTABLES = ("bwrap", "bash")
NETWORK_SANDBOX_EXECUTABLES = (*SANDBOX_EXECUTABLES, "slirp4netns")


async def _mount_identities(paths: list[Path]) -> list[tuple[int, int]]:
    """Detect replacements while allowing in-place edits through existing mounts."""
    identities = []
    for path in paths:
        stat = await anyio.Path(path).stat()
        identities.append((stat.st_dev, stat.st_ino))
    return identities


def _add_setenv(args: list[str], key: str, value: str) -> None:
    args.extend(["--setenv", key, value])


def get_sandbox_home(workspace: Path) -> Path:
    """Create the workspace's private home without expanding the backend's HOME."""
    workspace = workspace.resolve()
    home = workspace / "home"
    if home.is_symlink():
        raise ValueError(f"Sandbox home must not be a symlink: {home}")
    return ensure_path(home).resolve()


def get_sandbox_tmp(user_id: str) -> Path:
    """Create and validate the user's shared sandbox temporary directory."""
    return ensure_path(settings.path.cache_path / "tmp" / validate_user_id(user_id))


def _sandbox_path(home: Path) -> str:
    inherited_path = os.environ.get("PATH") or ""
    path_entries = [
        str(home / ".local" / "bin"),
        str(home / ".npm-global" / "bin"),
        str(home / "go" / "bin"),
        "/usr/local/go/bin",
        inherited_path,
        _DEFAULT_PATH,
    ]
    return ":".join(entry for entry in path_entries if entry)


async def _iter_sandbox_home_config_files() -> list[tuple[Path, Path]]:
    """Return (source, relative path) pairs for sandbox HOME config files."""
    config_root = settings.path.sandbox_home_path
    if not config_root.is_dir():
        return []

    config_files: list[tuple[Path, Path]] = []
    sources = [source async for source in anyio.Path(config_root).rglob("*")]
    for source in sorted(sources, key=Path):
        if not await source.is_file() or await source.is_symlink():
            continue
        source_path = Path(source)
        resolved_source = source_path.resolve()
        if not resolved_source.is_relative_to(config_root):
            continue
        config_files.append((resolved_source, source_path.relative_to(config_root)))
    return config_files


async def build_sandbox_command(
    command: str | list[str], workspace: Path, *, skills_loader: SkillsLoader,
    network_isolation: bool = True, extra_readonly_paths: tuple[Path, ...] = (),
) -> SandboxCommand:
    """Build the launch arguments and sandbox fingerprint from the same set of mounts."""
    workspace = workspace.resolve()
    workspace_python_env = workspace / ".venv"
    home = get_sandbox_home(workspace)
    config_home = home / ".config"
    user_id = get_user_id()
    workspace_skills = workspace / "skills"
    if user_id is None:
        raise ValueError("User ID is required for the sandbox")
    sandbox_tmp = await anyio.to_thread.run_sync(get_sandbox_tmp, user_id)

    args: list[str] = []
    if network_isolation:
        # Run the standard-library launcher outside the mount namespace. It
        # configures bwrap's network before allowing the command to execute.
        args.extend([
            sys.executable, "-I", str(Path(__file__).parent / "scripts" / "sandbox_network.py"),
        ])
    args.extend([
        "bwrap",
        "--new-session",
        "--die-with-parent",
        "--unshare-pid",
        "--unshare-ipc",
        "--cap-drop", "ALL",
        # Preserve root's file access across host bind mounts. Read-only mounts
        # still enforce write protection for built-in skills and system paths.
        "--cap-add", "CAP_DAC_OVERRIDE",
    ])
    if network_isolation:
        args.append("--unshare-net")

    sandbox_env: dict[str, str] = {
        "HOME": str(home),
        "XDG_CONFIG_HOME": str(config_home),
        "PATH": _sandbox_path(home),
        "PIP_REQUIRE_VIRTUALENV": "true",  # 确保 pip 在虚拟环境中运行
        "UV_PROJECT_ENVIRONMENT": str(workspace_python_env),  # uv虚拟py环境路径
        "UV_CACHE_DIR": str(home / ".cache" / "uv"),  # 包缓存目录
        "NPM_CONFIG_PREFIX": str(home / ".npm-global"),  # npm 全局安装目录
        "GOPATH": str(home / "go"),
        "GOMODCACHE": str(home / "go" / "pkg" / "mod"),
        "GOCACHE": str(home / ".cache" / "go-build"),
        "GOENV": str(config_home / "go" / "env"),
    }
    for key, value in sandbox_env.items():
        _add_setenv(args, key, value)

    args.extend(["--ro-bind", "/usr", "/usr"])
    for path in (
        "/bin",
        "/lib",
        "/lib64",
        "/opt",
        "/etc/alternatives",
        # TShark uses system protocol preferences and Lua configuration here.
        "/etc/wireshark",
        # Headless LibreOffice resolves shared registry links through /etc.
        "/etc/libreoffice",
        "/etc/papersize",
        # TeX Live stores configuration, generated formats and symlink targets here.
        "/etc/texmf",
        "/var/lib/texmf",
        # ImageMagick resolves system policies, fonts and delegates here.
        "/etc/ImageMagick-6",
        # Fontconfig needs its configuration as well as fonts under /usr.
        "/etc/fonts",
        "/var/cache/fontconfig",
        "/etc/ssl/certs",
        "/etc/pki/tls/certs",
        "/etc/pki/ca-trust",
        "/etc/crypto-policies",
        "/etc/ld.so.cache",
        "/etc/hosts",
    ):
        args.extend(["--ro-bind-try", path, path])
    if not network_isolation:
        args.extend(["--ro-bind-try", "/etc/resolv.conf", "/etc/resolv.conf"])

    # System paths are stable for the service lifetime. Only inspect sources
    # that can be replaced while a sandbox is running.
    tracked_paths: list[Path] = []

    def add_dynamic_bind(source: Path, target: Path, *, readonly: bool = True) -> None:
        args.extend(["--ro-bind" if readonly else "--bind", str(source), str(target)])
        tracked_paths.append(source)

    args.extend(["--proc", "/proc", "--dev", "/dev"])
    args.extend(["--bind", str(sandbox_tmp), "/tmp"])
    args.extend(["--tmpfs", str(workspace.parent), "--dir", str(workspace)])
    add_dynamic_bind(workspace, workspace, readonly=False)
    args.extend(["--dir", str(config_home)])

    # Keep centrally managed HOME config files read-only while all writable
    # HOME state remains private to the current workspace.
    for source, relative_path in await _iter_sandbox_home_config_files():
        add_dynamic_bind(source, home / relative_path)

    # Present built-in and custom skills through one workspace/skills tree.
    # Built-in directories are mounted read-only over same-named workspace
    # skills so the built-in version always has priority inside the sandbox.
    for skill in await skills_loader.list_skill_info(builtin_only=True):
        # Use the directory name, which can differ from frontmatter's name.
        target = workspace_skills / Path(skill.sandbox_filepath).parent.name
        builtin_skill = (skills_loader.builtin_skills / target.name).resolve()
        add_dynamic_bind(builtin_skill, target)

    for path in extra_readonly_paths:
        args.extend(["--ro-bind", str(path), str(path)])

    shell_command = shlex.join(command) if isinstance(command, list) else command
    args.extend(["--chdir", str(workspace), "--", "bash", "-c", shell_command])
    identities = await _mount_identities(tracked_paths)
    fingerprint = sha256(json.dumps((args, identities)).encode("utf-8")).hexdigest()
    return SandboxCommand(args=args, fingerprint=fingerprint)

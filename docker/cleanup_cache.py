import errno
import os
import shutil
import stat
import tomllib
from contextlib import contextmanager, suppress
from fnmatch import fnmatchcase
from pathlib import Path
from time import time

import anyio

MAX_CONCURRENCY = 2

CLEANUP_RULES = {
    # 保留 tmp 和 tmp/<user_id> 两层沙盒挂载目录。
    "tmp": {"retention_hours": 24, "keep_levels": 2},
    "background-tool-results": {"retention_hours": 24, "keep_levels": 0},
    "mcp": {"retention_hours": 24, "keep_levels": 0},
    "feishu-attachments": {"retention_hours": 1, "keep_levels": 0},
    "xpeech-feishu-folder-*": {"retention_hours": 1, "keep_levels": 0},
    "xpeech-feishu-quote-*": {"retention_hours": 1, "keep_levels": 0},
}


@contextmanager
def _checked_directory(directory: anyio.Path, rule_root: anyio.Path):
    """只在当前清理规则匹配的目录内操作。"""
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if not Path(os.readlink(f"/proc/self/fd/{fd}")).is_relative_to(rule_root):
            raise FileNotFoundError(directory)
        yield fd
    finally:
        os.close(fd)


def _clean_files(
    directory: anyio.Path, cutoff: float, rule_root: anyio.Path,
) -> list[tuple[anyio.Path, os.stat_result]]:
    """清理当前层的过期文件，记录子目录清理前的修改时间、设备号和 inode。"""
    subdirs = []
    with _checked_directory(directory, rule_root) as fd, os.scandir(fd) as entries:
        for entry in entries:
            with suppress(FileNotFoundError, IsADirectoryError):
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISDIR(info.st_mode):
                    subdirs.append((directory / entry.name, info))
                elif stat.S_ISREG(info.st_mode) and info.st_mtime < cutoff:
                    # DirEntry 会缓存 stat 结果，删除前重新检查文件身份和修改时间。
                    current = os.stat(entry.name, dir_fd=fd, follow_symlinks=False)
                    if os.path.samestat(info, current) and current.st_mtime < cutoff:
                        os.unlink(entry.name, dir_fd=fd)
    return subdirs


def _remove_if_empty(directory: anyio.Path, rule_root: anyio.Path, scanned: os.stat_result) -> None:
    try:
        with _checked_directory(directory.parent, rule_root) as fd:
            current = os.stat(directory.name, dir_fd=fd, follow_symlinks=False)
            # 同名目录可能已被替换，只删除扫描时记录的目录。
            if os.path.samestat(scanned, current):
                os.rmdir(directory.name, dir_fd=fd)
    except OSError as exc:
        if exc.errno not in (errno.ENOENT, errno.ENOTEMPTY, errno.ENOTDIR):
            raise


async def _clean_tree(
    root: anyio.Path, directory: anyio.Path, info: os.stat_result, cutoff: float, keep_levels: int,
) -> None:
    pending = [(directory, info)]
    expired = []
    while pending:
        current, scanned = pending.pop()
        with suppress(FileNotFoundError, NotADirectoryError):
            pending.extend(await anyio.to_thread.run_sync(_clean_files, current, cutoff, root))
            if scanned.st_mtime < cutoff and len(current.relative_to(root).parts) >= keep_levels:
                expired.append((current, scanned))

    for current, scanned in reversed(expired):
        await anyio.to_thread.run_sync(_remove_if_empty, current, root, scanned)


async def clean_directory(
    directory: anyio.Path, *, retention_hours: float, keep_levels: int, limit: anyio.Semaphore,
) -> None:
    """按规则目录的相对路径排除文件或子目录，并发清理独立子树。"""
    cutoff = time() - retention_hours * 3600
    directory = await directory.absolute()
    async with limit:
        # 删除文件会更新目录的修改时间，先判断目录是否过期。
        root_info = await directory.lstat()
        subdirs = await anyio.to_thread.run_sync(_clean_files, directory, cutoff, directory)

    async def clean_subtree(subdir: anyio.Path, info: os.stat_result) -> None:
        async with limit:
            await _clean_tree(directory, subdir, info, cutoff, keep_levels)

    async with anyio.create_task_group() as tasks:
        for subdir, info in subdirs:
            tasks.start_soon(clean_subtree, subdir, info)

    if keep_levels == 0 and root_info.st_mtime < cutoff:
        async with limit:
            await anyio.to_thread.run_sync(_remove_if_empty, directory, directory.parent, root_info)


async def clean_cache(cache_dir: anyio.Path, *, concurrency: int = MAX_CONCURRENCY) -> None:
    """按目录规则清理缓存，直接删除未匹配的顶层条目。"""
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    limit = anyio.Semaphore(concurrency)

    async def clean_entry(entry: anyio.Path) -> None:
        with suppress(FileNotFoundError, NotADirectoryError):
            async with limit:
                if not stat.S_ISDIR((await entry.lstat()).st_mode):
                    await entry.unlink()
                    return
            for pattern, rule in CLEANUP_RULES.items():
                if fnmatchcase(entry.name, pattern):
                    await clean_directory(entry, limit=limit, **rule)
                    return
            async with limit:
                await anyio.to_thread.run_sync(shutil.rmtree, entry)

    async with anyio.create_task_group() as tasks:
        with suppress(FileNotFoundError):
            async for entry in cache_dir.iterdir():
                tasks.start_soon(clean_entry, entry)


async def main() -> None:
    config = tomllib.loads(await anyio.Path("conf.toml").read_text(encoding="utf-8"))
    cache_dir = await anyio.Path(config["path"]["cache_path"]).expanduser()
    await clean_cache(await cache_dir.resolve())


if __name__ == "__main__":
    anyio.run(main)

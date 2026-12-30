import os
from contextlib import contextmanager

import anyio
import pytest

from docker import cleanup_cache
from docker.cleanup_cache import clean_cache, clean_directory
from xpeech.config.settings import settings
from xpeech.utils.security.sandbox import get_sandbox_tmp


@pytest.mark.asyncio
async def test_cleanup_preserves_sandbox_tmp_directories_and_expires_old_files(tmp_path, monkeypatch):
    cache_dir = tmp_path / "custom-cache"
    monkeypatch.setattr(settings.path, "cache_path", cache_dir)
    roots = {user: get_sandbox_tmp(user) for user in ("alice", "bob")}
    inodes = {user: root.stat().st_ino for user, root in roots.items()}
    empty_root = get_sandbox_tmp("empty-user")
    os.utime(empty_root, (0, 0))
    tmp_root = cache_dir / "tmp"
    tmp_inode = tmp_root.stat().st_ino
    for user, root in roots.items():
        (root / "recent").write_text(user)
        (root / "nested").mkdir()
        for path in (root / "old", root / "nested" / "old"):
            path.touch()
            os.utime(path, (0, 0))
        os.utime(root / "nested", (0, 0))
        os.utime(root, (0, 0))

    expired_file = cache_dir / "background-tool-results" / "alice" / "result.json"
    expired_file.parent.mkdir(parents=True)
    expired_file.touch()
    os.utime(expired_file, (0, 0))
    os.utime(expired_file.parent, (0, 0))
    os.utime(expired_file.parent.parent, (0, 0))
    fresh_file = cache_dir / "feishu-attachments" / "alice" / "recent"
    fresh_file.parent.mkdir(parents=True)
    fresh_file.touch()
    old_attachment = fresh_file.with_name("old")
    old_attachment.touch()
    os.utime(old_attachment, (0, 0))
    feishu_folder = cache_dir / "xpeech-feishu-folder-expired"
    feishu_folder.mkdir()
    (feishu_folder / "old").touch()
    os.utime(feishu_folder / "old", (0, 0))
    os.utime(feishu_folder, (0, 0))

    await clean_cache(anyio.Path(cache_dir))

    assert tmp_root.stat().st_ino == tmp_inode
    assert empty_root.is_dir()
    for user, root in roots.items():
        assert root.stat().st_ino == inodes[user]
        assert (root / "recent").read_text() == user
        assert not (root / "old").exists()
        assert not (root / "nested").exists()
    assert not expired_file.exists()
    assert not (cache_dir / "background-tool-results").exists()
    assert fresh_file.exists()
    assert not old_attachment.exists()
    assert not feishu_folder.exists()


@pytest.mark.asyncio
async def test_cleanup_applies_one_hour_to_feishu_and_24_hours_to_sandbox(tmp_path, monkeypatch):
    now = cleanup_cache.time()
    monkeypatch.setattr(cleanup_cache, "time", lambda: now)
    expired_at = now - 3601
    recent_at = now - 3599
    attachments = tmp_path / "feishu-attachments" / "alice"
    archive = tmp_path / "xpeech-feishu-folder-expired"
    quote = tmp_path / "xpeech-feishu-quote-expired"
    sandbox = tmp_path / "tmp" / "alice"
    for directory in (attachments, archive, quote, sandbox):
        directory.mkdir(parents=True)
        expired = directory / "expired"
        expired.touch()
        os.utime(expired, (expired_at, expired_at))
        os.utime(directory, (expired_at, expired_at))

    recent = attachments / "recent"
    recent.touch()
    os.utime(recent, (recent_at, recent_at))
    empty_attachments = attachments.parent / "bob"
    empty_attachments.mkdir()
    os.utime(empty_attachments, (recent_at, recent_at))
    os.utime(attachments, (recent_at, recent_at))
    os.utime(attachments.parent, (recent_at, recent_at))
    fresh_archive = tmp_path / "xpeech-feishu-folder-fresh"
    fresh_archive.mkdir()
    os.utime(fresh_archive, (recent_at, recent_at))
    (tmp_path / "unlisted").touch()

    await clean_cache(anyio.Path(tmp_path))

    assert recent.exists()
    assert empty_attachments.is_dir()
    assert fresh_archive.is_dir()
    assert not (attachments / "expired").exists()
    assert not archive.exists()
    assert not quote.exists()
    assert (sandbox / "expired").exists()
    assert not (tmp_path / "unlisted").exists()

    monkeypatch.setattr(cleanup_cache, "time", lambda: now + 4000)
    await clean_cache(anyio.Path(tmp_path))
    assert not attachments.parent.exists()
    assert not fresh_archive.exists()


@pytest.mark.asyncio
async def test_cleanup_keeps_recent_empty_directories_and_removes_expired_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(cleanup_cache, "time", lambda: 100_000)
    for name, timestamp in (
        ("tmp/alice/fresh", 13_601),
        ("tmp/alice/expired", 13_599),
        ("mcp", 13_601),
        ("background-tool-results", 13_599),
    ):
        path = tmp_path / name
        path.mkdir(parents=True)
        os.utime(path, (timestamp, timestamp))

    await clean_cache(anyio.Path(tmp_path))

    assert (tmp_path / "tmp/alice/fresh").is_dir()
    assert not (tmp_path / "tmp/alice/expired").exists()
    assert (tmp_path / "mcp").is_dir()
    assert not (tmp_path / "background-tool-results").exists()


@pytest.mark.asyncio
async def test_cleanup_removes_unlisted_entries_immediately_without_following_symlinks(tmp_path):
    cache_dir = tmp_path / "cache"
    unlisted = cache_dir / "alice"
    unlisted.mkdir(parents=True)
    (unlisted / "recent").touch()
    (cache_dir / "recent").touch()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "file").touch()
    (cache_dir / "tmp").symlink_to(outside, target_is_directory=True)
    (unlisted / "link").symlink_to(outside, target_is_directory=True)

    await clean_cache(anyio.Path(cache_dir))

    assert not list(cache_dir.iterdir())
    assert (outside / "file").is_file()


@pytest.mark.asyncio
@pytest.mark.parametrize(("destination", "replace_parent", "should_clean"), [
    ("outside", False, False),
    ("outside", True, False),
    ("cache/mcp", True, False),
    ("cache/tmp/alice/moved", True, True),
])
async def test_cleanup_checks_rule_directory_after_redirect(
    tmp_path, monkeypatch, destination, replace_parent, should_clean,
):
    cache_dir = tmp_path / "cache"
    nested = cache_dir / "tmp" / "alice" / "parent" / "nested"
    nested.mkdir(parents=True)
    destination = tmp_path / destination
    target = destination / "nested" / "old" if replace_parent else destination / "old"
    target.parent.mkdir(parents=True)
    target.write_text("keep")
    os.utime(target, (0, 0))
    original = cleanup_cache._clean_files

    def replace_before_scan(directory, cutoff, rule_root):
        if directory == anyio.Path(nested):
            replaced = nested.parent if replace_parent else nested
            replaced.rename(tmp_path / "original")
            replaced.symlink_to(destination, target_is_directory=True)
        return original(directory, cutoff, rule_root)

    monkeypatch.setattr(cleanup_cache, "_clean_files", replace_before_scan)
    # 单独运行 tmp 规则，避免 mcp 规则自行清理目标文件。
    await clean_directory(anyio.Path(cache_dir / "tmp"), limit=anyio.Semaphore(2), **cleanup_cache.CLEANUP_RULES["tmp"])

    assert target.exists() == (not should_clean)


@pytest.mark.asyncio
async def test_cleanup_keeps_replacement_file_after_scan(tmp_path, monkeypatch):
    directory = tmp_path / "tmp" / "alice"
    directory.mkdir(parents=True)
    old = directory / "result"
    old.write_text("old")
    os.utime(old, (0, 0))
    replacement = tmp_path / "replacement"
    replacement.write_text("new")
    os.utime(replacement, (0, 0))
    original = os.scandir

    @contextmanager
    def replace_after_scan(fd):
        with original(fd) as entries:
            scanned = list(entries)
            for entry in scanned:
                if entry.name == old.name:
                    # DirEntry 缓存首次 stat 的结果，模拟扫描后同名文件被替换。
                    entry.stat(follow_symlinks=False)
                    replacement.replace(old)
            yield scanned

    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", replace_after_scan)
        await clean_directory(
            anyio.Path(directory), retention_hours=24, keep_levels=1, limit=anyio.Semaphore(2),
        )

    assert old.read_text() == "new"


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["mcp", "tmp/alice/nested"])
async def test_cleanup_keeps_replacement_directory_before_removal(tmp_path, monkeypatch, name):
    directory = tmp_path / name
    directory.mkdir(parents=True)
    os.utime(directory, (0, 0))
    original = cleanup_cache._remove_if_empty

    def replace_before_removal(path, *args):
        if path == anyio.Path(directory):
            # 保留原目录，确保文件系统不会立刻复用它的 inode。
            directory.rename(tmp_path / "original")
            directory.mkdir()
        original(path, *args)

    monkeypatch.setattr(cleanup_cache, "_remove_if_empty", replace_before_removal)
    await clean_cache(anyio.Path(tmp_path))

    assert (tmp_path / "original").is_dir()
    assert directory.is_dir()


@pytest.mark.asyncio
async def test_cleanup_respects_retention_hours_at_every_depth(tmp_path, monkeypatch):
    monkeypatch.setattr("docker.cleanup_cache.time", lambda: 100_000)
    for name in ("old", "nested/old", "nested/recent"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        os.utime(path, (95_000, 95_000))
    os.utime(tmp_path / "nested/recent", (99_000, 99_000))

    await clean_directory(anyio.Path(tmp_path), retention_hours=1, keep_levels=0, limit=anyio.Semaphore(2))

    assert not (tmp_path / "old").exists()
    assert not (tmp_path / "nested/old").exists()
    assert (tmp_path / "nested/recent").exists()


@pytest.mark.asyncio
async def test_cleanup_runs_user_directories_concurrently_with_a_shared_limit(tmp_path, monkeypatch):
    for user in ("alice", "bob", "carol", "dave"):
        (tmp_path / "tmp" / user).mkdir(parents=True)
    paired = anyio.Event()
    active = 0
    original = cleanup_cache._clean_tree

    async def clean_pair(*args):
        nonlocal active
        active += 1
        assert active <= 2
        if active == 2:
            paired.set()
        await paired.wait()
        await original(*args)
        active -= 1

    monkeypatch.setattr(cleanup_cache, "_clean_tree", clean_pair)
    with anyio.fail_after(5):
        await clean_cache(anyio.Path(tmp_path), concurrency=2)

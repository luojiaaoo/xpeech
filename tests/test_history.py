import asyncio
import os
import time
from pathlib import Path

import pytest
import yaml

from xpeech.agent.history import SessionHistory, YamlHistoryRepository
from xpeech.exceptions import PathProtectionError

SESSION_IDS = [f"018f0000-0000-7000-8000-{index:012x}" for index in range(1, 10)]


def history_path(
    directory: Path,
    user_id: str,
    channel: str,
    session_id: str,
) -> Path:
    return directory / user_id / f"channel={channel}&session_id={session_id}.yaml"


class TestYamlHistoryRepository:
    @pytest.mark.asyncio
    async def test_concurrent_saves_use_only_channel_and_session_id(self, tmp_path: Path):
        repository = YamlHistoryRepository(tmp_path)
        normal_history = [{"role": "user", "content": "normal conversation"}]
        await repository.save("alice", "00000000-0000-7000-8000-000000000000", normal_history, channel="feishu")
        session_ids = SESSION_IDS[:2]
        histories = [
            [{"role": "user", "content": "run a"}],
            [{"role": "user", "content": "run b"}],
        ]

        await asyncio.gather(
            *(
                repository.save("alice", session_id, history, channel="feishu")
                for session_id, history in zip(session_ids, histories)
            )
        )

        paths = sorted((tmp_path / "alice").glob("channel=feishu&session_id=018f*.yaml"))
        assert [path.name for path in paths] == [
            f"channel=feishu&session_id={session_id}.yaml"
            for session_id in session_ids
        ]
        assert {yaml.safe_load(path.read_text(encoding="utf-8"))["context"][0]["content"] for path in paths} == {
            "run a",
            "run b",
        }
        loaded = await repository.load("alice", "00000000-0000-7000-8000-000000000000", channel="feishu")
        assert loaded.messages == normal_history

    @pytest.mark.asyncio
    async def test_save_preserves_system_messages_and_load_excludes_them(self, tmp_path: Path):
        repository = YamlHistoryRepository(tmp_path)
        history = [
            {"role": "system", "content": "hidden"},
            {"role": "user", "content": "<system-reminder>old memory</system-reminder>"},
            {"role": "user", "content": "<system-reminder>old skills</system-reminder>"},
            {"role": "user", "content": "<system-reminder>\nold identity\n</system-reminder>"},
            {"role": "user", "content": "hello"},
        ]
        await repository.save(
            "session",
            SESSION_IDS[0],
            history,
            channel="web",
        )

        loaded = await repository.load("session", SESSION_IDS[0], channel="web")

        assert loaded == SessionHistory(messages=[{"role": "user", "content": "hello"}])
        assert history_path(tmp_path, "session", "web", SESSION_IDS[0]).is_file()
        saved = yaml.safe_load(
            history_path(tmp_path, "session", "web", SESSION_IDS[0]).read_text(encoding="utf-8")
        )
        assert saved == {"context": history}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("content", [
        pytest.param(b"- role: user\n  content: legacy\n", id="legacy-list"),
        pytest.param(b"context: []\nactive_defer_mcp_tools: []\n", id="legacy-selection"),
        pytest.param(b"context: [broken", id="invalid-yaml"),
        pytest.param(b"context: [null]\n", id="invalid-context"),
        pytest.param(b"\xff", id="invalid-utf8"),
        pytest.param(b"", id="empty-file"),
    ])
    async def test_load_removes_unreadable_history(self, tmp_path: Path, content: bytes):
        repository = YamlHistoryRepository(tmp_path)
        path = history_path(tmp_path, "alice", "web", SESSION_IDS[0])
        path.parent.mkdir()
        path.write_bytes(content)
        messages = [{"role": "user", "content": "valid history"}]
        await repository.save("alice", SESSION_IDS[1], messages, channel="web")

        assert await repository.load("alice", SESSION_IDS[0], channel="web") == SessionHistory()
        assert not path.exists()
        assert await repository.load_session("alice", SESSION_IDS[1]) == messages

    @pytest.mark.asyncio
    async def test_read_session_removes_invalid_history_and_reports_it_missing(self, tmp_path: Path):
        repository = YamlHistoryRepository(tmp_path)
        path = history_path(tmp_path, "alice", "web", SESSION_IDS[0])
        path.parent.mkdir()
        path.write_text("context: []\ntype: old\n", encoding="utf-8")

        with pytest.raises(FileNotFoundError, match="Session history not found"):
            await repository.load_session("alice", SESSION_IDS[0])
        assert not path.exists()
        assert await repository.list_sessions("alice") == []

    @pytest.mark.asyncio
    async def test_load_filters_system_prompts_from_existing_files(self, tmp_path: Path):
        repository = YamlHistoryRepository(tmp_path)
        path = history_path(tmp_path, "alice", "web", SESSION_IDS[0])
        path.parent.mkdir()
        path.write_text(
            yaml.safe_dump(
                {"context": [
                    {"role": "system", "content": "legacy system prompt"},
                    {"role": "user", "content": "hello"},
                    {"role": "system", "content": "another internal prompt"},
                    {"role": "user", "content": "<system-reminder>\nold skills\n</system-reminder>"},
                    {"role": "assistant", "content": "answer"},
                ]}
            ),
            encoding="utf-8",
        )

        assert await repository.load_session("alice", SESSION_IDS[0]) == [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "answer"},
        ]

    @pytest.mark.asyncio
    async def test_retention_deletes_expired_files_for_any_session_and_channel(self, tmp_path: Path):
        repository = YamlHistoryRepository(tmp_path, max_history_days=30)
        messages = [{"role": "user", "content": "hello"}]
        expired = time.time() - 31 * 86400
        for session_id in ("00000000-0000-7000-8000-000000000000", SESSION_IDS[0]):
            for channel in ("web", "feishu"):
                await repository.save("alice", session_id, messages, channel=channel)
                os.utime(history_path(tmp_path, "alice", channel, session_id), (expired, expired))
        await repository.save("alice", SESSION_IDS[1], messages, channel="web")

        assert (await repository.load("alice", SESSION_IDS[1], channel="web")).messages == messages

        for session_id in ("00000000-0000-7000-8000-000000000000", SESSION_IDS[0]):
            for channel in ("web", "feishu"):
                assert not history_path(tmp_path, "alice", channel, session_id).exists()
        assert history_path(tmp_path, "alice", "web", SESSION_IDS[1]).is_file()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("operation", ["load", "list_sessions", "load_session"])
    async def test_retention_keeps_the_session_of_the_current_operation(self, tmp_path: Path, operation: str):
        repository = YamlHistoryRepository(tmp_path, max_history_days=30)
        messages = [{"role": "user", "content": "hello"}]
        expired = time.time() - 31 * 86400
        for channel in ("web", "feishu"):
            await repository.save("alice", SESSION_IDS[0], messages, channel=channel)
            os.utime(history_path(tmp_path, "alice", channel, SESSION_IDS[0]), (expired, expired))
        await repository.save("alice", SESSION_IDS[1], messages, channel="web")
        os.utime(history_path(tmp_path, "alice", "web", SESSION_IDS[1]), (expired, expired))

        if operation == "load":
            assert (await repository.load("alice", SESSION_IDS[0], channel="web")).messages == messages
        elif operation == "load_session":
            assert await repository.load_session("alice", SESSION_IDS[0]) == messages
        else:
            assert await repository.list_sessions("alice", current_session_id=SESSION_IDS[0]) == []

        for channel in ("web", "feishu"):
            assert history_path(tmp_path, "alice", channel, SESSION_IDS[0]).is_file()
        assert not history_path(tmp_path, "alice", "web", SESSION_IDS[1]).exists()

    @pytest.mark.asyncio
    async def test_channel_is_stored_in_filename_metadata(self, tmp_path: Path):
        repository = YamlHistoryRepository(tmp_path)
        await repository.save(
            "alice",
            SESSION_IDS[0],
            [{"role": "user", "content": "feishu chat"}],
            channel="feishu",
        )
        await repository.save(
            "alice",
            SESSION_IDS[1],
            [{"role": "user", "content": "web chat"}],
            channel="web",
        )

        assert history_path(tmp_path, "alice", "feishu", SESSION_IDS[0]).is_file()
        assert history_path(tmp_path, "alice", "web", SESSION_IDS[1]).is_file()
        assert (await repository.load("alice", SESSION_IDS[0], channel="feishu")).messages == [
            {"role": "user", "content": "feishu chat"}
        ]
        assert (await repository.load("alice", SESSION_IDS[1], channel="web")).messages == [
            {"role": "user", "content": "web chat"}
        ]

    @pytest.mark.asyncio
    async def test_delete_history(self, tmp_path: Path):
        repository = YamlHistoryRepository(tmp_path)
        await repository.save(
            "session",
            SESSION_IDS[0],
            [{"role": "user", "content": "hello"}],
            channel="web",
        )

        await repository.delete("session", SESSION_IDS[0], channel="web")

        assert await repository.load("session", SESSION_IDS[0], channel="web") == SessionHistory()

    @pytest.mark.asyncio
    async def test_filename_metadata_is_encoded_and_round_trips(self, tmp_path: Path):
        repository = YamlHistoryRepository(tmp_path)
        messages = [{"role": "user", "content": "encoded metadata"}]

        await repository.save("a&b", SESSION_IDS[0], messages, channel="custom/channel")

        assert history_path(
            tmp_path,
            "a%26b",
            "custom%2Fchannel",
            SESSION_IDS[0],
        ).is_file()
        assert (await repository.load("a&b", SESSION_IDS[0], channel="custom/channel")).messages == messages
        [listed] = await repository.list_sessions("a&b")
        assert listed["session_id"] == SESSION_IDS[0]
        assert listed["channel"] == "custom/channel"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("user_id, directory", [
        ("alice", "alice"),
        ("a/b", "a%2Fb"),
        ("../bob", "%2E%2E%2Fbob"),
        ("..", "%2E%2E"),
    ])
    async def test_history_is_stored_inside_user_directory(self, tmp_path: Path, user_id: str, directory: str):
        repository = YamlHistoryRepository(tmp_path)
        messages = [{"role": "user", "content": "hello"}]

        await repository.save(user_id, SESSION_IDS[0], messages, channel="web")

        [user_dir] = tmp_path.iterdir()
        assert user_dir.name == directory
        [path] = user_dir.iterdir()
        assert path.name == f"channel=web&session_id={SESSION_IDS[0]}.yaml"
        assert (await repository.load(user_id, SESSION_IDS[0], channel="web")).messages == messages
        await repository.delete(user_id, SESSION_IDS[0], channel="web")
        assert not path.exists()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("operation", ["load", "list_sessions", "load_session"])
    async def test_cleans_only_current_user_files(self, tmp_path: Path, operation: str):
        repository = YamlHistoryRepository(tmp_path, max_history_days=30)
        messages = [{"role": "user", "content": "hello"}]
        alice_ids = SESSION_IDS[:3]
        bob_ids = SESSION_IDS[3:6]
        for session_id in alice_ids:
            await repository.save("alice", session_id, messages, channel="web")
        for session_id in bob_ids:
            await repository.save("bob", session_id, messages, channel="web")

        expired = time.time() - 31 * 86400
        recent = time.time() - 29 * 86400
        timestamps = {
            ("alice", alice_ids[0]): recent,
            ("alice", alice_ids[1]): expired,
            ("alice", alice_ids[2]): recent,
            ("bob", bob_ids[0]): expired,
            ("bob", bob_ids[1]): expired,
            ("bob", bob_ids[2]): expired,
        }
        for (user_id, session_id), modified in timestamps.items():
            os.utime(history_path(tmp_path, user_id, "web", session_id), (modified, modified))

        invalid_paths = [
            tmp_path / "alice" / "notes.txt",
            tmp_path / "alice" / "channel=web.yaml",
            tmp_path / "alice" / "channel=web&session_id=chat-1.yaml",
            tmp_path / "alice" / "channel=web&session_id=default.yaml",
            tmp_path / "alice" / "channel=web&session_id=01234567-89ab-4def-8123-456789abcdef.yaml",
            tmp_path / "alice" / f"channel=web&session_id={SESSION_IDS[8].upper()}.yaml",
            tmp_path / "alice" / f"channel=web&type=session&session_id={SESSION_IDS[6]}.yaml",
            tmp_path / "alice" / f"channel=web&type=not_interactive&session_id={SESSION_IDS[7]}.yaml",
        ]
        for invalid_path in invalid_paths:
            invalid_path.write_text("invalid", encoding="utf-8")
        unrelated_paths = [tmp_path / "notes.txt", tmp_path / "bob" / "notes.txt"]
        for unrelated_path in unrelated_paths:
            unrelated_path.write_text("unrelated", encoding="utf-8")
        nested = tmp_path / "alice" / "keep-directory"
        nested.mkdir()

        if operation == "load":
            assert (await repository.load("alice", alice_ids[0], channel="web")).messages == messages
        elif operation == "load_session":
            assert await repository.load_session("alice", alice_ids[0]) == messages
        else:
            sessions = await repository.list_sessions("alice", current_session_id=alice_ids[0])
            assert [session["session_id"] for session in sessions] == [alice_ids[2]]

        assert history_path(tmp_path, "alice", "web", alice_ids[0]).is_file()
        assert not history_path(tmp_path, "alice", "web", alice_ids[1]).exists()
        assert history_path(tmp_path, "alice", "web", alice_ids[2]).is_file()
        assert history_path(tmp_path, "bob", "web", bob_ids[0]).is_file()
        assert history_path(tmp_path, "bob", "web", bob_ids[1]).is_file()
        assert history_path(tmp_path, "bob", "web", bob_ids[2]).is_file()
        assert all(not path.exists() for path in invalid_paths)
        assert all(path.read_text(encoding="utf-8") == "unrelated" for path in unrelated_paths)
        assert nested.is_dir()

    @pytest.mark.asyncio
    async def test_load_session_needs_only_unique_session_id(self, tmp_path: Path):
        repository = YamlHistoryRepository(tmp_path)
        await repository.save(
            "alice",
            SESSION_IDS[0],
            [{"role": "user", "content": "hello"}],
            channel="feishu",
        )

        assert await repository.load_session("alice", SESSION_IDS[0]) == [{"role": "user", "content": "hello"}]

    @pytest.mark.asyncio
    async def test_accepts_any_uuidv7_and_rejects_non_uuidv7_session_ids(self, tmp_path: Path):
        repository = YamlHistoryRepository(tmp_path)
        messages = [{"role": "user", "content": "uuidv7 session"}]

        await repository.save("alice", "00000000-0000-7000-8000-000000000000", messages, channel="web")
        loaded = await repository.load("alice", "00000000-0000-7000-8000-000000000000", channel="web")
        assert loaded.messages == messages

        for invalid in ("chat-1", "01234567-89ab-4def-8123-456789abcdef"):
            with pytest.raises(PathProtectionError, match="UUIDv7"):
                await repository.save("alice", invalid, messages, channel="web")

    def test_rejects_invalid_retention_days(self, tmp_path: Path):
        with pytest.raises(ValueError, match="at least 1"):
            YamlHistoryRepository(tmp_path, max_history_days=0)

from unittest.mock import AsyncMock
import asyncio
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import jwt
import pytest
from fastapi.testclient import TestClient

from xpeech.agent import execute as execute_module
from xpeech.agent.server.api import app
from xpeech.agent.skills.skill import SkillsLoader
from xpeech.config.settings import JWTChannelConfig, JWTConfig, settings
from xpeech.utils import jwt_auth
from xpeech.utils.jwt_auth import (
    MCP_TOKEN_MANAGER_AUDIENCE,
    SHELL_USER_AUDIENCE,
    ChannelToken,
    InternalToken,
    InternalUserToken,
    VerifyChannelToken,
    VerifyInternalToken,
    VerifyInternalUserToken,
    create_token,
    verify_token,
)
from xpeech.utils.security import sandbox

TEST_SECRET_KEY = "test-secret-key-that-is-at-least-32-bytes"
TEST_CHANNEL = "test"
TEST_CHANNEL_KEY = "test-channel-key-that-is-at-least-32-bytes"


@pytest.fixture(autouse=True)
def configured_test_channel(monkeypatch):
    monkeypatch.setitem(settings.jwt.channels, TEST_CHANNEL, JWTChannelConfig(secret_key=TEST_CHANNEL_KEY))


def test_shell_tokens_honor_lifetime_and_cannot_access_backend(monkeypatch):
    client = TestClient(app)
    now = datetime.now(UTC)
    lifetime = timedelta(seconds=150)
    issued_at = now - timedelta(seconds=120)
    monkeypatch.setattr(jwt_auth, "datetime", SimpleNamespace(now=lambda tz: issued_at))
    token = create_token(InternalUserToken("alice", SHELL_USER_AUDIENCE, lifetime=lifetime))
    headers = {"Authorization": f"Bearer {token}", "x-user-id": "bob"}
    assert verify_token(VerifyInternalUserToken(token, SHELL_USER_AUDIENCE)).user_id == "alice"
    with pytest.raises(jwt.InvalidAudienceError):
        verify_token(VerifyInternalUserToken(token, MCP_TOKEN_MANAGER_AUDIENCE))
    assert client.get("/internal/shell/user", headers=headers).status_code == 404
    assert client.get("/statistics", headers=headers).status_code == 401

    header, _, signature = token.split(".")
    _, altered_payload, _ = create_token(InternalUserToken("bob", SHELL_USER_AUDIENCE, lifetime=lifetime)).split(".")
    altered_token = f"{header}.{altered_payload}.{signature}"
    issued_at = now - lifetime - timedelta(seconds=1)
    for invalid_token in (
        create_token(InternalToken()),
        create_token(InternalUserToken("alice", MCP_TOKEN_MANAGER_AUDIENCE)),
        create_token(ChannelToken(channel=TEST_CHANNEL, user_id="alice")),
        altered_token,
        create_token(InternalUserToken("alice", SHELL_USER_AUDIENCE, lifetime=lifetime)),
    ):
        with pytest.raises(jwt.InvalidTokenError):
            verify_token(VerifyInternalUserToken(invalid_token, SHELL_USER_AUDIENCE))


def test_mcp_tokens_have_unique_jti_for_each_issuance(monkeypatch):
    now = datetime.now(UTC)
    monkeypatch.setattr(jwt_auth, "datetime", SimpleNamespace(now=lambda tz: now))
    tokens = [create_token(InternalUserToken("alice", MCP_TOKEN_MANAGER_AUDIENCE)) for _ in range(2)]
    claims = [
        jwt.decode(
            token, settings.jwt.secret_key, algorithms=[settings.jwt.algorithm], audience="xpeech:mcp-token-manager",
        )
        for token in tokens
    ]
    assert claims[0]["jti"] != claims[1]["jti"]
    for token in tokens:
        assert verify_token(VerifyInternalUserToken(token, MCP_TOKEN_MANAGER_AUDIENCE)).user_id == "alice"


def test_example_jwt_config_defines_web_and_feishu_as_channels():
    with Path("conf.toml.example").open("rb") as config_file:
        config = tomllib.load(config_file)

    jwt_config = JWTConfig.model_validate(config["jwt"])

    assert set(config["jwt"]) == {
        "secret_key",
        "channels",
        "algorithm",
        "access_token_expire_seconds",
    }
    assert set(jwt_config.channels) == {"web_client", "feishu"}
    for name, channel in jwt_config.channels.items():
        assert channel.secret_key == config["jwt"]["channels"][name]["secret_key"]
        assert set(config["jwt"]["channels"][name]) == {
            "secret_key", "system_identity_prompt", "custom_system_prompt",
        }
        assert channel.system_identity_prompt == ""
        assert channel.custom_system_prompt == ""
    assert "jwt" not in config["web_client"]
    assert "jwt" not in config["feishu"]


@pytest.mark.parametrize(
    "first, second",
    [
        ("internal", "web_client"),
        ("internal", "feishu"),
        ("web_client", "feishu"),
    ],
)
def test_jwt_config_rejects_reused_signing_keys(first, second):
    config = settings.jwt.model_dump()
    config["channels"][second]["secret_key"] = (
        config["secret_key"] if first == "internal" else config["channels"][first]["secret_key"]
    )

    with pytest.raises(ValueError, match="must use distinct values"):
        JWTConfig.model_validate(config)


def test_access_token_is_valid_for_exactly_one_minute(monkeypatch):
    now = datetime.now(UTC)
    monkeypatch.setattr(jwt_auth, "datetime", SimpleNamespace(now=lambda tz: now))
    monkeypatch.setattr(settings.jwt, "secret_key", TEST_SECRET_KEY)
    token = create_token(InternalToken())
    claims = jwt.decode(
        token,
        TEST_SECRET_KEY,
        algorithms=[settings.jwt.algorithm],
    )

    assert claims == {"exp": int((now + timedelta(seconds=60)).timestamp())}
    assert "kid" not in jwt.get_unverified_header(token)


@pytest.mark.parametrize("algorithm", ["HS256", "HS384", "HS512"])
def test_internal_and_channel_tokens_use_shared_jwt_settings(monkeypatch, algorithm):
    monkeypatch.setattr(settings.jwt, "algorithm", algorithm)
    monkeypatch.setattr(settings.jwt, "access_token_expire_seconds", 30)
    now = datetime.now(UTC)
    internal_secret = "i" * 64
    monkeypatch.setattr(settings.jwt, "secret_key", internal_secret)
    monkeypatch.setitem(settings.jwt.channels, "test", JWTChannelConfig(secret_key="c" * 64))

    internal_token = create_token(InternalToken())
    channel_token = create_token(ChannelToken("test"))
    after = datetime.now(UTC)
    internal_claims = verify_token(VerifyInternalToken(internal_token)).claims
    channel_claims = verify_token(VerifyChannelToken(channel_token)).claims

    assert jwt.get_unverified_header(internal_token)["alg"] == algorithm
    assert jwt.get_unverified_header(channel_token)["alg"] == algorithm
    expected_expiry = int((now + timedelta(seconds=30)).timestamp())
    assert expected_expiry <= internal_claims["exp"] <= int((after + timedelta(seconds=30)).timestamp())
    assert expected_expiry <= channel_claims["exp"] <= int((after + timedelta(seconds=30)).timestamp())


def test_access_token_does_not_carry_lark_user_access_token():
    token = create_token(ChannelToken(TEST_CHANNEL, user_id="test"))

    assert "lark_user_access_token" not in verify_token(VerifyChannelToken(token)).claims


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["/chat", "/chat_sync"])
async def test_chat_ignores_lark_user_access_tokens(tmp_path, mock_builtin_skill_dirs, monkeypatch, endpoint, backend_openai_client):
    monkeypatch.setattr(settings.path, "cache_path", tmp_path / "cache")
    monkeypatch.setattr(settings.path, "sandbox_home_path", tmp_path / "sandbox-home")
    mock_builtin_skill_dirs([])
    monkeypatch.setenv("LARKSUITE_CLI_USER_ACCESS_TOKEN", "u-process-token")
    both_started = asyncio.Event()
    started = []
    observed = []

    async def run(message, *, inbox=None):
        started.append(message.user_id)
        if len(started) == 2:
            both_started.set()
        if len(started) <= 2:
            await asyncio.wait_for(both_started.wait(), timeout=5)
        await asyncio.sleep(0)
        command = await sandbox.build_sandbox_command(
            "lark-cli whoami", tmp_path, skills_loader=SkillsLoader(tmp_path, channel="web_client", user_id="test-user"),
        )
        assert "LARKSUITE_CLI_USER_ACCESS_TOKEN" not in command.args
        observed.append(message.user_id)
        assert "lark_user_access_token" not in message.model_dump_json()
        yield {"event": "assistant", "context": "ok"}

    async def create(_user_id, **_kwargs):
        async def run_not_interactive(message):
            return [event async for event in run(message)]

        return SimpleNamespace(workspace=tmp_path, run=run, run_not_interactive=run_not_interactive)

    monkeypatch.setattr(execute_module.AgentRunner, "create", create)

    async def send(client, user_id, lark_user_access_token):
        token = create_token(ChannelToken("feishu", user_id=user_id))
        data = {"content": '[{"text":"hello"}]'}
        if lark_user_access_token is not None:
            data["lark_user_access_token"] = lark_user_access_token
        return await client.post(
            endpoint,
            headers={
                "Authorization": f"Bearer {token}",
                "x-session-id": "00000000-0000-7000-8000-000000000000",
                "x-sender-name": "test-user",
            },
            data=data,
        )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        responses = await asyncio.gather(
            send(client, "session-one", "u-first"),
            send(client, "session-two", "u-second"),
        )
        assert all(response.status_code == 200 for response in responses)
        assert set(observed) == {"session-one", "session-two"}
        response = await send(client, "session-one", None)

    assert response.status_code == 200
    assert observed[-1] == "session-one"


def test_expired_access_token_is_rejected():
    token = jwt.encode(
        {"exp": datetime.now(UTC) - timedelta(seconds=1)},
        settings.jwt.secret_key,
        algorithm=settings.jwt.algorithm,
    )

    try:
        verify_token(VerifyInternalToken(token))
    except jwt.ExpiredSignatureError:
        pass
    else:
        raise AssertionError("expired token was accepted")


def test_channel_access_token_only_requires_expiration():
    now = datetime.now(UTC)
    token = create_token(ChannelToken(TEST_CHANNEL))
    after = datetime.now(UTC)

    claims = verify_token(VerifyChannelToken(token)).claims

    assert int((now + timedelta(seconds=60)).timestamp()) <= claims["exp"] <= int((after + timedelta(seconds=60)).timestamp())
    assert jwt.get_unverified_header(token)["alg"] == "HS256"
    assert jwt.get_unverified_header(token)["kid"] == TEST_CHANNEL
    assert set(claims) == {"exp"}


def test_channel_token_cannot_be_decoded_as_internal_token():
    token = create_token(ChannelToken("feishu"))

    with pytest.raises(jwt.InvalidTokenError):
        verify_token(VerifyInternalToken(token))


def test_one_channel_key_cannot_impersonate_another_channel():
    token = jwt.encode(
        {"exp": 9999999999}, settings.jwt.channels["feishu"].secret_key,
        algorithm=settings.jwt.algorithm, headers={"kid": "web_client"},
    )

    with pytest.raises(jwt.InvalidTokenError):
        verify_token(VerifyChannelToken(token))


@pytest.mark.parametrize(
    "source, kid",
    [
        ("internal", "feishu"),
        ("internal", "web_client"),
        ("feishu", None),
        ("feishu", "web_client"),
        ("web_client", None),
        ("web_client", "feishu"),
    ],
)
def test_kid_cannot_select_a_different_signing_key(source, kid):
    keys = {
        "internal": settings.jwt.secret_key,
        "feishu": settings.jwt.channels["feishu"].secret_key,
        "web_client": settings.jwt.channels["web_client"].secret_key,
    }
    token = jwt.encode(
        {"exp": datetime.now(UTC) + timedelta(seconds=60)},
        keys[source],
        algorithm=settings.jwt.algorithm,
        headers={"kid": kid} if kid is not None else None,
    )

    response = TestClient(app).post(
        "/answer",
        data={"answer": "ok"},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 401


@pytest.mark.parametrize("headers", [{"kid": "unknown"}, {"kid": ""}])
def test_api_rejects_unknown_kid(headers):
    token = jwt.encode(
        {"exp": datetime.now(UTC) + timedelta(seconds=60)},
        settings.jwt.secret_key,
        algorithm=settings.jwt.algorithm,
        headers=headers,
    )

    response = TestClient(app).post(
        "/answer",
        data={"answer": "ok"},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 401


@pytest.mark.parametrize(
    "secret_key",
    [settings.jwt.channels["feishu"].secret_key, settings.jwt.channels["web_client"].secret_key],
)
def test_api_rejects_channel_token_without_kid(secret_key):
    token = jwt.encode(
        {"exp": datetime.now(UTC) + timedelta(seconds=60)},
        secret_key,
        algorithm=settings.jwt.algorithm,
    )

    response = TestClient(app).post(
        "/answer",
        data={"answer": "ok"},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 401


@pytest.mark.parametrize(
    "channel, secret_key",
    [
        ("feishu", settings.jwt.channels["feishu"].secret_key),
        ("web_client", settings.jwt.channels["web_client"].secret_key),
    ],
)
@pytest.mark.parametrize("session_id", ["00000000-0000-7000-8000-000000000000", "018f0000-0000-7000-8000-000000000001"])
def test_api_accepts_each_configured_channel_jwt(channel, secret_key, session_id):
    token = create_token(ChannelToken(channel, user_id="test"))

    response = TestClient(app).post(
        "/answer",
        data={"answer": "ok", "interaction_id": "expired", "interaction_type": "question"},
        headers={
            "Authorization": f"Bearer {token}",
            "x-session-id": session_id,
        },
    )

    assert response.status_code == 409


@pytest.mark.parametrize(
    "kid, secret_key",
    [
        ("feishu", settings.jwt.channels["feishu"].secret_key),
        ("web_client", settings.jwt.channels["web_client"].secret_key),
    ],
)
@pytest.mark.parametrize("expired", [False, True])
def test_api_rejects_channel_tokens_with_missing_or_expired_exp(kid, secret_key, expired):
    claims = {}
    if expired:
        claims["exp"] = datetime.now(UTC) - timedelta(seconds=1)
    token = jwt.encode(
        claims,
        secret_key,
        algorithm=settings.jwt.algorithm,
        headers={"kid": kid},
    )

    response = TestClient(app).post(
        "/answer",
        data={"answer": "ok"},
        headers={
            "Authorization": f"Bearer {token}",
        },
    )

    assert response.status_code == 401


def test_api_requires_jwt():
    client = TestClient(app)

    api_response = client.post("/answer", data={"answer": "ok"}, headers={})

    assert api_response.status_code == 401
    assert api_response.headers["www-authenticate"] == "Bearer"


def test_api_rejects_token_signed_with_another_key():
    client = TestClient(app)
    token = jwt.encode(
        {"exp": datetime.now(UTC) + timedelta(seconds=60)}, TEST_SECRET_KEY,
        algorithm=settings.jwt.algorithm, headers={"kid": "feishu"},
    )

    response = client.post(
        "/answer",
        data={"answer": "ok"},
        headers={
            "Authorization": f"Bearer {token}",
        },
    )

    assert response.status_code == 401
    assert response.json() == {"detail": "Invalid or expired bearer token"}


def test_token_endpoint_rejects_wrong_jwt_secret():
    client = TestClient(app)

    response = client.post(
        "/token",
        auth=("web_client", "wrong-secret"),
    )

    assert response.status_code == 401
    assert response.json() == {"detail": "Incorrect JWT secret"}
    assert response.headers["www-authenticate"] == "Basic"


@pytest.mark.parametrize("id_field, secret_field", [("username", "password"), ("client_id", "client_secret")])
def test_token_endpoint_requires_client_credentials_in_authorization_header(id_field, secret_field):
    response = TestClient(app).post(
        "/token",
        data={id_field: "web_client", secret_field: settings.jwt.channels["web_client"].secret_key},
    )

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Basic"


@pytest.mark.parametrize("channel", ["feishu", "web_client"])
def test_token_endpoint_issues_channel_jwt_for_docs(channel):
    client = TestClient(app)
    keys = {
        "feishu": settings.jwt.channels["feishu"].secret_key,
        "web_client": settings.jwt.channels["web_client"].secret_key,
    }

    token_response = client.post(
        "/token",
        auth=(channel, keys[channel]),
        data={"grant_type": "password", "username": "test", "password": ""},
    )

    assert token_response.status_code == 200
    assert token_response.headers["cache-control"] == "no-store"
    assert token_response.json()["token_type"] == "bearer"
    token = token_response.json()["access_token"]
    claims = verify_token(VerifyChannelToken(token)).claims
    assert jwt.get_unverified_header(token)["kid"] == channel
    assert set(claims) == {"exp", "sub"}
    assert claims["sub"] == "test"

    api_response = client.post(
        "/answer",
        data={"answer": "ok", "interaction_id": "expired", "interaction_type": "question"},
        headers={
            "Authorization": f"Bearer {token}",
            "x-session-id": "00000000-0000-7000-8000-000000000000",
        },
    )
    assert api_response.status_code == 409


@pytest.mark.parametrize(
    "method, path",
    [
        ("POST", "/chat"),
        ("POST", "/chat_sync"),
        ("POST", "/answer"),
        ("GET", "/files?path=result.txt"),
        ("GET", "/skills"),
        ("POST", "/skills/import"),
    ],
)
def test_business_endpoints_reject_internal_jwt(method, path):
    token = create_token(InternalToken())

    response = TestClient(app).request(
        method,
        path,
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 401


@pytest.mark.parametrize(
    "path",
    [
        "/statistics",
        "/statistics/timeseries",
        "/statistics/users",
        "/statistics/sessions",
        "/statistics/records/latest",
        "/statistics/updates",
        "/statistics/records",
    ],
)
@pytest.mark.parametrize("channel", ["feishu", "web_client", TEST_CHANNEL])
def test_statistics_endpoints_reject_channel_jwt(path, channel):
    token = create_token(ChannelToken(channel))

    response = TestClient(app).get(path, headers={"Authorization": f"Bearer {token}"})

    assert response.status_code == 401


@pytest.mark.parametrize("channel", ["feishu", "web_client", "docs"])
def test_token_endpoint_does_not_accept_internal_key(channel):
    response = TestClient(app).post(
        "/token",
        auth=(channel, settings.jwt.secret_key),
    )

    assert response.status_code == 401


def test_docs_are_public_and_use_oauth2_jwt_flow():
    client = TestClient(app)
    assert client.get("/docs").status_code == 200
    openapi_response = client.get("/openapi.json")

    assert openapi_response.status_code == 200
    schema = openapi_response.json()
    oauth2_security = schema["components"]["securitySchemes"]["OAuth2PasswordBearer"]
    assert oauth2_security["type"] == "oauth2"
    assert oauth2_security["flows"]["password"] == {
        "scopes": {},
        "tokenUrl": "token",
    }
    assert schema["paths"]["/chat"]["post"]["security"] == [{"OAuth2PasswordBearer": []}]
    assert "/token" not in schema["paths"]

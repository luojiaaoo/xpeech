import asyncio
import base64
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path
from threading import Event
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import parse_qs, parse_qsl, urlsplit

import httpx2
import pytest
from fastapi.testclient import TestClient
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from xpeech.config.settings import OAuth2AuthorizationCodeConfig, OAuth2DeviceCodeConfig
from xpeech.subapp.channel.web_client.dao import User
from xpeech.subapp.channel.web_client.routes.oauth2 import common, device_code

web_client_app = import_module("xpeech.subapp.channel.web_client.app")
settings_module = import_module("xpeech.config.settings")
OAuth2WebConfig = web_client_app.OAuth2WebConfig
InjectPromptWebConfig = web_client_app.InjectPromptWebConfig
WebConfig = web_client_app.WebConfig
OAuth2SettingsConfig = settings_module.OAuth2Config
WebClientSettingsConfig = settings_module.WebClientConfig
create_app = web_client_app.create_app
oauth_routes = import_module("xpeech.subapp.channel.web_client.routes.auth")
oauth2_claim = common.oauth2_claim
oauth2_filter = common.oauth2_filter
resolve_injected_prompt = oauth_routes.resolve_injected_prompt


def form_data(request: httpx2.Request) -> dict[str, str]:
    assert request.headers["content-type"].partition(";")[0] == "application/x-www-form-urlencoded"
    return dict(parse_qsl(request.content.decode(), strict_parsing=True))


def provider_settings(flow="authorization_code"):
    endpoint = "authorization_url" if flow == "authorization_code" else "device_authorization_url"
    return {
        "client_id": "client",
        "client_secret": "secret",
        "token_url": "https://oauth.test/token",
        "userinfo_url": "https://oauth.test/userinfo",
        flow: {endpoint: "https://oauth.test/authorize"},
    }


def test_oauth2_claim_resolves_nested_feishu_userinfo():
    userinfo = {
        "code": 0,
        "data": {
            "employee_no": "oauth-user-42",
            "name": "OAuth User",
        },
    }

    assert oauth2_claim(userinfo, ".data.employee_no") == "oauth-user-42"
    assert oauth2_claim(userinfo, ".data.name") == "OAuth User"
    assert oauth2_claim(
        {"data": {"items": [{"id": "oauth-user-42"}]}}, ".data.items[0].id"
    ) == "oauth-user-42"
    with pytest.raises(common.OAuth2ClaimError):
        oauth2_claim(userinfo, "data.employee_no")  # bare dotted path is not valid jq
    with pytest.raises(common.OAuth2ClaimError):
        oauth2_claim(userinfo, ".data.employee_no.value")  # cannot index a string
    with pytest.raises(common.OAuth2ClaimError):
        oauth2_claim(userinfo, ".data.missing")
    with pytest.raises(common.OAuth2ClaimError):
        oauth2_claim({"sub": 42}, ".sub")  # non-string claim value
    with pytest.raises(common.OAuth2ClaimError):
        oauth2_claim({"tags": ["a", "b"]}, ".tags[]")  # must yield exactly one value


def test_oauth2_filter_allows_when_any_output_is_produced():
    userinfo = {"data": {"department": "R&D", "active": True, "roles": ["user"]}}

    # any output allows login, even false or null
    assert oauth2_filter(userinfo, '.data.department == "R&D"') is True
    assert oauth2_filter(userinfo, '.data.department != "R&D"') is True  # [false]
    assert oauth2_filter(userinfo, ".data.missing") is True  # [null]
    assert oauth2_filter(userinfo, ".data.active") is True
    # denial requires the expression to produce no output, e.g. via select()
    assert oauth2_filter(userinfo, 'select(.data.department == "R&D")') is True
    assert oauth2_filter(
        {"data": {"department": "HR", "roles": []}},
        'select(.data.department == "R&D")',
    ) is False
    # iterating an empty array produces no output and denies login
    assert oauth2_filter({"data": {"roles": []}}, '.data.roles[] | select(. == "admin")') is False
    # iterating null is a jq runtime error and must raise
    with pytest.raises(common.OAuth2ClaimError):
        oauth2_filter(userinfo, '.data.missing[] | . == "x"')
    with pytest.raises(common.OAuth2ClaimError):
        oauth2_filter(userinfo, "department == 1")  # bare identifier is not valid jq


def test_oauth2_jq_expression_settings_are_validated_at_startup(tmp_path: Path):
    WebClientSettingsConfig(
    )

    with pytest.raises(ValueError, match="jq 表达式"):
        OAuth2SettingsConfig(**provider_settings(), provider_name="XX", userinfo_filter="department == 1")
    with pytest.raises(ValueError, match="jq 表达式"):
        OAuth2SettingsConfig(**provider_settings(), provider_name="XX", user_id_claim="sub")
    with pytest.raises(ValueError, match="jq 表达式"):
        OAuth2SettingsConfig(**provider_settings(), provider_name="XX", username_claim="data.name")
    assert (
        OAuth2SettingsConfig(
            **provider_settings(),
            provider_name="XX",
            user_id_claim=".data.employee_no",
            username_claim=".data.name",
            userinfo_filter='.data.department == "R&D"',
        ).userinfo_filter
        == '.data.department == "R&D"'
    )
    assert (
        OAuth2SettingsConfig(**provider_settings(), provider_name="XX").userinfo_filter is None
    )


def test_web_client_oauth2_settings_are_keyed_independently_of_display_names():
    assert WebClientSettingsConfig().oauth2 == {}

    provider = {**provider_settings(), "provider_name": "宁盾", "username_claim": ".name"}
    config = WebClientSettingsConfig(oauth2={"ningdun": provider, "ningdun_backup": provider})
    assert list(config.oauth2) == ["ningdun", "ningdun_backup"]
    assert config.oauth2["ningdun"].provider_name == config.oauth2["ningdun_backup"].provider_name == "宁盾"

    with pytest.raises(ValueError, match="valid dictionary"):
        WebClientSettingsConfig(oauth2=[provider])


@pytest.mark.parametrize("flow_settings", [{}, {"authorization_code": {}, "device_code": {}}])
def test_oauth2_requires_exactly_one_flow_subtable(flow_settings):
    with pytest.raises(ValueError, match="exactly one OAuth2 subtable"):
        OAuth2SettingsConfig(username_claim=".name", **flow_settings)


def test_oauth2_rejects_fields_in_the_wrong_flow_subtable():
    with pytest.raises(ValueError, match=r"device_code\.redirect_uri"):
        OAuth2SettingsConfig(device_code={"redirect_uri": "https://app.test/callback"}, username_claim=".name")
    with pytest.raises(ValueError, match=r"authorization_code\.device_authorization_url"):
        OAuth2SettingsConfig(authorization_code={"device_authorization_url": "https://oauth.test/device"}, username_claim=".name")


@pytest.mark.parametrize(("flow", "default", "override"), [
    ("authorization_code", "link", "qrcode"),
    ("device_code", "qrcode", "link"),
])
def test_oauth2_display_defaults_follow_flow_and_allow_override(flow, default, override):
    fields = {**provider_settings(flow), "username_claim": ".name"}
    assert OAuth2SettingsConfig(**fields).display_type == default
    assert OAuth2SettingsConfig(**fields, display_type=override).display_type == override


def test_oauth2_requires_authorization_code_endpoint():
    fields = provider_settings()
    fields["authorization_code"] = {}
    with pytest.raises(ValueError, match=r"authorization_code\.authorization_url"):
        OAuth2SettingsConfig(**fields, username_claim=".name")


def test_oauth2_validates_device_endpoints():
    settings = {
        "client_id": "client",
        "token_auth_method": "none",
        "token_url": "https://oauth.test/token",
        "userinfo_url": "https://oauth.test/userinfo",
        "username_claim": ".name",
    }
    with pytest.raises(ValueError, match="device_authorization_url"):
        OAuth2SettingsConfig(**settings, device_code={})
    with pytest.raises(ValueError, match="HTTPS"):
        OAuth2SettingsConfig(**settings, device_code={"device_authorization_url": "http://oauth.test/device"})
    config = OAuth2SettingsConfig(**settings, device_code={"device_authorization_url": "https://oauth.test/device"})
    assert isinstance(config.flow, OAuth2DeviceCodeConfig)
    assert config.client_secret == ""


@pytest.fixture
def device_login_client(tmp_path, monkeypatch, oauth_provider):
    user = User(id=42, user_id="device-user", username="Device User", password_hash="unused")
    dao = MagicMock(
        initialize=AsyncMock(), close=AsyncMock(), create_user=AsyncMock(return_value=user),
        get_user_by_user_id=AsyncMock(return_value=None), create_session=AsyncMock(),
    )
    clock = MagicMock(return_value=0)
    monkeypatch.setattr(device_code, "monotonic", clock)
    monkeypatch.setattr(web_client_app, "WebClientDAO", lambda engine: dao)
    web_settings = WebClientSettingsConfig(
        session_history_path=tmp_path / "history",
        oauth2={"device": OAuth2SettingsConfig(
            provider_name="Device Login",
            client_id="device+client", client_secret="client:secret", token_auth_method="client_secret_basic",
            device_code={"device_authorization_url": "https://oauth.test/device"}, token_url="https://oauth.test/token",
            userinfo_url="https://oauth.test/userinfo", scopes=["openid", "profile"],
            user_id_claim=".sub", username_claim=".name", auto_create_users=True,
        )},
    )
    monkeypatch.setattr(settings_module.settings, "web_client", web_settings)
    serve = MagicMock()
    monkeypatch.setattr(web_client_app.uvicorn, "run", serve)
    web_client_app.run(backend_url="http://backend.test")
    with TestClient(serve.call_args.args[0]) as client:
        yield client, oauth_provider, dao, clock


def test_device_authorization_polls_at_provider_interval_and_logs_in_without_callback(device_login_client):
    client, upstream, dao, clock = device_login_client
    verification_uri = "https://oauth.test/verify"
    upstream.side_effect = [
        httpx2.Response(200, json={
            "device_code": "provider-device-secret", "user_code": "AAAA-BBBB",
            "verification_uri": verification_uri, "verification_uri_complete": f"{verification_uri}?code=AAAA-BBBB",
            "expires_in": 300,
        }),
        httpx2.Response(400, json={"error": "authorization_pending"}),
        httpx2.Response(400, json={"error": "slow_down"}),
        httpx2.ReadTimeout("provider timed out"),
        httpx2.Response(200, json={"access_token": "provider-access-token"}),
        httpx2.Response(200, json={"sub": "device-user", "name": "Device User"}),
    ]

    provider = client.get("/api/config").json()["oauth2"]["device"]
    assert provider["device_authorization"] is True
    assert provider["display_type"] == "qrcode"
    assert client.get("/api/auth/oauth2/callback").status_code == 404
    created = client.post("/api/auth/oauth2/qr", json={"provider_key": "device"})
    assert created.status_code == 200
    assert created.headers["cache-control"] == "no-store"
    login = created.json()
    assert login["authorization_url"] == f"{verification_uri}?code=AAAA-BBBB"
    assert set(login) == {"authorization_url", "login_id", "poll_token", "expires_in"}
    assert login["expires_in"] == 300
    assert "provider-device-secret" not in created.text
    assert "client:secret" not in created.text
    poll = {"login_id": login["login_id"], "poll_token": login["poll_token"]}

    clock.return_value = 5
    assert client.post("/api/auth/oauth2/poll", json={**poll, "poll_token": "wrong"}).status_code == 404
    assert upstream.await_count == 1

    for time, post_count in ((4, 1), (5, 2), (9, 2), (10, 3), (19, 3), (20, 4), (39, 4)):
        clock.return_value = time
        assert client.post("/api/auth/oauth2/poll", json=poll).json() == {"status": "pending"}
        assert upstream.await_count == post_count
    dao.create_session.assert_not_awaited()

    clock.return_value = 40
    approved = client.post("/api/auth/oauth2/poll", json=poll)
    assert approved.json()["status"] == "approved"
    assert approved.json()["user"]["user_id"] == "device-user"
    assert "xpeech_session=" in approved.headers["set-cookie"]
    assert client.post("/api/auth/oauth2/poll", json=poll).status_code == 404
    dao.create_session.assert_awaited_once()
    start_request, *token_requests, userinfo = [call.args[0] for call in upstream.await_args_list]
    assert str(start_request.url) == "https://oauth.test/device"
    assert form_data(start_request) == {"scope": "openid profile"}
    basic = base64.b64encode(b"device%2Bclient:client%3Asecret").decode()
    assert start_request.headers["authorization"] == f"Basic {basic}"
    assert len(token_requests) == 4
    for request in token_requests:
        assert str(request.url) == "https://oauth.test/token"
        assert form_data(request) == {
            "grant_type": "urn:ietf:params:oauth:grant-type:device_code", "device_code": "provider-device-secret",
        }
        assert request.headers["authorization"] == start_request.headers["authorization"]
    assert str(userinfo.url) == "https://oauth.test/userinfo"
    assert userinfo.headers["authorization"] == "Bearer provider-access-token"


@pytest.mark.parametrize("complete", [
    None, "", "https://oauth.test/verify", "http://oauth.test/verify?code=123",
    "https://user@oauth.test/verify", "https://", "https://bad host/verify", "javascript:alert(1)", 123,
])
def test_device_authorization_falls_back_to_user_code(device_login_client, complete):
    client, upstream, _, _ = device_login_client
    upstream.return_value = httpx2.Response(200, json={
        "device_code": "secret", "user_code": "AAAA-BBBB", "verification_uri": "https://oauth.test/verify",
        "verification_uri_complete": complete, "expires_in": 120,
    })
    response = client.post("/api/auth/oauth2/qr", json={"provider_key": "device"})
    assert response.status_code == 200
    login = response.json()
    assert login["authorization_url"] == "https://oauth.test/verify"
    assert login["user_code"] == "AAAA-BBBB"


@pytest.mark.parametrize("uri, code", [("http://oauth.test/verify", "AAAA-BBBB"), ("https://oauth.test/verify", "")])
def test_device_authorization_rejects_unusable_links(device_login_client, uri, code):
    client, upstream, _, _ = device_login_client
    upstream.return_value = httpx2.Response(200, json={
        "device_code": "secret", "user_code": code, "verification_uri": uri, "expires_in": 120,
    })
    response = client.post("/api/auth/oauth2/qr", json={"provider_key": "device"})
    assert response.status_code == 502


@pytest.mark.parametrize("payload, expected_status", [
    ({"error": "access_denied"}, 400),
    ({"error": "expired_token"}, 400),
    ({"error": "invalid_grant"}, 502),
    ({"access_token": "invalid"}, 502),
])
def test_device_authorization_stops_after_terminal_error(device_login_client, payload, expected_status):
    client, upstream, dao, clock = device_login_client
    upstream.side_effect = [
        httpx2.Response(200, json={
            "device_code": "secret", "verification_uri_complete": "https://oauth.test/verify?code=AAAA-BBBB",
            "expires_in": 120, "interval": 2,
        }),
        httpx2.Response(400, json=payload),
    ]
    login = client.post("/api/auth/oauth2/qr", json={"provider_key": "device"}).json()
    assert login["authorization_url"] == "https://oauth.test/verify?code=AAAA-BBBB"
    poll = {"login_id": login["login_id"], "poll_token": login["poll_token"]}
    clock.return_value = 1
    assert client.post("/api/auth/oauth2/poll", json=poll).json() == {"status": "pending"}
    clock.return_value = 2
    assert client.post("/api/auth/oauth2/poll", json=poll).status_code == expected_status
    assert client.post("/api/auth/oauth2/poll", json=poll).status_code == 404
    assert upstream.await_count == 2
    dao.create_user.assert_not_awaited()
    dao.create_session.assert_not_awaited()


def test_concurrent_device_polls_exchange_the_device_code_once(device_login_client):
    client, upstream, dao, clock = device_login_client
    token_requested = Event()
    release_token = Event()

    async def post(request):
        if request.method == "GET":
            return httpx2.Response(200, json={"sub": "device-user", "name": "Device User"})
        if request.url.path == "/device":
            return httpx2.Response(200, json={
                "device_code": "secret", "verification_uri_complete": "https://oauth.test/verify?code=AAAA-BBBB",
                "expires_in": 120,
            })
        token_requested.set()
        assert await asyncio.to_thread(release_token.wait, 5)
        return httpx2.Response(200, json={"access_token": "token"})

    upstream.side_effect = post
    login = client.post("/api/auth/oauth2/qr", json={"provider_key": "device"}).json()
    poll = {"login_id": login["login_id"], "poll_token": login["poll_token"]}
    clock.return_value = 5

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(client.post, "/api/auth/oauth2/poll", json=poll)
        try:
            assert token_requested.wait(5)
            assert client.post("/api/auth/oauth2/poll", json=poll).json() == {"status": "pending"}
        finally:
            release_token.set()
        assert pending.result(timeout=5).json()["status"] == "approved"
    assert upstream.await_count == 3
    dao.create_session.assert_awaited_once()


@pytest.mark.asyncio
async def test_injected_prompt_command_replaces_state_without_length_limit():
    state = "state-token-1234567890"
    prompt_prefix = "前缀" * 300

    prompt = await resolve_injected_prompt(
        InjectPromptWebConfig(
            enabled=True,
            command_template=f"printf {prompt_prefix}${{state}}",
        ),
        state,
    )

    assert prompt == f"{prompt_prefix}{state}"
    assert len(prompt) > 512


@pytest.mark.parametrize("display_type", ["link", "qrcode"])
@pytest.mark.usefixtures("postgres_database")
def test_oauth2_login_maps_to_an_existing_web_user(
    tmp_path: Path,
    monkeypatch,
    display_type: str,
    oauth_provider,
):
    userinfo_payload = {
        "code": 0,
        "data": {
            "employee_no": "oauth-user-42",
            "name": "OAuth User",
        },
    }
    oauth_logger = MagicMock()

    oauth_provider.side_effect = [
        httpx2.Response(200, json={"access_token": "provider-access-token"}),
        httpx2.Response(200, json=userinfo_payload),
    ]
    monkeypatch.setattr(web_client_app, "PBKDF2_ITERATIONS", 1)
    monkeypatch.setattr(common, "logger", oauth_logger)
    app = create_app(
        WebConfig(
            backend_url="http://backend.test",
            static_dir=tmp_path / "missing-static",
            system_name="Test Assistant",
            cookie_name="xpeech_session_oauth",
            inject_prompt=InjectPromptWebConfig(
                enabled=True,
                command_template="printf unused-$state",
            ),
            oauth2={
                "xx": OAuth2WebConfig(
                    flow=OAuth2AuthorizationCodeConfig(
                        authorization_url="https://login.example.test/authorize",
                        redirect_uri="https://assistant.example.test/api/auth/oauth2/callback",
                        extra_authorization_params={"prompt": "login"},
                    ),
                    provider_name="XX",
                    display_type=display_type,
                    client_id="oauth-client",
                    client_secret="oauth-secret",
                    token_url="https://login.example.test/token",
                    userinfo_url="https://login.example.test/userinfo",
                    scopes=("openid", "profile"),
                    user_id_claim=".data.employee_no",
                    username_claim=".data.name",
                    token_auth_method="client_secret_post",
                ),
            },
        )
    )

    with TestClient(app) as client:
        public_config = client.get("/api/config").json()
        assert public_config["oauth2"] == {
            "xx": {
                "provider_name": "XX",
                "display_type": display_type,
                "device_authorization": False,
            },
        }
        assert public_config["inject_prompt"] == {"enabled": True}

        assert client.post(
            "/api/auth/login",
            json={"user_id": "admin", "password": "admin123456"},
        ).status_code == 200
        assert client.post(
            "/api/admin/users",
            json={
                "username": "OAuthUser",
                "user_id": "oauth-user-42",
                "password": "local-password",
                "is_admin": False,
            },
        ).status_code == 201
        client.post("/api/auth/logout")

        entry_state = "state.token_~1234-567890"
        qr_response = client.post(
            "/api/auth/oauth2/qr",
            json={"provider_key": "xx", "state": entry_state},
        )
        assert qr_response.status_code == 200
        qr_login = qr_response.json()
        repeated_qr_login = client.post(
            "/api/auth/oauth2/qr",
            json={"provider_key": "xx", "state": entry_state},
        ).json()
        assert repeated_qr_login["login_id"] != qr_login["login_id"]
        assert repeated_qr_login["authorization_url"] != qr_login["authorization_url"]
        assert repeated_qr_login["poll_token"] != qr_login["poll_token"]
        qr_login = repeated_qr_login
        authorization_query = parse_qs(
            urlsplit(qr_login["authorization_url"]).query
        )
        assert authorization_query["client_id"] == ["oauth-client"]
        expected_redirect_uri = "https://assistant.example.test/api/auth/oauth2/callback"
        assert authorization_query["redirect_uri"] == [expected_redirect_uri]
        oauth2_state = authorization_query["state"][0]
        assert entry_state not in oauth2_state
        assert re.fullmatch(r"[A-Za-z0-9_-]{43}", oauth2_state)
        assert authorization_query["scope"] == ["openid profile"]
        assert authorization_query["prompt"] == ["login"]
        assert authorization_query["code_challenge_method"] == ["S256"]

        poll_body = {
            "login_id": qr_login["login_id"],
            "poll_token": qr_login["poll_token"],
        }
        assert client.post("/api/auth/oauth2/poll", json=poll_body).json() == {
            "status": "pending"
        }
        assert client.post(
            "/api/auth/oauth2/poll",
            json={**poll_body, "poll_token": "not-the-browser-secret"},
        ).status_code == 404

        callback_params = {
            "state": authorization_query["state"][0],
            "code": "oauth-code",
        }
        callback = client.get(
            "/api/auth/oauth2/callback",
            params=callback_params,
            follow_redirects=False,
        )
        if display_type == "link":
            assert callback.status_code == 303
            callback_location = urlsplit(callback.headers["location"])
            assert callback_location.path == "/"
            assert parse_qs(callback_location.query)["state"] == [entry_state]
            assert client.get("/api/auth/me").json()["user_id"] == "oauth-user-42"

            repeated_callback = client.get(
                "/api/auth/oauth2/callback",
                params={"state": authorization_query["state"][0], "code": "oauth-code"},
            )
            assert repeated_callback.status_code == 400
            assert client.post("/api/auth/oauth2/poll", json=poll_body).status_code == 404
        else:
            assert callback.status_code == 200
            assert "授权成功" in callback.text
            assert "3 秒后自动关闭" in callback.text
            assert "`${seconds} 秒后自动关闭`" in callback.text
            assert "window.close()" in callback.text
            assert "script-src 'nonce-" in callback.headers["content-security-policy"]

            repeated_callback = client.get(
                "/api/auth/oauth2/callback",
                params={"state": authorization_query["state"][0], "code": "oauth-code"},
            )
            assert repeated_callback.status_code == 200

            approved = client.post("/api/auth/oauth2/poll", json=poll_body)
            assert approved.status_code == 200
            assert approved.json()["status"] == "approved"
            assert approved.json()["user"]["user_id"] == "oauth-user-42"
            assert "user_prefix" not in approved.json()
            assert client.get("/api/auth/me").json()["user_id"] == "oauth-user-42"

        injected = client.get("/api/auth/inject-prompt", params={"state": entry_state})
        assert injected.status_code == 200
        assert injected.json()["user_prefix"] == f"unused-{entry_state}"
        assert injected.headers["cache-control"] == "no-store"

        assert oauth_provider.await_count == 2

        assert client.post(
            "/api/auth/oauth2/qr",
            json={"provider_key": "xx", "state": "x" * 129},
        ).status_code == 422
        assert client.post(
            "/api/auth/oauth2/qr",
            json={"provider_key": "xx", "state": "state+token-1234567890"},
        ).status_code == 422

    token_request, userinfo = [call.args[0] for call in oauth_provider.await_args_list]
    assert (token_request.method, str(token_request.url)) == ("POST", "https://login.example.test/token")
    data = form_data(token_request)
    assert data["code"] == "oauth-code"
    assert data["client_id"] == "oauth-client"
    assert data["client_secret"] == "oauth-secret"
    assert data["redirect_uri"] == expected_redirect_uri
    challenge = base64.urlsafe_b64encode(hashlib.sha256(data["code_verifier"].encode()).digest()).decode().rstrip("=")
    assert authorization_query["code_challenge"] == [challenge]
    assert (userinfo.method, str(userinfo.url)) == ("GET", "https://login.example.test/userinfo")
    assert userinfo.headers["authorization"] == "Bearer provider-access-token"
    oauth_logger.info.assert_called_once()
    log_args = oauth_logger.info.call_args.args
    assert log_args[:2] == (
        "OAuth2 userinfo received provider={} userinfo={}",
        "XX",
    )
    assert json.loads(log_args[2]) == userinfo_payload


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_oauth2_login_uses_the_selected_provider(tmp_path: Path, monkeypatch, oauth_provider, scheme):

    oauth_provider.side_effect = [
        httpx2.Response(200, json={"access_token": "second-access-token"}),
        httpx2.Response(200, json={"sub": "multi-provider-user", "name": "User"}),
    ]

    def provider(name: str, client_id: str, base_url: str) -> OAuth2WebConfig:
        return OAuth2WebConfig(
            flow=OAuth2AuthorizationCodeConfig(authorization_url=f"{base_url}/authorize"),
            provider_name=name,
            display_type="qrcode",
            client_id=client_id,
            client_secret=f"{client_id}-secret",
            token_url=f"{base_url}/token",
            userinfo_url=f"{base_url}/userinfo",
            scopes=("openid",),
            user_id_claim=".sub",
            username_claim=".name",
            token_auth_method="client_secret_post",
            auto_create_users=True,
        )

    user = User(id=42, user_id="multi-provider-user", username="User", password_hash="unused")
    dao = MagicMock(
        initialize=AsyncMock(), close=AsyncMock(), create_user=AsyncMock(return_value=user),
        get_user_by_user_id=AsyncMock(side_effect=[None, user]), create_session=AsyncMock(),
    )
    monkeypatch.setattr(web_client_app, "WebClientDAO", lambda engine: dao)
    app = create_app(
        WebConfig(
            backend_url="http://backend.test",
            static_dir=tmp_path / "missing-static",
            system_name="Test Assistant",
            oauth2={
                "first": provider("宁盾", "first-client", "https://first.example.test"),
                "second": provider("宁盾", "second-client", "https://second.example.test"),
            },
        )
    )

    with TestClient(
        ProxyHeadersMiddleware(app, trusted_hosts="testclient"),
        base_url="http://chat.example.test:7939",
        headers={"X-Forwarded-Proto": scheme},
    ) as client:
        assert client.get("/api/config").json()["oauth2"] == {
            "first": {"provider_name": "宁盾", "display_type": "qrcode", "device_authorization": False},
            "second": {"provider_name": "宁盾", "display_type": "qrcode", "device_authorization": False},
        }
        assert client.post("/api/auth/oauth2/qr", json={}).status_code == 422
        for unknown_key in ("missing", "宁盾", "Second", " second "):
            assert client.post(
                "/api/auth/oauth2/qr",
                json={"provider_key": unknown_key},
            ).status_code == 404

        create_response = client.post(
            "/api/auth/oauth2/qr",
            json={"provider_key": "second"},
        )
        assert create_response.status_code == 200
        oauth2_login = create_response.json()
        authorization_url = urlsplit(oauth2_login["authorization_url"])
        assert authorization_url.netloc == "second.example.test"
        assert parse_qs(authorization_url.query)["client_id"] == ["second-client"]
        redirect_uri = f"{scheme}://chat.example.test:7939/api/auth/oauth2/callback"
        assert parse_qs(authorization_url.query)["redirect_uri"] == [redirect_uri]

        callback = client.get(
            "/api/auth/oauth2/callback",
            params={
                "state": parse_qs(authorization_url.query)["state"][0],
                "code": "oauth-code",
            },
        )
        assert callback.status_code == 200
        approved = client.post("/api/auth/oauth2/poll", json={
            "login_id": oauth2_login["login_id"], "poll_token": oauth2_login["poll_token"],
        })
        assert approved.status_code == 200
        assert ("; Secure" in approved.headers["set-cookie"]) == (scheme == "https")

    token_request, userinfo = [call.args[0] for call in oauth_provider.await_args_list]
    assert (token_request.method, str(token_request.url)) == ("POST", "https://second.example.test/token")
    data = form_data(token_request)
    assert data["client_id"] == "second-client"
    assert data["redirect_uri"] == redirect_uri
    assert data["client_secret"] == "second-client-secret"
    challenge = hashlib.sha256(data["code_verifier"].encode()).digest()
    assert parse_qs(authorization_url.query)["code_challenge"] == [
        base64.urlsafe_b64encode(challenge).decode().rstrip("="),
    ]
    assert (userinfo.method, str(userinfo.url)) == ("GET", "https://second.example.test/userinfo")


@pytest.mark.usefixtures("postgres_database")
def test_oauth2_endpoints_are_hidden_when_disabled(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(web_client_app, "PBKDF2_ITERATIONS", 1)
    app = create_app(
        WebConfig(
            backend_url="http://backend.test",
            static_dir=tmp_path / "missing-static",
            system_name="Test Assistant",
        )
    )

    with TestClient(app) as client:
        assert client.get("/api/config").json()["oauth2"] == {}
        assert client.post(
            "/api/auth/oauth2/qr",
            json={"provider_key": "xx"},
        ).status_code == 404
        assert client.post(
            "/api/auth/login",
            json={"user_id": "admin", "password": "admin123456"},
        ).status_code == 200
        assert client.get(
            "/api/auth/inject-prompt",
            params={"state": "state-token-1234567890"},
        ).status_code == 404

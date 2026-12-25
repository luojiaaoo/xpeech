import re
from pathlib import Path
from unittest.mock import MagicMock
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from xpeech.config.settings import OAuth2AuthorizationCodeConfig
from xpeech.subapp.channel.web_client.models import InjectPromptWebConfig, OAuth2WebConfig, WebConfig
from xpeech.subapp.channel.web_client.routes.auth import create_auth_router


@pytest.mark.parametrize("entry_state", [None, "state-token-1234567890"])
def test_oauth2_state_is_independent_and_unique_for_each_login(entry_state):
    oauth = OAuth2WebConfig(
        flow=OAuth2AuthorizationCodeConfig(
            authorization_url="https://oauth.test/authorize?client_id=old&state=old&tenant=demo",
            redirect_uri="http://testserver/api/auth/oauth2/callback",
        ),
        provider_name="test", client_id="client", client_secret="secret",
        token_url="https://oauth.test/token", userinfo_url="https://oauth.test/userinfo",
        scopes=(), user_id_claim=".sub", token_auth_method="client_secret_post",
        display_type="link",
    )
    config = WebConfig(
        backend_url="http://backend", static_dir=Path("."), system_name="Test", oauth2={"test": oauth},
        inject_prompt=InjectPromptWebConfig(enabled=True),
    )

    def current_user():
        return MagicMock()

    app = FastAPI()
    app.include_router(create_auth_router(config, MagicMock(), current_user, MagicMock(), MagicMock()))
    body = {"provider_key": "test"}
    if entry_state is not None:
        body["state"] = entry_state
    with TestClient(app) as api:
        states = []
        for _ in range(2):
            response = api.post("/api/auth/oauth2/qr", json=body)
            assert response.status_code == 200
            params = parse_qs(urlsplit(response.json()["authorization_url"]).query)
            assert params["client_id"] == ["client"]
            assert params["tenant"] == ["demo"]
            state, = params["state"]
            assert re.fullmatch(r"[A-Za-z0-9_-]{43}", state)
            if entry_state is not None:
                assert entry_state not in state
            states.append(state)
        assert states[0] != states[1]

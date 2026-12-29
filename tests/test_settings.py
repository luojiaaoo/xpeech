import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from xpeech.config.settings import ToolConfig


@pytest.mark.parametrize("config", [
    {},
    {"mcp_token_manager_url": "http://manager:7884"},
    {"mcp": {}},
    {"mcp": {"token_manager_callback_url": ""}},
    {"mcp": {"token_manager_callback_url": "mcp-token-manager:7884"}},
    {"mcp": {"token_manager_callback_url": "https://manager.example.org"}},
    {"mcp": {"token_manager_callback_url": "https://manager.example.org/callback?foo=1"}},
    {"mcp": {"token_manager_callback_url": "https://manager.example.org/callback#fragment"}},
    {"mcp": {"token_manager_callback_url": "https://user@manager.example.org/callback"}},
    {"mcp": {"token_manager_url": "https://manager.example.org"}},
    {"mcp": {"token_manager_callback_url": "https://manager.example.org/path", "token_manager_internal_url": "http://manager:7884"}},
])
def test_mcp_token_manager_address_is_required_at_load_time(config):
    with pytest.raises(ValidationError, match="mcp"):
        ToolConfig.model_validate(config)


@pytest.mark.parametrize("with_environment", [False, True])
def test_settings_read_toml_without_loading_environment_or_dotenv(tmp_path, with_environment):
    root = Path(__file__).resolve().parents[1]
    config = (root / "conf.toml.example").read_text(encoding="utf-8")
    config = config.replace("http://vllm-tokenizer:8000", "https://tokenizer.test/render/")
    config = config.replace("data/cache", "custom/cache")
    (tmp_path / "conf.toml").write_text(config, encoding="utf-8")
    (tmp_path / ".env").write_text(
        "XPEECH_DATABASE__HOST=dotenv-host\nXPEECH_DOTENV_ONLY=loaded\n",
        encoding="utf-8",
    )
    environment = {key: value for key, value in os.environ.items() if not key.startswith("XPEECH_")}
    if with_environment:
        environment.update({
            "XPEECH_DATABASE": "invalid-json-must-not-be-parsed",
            "XPEECH_MCP_TOKEN_MANAGER_URL": "http://ignored.example.org",
            "XPEECH_DATABASE__HOST": "environment-host",
            "DATABASE": "invalid-json-must-not-be-parsed",
        })
    result = subprocess.run(
        [sys.executable, "-c", """
import json
import os
import sys
sys.path.insert(0, sys.argv[1])
from xpeech.config.settings import Settings, settings
print(json.dumps({
    "host": settings.database.host,
    "reloaded_host": Settings().database.host,
    "constructor_host": Settings(database={"host": "constructor-host"}).database.host,
    "fallback_username": settings.web_client.fallback_username,
    "cache_dir": str(settings.path.cache_path),
    "mcp_timeout": settings.tool.mcp_servers["xsct-bench"].tool_timeout,
    "token_manager_callback_url": str(settings.tool.mcp.token_manager_callback_url),
    "token_manager_callback_public": settings.tool.mcp.token_manager_callback_public,
    "tokenizer": settings.llm.tokenizer.model_dump(),
    "dotenv_loaded": "XPEECH_DOTENV_ONLY" in os.environ,
}))
""", str(root)],
        cwd=tmp_path, env=environment, capture_output=True, text=True, check=True,
    )
    assert json.loads(result.stdout) == {
        "host": "postgres", "reloaded_host": "postgres",
        "constructor_host": "postgres", "fallback_username": "Unknown", "dotenv_loaded": False,
        "cache_dir": str(tmp_path / "custom/cache"),
        "mcp_timeout": 120.0,
        "token_manager_callback_url": "https://mcp-token.example.com/mcp/oauth2/callback",
        "token_manager_callback_public": False,
        "tokenizer": {"api_base": "https://tokenizer.test/render", "model": "Qwen/Qwen3.8-27B", "timeout": 120.0},
    }

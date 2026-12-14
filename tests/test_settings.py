import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("with_environment", [False, True])
def test_settings_read_toml_without_loading_environment_or_dotenv(tmp_path, with_environment):
    root = Path(__file__).resolve().parents[1]
    config = (root / "conf.toml.example").read_text(encoding="utf-8")
    config = config.replace("http://vllm-tokenizer:8000", "https://tokenizer.test/render/")
    config = config.replace("data/session/background-tool-results", "custom/results")
    (tmp_path / "conf.toml").write_text(config, encoding="utf-8")
    (tmp_path / ".env").write_text(
        "XPEECH_DATABASE__HOST=dotenv-host\nXPEECH_DOTENV_ONLY=loaded\n",
        encoding="utf-8",
    )
    environment = {key: value for key, value in os.environ.items() if not key.startswith("XPEECH_")}
    if with_environment:
        environment.update({
            "XPEECH_DATABASE": "invalid-json-must-not-be-parsed",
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
    "background_dir": str(settings.path.background_tool_result_path),
    "mcp_timeout": settings.tool.mcp_servers["xsct-bench"].tool_timeout,
    "tokenizer": settings.llm.tokenizer.model_dump(),
    "dotenv_loaded": "XPEECH_DOTENV_ONLY" in os.environ,
}))
""", str(root)],
        cwd=tmp_path, env=environment, capture_output=True, text=True, check=True,
    )
    assert json.loads(result.stdout) == {
        "host": "postgres", "reloaded_host": "postgres",
        "constructor_host": "postgres", "fallback_username": "Unknown", "dotenv_loaded": False,
        "background_dir": str(tmp_path / "custom/results"),
        "mcp_timeout": 120.0,
        "tokenizer": {"api_base": "https://tokenizer.test/render", "model": "Qwen/Qwen3.8-27B", "timeout": 120.0},
    }

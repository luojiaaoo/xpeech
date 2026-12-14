import pytest

from xpeech.config.settings import BrowserPreviewConfig, PathConfig, WebClientConfig
from xpeech.exceptions import PathProtectionError


def test_config_paths_expand_using_backend_home(tmp_path, monkeypatch):
    backend_home = tmp_path / "backend-home"
    monkeypatch.setenv("HOME", str(backend_home))
    config = PathConfig.model_validate({name: f"~/data/{name}" for name in PathConfig.model_fields})

    for name in PathConfig.model_fields:
        assert getattr(config, name) == backend_home / "data" / name


@pytest.mark.parametrize(("model", "field"), [
    (BrowserPreviewConfig, "browser_preview_path"),
    (WebClientConfig, "session_history_path"),
])
def test_other_config_paths_are_absolute_at_load(tmp_path, monkeypatch, model, field):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "backend-home"))

    values = {field: "~/store"}
    assert getattr(model.model_validate(values), field) == tmp_path / "backend-home/store"
    values[field] = "relative/store"
    assert getattr(model.model_validate(values), field) == tmp_path / "relative/store"


def test_default_config_paths_are_also_resolved(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = PathConfig.model_validate({
        name: tmp_path / name for name, field in PathConfig.model_fields.items() if field.is_required()
    })
    assert paths.background_tool_result_path == tmp_path / "data/session/background-tool-results"
    assert BrowserPreviewConfig().browser_preview_path == tmp_path / "data/browser_preview"
    assert WebClientConfig().session_history_path == tmp_path / "data/web_client/session_history"


def test_resolve_user_workspace_creates_then_checks_the_existing_path(tmp_path):
    config = PathConfig.model_validate({name: tmp_path / name for name in PathConfig.model_fields})
    workspace = config.workspace_base_path / "alice"

    assert config.resolve_user_workspace("alice") == workspace
    assert workspace.is_dir()
    assert config.resolve_user_workspace("alice") == workspace

    workspace.rmdir()
    workspace.write_text("not a directory")
    with pytest.raises(PathProtectionError, match="must be a directory"):
        config.resolve_user_workspace("alice")

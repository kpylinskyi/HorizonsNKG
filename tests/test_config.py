from pathlib import Path

import pytest

from horizons_nkg.config import ConfigError, Settings, load_settings

EXAMPLE = Path(__file__).resolve().parents[1] / "config.example.toml"


def test_defaults_without_a_file():
    settings = load_settings(environ={})
    assert settings.source is None
    assert settings.llm.base_url == "http://localhost:11434/v1"
    assert settings.llm.model == "qwen3:8b"


def test_example_file_is_valid_and_matches_defaults():
    settings = load_settings(EXAMPLE, environ={})
    assert settings.llm == Settings().llm
    assert settings.store.path == EXAMPLE.parent / Settings().store.path


def test_store_path_is_relative_to_config_file(isolated, monkeypatch):
    project = isolated / "project"
    project.mkdir()
    (project / "config.toml").write_text('[store]\npath = "data/graph"\n')
    elsewhere = isolated / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    settings = load_settings(project / "config.toml", environ={})
    assert settings.store.path == project.resolve() / "data" / "graph"


def test_absolute_and_home_store_paths_are_kept(isolated):
    (isolated / "config.toml").write_text('[store]\npath = "~/nkg"\n')
    assert load_settings(environ={}).store.path == Path.home() / "nkg"
    (isolated / "config.toml").write_text('[store]\npath = "/tmp/nkg"\n')
    assert load_settings(environ={}).store.path == Path("/tmp/nkg")


def test_store_path_without_file_is_relative_to_current_folder():
    assert load_settings(environ={}).store.path == Path("data/graph")


def test_reads_config_toml_in_current_folder(isolated):
    (isolated / "config.toml").write_text('[llm]\nmodel = "gpt-oss:20b"\n')
    settings = load_settings(environ={})
    assert settings.source == Path("config.toml")
    assert settings.llm.model == "gpt-oss:20b"
    assert settings.llm.base_url == "http://localhost:11434/v1"  # default kept


def test_config_file_from_environment(isolated):
    path = isolated / "other.toml"
    path.write_text('[llm]\nbase_url = "http://localhost:8080/v1"\n')
    settings = load_settings(environ={"HORIZONS_CONFIG": str(path)})
    assert settings.source == path
    assert settings.llm.base_url == "http://localhost:8080/v1"


def test_environment_overrides_file(isolated):
    (isolated / "config.toml").write_text('[llm]\nmodel = "qwen3:8b"\n')
    settings = load_settings(environ={"HORIZONS_MODEL": "llama3.2"})
    assert settings.llm.model == "llama3.2"


def test_missing_explicit_file_is_an_error(isolated):
    with pytest.raises(ConfigError, match="not found"):
        load_settings(isolated / "nope.toml", environ={})


def test_misspelled_key_is_an_error(isolated):
    (isolated / "config.toml").write_text('[llm]\nmodle = "qwen3:8b"\n')
    with pytest.raises(ConfigError, match="modle"):
        load_settings(environ={})


def test_negative_retries_is_an_error(isolated):
    (isolated / "config.toml").write_text("[llm]\nmax_retries = -1\n")
    with pytest.raises(ConfigError, match="max_retries"):
        load_settings(environ={})


def test_invalid_toml_is_an_error(isolated):
    (isolated / "config.toml").write_text("[llm\n")
    with pytest.raises(ConfigError, match="not valid TOML"):
        load_settings(environ={})

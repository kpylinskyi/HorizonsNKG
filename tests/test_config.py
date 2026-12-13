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
    assert settings.chat == Settings().chat
    assert settings.extract == Settings().extract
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


def test_graph_name_from_file_environment_and_argument(isolated):
    (isolated / "config.toml").write_text('[store]\ngraph = "patient-01"\n')
    store = load_settings(environ={}).store
    assert store.graph_path() == isolated.resolve() / "data" / "graph" / "patient-01"
    assert store.graph_path("ola").name == "ola"
    assert load_settings(environ={"HORIZONS_GRAPH": "chat"}).store.graph == "chat"


@pytest.mark.parametrize("name", ["Patient 01", "../escape", "-x"])
def test_invalid_graph_names_are_errors(isolated, name):
    with pytest.raises(ConfigError, match="graph"):
        load_settings(environ={"HORIZONS_GRAPH": name})
    with pytest.raises(ConfigError, match="Invalid graph name"):
        load_settings(environ={}).store.graph_path(name)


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


def test_assistant_speaker_in_config_is_an_error(isolated):
    (isolated / "config.toml").write_text('[chat]\nspeaker = "assistant"\n')
    with pytest.raises(ConfigError, match="reserved for the model"):
        load_settings(environ={})


def test_invalid_toml_is_an_error(isolated):
    (isolated / "config.toml").write_text("[llm\n")
    with pytest.raises(ConfigError, match="not valid TOML"):
        load_settings(environ={})


def test_hybrid_keeps_rule_claims_by_default():
    assert Settings().extract.claims == "rules"

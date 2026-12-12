import pytest
from typer.testing import CliRunner

from horizons_nkg import __version__, cli
from horizons_nkg.llm import LLMClient

runner = CliRunner()


@pytest.fixture
def use_fake_server(fake_server, monkeypatch):
    """Make the CLI talk to the in-memory server instead of a real one."""
    monkeypatch.setattr(cli, "LLMClient", lambda s: LLMClient(s, client=fake_server.client()))
    return fake_server


def test_version():
    result = runner.invoke(cli.app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_config_shows_defaults():
    result = runner.invoke(cli.app, ["config"])
    assert result.exit_code == 0
    assert "built-in defaults" in result.output
    assert "qwen3:8b" in result.output


def test_ping_ok(use_fake_server):
    result = runner.invoke(cli.app, ["ping"])
    assert result.exit_code == 0, result.output
    assert "Reply in" in result.output
    assert "ready" in result.output
    assert "OK" in result.output


def test_ping_empty_reply_fails(use_fake_server):
    use_fake_server.reply = ""
    result = runner.invoke(cli.app, ["ping"])
    assert result.exit_code == 1
    assert "empty reply" in result.output
    assert "OK" not in result.output


def test_ping_server_down(use_fake_server):
    use_fake_server.down = True
    result = runner.invoke(cli.app, ["ping"])
    assert result.exit_code == 1
    assert "Cannot reach a model server" in result.output


def test_ping_model_missing(use_fake_server):
    use_fake_server.models = ["llama3.2"]
    result = runner.invoke(cli.app, ["ping"])
    assert result.exit_code == 1
    assert "is not in that list" in result.output
    assert "ollama pull qwen3:8b" in result.output


def test_bad_config_file(isolated):
    (isolated / "config.toml").write_text("[llm]\ntimeout = -5\n")
    result = runner.invoke(cli.app, ["ping"])
    assert result.exit_code == 1
    assert "Invalid settings" in result.output

from pathlib import Path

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


FIXTURE = Path(__file__).parent / "fixtures" / "small_graph.trig"


@pytest.fixture
def config_file(isolated):
    (isolated / "config.toml").write_text('[store]\npath = "graph"\n')
    return isolated / "config.toml"


def test_graph_load_stats_check_export(config_file, isolated):
    result = runner.invoke(cli.app, ["graph", "load", str(FIXTURE)])
    assert result.exit_code == 0, result.output
    assert "new triples" in result.output

    result = runner.invoke(cli.app, ["graph", "stats"])
    assert result.exit_code == 0, result.output
    assert "urn:horizons:graph:claims" in result.output

    result = runner.invoke(cli.app, ["graph", "check"])
    assert result.exit_code == 0, result.output
    assert "no problems" in result.output

    out = isolated / "export.trig"
    result = runner.invoke(cli.app, ["graph", "export", "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert "rdf:reifies" in out.read_text()


def test_graphs_are_separate_and_listed(config_file, isolated):
    assert runner.invoke(cli.app, ["graph", "load", str(FIXTURE), "-g", "ola"]).exit_code == 0
    assert (isolated / "graph" / "ola").is_dir()

    result = runner.invoke(cli.app, ["graph", "stats", "--graph", "marek"])
    assert result.exit_code == 1
    assert "No graph at" in result.output

    result = runner.invoke(cli.app, ["graph", "list"])
    assert result.output.split() == ["ola"]


def test_invalid_graph_name_option(config_file):
    result = runner.invoke(cli.app, ["graph", "stats", "--graph", "../x"])
    assert result.exit_code == 1
    assert "Invalid graph name" in result.output


@pytest.mark.parametrize("command", ["stats", "check", "export"])
def test_read_only_commands_refuse_a_missing_store(config_file, isolated, command):
    result = runner.invoke(cli.app, ["graph", command])
    assert result.exit_code == 1
    assert "No graph at" in result.output
    assert not (isolated / "graph").exists()


def test_graph_check_reports_problems(config_file, isolated):
    bad = isolated / "bad.trig"
    bad.write_text(
        "GRAPH <urn:horizons:graph:perspectives> { <urn:p> a "
        "<https://w3id.org/horizons-nkg/nkg#Perspective> }"
    )
    runner.invoke(cli.app, ["graph", "load", str(bad)])
    result = runner.invoke(cli.app, ["graph", "check"])
    assert result.exit_code == 1
    assert "perspective without a holder: urn:p" in result.output


def test_graph_load_invalid_file(config_file, isolated):
    bad = isolated / "bad.trig"
    bad.write_text("GRAPH <urn:g> {")
    result = runner.invoke(cli.app, ["graph", "load", str(bad)])
    assert result.exit_code == 1
    assert "Not valid TriG" in result.output


def test_chat_stores_and_reloads_the_conversation(config_file, use_fake_server):
    use_fake_server.reply = "Tell me more."
    args = ["chat", "--speaker", "kyrylo", "--name", "Kyrylo"]
    result = runner.invoke(cli.app, args, input="I slept badly.\n/quit\n")
    assert result.exit_code == 0, result.output
    assert "Horizons> Tell me more." in result.output

    result = runner.invoke(cli.app, ["chat", "--speaker", "kyrylo"], input="")
    assert result.exit_code == 0, result.output
    assert "Continuing the conversation (2 earlier messages)" in result.output
    assert "Kyrylo: I slept badly." in result.output
    assert "Kyrylo> " in result.output


def test_chat_reports_model_errors_and_goes_on(config_file, use_fake_server):
    use_fake_server.down = True
    result = runner.invoke(cli.app, ["chat"], input="Hello\n")
    assert result.exit_code == 0
    assert "Cannot reach a model server" in result.output


def test_ctrl_c_during_an_answer_returns_to_the_prompt(config_file, use_fake_server):
    interrupt = [True]

    def handle(request):
        if interrupt.pop() if interrupt else False:
            raise KeyboardInterrupt
        return original(request)

    original, use_fake_server.handle = use_fake_server.handle, handle
    result = runner.invoke(cli.app, ["chat"], input="First\nSecond\n/quit\n")
    assert result.exit_code == 0, result.output
    assert "Stopped. Your message is saved without an answer." in result.output
    assert "Horizons> ready" in result.output


def test_chat_rejects_assistant_as_speaker(config_file):
    result = runner.invoke(cli.app, ["chat", "--speaker", "assistant"], input="")
    assert result.exit_code == 1
    assert "reserved for the model" in result.output


def test_chat_rejects_invalid_speaker(config_file):
    result = runner.invoke(cli.app, ["chat", "--speaker", "Not Valid"], input="")
    assert result.exit_code == 1
    assert "Invalid --speaker" in result.output


def test_chat_shows_what_was_extracted(config_file, use_fake_server):
    use_fake_server.extractions = ['{"events": [{"id": "bad-sleep", "label": "bad sleep"}]}']
    result = runner.invoke(cli.app, ["chat", "--speaker", "kyrylo"], input="I sleep badly.\n")
    assert "(noted: 1 event)" in result.output


def test_extract_command_catches_up_and_reports_the_rate(config_file, use_fake_server, isolated):
    (isolated / "config.toml").write_text('[store]\npath = "graph"\n[extract]\nenabled = false\n')
    runner.invoke(cli.app, ["chat", "--speaker", "kyrylo"], input="One.\nTwo.\n")
    use_fake_server.extractions = ["{}", "not json", "no", "never"]
    result = runner.invoke(cli.app, ["extract"])
    assert result.exit_code == 0, result.output
    assert "[1/2] message 1: noted: nothing to extract" in result.output
    assert "[2/2] message 3: extraction failed" in result.output
    assert "Extracted 1 of 2 messages (50%); 1 on the first try." in result.output

    use_fake_server.extractions = ['{"events": [{"id": "two", "label": "two"}]}']
    result = runner.invoke(cli.app, ["extract", "--show"])
    assert "Extracted 1 of 1 messages (100%)" in result.output
    assert '"label": "two"' in result.output
    assert "Nothing to extract" in runner.invoke(cli.app, ["extract"]).output


def test_dry_run_all_extracts_again_without_writing(config_file, use_fake_server, isolated):
    (isolated / "config.toml").write_text('[store]\npath = "graph"\n[extract]\nenabled = false\n')
    runner.invoke(cli.app, ["chat", "--speaker", "kyrylo"], input="One.\nTwo.\n")
    use_fake_server.extractions = ["{}"]
    runner.invoke(cli.app, ["extract"])
    before = runner.invoke(cli.app, ["graph", "export"]).output

    use_fake_server.extractions = ['{"events": [{"id": "x", "label": "x"}]}', "{}"]
    result = runner.invoke(cli.app, ["extract", "--dry-run", "--all", "--show"])
    assert result.exit_code == 0, result.output
    assert "[1/2] message 1: noted: 1 event" in result.output
    assert '"label": "x"' in result.output
    assert "Dry run: nothing was written." in result.output
    assert runner.invoke(cli.app, ["graph", "export"]).output == before


def test_all_without_dry_run_is_refused(config_file):
    result = runner.invoke(cli.app, ["extract", "--all"])
    assert result.exit_code == 1
    assert "use it with --dry-run" in result.output

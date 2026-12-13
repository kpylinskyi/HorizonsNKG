import pytest
from typer.testing import CliRunner

from horizons_nkg import cli
from horizons_nkg.config import LLMSettings
from horizons_nkg.llm import LLMClient
from horizons_nkg.spelling import SpellingCorrector, guard


@pytest.mark.parametrize(
    ("original", "corrected", "kept"),
    [
        ("Hovewer I haven't started", "However I haven't started", "However I haven't started"),
        ("NPC's that bahve like", "NPCs that behave like", "NPCs that behave like"),
        ("She want's me to aplly.", "She wants me to apply!", "She wants me to apply."),
        ("I done the assignment", "I did the assignment", "I done the assignment"),
        ("deadlines colliding", "the deadlines are colliding", "deadlines colliding"),
        ("too much classes", "too many classes", "too much classes"),
    ],
    ids=["typo", "two-typos", "punctuation-kept", "grammar", "added-words", "reworded"],
)
def test_guard_keeps_only_small_fixes_inside_words(original, corrected, kept):
    assert guard(original, corrected) == kept


def test_corrector_applies_the_guard_to_the_reply(fake_server):
    fake_server.reply = "However, I did not start."
    fix = SpellingCorrector(LLMClient(LLMSettings(), client=fake_server.client()))
    assert fix("Hovewer, I haven't started.") == "However, I haven't started."


def test_corrector_falls_back_to_the_original_when_the_model_is_down(fake_server):
    fake_server.down = True
    fix = SpellingCorrector(LLMClient(LLMSettings(), client=fake_server.client()))
    assert fix("Hovewer") == "Hovewer"


def test_spelling_needs_the_rules_method(use_fake_server):
    args = ["extract", "--method", "llm", "--spelling"]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 1
    assert "--spelling applies only to the rules and hybrid methods" in result.output

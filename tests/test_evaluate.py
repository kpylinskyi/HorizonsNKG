import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from horizons_nkg import cli
from horizons_nkg.evaluate import CATEGORIES, Gold, GoldMessage, score
from horizons_nkg.schemas import Event, TurnExtraction

GOLD_FILE = Path(__file__).parents[1] / "eval" / "gold" / "thesis-sleep.json"
GOLD = Gold.load(GOLD_FILE)


def _framing(f) -> dict:
    return {"id": "frame", "source": f.source[0], "target": f.target, "expression": "x"}


def perfect(m: GoldMessage) -> dict:
    """What a perfect model would answer for one gold message."""
    return {
        "events": [{"id": e.id, "label": e.id.replace("-", " "), "date": e.date} for e in m.events],
        "people": [{"id": p.id, "name": p.id, "role": p.role} for p in m.people],
        "claims": [c.model_dump() | {"quote": "q"} for c in m.claims],
        "framings": [_framing(f) for f in m.framings],
    }


def answers() -> list[TurnExtraction]:
    return [TurnExtraction.model_validate(perfect(m)) for m in GOLD.messages]


def notes(report) -> list[str]:
    return [n for m in report.messages for n in m.notes]


def test_perfect_answers_get_full_marks():
    report = score(GOLD, answers())
    for c in CATEGORIES:
        assert report.total(c).found == report.total(c).total
    assert str(report.total("claims")) == "10/10"
    assert report.lines()[-3:] == [
        "Extra: none",
        "Same event, several ids: none",
        "Failed: 0 of 6 messages",
    ]


def test_reversed_claim_is_named():
    xs = answers()
    c = xs[0].claims[1]
    c.subject, c.object = c.object, c.subject
    report = score(GOLD, xs)
    assert "missed claim deadlines causes bad-sleep (supervisor): reversed" in notes(report)
    assert "extra claim: bad-sleep causes deadlines (supervisor)" in notes(report)
    assert str(report.total("claims")) == "9/10"
    assert "Precision: events 100%, people 100%, claims 90%" in report.lines()


def test_extras_are_counted_in_plural():
    xs = answers()
    for c in xs[0].claims[1:]:
        c.subject, c.object = c.object, c.subject
    assert "Extra: 2 claims" in score(GOLD, xs).lines()


def test_other_ids_are_matched_by_keywords_and_duplicates_shown():
    xs = answers()
    xs[4].events.append(Event(id="screen-time", label="end up on the screen"))
    xs[4].claims[2].object = "screen-time"
    report = score(GOLD, xs)
    assert str(report.messages[4].tallies["claims"]) == "3/3"
    assert report.duplicates == {"screen-at-night": ["screen-at-night", "screen-time"]}


def test_date_on_the_wrong_event():
    xs = answers()
    xs[1].events[0] = Event(id="thesis-start", label="started my thesis", date="2026-10")
    report = score(GOLD, xs)
    assert "date of bad-sleep: none, not 2026-10" in notes(report)
    assert "missed event: bad-sleep" in notes(report)


def test_lost_negation_is_not_the_gold_event():
    xs = answers()
    xs[5].events[0] = Event(id="coffee-after-lunch", label="coffee after lunch")
    xs[5].claims[0].subject = "coffee-after-lunch"
    report = score(GOLD, xs)
    assert "extra event: coffee-after-lunch" in notes(report)
    assert "extra claim: coffee-after-lunch? causes better-sleep (kyrylo)" in notes(report)
    assert "Extra: 1 event, 1 claim" in report.lines()
    assert "missed claim stopped-coffee causes better-sleep (kyrylo): missing" in notes(report)


def test_failed_message_misses_everything():
    xs = answers()
    xs[2] = None
    report = score(GOLD, xs)
    assert report.messages[2].failed
    assert str(report.total("framings")) == "0/2"
    assert report.lines()[-1] == "Failed: 1 of 6 messages"


def test_gold_ids_need_keywords():
    data = json.loads(GOLD_FILE.read_text())
    data["messages"][0]["events"].append({"id": "unlisted"})
    with pytest.raises(ValidationError, match="ids without keywords: unlisted"):
        Gold.model_validate(data)


def test_eval_command_replays_and_scores(use_fake_server):
    use_fake_server.extractions = [json.dumps(perfect(m)) for m in GOLD.messages]
    result = CliRunner().invoke(cli.app, ["eval", str(GOLD_FILE)])
    assert result.exit_code == 0, result.output
    assert "[6/6] noted:" in result.output
    assert "Total: events 10/10, dates 1/1, people 2/2, claims 10/10, framings 2/2" in result.output


def test_eval_scores_a_prompt_variant(use_fake_server, isolated):
    (isolated / "variant.txt").write_text("Extract: {text}")
    use_fake_server.extractions = [json.dumps(perfect(m)) for m in GOLD.messages]
    result = CliRunner().invoke(cli.app, ["eval", str(GOLD_FILE), "--prompt", "variant.txt"])
    assert result.exit_code == 0, result.output
    assert "with qwen3:8b, prompt variant.txt." in result.output
    first = json.loads(use_fake_server.requests[0].content)["messages"][0]["content"]
    assert first == "Extract: " + GOLD.messages[0].text


def test_eval_refuses_a_broken_prompt_before_asking_the_model(use_fake_server, isolated):
    (isolated / "variant.txt").write_text("Extract: {txt}")
    result = CliRunner().invoke(cli.app, ["eval", str(GOLD_FILE), "--prompt", "variant.txt"])
    assert result.exit_code == 1
    assert "unknown placeholder {txt}" in result.output
    assert use_fake_server.requests == []


def test_unknown_method_is_refused(use_fake_server):
    result = CliRunner().invoke(cli.app, ["eval", str(GOLD_FILE), "--method", "magic"])
    assert result.exit_code == 1
    assert "Invalid --method" in result.output


def test_prompt_needs_the_llm_method(use_fake_server, isolated):
    (isolated / "variant.txt").write_text("Extract: {text}")
    args = ["eval", str(GOLD_FILE), "--method", "rules", "--prompt", "variant.txt"]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 1
    assert "--prompt applies only to the llm and hybrid methods" in result.output


@pytest.mark.parametrize("path", sorted(GOLD_FILE.parent.glob("*.json")), ids=lambda p: p.stem)
def test_every_gold_file_gives_full_marks_to_a_perfect_model(path):
    gold = Gold.load(path)
    report = score(gold, [TurnExtraction.model_validate(perfect(m)) for m in gold.messages])
    assert all(report.total(c).found == report.total(c).total for c in CATEGORIES)
    assert report.lines()[-3:-1] == ["Extra: none", "Same event, several ids: none"]


def test_precision_is_left_out_for_what_was_never_produced():
    report = score(GOLD, [TurnExtraction() for _ in GOLD.messages])
    assert report.precision("claims") is None
    assert "Precision: " in report.lines()


def test_claims_option_needs_the_hybrid_method(use_fake_server):
    result = CliRunner().invoke(cli.app, ["eval", str(GOLD_FILE), "--claims", "rules"])
    assert result.exit_code == 1
    assert "--claims applies only to the hybrid method" in result.output

"""Merging the model's and the rules' extractions; the parse itself is tested in test_rules."""

from horizons_nkg.hybrid import merge
from horizons_nkg.schemas import TurnExtraction

MODEL = TurnExtraction.model_validate(
    {
        "events": [
            {"id": "stress", "label": "stressed out"},
            {"id": "deadlines-colliding", "label": "deadlines are colliding"},
        ],
        "people": [{"id": "rui", "name": "Rui", "role": "supervisor"}],
        "claims": [
            {"subject": "deadlines-colliding", "relation": "causes", "object": "stress",
             "holder": "kyrylo", "quote": "because deadlines are colliding"},
        ],
    }
)  # fmt: skip
RULES = TurnExtraction.model_validate(
    {
        "events": [
            {"id": "am-stressed-out", "label": "am stressed out", "date": "2026-12"},
            {"id": "colliding-deadlines", "label": "colliding deadlines"},
            {"id": "lost-sleep", "label": "lost sleep"},
        ],
        "people": [{"id": "supervisor", "name": "my supervisor", "role": "supervisor"}],
        "claims": [
            {"subject": "colliding-deadlines", "relation": "causes", "object": "am-stressed-out",
             "holder": "supervisor", "quote": "q"},
            {"subject": "am-stressed-out", "relation": "causes", "object": "lost-sleep",
             "holder": "kyrylo", "quote": "q"},
        ],
        "framings": [{"id": "battle-fight", "source": "battle", "target": "am-stressed-out",
                      "expression": "fighting"}],
    }
)  # fmt: skip


def run(claims: str, confirmed=lambda c: True) -> TurnExtraction:
    return merge(
        MODEL,
        RULES,
        claims=claims,
        confirmed=confirmed,
        known_events={},
        known_people={},
        speaker="kyrylo",
    )


def keys(x: TurnExtraction) -> set[tuple]:
    return {(c.subject, c.relation, c.object, c.holder) for c in x.claims}


def test_rule_claims_move_onto_the_models_events_and_people():
    x = run("rules")
    assert ("deadlines-colliding", "causes", "stress", "rui") in keys(x)
    assert x.framings[0].target == "stress"


def test_a_rule_event_the_model_missed_comes_with_its_claim():
    x = run("rules")
    assert ("stress", "causes", "lost-sleep", "kyrylo") in keys(x)
    assert "lost-sleep" in {e.id for e in x.events}
    assert "am-stressed-out" not in {e.id for e in x.events}


def test_a_rule_date_lands_on_the_models_event():
    dates = {e.id: e.date for e in run("rules").events}
    assert dates["stress"] == "2026-12"


def test_confirmed_keeps_only_the_models_claims_with_a_linking_word():
    assert keys(run("confirmed")) == {("deadlines-colliding", "causes", "stress", "kyrylo")}
    assert keys(run("confirmed", confirmed=lambda c: False)) == set()


def test_both_keeps_claims_from_either_side():
    assert len(keys(run("both"))) == 3


def test_people_stay_the_models():
    assert [p.id for p in run("both").people] == ["rui"]

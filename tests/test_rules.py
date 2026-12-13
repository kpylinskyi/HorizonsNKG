"""The rule-based extractor. Tests that parse need the rules extra; the rest always run."""

import importlib.util
from pathlib import Path

import pytest

from horizons_nkg.evaluate import Gold, replay, score
from horizons_nkg.graph import NKGStore
from horizons_nkg.rules import RuleExtractor, RulesUnavailable, _date, _same
from horizons_nkg.schemas import Claim

MODEL = "en_core_web_trf"
GOLD = Gold.load(Path(__file__).parents[1] / "eval" / "gold" / "thesis-sleep.json")


def _installed() -> bool:
    if importlib.util.find_spec("spacy") is None:
        return False
    import spacy

    return spacy.util.is_package(MODEL)


needs_model = pytest.mark.skipif(not _installed(), reason=f"needs spaCy and {MODEL}")


@pytest.mark.parametrize(
    ("text", "date"),
    [("October 2026", "2026-10"), ("12 October 2026", "2026-10-12"), ("2025", "2025")],
)
def test_dates_with_a_year(text, date):
    assert _date(text) == date


def test_dates_without_a_year_give_nothing():
    assert _date("last week") is None


def test_similar_labels_are_one_event():
    assert _same("sleep badly", "bad sleep")
    assert not _same("slept better", "bad sleep")


@pytest.mark.skipif(_installed(), reason="spaCy and the model are installed")
def test_missing_spacy_is_explained():
    with pytest.raises(RulesUnavailable, match="uv sync --extra rules|not installed"):
        RuleExtractor(NKGStore.in_memory(), model=MODEL)


def run(store: NKGStore, *texts: str):
    me = store.add_perspective("kyrylo", "Kyrylo")
    x = RuleExtractor(store, model=MODEL)
    for text in texts:
        u = store.add_utterance(text, perspective=me)
        outcome = x.process(text, speaker="kyrylo", speaker_name="Kyrylo", utterance=u)
        assert outcome.ok, outcome.error
    return outcome.extraction


@needs_model
def test_quoted_view_is_held_by_the_quoted_person():
    store = NKGStore.in_memory()
    x = run(store, "I feel tired. My doctor says it's the stress.")
    assert [(p.id, p.role) for p in x.people] == [("doctor", "doctor")]
    claim = x.claims[0]
    assert (claim.subject, claim.relation, claim.holder) == ("stress", "causes", "doctor")


@needs_model
def test_agreeing_takes_over_the_claims():
    store = NKGStore.in_memory()
    x = run(store, "I feel tired. My doctor says it's the stress.", "Maybe my doctor is right.")
    assert [(c.subject, c.holder) for c in x.claims] == [("stress", "kyrylo")]


@needs_model
def test_and_then_is_order():
    x = run(NKGStore.in_memory(), "I missed the bus, and then I was late for work.")
    assert [c.relation for c in x.claims] == ["before"]


@needs_model
def test_rules_are_recorded_as_the_extractor():
    store = NKGStore.in_memory()
    run(store, "Since I moved I sleep badly.")
    agents = store.query("SELECT ?l WHERE { GRAPH ?g { ?a a prov:SoftwareAgent ; rdfs:label ?l } }")
    assert agents == [{"l": f"rules ({MODEL})"}]


@needs_model
def test_score_on_the_conversation_the_rules_were_written_for():
    xs = [o.extraction for o in replay(GOLD, lambda store: RuleExtractor(store, model=MODEL))]
    report = score(GOLD, xs)
    assert str(report.total("claims")) == "9/10"
    assert str(report.total("events")) == "10/10"


@needs_model
def test_a_corrector_runs_before_the_parse():
    store = NKGStore.in_memory()
    me = store.add_perspective("kyrylo", "Kyrylo")
    x = RuleExtractor(store, model=MODEL, corrector=lambda t: t.replace("hovewer", "however"))
    u = store.add_utterance("I was tired, hovewer I worked.", perspective=me)
    outcome = x.process(
        "I was tired, hovewer I worked.", speaker="kyrylo", speaker_name="K", utterance=u
    )
    assert all("hovewer" not in e.label for e in outcome.extraction.events)


@needs_model
def test_hybrid_confirms_a_model_claim_by_its_linking_word(fake_server):
    from horizons_nkg.config import LLMSettings
    from horizons_nkg.extract import LLMExtractor
    from horizons_nkg.hybrid import HybridExtractor
    from horizons_nkg.llm import LLMClient

    store = NKGStore.in_memory()
    llm = LLMExtractor(store, LLMClient(LLMSettings(), client=fake_server.client()))
    x = HybridExtractor(llm, RuleExtractor(store, model=MODEL), claims="confirmed")
    check = x.confirmed("I was tired. I slept badly because of the noise.")
    claim = {"subject": "a", "relation": "causes", "object": "b", "holder": "k", "quote": ""}
    assert check(Claim(**claim | {"quote": "slept badly because of the noise"}))
    assert not check(Claim(**claim | {"quote": "I was tired"}))

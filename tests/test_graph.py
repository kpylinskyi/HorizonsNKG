import re
from datetime import UTC, date, datetime
from pathlib import Path

import pyoxigraph as ox
import pytest

from horizons_nkg.graph import (
    GRAPHS,
    NKG,
    VOCABULARY,
    Episode,
    GraphError,
    NKGStore,
    faro,
    node,
    slugify,
)

FIXTURE = Path(__file__).parent / "fixtures" / "small_graph.trig"


def quads(store: NKGStore) -> set[ox.Quad]:
    return {q for q in store._store if q.graph_name != GRAPHS["vocabulary"]}


def test_vocabulary_declares_every_nkg_term_used():
    declared = set(re.findall(r"^nkg:(\w+)", VOCABULARY.read_text(), re.MULTILINE))
    used = set(re.findall(r"nkg:(\w+)", FIXTURE.read_text()))
    assert used <= declared


def test_vocabulary_namespace_matches_code(example):
    ontology = f"<{NKG.rstrip('#')}>"
    owl_ontology = "<http://www.w3.org/2002/07/owl#Ontology>"
    assert example.ask(f"ASK {{ GRAPH ?g {{ {ontology} a {owl_ontology} }} }}")


def test_fixture_matches_api(example, from_file):
    assert quads(example) == quads(from_file)


def test_example_passes_checks(from_file):
    assert from_file.check() == []


def test_claims_are_not_asserted(from_file):
    assert not from_file.ask(
        "ASK { GRAPH ?g { <urn:horizons:event:night-shifts> faro:causes ?x } }"
    )


def test_claims_of_one_perspective(from_file):
    rows = from_file.run("claims", perspective=node("perspective", "user"))
    assert [(r["holder"], r["evidence"]) for r in rows] == [
        ("Ola", "The night shifts wore me out.")
    ]


def test_disagreement_between_user_and_doctor(from_file):
    rows = from_file.run("disagreements")
    assert len(rows) == 1
    holders = {rows[0]["holderA"], rows[0]["holderB"]}
    assert holders == {"Ola", "Ola's doctor"}
    assert rows[0]["predicate"] == "http://purl.org/faro/causes"


def test_current_narrative_and_its_revision(from_file):
    v1, v2 = from_file.narrative_versions("user")
    episodes = from_file.run("narrative", narrative=v2)
    assert [e["order"] for e in episodes] == [1, 2, 3]
    assert episodes[1]["gloss"] == "The night shifts began."
    assert from_file.ask(f"ASK {{ GRAPH ?g {{ <{v2.value}> prov:wasRevisionOf <{v1.value}> }} }}")


def test_active_frame_replaced(from_file):
    rows = from_file.run("frames")
    assert [(r["holder"], r["source"], r["entails"]) for r in rows] == [
        ("Ola", "fuel", "rest refills energy")
    ]


def test_events_in_time_order(from_file):
    labels = [r["label"] for r in from_file.run("events")]
    assert labels == ["Started a new job", "Night shifts", "Exhaustion", "Poor sleep"]


def test_slugify():
    assert slugify("Night shifts!") == "night-shifts"
    with pytest.raises(ValueError):
        slugify("???")


def test_same_claim_twice_is_stored_once():
    store = NKGStore.in_memory()
    user = store.add_perspective("user", "Ola")
    a, b = store.add_event("a", "A"), store.add_event("b", "B")
    first = store.add_claim(a, faro.causes, b, perspective=user)
    second = store.add_claim(a, faro.causes, b, perspective=user)
    assert first == second
    assert len(store.run("claims")) == 1


def test_repeated_claim_keeps_first_time_and_all_wordings():
    store = NKGStore.in_memory()
    user = store.add_perspective("user", "Ola")
    a, b = store.add_event("a", "A"), store.add_event("b", "B")
    first, later = datetime(2026, 11, 1, tzinfo=UTC), datetime(2026, 11, 2, tzinfo=UTC)
    store.add_claim(a, faro.causes, b, perspective=user, evidence="It wore me out.", at=first)
    store.add_claim(a, faro.causes, b, perspective=user, evidence="Shifts did this.", at=later)
    (row,) = store.run("claims")
    assert sorted(row["evidence"].split(" | ")) == ["It wore me out.", "Shifts did this."]
    times = store.query("SELECT ?t WHERE { GRAPH ?g { ?c prov:generatedAtTime ?t } }")
    assert [t["t"] for t in times] == ["2026-11-01T00:00:00Z"]


def test_known_claims_are_listed_by_id():
    store = NKGStore.in_memory()
    user = store.add_perspective("user", "Ola")
    a, b = store.add_event("a", "A"), store.add_event("b", "B")
    store.add_claim(a, faro.causes, b, perspective=user)
    assert store.known_claims() == [("a", "causes", "b", "user")]


def test_adding_a_perspective_again_replaces_label_and_tradition():
    store = NKGStore.in_memory()
    doctor = store.add_perspective("doctor", "my doctor", tradition="medicine")
    a, b = store.add_event("a", "A"), store.add_event("b", "B")
    store.add_claim(a, faro.causes, b, perspective=doctor)
    store.add_perspective("doctor", "Dr Nowak", tradition="clinical practice")
    assert [r["holder"] for r in store.run("claims")] == ["Dr Nowak"]
    traditions = store.query("SELECT ?t WHERE { GRAPH ?g { ?p nkg:epistemicTradition ?t } }")
    assert traditions == [{"t": "clinical practice"}]


def test_new_version_number_follows_the_highest_one():
    store = NKGStore.in_memory()
    user = store.add_perspective("user", "Ola")
    v1 = store.add_narrative("user", [Episode("one")], perspective=user)
    v2 = store.add_narrative("user", [Episode("two")], perspective=user)
    store._store.remove_graph(v1)
    v3 = store.add_narrative("user", [Episode("three")], perspective=user)
    assert v3 == node("story", "user", "v3")
    assert [e["gloss"] for e in store.run("narrative", narrative=v2)] == ["two"]
    assert store.ask(f"ASK {{ GRAPH ?g {{ <{v3.value}> prov:wasRevisionOf <{v2.value}> }} }}")


def test_utterances_are_numbered_in_order():
    store = NKGStore.in_memory()
    user = store.add_perspective("user", "Ola")
    store.add_utterance("one", perspective=user)
    store.add_utterance("two", perspective=user)
    assert [(u["order"], u["text"]) for u in store.conversation()] == [(1, "one"), (2, "two")]
    assert [u["text"] for u in store.conversation(limit=1)] == ["two"]


def test_first_narrative_has_no_revision():
    store = NKGStore.in_memory()
    user = store.add_perspective("user", "Ola")
    v1 = store.add_narrative("user", [Episode("Once.")], perspective=user)
    assert v1 == node("story", "user", "v1")
    assert not store.ask("ASK { GRAPH ?g { ?n prov:wasRevisionOf ?m } }")


def test_check_finds_problems():
    store = NKGStore.in_memory()
    store.load_trig(
        b"GRAPH <urn:horizons:graph:claims> {"
        b" <urn:horizons:claim:x> <http://www.w3.org/1999/02/22-rdf-syntax-ns#reifies>"
        b" <<( <urn:a> <urn:b> <urn:c> )>> }"
    )
    assert store.check() == ["claim without a perspective: urn:horizons:claim:x"]


def test_event_date():
    store = NKGStore.in_memory()
    store.add_event("x", "X", when=date(2026, 1, 2))
    assert store.run("events")[0]["date"] == "2026-01-02"


def test_export_import_round_trip(example):
    copy = NKGStore.in_memory()
    copy.load_trig(example.export_trig())
    assert quads(copy) == quads(example)


def test_export_leaves_out_vocabulary(example):
    assert b"owl:Ontology" not in example.export_trig()
    assert b"Ontology" in example.export_trig(include_vocabulary=True)


def test_invalid_trig_is_an_error():
    with pytest.raises(GraphError, match="Not valid TriG"):
        NKGStore.in_memory().load_trig(b"GRAPH <urn:g> { <urn:a> ")


def test_store_persists_on_disk(isolated):
    path = isolated / "graph"
    store = NKGStore.open(path)
    store.add_perspective("user", "Ola")
    store.flush()
    del store
    reopened = NKGStore.open(path)
    assert len(reopened.query("SELECT ?p WHERE { GRAPH ?g { ?p a nkg:Perspective } }")) == 1


def test_missing_store_is_refused_when_not_creating(isolated):
    with pytest.raises(GraphError, match="No graph at"):
        NKGStore.open(isolated / "nope", create=False)
    assert not (isolated / "nope").exists()


def test_store_in_use_is_an_error(isolated):
    path = isolated / "graph"
    first = NKGStore.open(path)
    with pytest.raises(GraphError, match="another horizons command"):
        NKGStore.open(path)
    del first

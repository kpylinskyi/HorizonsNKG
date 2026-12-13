import json
from pathlib import Path

import pytest

from horizons_nkg.config import LLMSettings
from horizons_nkg.extract import PROMPT, ExtractionError, Extractor, LLMExtractor, check_prompt
from horizons_nkg.graph import NKGStore, node
from horizons_nkg.llm import LLMClient
from horizons_nkg.loop import Chat
from horizons_nkg.schemas import TurnExtraction, json_schema

MESSAGE = (
    "Since I started my thesis I sleep badly. "
    "My supervisor thinks it's the deadlines, I think it's the screen at night."
)
GOLD = (Path(__file__).parent / "fixtures" / "extraction_supervisor.json").read_text()


@pytest.fixture
def extractor(fake_server) -> LLMExtractor:
    store = NKGStore.in_memory()
    store.add_perspective("kyrylo", "Kyrylo")
    return LLMExtractor(store, LLMClient(LLMSettings(), client=fake_server.client()))


def extract_gold(extractor, fake_server):
    fake_server.extractions = [GOLD]
    store = extractor.store
    utterance = store.add_utterance(MESSAGE, perspective=node("perspective", "kyrylo"))
    outcome = extractor.process(
        MESSAGE, speaker="kyrylo", speaker_name="Kyrylo", utterance=utterance
    )
    return outcome, utterance


def last_request(fake_server) -> dict:
    return json.loads(fake_server.requests[-1].content)


def test_schema_has_no_references():
    assert "$ref" not in json.dumps(json_schema())


def test_request_asks_for_json_with_the_schema(extractor, fake_server):
    extract_gold(extractor, fake_server)
    body = last_request(fake_server)
    assert body["response_format"]["type"] == "json_schema"
    assert body["temperature"] == 0
    assert body["reasoning_effort"] == "none"
    assert body["max_tokens"] == 2048
    assert MESSAGE in body["messages"][0]["content"]
    assert (
        '"subject": "rain", "relation": "causes", "object": "late-match"'
        in (body["messages"][0]["content"])
    )


def test_gold_message_becomes_claims_with_reported_holder(extractor, fake_server):
    outcome, utterance = extract_gold(extractor, fake_server)
    assert outcome.ok and outcome.attempts == 1
    assert outcome.summary() == "noted: 4 events, 1 person, 3 claims"
    store = extractor.store
    claims = {(c["holder"], c["subject"].rsplit(":", 1)[1]) for c in store.run("claims")}
    assert claims == {
        ("my supervisor", "deadlines"),
        ("Kyrylo", "screen-at-night"),
        ("Kyrylo", "thesis-start"),
    }
    reported = store.query("SELECT ?c ?by WHERE { GRAPH ?g { ?c nkg:reportedBy ?by } }")
    assert [r["by"] for r in reported] == ["urn:horizons:perspective:kyrylo"]
    assert store.ask(f"ASK {{ GRAPH ?g {{ ?c prov:wasDerivedFrom <{utterance.value}> }} }}")
    assert len(store.run("disagreements")) == 1
    assert store.check() == []


def test_role_becomes_a_community(extractor, fake_server):
    extract_gold(extractor, fake_server)
    rows = extractor.store.query(
        "SELECT ?label WHERE { GRAPH ?g { <urn:horizons:perspective:supervisor> "
        "nkg:community/rdfs:label ?label } }"
    )
    assert rows == [{"label": "supervisor"}]


def test_extracted_message_is_not_pending(extractor, fake_server):
    extract_gold(extractor, fake_server)
    assert extractor.store.unextracted() == []


def test_thinking_can_be_turned_on(fake_server):
    store = NKGStore.in_memory()
    client = LLMClient(LLMSettings(), client=fake_server.client())
    LLMExtractor(store, client, think=True).extract("x", speaker="kyrylo", speaker_name="K")
    assert "reasoning_effort" not in last_request(fake_server)


def test_known_people_keep_their_name_and_role(extractor, fake_server):
    extract_gold(extractor, fake_server)
    again = {"people": [{"id": "supervisor", "name": "the boss", "role": "someone with a point"}]}
    fake_server.extractions = [json.dumps(again)]
    u = extractor.store.add_utterance("x", perspective=node("perspective", "kyrylo"))
    extractor.process("x", speaker="kyrylo", speaker_name="Kyrylo", utterance=u)
    assert extractor.store.known_people()["supervisor"] == "my supervisor"
    rows = extractor.store.query(
        "SELECT ?label WHERE { GRAPH ?g { <urn:horizons:perspective:supervisor> "
        "nkg:community/rdfs:label ?label } }"
    )
    assert rows == [{"label": "supervisor"}]


def test_known_event_gets_a_date_but_keeps_its_label(extractor, fake_server):
    extract_gold(extractor, fake_server)
    again = {"events": [{"id": "bad-sleep", "label": "sleeping badly", "date": "2026-10"}]}
    fake_server.extractions = [json.dumps(again)]
    u = extractor.store.add_utterance(
        "It started in October 2026.", perspective=node("perspective", "kyrylo")
    )
    extractor.process(
        "It started in October 2026.", speaker="kyrylo", speaker_name="Kyrylo", utterance=u
    )
    event = {e["label"]: e["date"] for e in extractor.store.run("events")}
    assert event["bad sleep"] == "2026-10"
    assert "sleeping badly" not in event


def test_known_ids_are_offered_for_reuse(extractor, fake_server):
    extract_gold(extractor, fake_server)
    extractor.extract("Still bad.", speaker="kyrylo", speaker_name="Kyrylo")
    prompt = last_request(fake_server)["messages"][0]["content"]
    assert "bad-sleep (bad sleep)" in prompt
    assert "supervisor (my supervisor)" in prompt
    assert "assistant" not in prompt.split("People:")[1].split("\n")[0]


def test_a_variant_can_list_known_claims(extractor, fake_server):
    extract_gold(extractor, fake_server)
    extractor.prompt = "Claims: {claims}\n{text}"
    extractor.extract("Still bad.", speaker="kyrylo", speaker_name="Kyrylo")
    prompt = last_request(fake_server)["messages"][0]["content"]
    assert "deadlines causes bad-sleep (held by supervisor)" in prompt


def test_unusable_json_is_retried_with_the_reason(extractor, fake_server):
    fake_server.extractions = ["not json", GOLD]
    _, attempts = extractor.extract(MESSAGE, speaker="kyrylo", speaker_name="Kyrylo")
    assert attempts == 2
    assert "not valid JSON" in last_request(fake_server)["messages"][-1]["content"]


def test_events_named_only_in_claims_are_added(extractor):
    data = json.loads(GOLD)
    data["events"] = [e for e in data["events"] if e["id"] != "deadlines"]
    x = extractor.parse(json.dumps(data), speaker="kyrylo")
    assert {"id": "deadlines", "label": "deadlines", "date": None} in [
        e.model_dump() for e in x.events
    ]


def test_loose_ids_are_tidied(extractor):
    data = {
        "claims": [
            {
                "subject": "Bad Sleep",
                "relation": "causes",
                "object": "switch off",
                "holder": "Kyrylo",
                "quote": "x",
            }
        ],
        "framings": [
            {
                "id": "Fighting Brain",
                "source": "battle",
                "target": "switch off",
                "expression": "fighting my own brain to switch off",
            }
        ],
    }
    x = extractor.parse(json.dumps(data), speaker="kyrylo")
    assert (x.claims[0].subject, x.claims[0].object, x.claims[0].holder) == (
        "bad-sleep",
        "switch-off",
        "kyrylo",
    )
    assert (x.framings[0].id, x.framings[0].target) == ("fighting-brain", "switch-off")
    assert {e.id for e in x.events} == {"bad-sleep", "switch-off"}


def test_id_without_letters_is_retried(extractor, fake_server):
    data = json.loads(GOLD)
    data["claims"][0]["subject"] = "???"
    fake_server.extractions = [json.dumps(data), GOLD]
    _, attempts = extractor.extract(MESSAGE, speaker="kyrylo", speaker_name="Kyrylo")
    assert attempts == 2
    assert "does not match the schema" in last_request(fake_server)["messages"][-1]["content"]


def test_unknown_holder_is_retried(extractor, fake_server):
    data = json.loads(GOLD)
    data["claims"][0]["holder"] = "my-boss"
    fake_server.extractions = [json.dumps(data), GOLD]
    _, attempts = extractor.extract(MESSAGE, speaker="kyrylo", speaker_name="Kyrylo")
    assert attempts == 2
    assert "'my-boss' is neither" in last_request(fake_server)["messages"][-1]["content"]


def test_code_fences_are_accepted(extractor):
    assert extractor.parse(f"```json\n{GOLD}\n```", speaker="kyrylo").claims


def test_assistant_cannot_hold_a_claim(extractor):
    data = json.loads(GOLD)
    data["claims"][0]["holder"] = "assistant"
    with pytest.raises(ValueError, match="cannot be held by the assistant"):
        extractor.parse(json.dumps(data), speaker="kyrylo")


def test_failure_after_retries(extractor, fake_server):
    fake_server.extractions = ["no", "still no", "never"]
    with pytest.raises(ExtractionError, match="after 3 attempts"):
        extractor.extract(MESSAGE, speaker="kyrylo", speaker_name="Kyrylo")


def test_partial_dates(extractor, fake_server):
    data = {"events": [{"id": "move", "label": "moved to Krakow", "date": "2024-09"}]}
    fake_server.extractions = [json.dumps(data)]
    u = extractor.store.add_utterance("x", perspective=node("perspective", "kyrylo"))
    extractor.process("x", speaker="kyrylo", speaker_name="Kyrylo", utterance=u)
    assert extractor.store.run("events")[0]["date"] == "2024-09"


def test_chat_extracts_before_answering(fake_server):
    fake_server.extractions = [GOLD]
    store = NKGStore.in_memory()
    client = LLMClient(LLMSettings(), client=fake_server.client())
    chat = Chat(
        store,
        client,
        speaker="kyrylo",
        speaker_name="Kyrylo",
        extractor=LLMExtractor(store, client),
    )
    assert chat.turn(MESSAGE) == "ready"
    assert chat.last_outcome.ok
    assert len(store.run("claims")) == 3


def test_failed_extraction_does_not_stop_the_answer(fake_server):
    fake_server.extractions = ["no", "no", "no"]
    store = NKGStore.in_memory()
    client = LLMClient(LLMSettings(), client=fake_server.client())
    chat = Chat(store, client, speaker="kyrylo", extractor=LLMExtractor(store, client))
    assert chat.turn(MESSAGE) == "ready"
    assert not chat.last_outcome.ok
    assert len(store.unextracted()) == 1


def test_a_prompt_variant_replaces_the_built_in_one(fake_server):
    store = NKGStore.in_memory()
    client = LLMClient(LLMSettings(), client=fake_server.client())
    LLMExtractor(store, client, prompt="Message: {text}").extract(
        "hi", speaker="k", speaker_name="K"
    )
    assert last_request(fake_server)["messages"][0]["content"] == "Message: hi"


def test_built_in_prompt_fills_in():
    check_prompt(PROMPT.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("template", "reason"),
    [
        ("{text} {mood}", "unknown placeholder {mood}"),
        ('{"id": 1} {text}', 'unknown placeholder {"id"}'),
        ("{text} }", "Single '}'"),
        ("Extract it.", "no {text} placeholder"),
    ],
)
def test_broken_prompts_are_explained(template, reason):
    with pytest.raises(ValueError, match="literal brace|no {text}") as e:
        check_prompt(template)
    assert reason in str(e.value)


class FixedExtractor(Extractor):
    """An extractor without a model: always returns the gold answer."""

    def extract(self, text, *, speaker, speaker_name):
        return self.check(TurnExtraction.model_validate_json(GOLD), speaker=speaker), 1


def test_an_extractor_without_a_model_plugs_in():
    store = NKGStore.in_memory()
    u = store.add_utterance(MESSAGE, perspective=store.add_perspective("kyrylo", "Kyrylo"))
    x = FixedExtractor(store, agent="fixed rules")
    outcome = x.process(MESSAGE, speaker="kyrylo", speaker_name="Kyrylo", utterance=u)
    assert outcome.ok and outcome.counts["claims"] == 3
    agents = store.query("SELECT ?l WHERE { GRAPH ?g { ?a a prov:SoftwareAgent ; rdfs:label ?l } }")
    assert agents == [{"l": "fixed rules"}]

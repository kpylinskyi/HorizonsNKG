"""Turn one message into events, people, claims and framings, and store them."""

from __future__ import annotations

import json
import re
import string
from dataclasses import dataclass, field
from importlib.resources import files

import pyoxigraph as ox
from pydantic import ValidationError

from horizons_nkg.config import ASSISTANT
from horizons_nkg.graph import NKGStore, faro, node
from horizons_nkg.llm import LLMClient
from horizons_nkg.schemas import TurnExtraction, json_schema

PROMPT = files("horizons_nkg") / "prompts" / "extract.txt"
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {"name": "turn_extraction", "schema": json_schema()},
}
RELATIONS = {
    "causes": faro.causes,
    "enables": faro.enables,
    "prevents": faro.prevents,
    "before": faro.before,
}
FIELDS = {"speaker", "speaker_name", "events", "people", "claims", "text"}
SINGULAR = {"events": "event", "people": "person", "claims": "claim", "framings": "framing"}
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


def _counts(x: TurnExtraction) -> dict[str, int]:
    return {
        "events": len(x.events),
        "people": len(x.people),
        "claims": len(x.claims),
        "framings": len(x.framings),
    }


def _listing(ids: dict[str, str]) -> str:
    return ", ".join(f"{k} ({v})" for k, v in ids.items()) or "none"


def _claims(claims: list[tuple[str, ...]]) -> str:
    return "; ".join(f"{s} {r} {o} (held by {h})" for s, r, o, h in claims) or "none"


def check_prompt(template: str) -> None:
    """Raise ``ValueError`` if a prompt template would not fill in."""
    hint = "write a literal brace as {{ or }}"
    try:
        names = {n for _, n, _, _ in string.Formatter().parse(template) if n is not None}
    except ValueError as e:
        raise ValueError(f"{e}; {hint}") from e
    if unknown := sorted(names - FIELDS):
        known = ", ".join(f"{{{n}}}" for n in sorted(FIELDS))
        listed = ", ".join(f"{{{n}}}" for n in unknown)
        raise ValueError(f"unknown placeholder {listed}; use {known}, and {hint}")
    if "text" not in names:
        raise ValueError("no {text} placeholder for the message")


class ExtractionError(Exception):
    """No usable extraction, even after retries."""

    def __init__(self, message: str, *, attempts: int = 1) -> None:
        super().__init__(message)
        self.attempts = attempts


@dataclass
class Outcome:
    attempts: int
    counts: dict[str, int] = field(default_factory=dict)
    error: str | None = None
    extraction: TurnExtraction | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def summary(self) -> str:
        if not self.ok:
            return f"extraction failed: {self.error}"
        parts = [f"{n} {name if n > 1 else SINGULAR[name]}" for name, n in self.counts.items() if n]
        return "noted: " + (", ".join(parts) if parts else "nothing to extract")


class Extractor:
    """Turns a message into a :class:`TurnExtraction` and stores it.

    Subclasses decide how to extract; ``agent`` names them in the provenance graph.
    """

    def __init__(self, store: NKGStore, *, agent: str) -> None:
        self.store = store
        self.agent = agent

    def extract(self, text: str, *, speaker: str, speaker_name: str) -> tuple[TurnExtraction, int]:
        """The extraction of ``text`` and how many attempts it took."""
        raise NotImplementedError

    def check(self, x: TurnExtraction, *, speaker: str) -> TurnExtraction:
        """Add events that claims name but do not list; raises ``ValueError`` on bad ids."""
        known_events = set(self.store.known_events())
        x.add_missing_events(known_events)
        people = set(self.store.known_people())
        if problems := x.problems(speaker=speaker, events=known_events, people=people):
            raise ValueError("; ".join(problems))
        return x

    def write(self, x: TurnExtraction, *, speaker: str, utterance: ox.NamedNode) -> dict[str, int]:
        """Store an extraction; claims of quoted people are marked as reported by the speaker."""
        store, me = self.store, node("perspective", speaker)
        known_events = store.known_events()
        for e in x.events:
            label = known_events.get(e.id, e.label)  # a known event keeps its label
            store.add_event(e.id, label, when=e.date)
        known = store.known_people()
        for p in x.people:
            if p.id != speaker and p.id not in known:
                community = store.add_community(p.role) if p.role else None
                store.add_perspective(p.id, p.name, community=community)
        for c in x.claims:
            holder = node("perspective", c.holder)
            store.add_claim(
                node("event", c.subject),
                RELATIONS[c.relation],
                node("event", c.object),
                perspective=holder,
                evidence=c.quote,
                reported_by=None if holder == me else me,
                source=utterance,
            )
        for f in x.framings:
            store.add_framing(
                f.id,
                perspective=me,
                source=f.source,
                target=node("event", f.target) if f.target else None,
                entails=f.entails,
                evidence=f.expression,
            )
        store.record_extraction(utterance, model=self.agent)
        store.flush()
        return _counts(x)

    def process(
        self,
        text: str,
        *,
        speaker: str,
        speaker_name: str,
        utterance: ox.NamedNode,
        write: bool = True,
    ) -> Outcome:
        """Extract one message and, if ``write``, store it; a failure is reported, not raised."""
        try:
            extraction, attempts = self.extract(text, speaker=speaker, speaker_name=speaker_name)
        except ExtractionError as e:
            return Outcome(attempts=e.attempts, error=str(e))
        if write:
            self.write(extraction, speaker=speaker, utterance=utterance)
        return Outcome(attempts, _counts(extraction), extraction=extraction)


class LLMExtractor(Extractor):
    """Asks the model for JSON that matches the schema, retrying with the reason."""

    def __init__(
        self,
        store: NKGStore,
        client: LLMClient,
        *,
        retries: int = 2,
        think: bool = False,
        max_tokens: int = 2048,
        prompt: str | None = None,
    ) -> None:
        super().__init__(store, agent=client.settings.model)
        self.client = client
        self.retries = retries
        self.prompt = PROMPT.read_text(encoding="utf-8") if prompt is None else prompt
        self.options = {
            "temperature": 0,
            "response_format": RESPONSE_FORMAT,
            "reasoning_effort": None if think else "none",
            "max_tokens": max_tokens,
        }

    def parse(self, reply: str, *, speaker: str) -> TurnExtraction:
        """Validate the model's reply; raises ``ValueError`` with a readable reason."""
        try:
            extraction = TurnExtraction.model_validate(json.loads(_FENCE.sub("", reply.strip())))
        except json.JSONDecodeError as e:
            raise ValueError(f"not valid JSON ({e.msg})") from e
        except ValidationError as e:
            raise ValueError(
                f"does not match the schema: {e.errors()[0]['msg']} "
                f"at {'.'.join(map(str, e.errors()[0]['loc']))}"
            ) from e
        return self.check(extraction, speaker=speaker)

    def extract(self, text: str, *, speaker: str, speaker_name: str) -> tuple[TurnExtraction, int]:
        """Ask the model, retrying with the reason when its answer is unusable."""
        people = {k: v for k, v in self.store.known_people().items() if k != ASSISTANT}
        prompt = self.prompt.format(
            speaker=speaker,
            speaker_name=speaker_name,
            events=_listing(self.store.known_events()),
            people=_listing(people),
            claims=_claims(self.store.known_claims()),
            text=text,
        )
        messages = [{"role": "user", "content": prompt}]
        for attempt in range(1, self.retries + 2):
            reply = self.client.chat(messages, **self.options)
            try:
                return self.parse(reply, speaker=speaker), attempt
            except ValueError as e:
                reason = str(e)
                messages += [
                    {"role": "assistant", "content": reply},
                    {
                        "role": "user",
                        "content": f"That is not usable: {reason}. Reply with corrected JSON only.",
                    },
                ]
        n = self.retries + 1
        raise ExtractionError(f"{reason} (after {n} attempts)", attempts=n)

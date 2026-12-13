"""Score extraction against a hand-annotated gold conversation.

The gold file gives, for each message, what extraction should find, and keywords that
recognise the model's own ids: "screen-time" counts as the gold "screen-at-night".
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from horizons_nkg.extract import SINGULAR, Extractor, Outcome
from horizons_nkg.graph import NKGStore
from horizons_nkg.schemas import Claim, TurnExtraction

Key = tuple[str, str, str, str]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GoldEvent(_Strict):
    id: str
    date: str | None = None


class GoldPerson(_Strict):
    id: str
    role: str | None = None


class GoldClaim(_Strict):
    subject: str
    relation: Literal["causes", "enables", "prevents", "before"]
    object: str
    holder: str

    def key(self) -> Key:
        return (self.subject, self.relation, self.object, self.holder)


class GoldFraming(_Strict):
    source: list[str]
    target: str | None = None


class GoldMessage(_Strict):
    text: str
    events: list[GoldEvent] = []
    people: list[GoldPerson] = []
    claims: list[GoldClaim] = []
    framings: list[GoldFraming] = []


class Gold(_Strict):
    about: str = ""
    speaker: str
    speaker_name: str
    events: dict[str, list[str]]
    people: dict[str, list[str]] = {}
    messages: list[GoldMessage]

    @model_validator(mode="after")
    def _ids_have_keywords(self) -> Gold:
        holders = set(self.people) | {self.speaker}
        for m in self.messages:
            ids = [e.id for e in m.events] + [i for c in m.claims for i in (c.subject, c.object)]
            ids += [f.target for f in m.framings if f.target]
            unknown = [i for i in ids if i not in self.events]
            unknown += [p.id for p in m.people if p.id not in self.people]
            unknown += [c.holder for c in m.claims if c.holder not in holders]
            if unknown:
                raise ValueError(f"ids without keywords: {', '.join(unknown)}")
        return self

    @classmethod
    def load(cls, path: Path) -> Gold:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


def _match(keywords: dict[str, list[str]], text: str, prefer: Collection[str] = ()) -> str | None:
    text = text.replace("-", " ").lower()
    hits = [g for g, words in keywords.items() if any(w in text for w in words)]
    hits.sort(key=lambda g: g not in prefer)
    return hits[0] if hits else None


class Aligner:
    """Maps the model's ids to gold ids by keywords; the first mapping of an id is kept."""

    def __init__(self, gold: Gold) -> None:
        self.gold = gold
        self.events: dict[str, str | None] = {}
        self.people: dict[str, str | None] = {gold.speaker: gold.speaker}

    def event(self, model_id: str, label: str = "", prefer: Collection[str] = ()) -> str | None:
        if model_id not in self.events:
            self.events[model_id] = _match(self.gold.events, f"{model_id} {label}", prefer)
        return self.events[model_id]

    def person(self, model_id: str, name: str = "") -> str | None:
        if model_id not in self.people:
            self.people[model_id] = _match(self.gold.people, f"{model_id} {name}")
        return self.people[model_id]

    def claim(self, c: Claim, prefer: Collection[str]) -> Key:
        """Gold ids where they match; the model's own id with a "?" where not."""
        s = self.event(c.subject, prefer=prefer) or f"{c.subject}?"
        o = self.event(c.object, prefer=prefer) or f"{c.object}?"
        return (s, c.relation, o, self.person(c.holder) or f"{c.holder}?")


@dataclass
class Tally:
    found: int = 0
    total: int = 0

    def add(self, ok: bool) -> None:
        self.found += ok
        self.total += 1

    def __str__(self) -> str:
        return f"{self.found}/{self.total}"


CATEGORIES = ("events", "dates", "people", "claims", "framings")
PLURAL = {one: many for many, one in SINGULAR.items()}


@dataclass
class MessageScore:
    failed: bool = False
    tallies: dict[str, Tally] = field(default_factory=lambda: {c: Tally() for c in CATEGORIES})
    extra: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    notes: list[str] = field(default_factory=list)

    def check(self, category: str, ok: bool, note: str) -> None:
        self.tallies[category].add(ok)
        if not ok:
            self.notes.append(note)

    def add_extra(self, kind: str, what: str) -> None:
        self.extra[kind] += 1
        self.notes.append(f"extra {kind}: {what}")


def _show(k: Key) -> str:
    s, r, o, h = k
    return f"{s} {r} {o} ({h})"


def _why(k: Key, found: set[Key]) -> str:
    s, r, o, h = k
    if any(m[0] == o and m[2] == s and m[3] == h for m in found):
        return "reversed"
    if any(m[0] == s and m[2] == o and m[3] == h for m in found):
        return "wrong relation"
    if any(m[:3] == k[:3] for m in found):
        return "wrong holder"
    return "missing"


def _is_domain(source: str, words: list[str]) -> bool:
    text = source.lower()
    return len(text.split()) <= 2 and any(w in text for w in words)


def _score(gm: GoldMessage, x: TurnExtraction | None, align: Aligner, me: str) -> MessageScore:
    s = MessageScore(failed=x is None)
    x = x or TurnExtraction()
    prefer = {e.id for e in gm.events}

    listed = {}
    for e in x.events:
        g = align.event(e.id, e.label, prefer)
        if g is None:
            s.add_extra("event", e.id)
        else:
            listed.setdefault(g, e)
    for e in gm.events:
        s.check("events", e.id in listed, f"missed event: {e.id}")
        if e.date:
            got = listed[e.id].date if e.id in listed else None
            s.check("dates", got == e.date, f"date of {e.id}: {got or 'none'}, not {e.date}")

    named = {}
    for p in x.people:
        g = align.person(p.id, p.name)
        if g is None or g == me:
            s.add_extra("person", p.id)
        else:
            named.setdefault(g, p)
    for p in gm.people:
        role = (named[p.id].role or "") if p.id in named else None
        if role is None:
            s.check("people", False, f"missed person: {p.id}")
        else:
            ok = p.role is None or p.role.lower() in role.lower()
            s.check("people", ok, f"role of {p.id}: {role or 'none'}, not {p.role}")

    found = {align.claim(c, prefer) for c in x.claims}
    wanted = {c.key() for c in gm.claims}
    for k in sorted(wanted, key=_show):
        s.check("claims", k in found, f"missed claim {_show(k)}: {_why(k, found)}")
    for k in sorted(found - wanted, key=_show):
        s.add_extra("claim", _show(k))

    for g in gm.framings:
        sources = [f.source for f in x.framings]
        ok = any(_is_domain(f, g.source) for f in sources)
        s.check("framings", ok, f"framing source: {sources}")
        if g.target:
            targets = [align.event(f.target, prefer=prefer) for f in x.framings if f.target]
            s.check("framings", g.target in targets, f"framing target: not {g.target}")
    if not gm.framings:
        for f in x.framings:
            s.add_extra("framing", f.source)
    return s


@dataclass
class Report:
    messages: list[MessageScore]
    duplicates: dict[str, list[str]]

    def total(self, category: str) -> Tally:
        t = Tally()
        for m in self.messages:
            t.found += m.tallies[category].found
            t.total += m.tallies[category].total
        return t

    def precision(self, category: str) -> float | None:
        """Share of what the extractor produced that the gold has; None if it produced nothing."""
        found = self.total(category).found
        made = found + sum(m.extra.get(SINGULAR[category], 0) for m in self.messages)
        return found / made if made else None

    def lines(self) -> list[str]:
        out = []
        for i, m in enumerate(self.messages, 1):
            parts = [f"{c} {t}" for c, t in m.tallies.items() if t.total]
            flag = "extraction failed; " if m.failed else ""
            out.append(f"message {i}: {flag}" + ", ".join(parts))
            out += [f"  {n}" for n in m.notes]
        totals = [f"{c} {self.total(c)}" for c in CATEGORIES if self.total(c).total]
        out.append("Total: " + ", ".join(totals))
        shares = [(c, self.precision(c)) for c in ("events", "people", "claims")]
        out.append("Precision: " + ", ".join(f"{c} {p:.0%}" for c, p in shares if p is not None))
        extra = defaultdict(int)
        for m in self.messages:
            for kind, n in m.extra.items():
                extra[kind] += n
        extras = [f"{n} {k if n == 1 else PLURAL[k]}" for k, n in extra.items()]
        out.append("Extra: " + (", ".join(extras) or "none"))
        dups = [f"{g} ({', '.join(ids)})" for g, ids in self.duplicates.items()]
        out.append("Same event, several ids: " + ("; ".join(dups) or "none"))
        failed = sum(m.failed for m in self.messages)
        out.append(f"Failed: {failed} of {len(self.messages)} messages")
        return out


def score(gold: Gold, extractions: list[TurnExtraction | None]) -> Report:
    align = Aligner(gold)
    pairs = zip(gold.messages, extractions, strict=True)
    messages = [_score(gm, x, align, gold.speaker) for gm, x in pairs]
    groups = defaultdict(list)
    for model_id, g in align.events.items():
        if g:
            groups[g].append(model_id)
    return Report(messages, {g: ids for g, ids in groups.items() if len(ids) > 1})


def replay(gold: Gold, make_extractor: Callable[[NKGStore], Extractor]) -> Iterator[Outcome]:
    """Extract each message into an empty in-memory graph, in order, as a live chat would."""
    store = NKGStore.in_memory()
    me = store.add_perspective(gold.speaker, gold.speaker_name)
    extractor = make_extractor(store)
    for m in gold.messages:
        u = store.add_utterance(m.text, perspective=me)
        name = gold.speaker_name
        yield extractor.process(m.text, speaker=gold.speaker, speaker_name=name, utterance=u)

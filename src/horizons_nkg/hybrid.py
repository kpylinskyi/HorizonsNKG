"""Combine the model and the rules: events and people from the model, claims from the parser.

``claims`` chooses the claims: ``rules`` (the default, best precision so far) keeps the rules'
claims, ``confirmed`` keeps the model's claims whose sentence has a linking word, ``both`` either.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Literal

from horizons_nkg.extract import ExtractionError, Extractor, LLMExtractor
from horizons_nkg.rules import RuleExtractor, _stems
from horizons_nkg.schemas import Claim, Event, TurnExtraction

Claims = Literal["rules", "confirmed", "both"]
MARKERS = {"because", "since", "so", "therefore", "cause", "make", "keep", "lead", "save"}
MARKERS |= {"then", "after", "before", "when", "thanks", "due", "use", "enable", "help"}
"""Lemmas that state a link between events; a model's claim needs one in its sentence."""


def _words(*texts: str | None) -> set[str]:
    found = {w for t in texts if t for w in re.findall(r"[a-z0-9]+", t.lower())}
    return found - {"my", "the", "a", "an", "of"}


def _match(label: str, pool: dict[str, str]) -> str | None:
    """The pool event whose label shares most of the shorter label's content words."""
    x = _stems(label)
    best, score = None, 0.6
    for pid, other in pool.items():
        y = _stems(other)
        if x and y and (s := len(x & y) / min(len(x), len(y))) >= score:
            best, score = pid, s
    return best


def merge(
    model: TurnExtraction,
    rules: TurnExtraction,
    *,
    claims: Claims,
    confirmed: Callable[[Claim], bool],
    known_events: dict[str, str],
    known_people: dict[str, str],
    speaker: str,
) -> TurnExtraction:
    """The model's events and people, with the chosen claims mapped onto their ids."""
    events = {e.id: e for e in model.events}
    pool = {**known_events, **{e.id: e.label for e in model.events}}
    ids, spare = {}, {}
    for e in rules.events:
        found = e.id if e.id in known_events else _match(e.label, pool)
        if found is None:
            found, spare[e.id] = e.id, e
        elif e.date and not (events.get(found) and events[found].date):
            events[found] = Event(id=found, label=pool[found], date=e.date)
        ids[e.id] = found

    people = {p.id: p for p in model.people}
    names = {**known_people, **{p.id: f"{p.name} {p.role or ''}" for p in model.people}}
    who, unknown = {speaker: speaker}, {}
    for p in rules.people:
        mine = _words(p.id, p.name, p.role)
        found = next((i for i, name in names.items() if mine & _words(i, name)), None)
        if found is None:
            found, unknown[p.id] = p.id, p
        who[p.id] = found

    chosen: dict[tuple, Claim] = {}
    if claims in ("rules", "both"):
        for c in rules.claims:
            s, o, h = ids.get(c.subject, c.subject), ids.get(c.object, c.object), who[c.holder]
            fixed = c.model_copy(update={"subject": s, "object": o, "holder": h})
            chosen.setdefault((s, c.relation, o, h), fixed)
    if claims in ("confirmed", "both"):
        for c in filter(confirmed, model.claims):
            chosen.setdefault((c.subject, c.relation, c.object, c.holder), c)

    used = {i for c in chosen.values() for i in (c.subject, c.object)}
    events |= {i: e for i, e in spare.items() if i in used}
    holders = {c.holder for c in chosen.values()}
    people |= {i: p for i, p in unknown.items() if i in holders}
    framings = [
        f.model_copy(update={"target": ids.get(f.target, f.target)}) for f in rules.framings
    ]
    return TurnExtraction(
        events=list(events.values()),
        people=list(people.values()),
        claims=list(chosen.values()),
        framings=framings,
    )


class HybridExtractor(Extractor):
    """Runs the model and the rules on each message and merges what they found."""

    def __init__(
        self,
        llm: LLMExtractor,
        rules: RuleExtractor,
        *,
        claims: Claims = "rules",
        agent: str | None = None,
    ) -> None:
        super().__init__(llm.store, agent=agent or f"hybrid ({llm.agent} + {rules.agent})")
        self.llm, self.rules, self.claims = llm, rules, claims

    def confirmed(self, text: str) -> Callable[[Claim], bool]:
        """Whether a claim's sentence has a linking word, judged by the parser's lemmas."""
        doc = self.rules.nlp(text)
        found = [(_stems(s.text), {t.lemma_.lower() for t in s} & MARKERS) for s in doc.sents]

        def check(c: Claim) -> bool:
            """Most of the quote's content words in one sentence that has a linking word."""
            quoted = _stems(c.quote)
            need = max(1, (len(quoted) + 1) // 2)
            return any(marks and len(quoted & words) >= need for words, marks in found)

        return check

    def extract(self, text: str, *, speaker: str, speaker_name: str) -> tuple[TurnExtraction, int]:
        """Both extractions merged; the rules alone if the model fails."""
        found, _ = self.rules.extract(text, speaker=speaker, speaker_name=speaker_name)
        try:
            model, attempts = self.llm.extract(text, speaker=speaker, speaker_name=speaker_name)
        except ExtractionError:
            return found, self.llm.retries + 1
        x = merge(
            model,
            found,
            claims=self.claims,
            confirmed=self.confirmed(text),
            known_events=self.store.known_events(),
            known_people=self.store.known_people(),
            speaker=speaker,
        )
        try:
            return self.check(x, speaker=speaker), attempts
        except ValueError as e:
            raise ExtractionError(str(e)) from e

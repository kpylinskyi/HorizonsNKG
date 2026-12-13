"""Extract events, people, claims and framings with a dependency parser and rules, no LLM.

Needs the ``rules`` extra: spaCy and an English model (``uv sync --extra rules``).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from functools import cache

from horizons_nkg.extract import ExtractionError, Extractor
from horizons_nkg.graph import NKGStore, slugify
from horizons_nkg.schemas import Claim, Event, Framing, Person, TurnExtraction

SAY = {"think", "say", "believe", "reckon", "claim", "suggest", "insist", "argue", "tell"}
"""Verbs whose subject holds the view in the clause under them."""
CAUSE = {"keep", "make", "cause", "drive", "push", "give"}
"""Verbs that say their subject brings about something in the object: "X keeps me up"."""
REASON = {"reason", "cause", "culprit", "problem"}
"""Nouns that make a cause of their subject: "X is the real reason"."""
DUMMY = {"feel", "seem", "look", "sound"}
"""Verbs whose "it" points at nothing: "it feels like ..."."""
MORE = {"better", "worse", "more", "less", "longer", "shorter"}
"""Comparatives that present a following event as an outcome: "... and slept better"."""
SOURCES = {
    "fight": "battle", "battle": "battle", "struggle": "battle", "attack": "battle",
    "defeat": "battle", "war": "battle", "drown": "water", "sink": "water",
    "trap": "prison", "stick": "prison", "journey": "journey", "climb": "journey",
}  # fmt: skip
"""Words that borrow from a source domain, by lemma."""
MINOR = {"the", "a", "an", "my", "our", "your", "his", "her", "their", "own", "i", "me", "it"}
MINOR |= {"at", "on", "in", "to", "of", "for", "up", "off", "after", "before"}
MONTHS = "january february march april may june july august september october november december"
_MONTH = {m: i for i, m in enumerate(MONTHS.split(), 1)}


class RulesUnavailable(RuntimeError):
    """spaCy or its English model is not installed."""


def _stem(word: str) -> str:
    w = word.lower()
    for suffix in ("ly", "s", "ing", "ed"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3 and not w.endswith("ss"):
            w = w[: -len(suffix)]
    return w


def _stems(label: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[a-z0-9]+", label.lower()) if w not in MINOR}


def _same(a: str, b: str) -> bool:
    """Whether two event labels name the same thing: most content words shared."""
    x, y = _stems(a), _stems(b)
    return bool(x and y) and len(x & y) / len(x | y) >= 0.5


def _date(text: str) -> str | None:
    """``"October 2026"`` -> ``"2026-10"``; dates without a year give nothing."""
    words = text.lower().replace(",", " ").split()
    year = next((w for w in words if re.fullmatch(r"\d{4}", w)), None)
    month = next((_MONTH[w] for w in words if w in _MONTH), None)
    day = next((w for w in words if re.fullmatch(r"\d{1,2}", w)), None)
    if year is None:
        return None
    if month is None:
        return year
    return f"{year}-{month:02d}" + (f"-{int(day):02d}" if day else "")


class RuleExtractor(Extractor):
    """Reads a message with spaCy's parser and turns known patterns into structure."""

    def __init__(
        self,
        store: NKGStore,
        *,
        model: str = "en_core_web_trf",
        corrector: Callable[[str], str] | None = None,
        agent: str | None = None,
    ) -> None:
        self.nlp = _load(model)
        self.corrector = corrector
        super().__init__(store, agent=agent or f"rules ({model})")

    def extract(self, text: str, *, speaker: str, speaker_name: str) -> tuple[TurnExtraction, int]:
        """Parse ``text``, after the corrector's typo fixes if there is one."""
        if self.corrector is not None:
            text = self.corrector(text)
        x = _Reader(self.store, speaker).read(self.nlp(text))
        try:
            return self.check(x, speaker=speaker), 1
        except ValueError as e:
            raise ExtractionError(str(e)) from e


@cache
def _load(model: str):
    """Load a spaCy model once per process; loading a transformer takes seconds."""
    try:
        import spacy
    except ImportError as e:
        raise RulesUnavailable("the rules method needs spaCy: uv sync --extra rules") from e
    try:
        return spacy.load(model)
    except OSError as e:
        raise RulesUnavailable(f"spaCy model {model!r} is not installed") from e


class _Reader:
    """One message: walks each sentence's parse and collects what the rules find."""

    def __init__(self, store: NKGStore, speaker: str) -> None:
        self.speaker = speaker
        self.known_events = store.known_events()
        self.known_people = store.known_people()
        self.known_claims = store.known_claims()
        self.events: dict[str, Event] = {}
        self.people: dict[str, Person] = {}
        self.claims: dict[tuple, Claim] = {}
        self.framings: list[Framing] = []
        effects = Counter(o for _, _, o, _ in self.known_claims)
        self.topic = effects.most_common(1)[0][0] if effects else None
        self.quote = ""

    def read(self, doc) -> TurnExtraction:
        for i, sent in enumerate(doc.sents):
            self.quote = sent.text.strip()
            self.clause(sent.root, self.speaker, first=i == 0)
        return TurnExtraction(
            events=list(self.events.values()),
            people=list(self.people.values()),
            claims=list(self.claims.values()),
            framings=self.framings,
        )

    def event(self, label: str, date: str | None = None) -> str:
        """The id of the event ``label`` names: a known or earlier one if similar, else new."""
        label = label.lower().strip()
        pool = {**self.known_events, **{e.id: e.label for e in self.events.values()}}
        found = next((i for i, known in pool.items() if _same(label, known)), None)
        if found is None:
            words = [w for w in re.findall(r"[a-z0-9]+", label) if w not in MINOR]
            found = slugify(" ".join(words[:4]) or label)
        if found not in self.events or (date and not self.events[found].date):
            self.events[found] = Event(id=found, label=pool.get(found, label), date=date)
        return found

    def claim(self, s: str | None, relation: str, o: str | None, holder: str) -> None:
        if s and o and s != o:
            c = Claim(subject=s, relation=relation, object=o, holder=holder, quote=self.quote)
            self.claims.setdefault((s, relation, o, holder), c)

    def person(self, token) -> str:
        """The id of who ``token`` refers to; new people are listed with name and role."""
        if token.lower_ in {"i", "me", "we", "us"}:
            return self.speaker
        names = [t for t in [token, *token.children] if t.ent_type_ == "PERSON"]
        head = names[0] if names else token
        pid = slugify(head.text if names else head.lemma_)
        if pid in self.known_people or pid in self.people:
            return pid
        roles = [t for t in token.children if t.dep_ == "appos" and t.ent_type_ != "PERSON"]
        role = _phrase(roles[0]) if roles else (None if names else token.lemma_)
        poss = " ".join(t.text for t in token.children if t.dep_ == "poss")
        name = head.text if names else f"{poss} {token.text}".strip().lower()
        self.people[pid] = Person(id=pid, name=name, role=role)
        return pid

    def clause(self, verb, holder: str, *, first: bool = False) -> str | None:
        """Read the clause headed by ``verb``; returns the id of the event it is about."""
        subject = _subject(verb)
        lemma = verb.lemma_.lower()
        found = None
        if lemma in SAY and subject is not None:
            holder = self.person(subject)
        elif self.agrees(verb, subject) or self.cause_of_topic(verb, subject, holder):
            pass
        elif lemma in CAUSE and subject is not None and _object_is_person(verb):
            cause = self.event(_phrase(subject))
            found = self.event(_phrase(verb, skip_verb=True))
            self.claim(cause, "causes", found, holder)
        elif lemma in SOURCES:
            source, words = SOURCES[lemma], _phrase(verb)
            f = Framing(id=f"{source}-{lemma}", source=source, target=self.topic, expression=words)
            self.framings.append(f)
        elif subject is not None and subject.lower_ == "it":
            if lemma not in DUMMY and self.topic:
                found = self.event(self.known_events.get(self.topic, self.topic), _date_of(verb))
        elif subject is not None and subject.lower_ in {"i", "we"}:
            found = self.event(_phrase(verb), _date_of(verb))
            if first and verb.dep_ == "ROOT":
                self.topic = found
        clauses = [t for t in verb.children if t.dep_ in ("advcl", "conj", "ccomp")]
        for child in clauses + _when_clauses(verb):
            self.link(found, child, self.clause(child, holder), holder)
        return found

    def link(self, head: str | None, child, other: str | None, holder: str) -> None:
        """Relate the events of a clause and of a clause attached to it, by its marker."""
        marks = _words(child, ("mark", "advmod"))
        if marks & {"since", "when", "after"}:
            self.claim(other, "before", head, holder)
        elif marks & {"because", "as"}:
            self.claim(other, "causes", head, holder)
        elif "then" in marks:
            self.claim(head, "before", other, holder)
        elif "so" in marks or (child.dep_ == "conj" and marks & MORE):
            self.claim(head, "causes", other, holder)

    def agrees(self, verb, subject) -> bool:
        """Agreement, "X is right" or "X has a point": the speaker takes over X's claims."""
        words = _words(verb, ("acomp", "dobj", "attr"))
        if subject is None or not words & {"right", "correct", "point"}:
            return False
        other = self.person(subject)
        held = [c for c in self.known_claims if c[3] == other]
        held += [(c.subject, c.relation, c.object, c.holder) for c in self.claims.values()]
        for s, r, o, h in held:
            if h == other:
                self.claim(s, r, o, self.speaker)
        return True

    def cause_of_topic(self, verb, subject, holder: str) -> bool:
        """A cause of the topic: "it's the deadlines", "caffeine is the real reason"."""
        attrs = [t for t in verb.children if t.dep_ == "attr"]
        if verb.lemma_ != "be" or not attrs or subject is None:
            return False
        if subject.lower_ == "it":
            cause = attrs[0]
        elif attrs[0].lemma_.lower() in REASON:
            cause = subject
        else:
            return False
        self.claim(self.event(_phrase(cause)), "causes", self.topic, holder)
        return True


def _subject(verb):
    """The verb's subject; a verb joined by "and" shares the subject of the first."""
    found = next((t for t in verb.children if t.dep_ in ("nsubj", "nsubjpass")), None)
    if found is None and verb.dep_ == "conj":
        return _subject(verb.head)
    return found


def _when_clauses(verb) -> list:
    """A "when" clause the parser hangs on a date: "it started in October, when I ..."."""
    found = [t for t in verb.subtree if t.dep_ == "relcl" and t.head.ent_type_ == "DATE"]
    return [t for t in found if verb in list(t.ancestors)[:4] and "when" in _words(t)]


def _words(token, deps: tuple[str, ...] = ()) -> set[str]:
    """The lowercased words directly under ``token``, optionally only with these relations."""
    return {t.lower_ for t in token.children if not deps or t.dep_ in deps}


def _object_is_person(verb) -> bool:
    return any(t.dep_ == "dobj" and t.pos_ == "PRON" for t in verb.children)


SKIP = {"nsubj", "nsubjpass", "mark", "advcl", "ccomp", "conj", "cc", "punct", "aux", "auxpass"}
SKIP |= {"det", "poss", "appos"}
FILLER = {"then", "so", "maybe", "when", "also", "just", "still", "really"}


def _phrase(token, *, skip_verb: bool = False) -> str:
    """The words of ``token``'s phrase, without clauses, subjects, fillers and dates."""
    dropped = set()
    for child in token.children:
        dated = any(t.ent_type_ == "DATE" for t in child.subtree)
        if child.dep_ in SKIP or child.lower_ in FILLER or (dated and child.dep_ != "pobj"):
            dropped |= {t.i for t in child.subtree}
        elif child.dep_ == "dobj" and child.pos_ == "PRON" and skip_verb:
            dropped.add(child.i)
    words = [t for t in token.subtree if t.i not in dropped and t.dep_ not in ("det", "poss")]
    if skip_verb:
        words = [t for t in words if t.i != token.i]
    return " ".join(t.text for t in words if not t.is_punct).lower()


def _date_of(verb) -> str | None:
    """The first full date (with a year) attached to ``verb``."""
    near = {verb.i, *(t.i for t in verb.children)}
    dates = [_date(e.text) for e in verb.doc.ents if e.label_ == "DATE" and e.root.head.i in near]
    return next((d for d in dates if d), None)

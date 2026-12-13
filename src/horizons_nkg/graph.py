"""The Narrative Knowledge Graph, stored with pyoxigraph.

One named graph per layer (``GRAPHS``) and per narrative version. Claims are
unasserted: ``?claim rdf:reifies <<( s p o )>> ; nkg:fromPerspective ?p``.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from importlib.resources import files
from pathlib import Path

import pyoxigraph as ox

NKG = "https://w3id.org/horizons-nkg/nkg#"
DATA = "urn:horizons:"
PREFIXES = {
    "nkg": NKG,
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "prov": "http://www.w3.org/ns/prov#",
    "sem": "http://semanticweb.cs.vu.nl/2009/11/sem/",
    "faro": "http://purl.org/faro/",
    "skos": "http://www.w3.org/2004/02/skos/core#",
}


class Namespace:
    """``faro.causes`` -> ``NamedNode("http://purl.org/faro/causes")``."""

    def __init__(self, base: str) -> None:
        self.base = base

    def __getattr__(self, name: str) -> ox.NamedNode:
        return ox.NamedNode(self.base + name)


nkg, rdf, rdfs, xsd, prov, sem, faro, skos = (
    Namespace(PREFIXES[p]) for p in ("nkg", "rdf", "rdfs", "xsd", "prov", "sem", "faro", "skos")
)


def slugify(text: str) -> str:
    """``"Night shifts!"`` -> ``"night-shifts"``."""
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if not slug:
        raise ValueError(f"Cannot make an identifier from {text!r}")
    return slug


def node(kind: str, *names: str) -> ox.NamedNode:
    """``node("event", "Night shifts")`` -> ``<urn:horizons:event:night-shifts>``."""
    return ox.NamedNode(DATA + ":".join([kind, *(slugify(n) for n in names)]))


GRAPHS = {
    name: node("graph", name)
    for name in (
        "vocabulary",
        "conversation",
        "perspectives",
        "events",
        "claims",
        "frames",
        "provenance",
        "domain",
    )
}
QUERIES = files("horizons_nkg") / "queries"
VOCABULARY = files("horizons_nkg") / "ontology" / "nkg.ttl"

# Each check returns the nodes that break one rule of the data model.
CHECKS = {
    "claim without a perspective": """
        SELECT DISTINCT ?node WHERE { GRAPH <urn:horizons:graph:claims> {
          ?node rdf:reifies ?t FILTER NOT EXISTS { ?node nkg:fromPerspective ?p } } }""",
    "claim that does not reify a triple": """
        SELECT DISTINCT ?node WHERE { GRAPH <urn:horizons:graph:claims> {
          ?node rdf:reifies ?t FILTER (!isTRIPLE(?t)) } }""",
    "perspective without a holder": """
        SELECT DISTINCT ?node WHERE { GRAPH <urn:horizons:graph:perspectives> {
          ?node a nkg:Perspective FILTER NOT EXISTS { ?node nkg:holder ?h } } }""",
    "narrative without episodes": """
        SELECT DISTINCT ?node WHERE { GRAPH ?node {
          ?node a nkg:Narrative FILTER NOT EXISTS { ?node nkg:episode ?e } } }""",
    "utterance without order, speaker or text": """
        SELECT DISTINCT ?node WHERE { GRAPH <urn:horizons:graph:conversation> {
          ?node a nkg:Utterance
          FILTER NOT EXISTS { ?node nkg:order ?o ; nkg:fromPerspective ?p ; prov:value ?t } } }""",
    "episode without order or gloss": """
        SELECT DISTINCT ?node WHERE { GRAPH ?g { ?n nkg:episode ?node
          FILTER NOT EXISTS { ?node nkg:order ?o ; nkg:gloss ?w } } }""",
}


class GraphError(Exception):
    """The graph store could not be opened or read."""


@dataclass(frozen=True)
class Episode:
    gloss: str
    event: ox.NamedNode | None = None


def _value(term: ox.NamedNode | ox.BlankNode | ox.Literal | ox.Triple | None):
    """Turn a query result term into a plain Python value."""
    if term is None:
        return None
    if isinstance(term, ox.Literal):
        if term.datatype == xsd.integer:
            return int(term.value)
        return term.value
    if isinstance(term, ox.Triple):
        return f"<< {_value(term.subject)} {_value(term.predicate)} {_value(term.object)} >>"
    return term.value


def _local(iri: str) -> str:
    """The last part of an IRI: ``"urn:horizons:event:night-shifts"`` -> ``"night-shifts"``."""
    return re.split(r"[:/#]", iri)[-1]


def _date(when: date | str) -> ox.Literal:
    """A date, or a year or year-month string, as the matching XSD literal."""
    text = when.isoformat() if isinstance(when, date) else when
    datatype = {4: xsd.gYear, 7: xsd.gYearMonth}.get(len(text), xsd.date)
    return ox.Literal(text, datatype=datatype)


def _timestamp(at: datetime | None) -> ox.Literal:
    """``at`` (default: now, UTC) as an ``xsd:dateTime`` literal."""
    return ox.Literal((at or datetime.now(UTC)).isoformat(), datatype=xsd.dateTime)


class NKGStore:
    """Read and write the NKG. Use ``NKGStore.open(path)`` or ``NKGStore.in_memory()``."""

    def __init__(self, store: ox.Store) -> None:
        self._store = store
        self.load_vocabulary()

    @classmethod
    def open(cls, path: Path, *, create: bool = True) -> NKGStore:
        """Open the store at ``path``; with ``create=False``, refuse one that does not exist."""
        if not create and not (path.is_dir() and any(path.iterdir())):
            raise GraphError(
                f"No graph at {path}. Check the graph name and [store] path, "
                "or create it with `horizons graph load FILE`."
            )
        path.mkdir(parents=True, exist_ok=True)
        try:
            return cls(ox.Store(str(path)))
        except OSError as e:
            raise GraphError(
                f"Cannot open the graph at {path}. Is another horizons command using it? ({e})"
            ) from e

    @classmethod
    def in_memory(cls) -> NKGStore:
        return cls(ox.Store())

    def __len__(self) -> int:
        return len(self._store)

    def flush(self) -> None:
        self._store.flush()

    def query(self, sparql: str, **bindings: ox.NamedNode | ox.Literal) -> list[dict]:
        """Run a SELECT query; keyword arguments bind variables (they must be selected)."""
        solutions = self._store.query(
            sparql,
            prefixes=PREFIXES,
            substitutions={ox.Variable(k): v for k, v in bindings.items()},
        )
        names = [v.value for v in solutions.variables]
        return [{n: _value(row[n]) for n in names} for row in solutions]

    def run(self, name: str, **bindings: ox.NamedNode | ox.Literal) -> list[dict]:
        """Run one of the bundled queries, e.g. ``run("claims")``."""
        sparql = (QUERIES / f"{name}.rq").read_text(encoding="utf-8")
        return self.query(sparql, **bindings)

    def ask(self, sparql: str) -> bool:
        return bool(self._store.query(sparql, prefixes=PREFIXES))

    def check(self) -> list[str]:
        """Problems with the data model, as readable lines; empty if none."""
        return [
            f"{rule}: {row['node']}"
            for rule, sparql in CHECKS.items()
            for row in self.query(sparql)
        ]

    def stats(self) -> dict[str, int]:
        """Number of triples in each named graph."""
        counts = self.query(
            "SELECT ?g (COUNT(*) AS ?n) WHERE { GRAPH ?g { ?s ?p ?o } } GROUP BY ?g ORDER BY ?g"
        )
        return {row["g"]: row["n"] for row in counts}

    def known_events(self) -> dict[str, str]:
        """Event ids and labels, for reuse by extraction."""
        rows = self.query(
            "SELECT ?e ?label WHERE { GRAPH <urn:horizons:graph:events> "
            "{ ?e a sem:Event ; rdfs:label ?label } }"
        )
        return {_local(r["e"]): r["label"] for r in rows}

    def known_people(self) -> dict[str, str]:
        """Holder ids and names of all perspectives, for reuse by extraction."""
        rows = self.query(
            "SELECT ?a ?name WHERE { GRAPH <urn:horizons:graph:perspectives> "
            "{ ?p nkg:holder ?a . ?a rdfs:label ?name } }"
        )
        return {_local(r["a"]): r["name"] for r in rows}

    def known_claims(self) -> list[tuple[str, ...]]:
        """Claims as (subject, relation, object, holder) ids, for reuse by extraction."""
        rows = self.query(
            "SELECT ?s ?p ?o ?a WHERE { GRAPH <urn:horizons:graph:claims> "
            "{ ?c rdf:reifies <<( ?s ?p ?o )>> ; nkg:fromPerspective ?v } "
            "GRAPH <urn:horizons:graph:perspectives> { ?v nkg:holder ?a } } ORDER BY ?a ?s ?o"
        )
        return [tuple(_local(r[k]) for k in "spoa") for r in rows]

    def unextracted(self, *, include_extracted: bool = False) -> list[dict]:
        """Utterances, other than the assistant's, that no extraction has used yet.

        With ``include_extracted``, all of them.
        """
        used = {
            r["u"]
            for r in self.query(
                "SELECT ?u WHERE { GRAPH <urn:horizons:graph:provenance> { ?x prov:used ?u } }"
            )
        }
        assistant = node("perspective", "assistant").value
        return [
            u
            for u in self.run("conversation")
            if u["perspective"] != assistant and (include_extracted or u["utterance"] not in used)
        ]

    def record_extraction(
        self, utterance: ox.NamedNode, *, model: str, at: datetime | None = None
    ) -> ox.NamedNode:
        """Note that ``model`` extracted ``utterance``, so it is not extracted again."""
        activity = ox.NamedNode(utterance.value.replace(":utterance:", ":extraction:"))
        agent = node("model", model)
        self._add(
            GRAPHS["provenance"],
            [
                (activity, rdf.type, prov.Activity),
                (activity, prov.used, utterance),
                (activity, prov.wasAssociatedWith, agent),
                (activity, prov.endedAtTime, _timestamp(at)),
                (agent, rdf.type, prov.SoftwareAgent),
                (agent, rdfs.label, ox.Literal(model)),
            ],
        )
        return activity

    def holder_label(self, holder: str) -> str | None:
        """The stored name of ``holder``, if any."""
        rows = self.query(
            "SELECT ?a ?label WHERE "
            "{ GRAPH <urn:horizons:graph:perspectives> { ?a rdfs:label ?label } }",
            a=node("agent", holder),
        )
        return rows[0]["label"] if rows else None

    def narrative_versions(self, holder: str) -> list[ox.NamedNode]:
        """Named graphs of one holder's narrative, oldest first."""
        prefix = node("story", holder).value + ":v"
        versions = [g for g in self._store.named_graphs() if g.value.startswith(prefix)]
        return sorted(versions, key=lambda g: int(g.value.removeprefix(prefix)))

    def conversation(self, limit: int | None = None) -> list[dict]:
        """The conversation in order, or only its last ``limit`` utterances."""
        utterances = self.run("conversation")
        return utterances[-limit:] if limit else utterances

    def add_perspective(
        self,
        holder: str,
        label: str,
        *,
        community: ox.NamedNode | None = None,
        tradition: str | None = None,
    ) -> ox.NamedNode:
        """Add a perspective and its holder (a short id such as "user").

        Adding it again replaces the label and tradition; communities accumulate.
        """
        agent, perspective = node("agent", holder), node("perspective", holder)
        g = GRAPHS["perspectives"]
        self._add(
            g,
            [
                (agent, rdf.type, prov.Agent),
                (perspective, rdf.type, nkg.Perspective),
                (perspective, nkg.holder, agent),
            ],
        )
        self._set(g, agent, rdfs.label, ox.Literal(label))
        if community is not None:
            self._add(g, [(perspective, nkg.community, community)])
        if tradition is not None:
            self._set(g, perspective, nkg.epistemicTradition, ox.Literal(tradition))
        return perspective

    def add_utterance(
        self, text: str, *, perspective: ox.NamedNode, at: datetime | None = None
    ) -> ox.NamedNode:
        """Append one message to the conversation."""
        last = self.query(
            "SELECT (MAX(?o) AS ?n) WHERE { GRAPH <urn:horizons:graph:conversation> "
            "{ ?u nkg:order ?o } }"
        )[0]["n"]
        order = (last or 0) + 1
        utterance = node("utterance", str(order))
        self._add(
            GRAPHS["conversation"],
            [
                (utterance, rdf.type, nkg.Utterance),
                (utterance, nkg.order, ox.Literal(str(order), datatype=xsd.integer)),
                (utterance, nkg.fromPerspective, perspective),
                (utterance, prov.value, ox.Literal(text)),
                (utterance, prov.generatedAtTime, _timestamp(at)),
            ],
        )
        return utterance

    def add_community(self, name: str) -> ox.NamedNode:
        """A group or field such as "neurology", usable as ``community`` of a perspective."""
        community = node("community", name)
        self._set(GRAPHS["perspectives"], community, rdfs.label, ox.Literal(name))
        return community

    def add_event(
        self, event_id: str, label: str, *, when: date | str | None = None
    ) -> ox.NamedNode:
        """Add an event; ``when`` is a date or "YYYY", "YYYY-MM", "YYYY-MM-DD"."""
        event = node("event", event_id)
        g = GRAPHS["events"]
        self._add(g, [(event, rdf.type, sem.Event)])
        self._set(g, event, rdfs.label, ox.Literal(label))
        if when is not None:
            self._set(g, event, sem.hasBeginTimeStamp, _date(when))
        return event

    def add_claim(
        self,
        subject: ox.NamedNode,
        predicate: ox.NamedNode,
        obj: ox.NamedNode | ox.Literal,
        *,
        perspective: ox.NamedNode,
        evidence: str | None = None,
        reported_by: ox.NamedNode | None = None,
        source: ox.NamedNode | None = None,
        at: datetime | None = None,
    ) -> ox.NamedNode:
        """Record that ``perspective`` holds the statement, without asserting it.

        Repeating a claim keeps its first timestamp and adds the new wording as evidence.
        """
        statement = ox.Triple(subject, predicate, obj)
        digest = hashlib.sha1(f"{statement}|{perspective}".encode()).hexdigest()[:12]
        claim = ox.NamedNode(f"{DATA}claim:{digest}")
        if not self._has(claim, rdf.reifies, GRAPHS["claims"]):
            self._add(
                GRAPHS["claims"],
                [
                    (claim, rdf.reifies, statement),
                    (claim, nkg.fromPerspective, perspective),
                    (claim, prov.generatedAtTime, _timestamp(at)),
                ],
            )
        extra = [(claim, nkg.evidentialBasis, ox.Literal(evidence))] if evidence else []
        if reported_by is not None:
            extra.append((claim, nkg.reportedBy, reported_by))
        if source is not None:
            extra.append((claim, prov.wasDerivedFrom, source))
        self._add(GRAPHS["claims"], extra)
        return claim

    def add_framing(
        self,
        framing_id: str,
        *,
        perspective: ox.NamedNode,
        source: str,
        target: ox.NamedNode | None = None,
        entails: Iterable[str] = (),
        evidence: str | None = None,
        active: bool = True,
    ) -> ox.NamedNode:
        """Add a framing; if ``active``, it becomes the perspective's active frame."""
        framing = node("framing", framing_id)
        g = GRAPHS["frames"]
        self._add(
            g,
            [
                (framing, rdf.type, nkg.MetaphoricalFraming),
                (framing, nkg.fromPerspective, perspective),
                (framing, nkg.source, ox.Literal(source)),
            ],
        )
        if target is not None:
            self._add(g, [(framing, nkg.target, target)])
        self._add(g, [(framing, nkg.entails, ox.Literal(e)) for e in entails])
        if evidence:
            self._add(g, [(framing, nkg.evidentialBasis, ox.Literal(evidence))])
        if active:
            self._set(GRAPHS["perspectives"], perspective, nkg.activeFrame, framing)
        return framing

    def add_narrative(
        self,
        holder: str,
        episodes: Iterable[Episode],
        *,
        perspective: ox.NamedNode,
        at: datetime | None = None,
    ) -> ox.NamedNode:
        """Store a new version of ``holder``'s narrative as its own named graph."""
        previous = self.narrative_versions(holder)
        last = int(previous[-1].value.rsplit(":v", 1)[1]) if previous else 0
        narrative = node("story", holder, f"v{last + 1}")
        quads = [
            (narrative, rdf.type, nkg.Narrative),
            (narrative, nkg.fromPerspective, perspective),
        ]
        for i, episode in enumerate(episodes, start=1):
            e = ox.NamedNode(f"{narrative.value}:e{i}")
            quads += [
                (narrative, nkg.episode, e),
                (e, rdf.type, nkg.Episode),
                (e, nkg.order, ox.Literal(str(i), datatype=xsd.integer)),
                (e, nkg.gloss, ox.Literal(episode.gloss)),
            ]
            if episode.event is not None:
                quads.append((e, nkg.recounts, episode.event))
        self._add(narrative, quads)

        provenance = [(narrative, prov.generatedAtTime, _timestamp(at))]
        if previous:
            provenance.append((narrative, prov.wasRevisionOf, previous[-1]))
        self._add(GRAPHS["provenance"], provenance)
        return narrative

    def link_lay_term(self, term: str, concept: ox.NamedNode) -> ox.NamedNode:
        """Link a lay expression to a domain concept (``skos:relatedMatch``, not equivalence)."""
        node_ = node("term", term)
        self._add(
            GRAPHS["domain"],
            [
                (node_, rdfs.label, ox.Literal(term)),
                (node_, skos.relatedMatch, concept),
            ],
        )
        return node_

    def load_vocabulary(self) -> None:
        self._store.clear_graph(GRAPHS["vocabulary"])
        self._store.load(
            VOCABULARY.read_bytes(), format=ox.RdfFormat.TURTLE, to_graph=GRAPHS["vocabulary"]
        )

    def load_trig(self, data: bytes) -> None:
        try:
            self._store.load(data, format=ox.RdfFormat.TRIG)
        except SyntaxError as e:
            raise GraphError(f"Not valid TriG: {e}") from e

    def export_trig(self, *, include_vocabulary: bool = False) -> bytes:
        """The graph as TriG, sorted for stable output."""
        quads = [
            q for q in self._store if include_vocabulary or q.graph_name != GRAPHS["vocabulary"]
        ]
        quads.sort(
            key=lambda q: (str(q.graph_name), str(q.subject), str(q.predicate), str(q.object))
        )
        return ox.serialize(quads, format=ox.RdfFormat.TRIG, prefixes=PREFIXES)

    def _has(self, subject: ox.NamedNode, predicate: ox.NamedNode, graph: ox.NamedNode) -> bool:
        return any(self._store.quads_for_pattern(subject, predicate, None, graph))

    def _set(self, graph: ox.NamedNode, subject, predicate, obj) -> None:
        """Replace every value of ``predicate`` on ``subject`` with ``obj``."""
        for old in list(self._store.quads_for_pattern(subject, predicate, None, graph)):
            self._store.remove(old)
        self._add(graph, [(subject, predicate, obj)])

    def _add(self, graph: ox.NamedNode, triples: Iterable[tuple]) -> None:
        self._store.extend(ox.Quad(s, p, o, graph) for s, p, o in triples)

"""What the model returns when it extracts structure from one message."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from horizons_nkg.config import ASSISTANT, ID_PATTERN
from horizons_nkg.graph import slugify


def _tidy(value: Any) -> Any:
    """Models write ids loosely: "Switch off" becomes "switch-off"."""
    return slugify(value) if isinstance(value, str) else value


Id = Annotated[
    str,
    BeforeValidator(_tidy),
    Field(pattern=ID_PATTERN, description="Short id: lowercase, digits, hyphens."),
]


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: Id
    label: str = Field(description="A few words naming the event or state.")
    date: str | None = Field(
        default=None,
        pattern=r"^\d{4}(-\d{2}(-\d{2})?)?$",
        description="YYYY, YYYY-MM or YYYY-MM-DD, only if the message gives it.",
    )


class Person(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: Id
    name: str = Field(description='How the speaker refers to them, e.g. "my supervisor".')
    role: str | None = Field(
        default=None, description='Their role or field, e.g. "supervisor", "neurologist".'
    )


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: Id = Field(description="Id of the cause, or the earlier event.")
    relation: Literal["causes", "enables", "prevents", "before"]
    object: Id = Field(description="Id of the effect, or the later event.")
    holder: Id = Field(description="Id of who holds this view: the speaker or a person.")
    quote: str = Field(description="The words of the message this claim comes from.")


class Framing(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: Id
    source: str = Field(description='The domain the metaphor borrows from, e.g. "battle".')
    target: Id | None = Field(default=None, description="Id of the event it is about.")
    expression: str = Field(description="The words that use the metaphor.")
    entails: list[str] = Field(default_factory=list, description="What the metaphor implies.")


class TurnExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    events: list[Event] = Field(default_factory=list)
    people: list[Person] = Field(default_factory=list, description="People the speaker quotes.")
    claims: list[Claim] = Field(default_factory=list)
    framings: list[Framing] = Field(default_factory=list)

    def add_missing_events(self, known: set[str]) -> list[str]:
        """Add events that claims or framings name but the model did not list."""
        listed = known | {e.id for e in self.events}
        named = [i for c in self.claims for i in (c.subject, c.object)]
        named += [f.target for f in self.framings if f.target]
        missing = list(dict.fromkeys(i for i in named if i not in listed))
        self.events += [Event(id=i, label=i.replace("-", " ")) for i in missing]
        return missing

    def problems(self, *, speaker: str, events: set[str], people: set[str]) -> list[str]:
        """References to ids that are neither in this extraction nor already known."""
        event_ids = events | {e.id for e in self.events}
        holder_ids = people | {p.id for p in self.people} | {speaker}
        found = [f"person id {p.id!r} is reserved" for p in self.people if p.id == ASSISTANT]
        for c in self.claims:
            found += [
                f"claim refers to unknown event {i!r}"
                for i in (c.subject, c.object)
                if i not in event_ids
            ]
            if c.holder == ASSISTANT:
                found.append("a claim in a person's message cannot be held by the assistant")
            elif c.holder not in holder_ids:
                found.append(f"claim holder {c.holder!r} is neither the speaker nor a person")
        for f in self.framings:
            if f.target is not None and f.target not in event_ids:
                found.append(f"framing {f.id!r} refers to unknown event {f.target!r}")
        return found


def json_schema() -> dict[str, Any]:
    """The JSON schema of :class:`TurnExtraction`, with ``$ref`` links inlined."""
    schema = TurnExtraction.model_json_schema()
    definitions = schema.pop("$defs", {})

    def inline(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return inline(definitions[node["$ref"].rsplit("/", 1)[1]])
            return {k: inline(v) for k, v in node.items()}
        if isinstance(node, list):
            return [inline(v) for v in node]
        return node

    return inline(schema)

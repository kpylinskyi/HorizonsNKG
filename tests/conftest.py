"""Shared fixtures. Tests never talk to a real model server."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx2
import pyoxigraph as ox
import pytest
from openai import OpenAI

from horizons_nkg import cli
from horizons_nkg.graph import Episode, NKGStore, faro
from horizons_nkg.llm import LLMClient


class FakeServer:
    """A stand-in for Ollama's OpenAI-compatible API, served in memory."""

    def __init__(self) -> None:
        self.models = ["qwen3:8b"]
        self.reply = "ready"
        self.extractions: list[str] = []
        """Replies to extraction requests, used in order; then an empty extraction."""
        self.down = False
        self.requests: list[httpx2.Request] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if self.down:
            raise httpx2.ConnectError("connection refused", request=request)
        if request.url.path.endswith("/models"):
            data = [
                {"id": m, "object": "model", "created": 0, "owned_by": "local"} for m in self.models
            ]
            return httpx2.Response(200, json={"object": "list", "data": data})
        if request.url.path.endswith("/chat/completions"):
            body = json.loads(request.content)
            model = body["model"]
            if model not in self.models:
                return httpx2.Response(
                    404, json={"error": {"message": f"model '{model}' not found"}}
                )
            if "response_format" in body:
                content = self.extractions.pop(0) if self.extractions else "{}"
            else:
                content = self.reply
            message = {"role": "assistant", "content": content}
            return httpx2.Response(
                200,
                json={
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 0,
                    "model": model,
                    "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                },
            )
        return httpx2.Response(404, json={"error": {"message": "unknown path"}})

    def client(self) -> OpenAI:
        transport = httpx2.MockTransport(self.handle)
        return OpenAI(
            base_url="http://fake-server/v1",
            api_key="test",
            max_retries=0,
            http_client=httpx2.Client(transport=transport),
        )


@pytest.fixture
def fake_server() -> FakeServer:
    return FakeServer()


@pytest.fixture
def use_fake_server(fake_server, monkeypatch):
    """Make the CLI talk to the in-memory server instead of a real one."""
    monkeypatch.setattr(cli, "LLMClient", lambda s: LLMClient(s, client=fake_server.client()))
    return fake_server


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Run each test in an empty folder with no HORIZONS_* variables set."""
    for var in ("HORIZONS_CONFIG", "HORIZONS_BASE_URL", "HORIZONS_MODEL", "HORIZONS_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


T0 = datetime(2026, 11, 20, 10, 0, tzinfo=UTC)
FIXTURE = Path(__file__).parent / "fixtures" / "small_graph.trig"


def build_example(store: NKGStore) -> NKGStore:
    """An invented story: no real people, no SNOMED CT codes."""
    user = store.add_perspective("user", "Ola", tradition="lived experience")
    doctor = store.add_perspective("doctor", "Ola's doctor", tradition="clinical practice")
    assistant = store.add_perspective("assistant", "Horizons")

    store.add_utterance("The night shifts wore me out.", perspective=user, at=T0)
    store.add_utterance(
        "That sounds exhausting. When did the night shifts start?", perspective=assistant, at=T0
    )

    new_job = store.add_event("new-job", "Started a new job", when=date(2026, 9, 1))
    shifts = store.add_event("night-shifts", "Night shifts", when=date(2026, 10, 1))
    sleep = store.add_event("poor-sleep", "Poor sleep")
    tired = store.add_event("exhaustion", "Exhaustion", when=date(2026, 11, 10))

    store.add_claim(
        shifts,
        faro.causes,
        tired,
        perspective=user,
        evidence="The night shifts wore me out.",
        at=T0,
    )
    store.add_claim(
        sleep,
        faro.causes,
        tired,
        perspective=doctor,
        evidence="My doctor says it is just poor sleep.",
        at=T0,
    )
    store.add_claim(
        shifts,
        faro.enables,
        sleep,
        perspective=assistant,
        evidence="Night shifts can disturb sleep.",
        at=T0,
    )

    store.add_framing(
        "battle",
        perspective=user,
        source="battle",
        target=tired,
        entails=["rest is giving up"],
        evidence="I have to fight through it.",
    )
    store.add_framing(
        "empty-tank",
        perspective=user,
        source="fuel",
        target=tired,
        entails=["rest refills energy"],
        evidence="I am running on empty.",
    )

    store.add_narrative(
        "user",
        [
            Episode("I started a new job and was fine.", new_job),
            Episode("Then the exhaustion came.", tired),
        ],
        perspective=user,
        at=T0,
    )
    store.add_narrative(
        "user",
        [
            Episode("I started a new job.", new_job),
            Episode("The night shifts began.", shifts),
            Episode("I ran out of energy.", tired),
        ],
        perspective=user,
        at=T0 + timedelta(days=7),
    )

    store.link_lay_term("running on empty", ox.NamedNode("http://example.org/concept/fatigue"))
    return store


@pytest.fixture
def example() -> NKGStore:
    """The example built through the API."""
    return build_example(NKGStore.in_memory())


@pytest.fixture
def from_file() -> NKGStore:
    """The same example, loaded from tests/fixtures/small_graph.trig."""
    store = NKGStore.in_memory()
    store.load_trig(FIXTURE.read_bytes())
    return store

"""Shared fixtures. Tests never talk to a real model server."""

from __future__ import annotations

import json

import httpx2
import pytest
from openai import OpenAI


class FakeServer:
    """A stand-in for Ollama's OpenAI-compatible API, served in memory."""

    def __init__(self) -> None:
        self.models = ["qwen3:8b"]
        self.reply = "ready"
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
            model = json.loads(request.content)["model"]
            if model not in self.models:
                return httpx2.Response(
                    404, json={"error": {"message": f"model '{model}' not found"}}
                )
            message = {"role": "assistant", "content": self.reply}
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


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Run each test in an empty folder with no HORIZONS_* variables set."""
    for var in ("HORIZONS_CONFIG", "HORIZONS_BASE_URL", "HORIZONS_MODEL", "HORIZONS_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path

"""Client for a local OpenAI-compatible model server (Ollama or llama-server)."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

import openai
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from horizons_nkg.config import LLMSettings

# Reasoning models such as Qwen3 wrap their reasoning in <think> tags.
_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

PING_PROMPT = "Reply with the single word: ready"


class LLMError(Exception):
    """The model server could not be reached or did not give an answer."""


@dataclass(frozen=True)
class PingResult:
    model: str
    reply: str
    seconds: float


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks and surrounding whitespace."""
    return _THINK_BLOCK.sub("", text).strip()


class LLMClient:
    """Thin wrapper around the OpenAI client with clear error messages."""

    def __init__(self, settings: LLMSettings, client: OpenAI | None = None) -> None:
        self.settings = settings
        self._client = client or OpenAI(
            base_url=settings.base_url,
            api_key=settings.api_key,
            timeout=settings.timeout,
            max_retries=settings.max_retries,
        )

    def list_models(self) -> list[str]:
        """Names of the models the server offers."""
        try:
            page = self._client.models.list()
        except openai.APIError as e:
            raise self._explain(e) from e
        return sorted(m.id for m in page.data)

    def chat(
        self,
        messages: list[ChatCompletionMessageParam],
        *,
        temperature: float | None = None,
        response_format: dict | None = None,
        reasoning_effort: str | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Send a conversation and return the text of the reply."""
        options = {
            "temperature": temperature,
            "response_format": response_format,
            "reasoning_effort": reasoning_effort,
            "max_tokens": max_tokens,
        }
        extra = {k: v for k, v in options.items() if v is not None}
        try:
            response = self._client.chat.completions.create(
                model=self.settings.model, messages=messages, **extra
            )
        except openai.APIError as e:
            raise self._explain(e) from e
        if not response.choices:
            raise LLMError("The model server returned no answer.")
        text = strip_thinking(response.choices[0].message.content or "")
        if not text:
            raise LLMError(
                f"{self.settings.model} returned an empty reply. A reasoning model may have "
                "spent the whole answer on thinking; try again or use another model."
            )
        return text

    def ping(self) -> PingResult:
        """Ask the model for one word and time the round trip."""
        start = time.perf_counter()
        reply = self.chat([{"role": "user", "content": PING_PROMPT}], temperature=0)
        return PingResult(self.settings.model, reply, time.perf_counter() - start)

    def _explain(self, error: openai.APIError) -> LLMError:
        url, model = self.settings.base_url, self.settings.model
        if isinstance(error, openai.APITimeoutError):
            return LLMError(
                f"No reply from {url} within {self.settings.timeout:g} s. "
                "The model may still be loading; try again or raise `timeout` in config.toml."
            )
        if isinstance(error, openai.APIConnectionError):
            return LLMError(
                f"Cannot reach a model server at {url}. "
                "Start it first (for Ollama: `ollama serve`, or open the Ollama app)."
            )
        if isinstance(error, openai.NotFoundError):
            return LLMError(
                f"The server at {url} has no model called {model!r}. "
                f"For Ollama, download it with `ollama pull {model}`."
            )
        return LLMError(f"The model server at {url} returned an error: {error}")

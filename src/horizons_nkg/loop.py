"""One turn of the conversation: store the message, ask the model, store the answer."""

from __future__ import annotations

from importlib.resources import files

from openai.types.chat import ChatCompletionMessageParam

from horizons_nkg.config import ASSISTANT
from horizons_nkg.graph import NKGStore
from horizons_nkg.llm import LLMClient

SYSTEM_PROMPT = files("horizons_nkg") / "prompts" / "system.txt"


class Chat:
    def __init__(
        self,
        store: NKGStore,
        client: LLMClient,
        *,
        speaker: str,
        speaker_name: str | None = None,
        history: int = 20,
    ) -> None:
        self.store = store
        self.client = client
        self.history = history
        if speaker == ASSISTANT:
            raise ValueError(f'"{ASSISTANT}" is reserved for the model; choose another id')
        self.speaker_name = speaker_name or store.holder_label(speaker) or speaker
        self.speaker = store.add_perspective(speaker, self.speaker_name)
        self.assistant = store.add_perspective(ASSISTANT, "Horizons assistant")

    def messages(self) -> list[ChatCompletionMessageParam]:
        """System prompt plus the last ``history`` utterances, as chat messages."""
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": SYSTEM_PROMPT.read_text(encoding="utf-8")}
        ]
        for u in self.store.conversation(limit=self.history):
            role = "assistant" if u["perspective"] == self.assistant.value else "user"
            messages.append({"role": role, "content": u["text"]})
        return messages

    def turn(self, text: str) -> str:
        """Store ``text``, get the model's answer and store it too.

        If the model fails, the message stays stored and the error is raised.
        """
        self.store.add_utterance(text, perspective=self.speaker)
        self.store.flush()
        answer = self.client.chat(self.messages())
        self.store.add_utterance(answer, perspective=self.assistant)
        self.store.flush()
        return answer

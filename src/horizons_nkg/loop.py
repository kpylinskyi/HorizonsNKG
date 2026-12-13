"""One turn of the conversation: store the message, ask the model, store the answer."""

from __future__ import annotations

from importlib.resources import files

from openai.types.chat import ChatCompletionMessageParam

from horizons_nkg.config import ASSISTANT, ASSISTANT_NAME
from horizons_nkg.extract import Extractor, Outcome
from horizons_nkg.graph import NKGStore
from horizons_nkg.llm import LLMClient

SYSTEM_PROMPT = files("horizons_nkg") / "prompts" / "system.txt"
MULTI_SPEAKER_NOTE = "\nSeveral people take part; each of their messages starts with their name.\n"


class Chat:
    def __init__(
        self,
        store: NKGStore,
        client: LLMClient,
        *,
        speaker: str,
        speaker_name: str | None = None,
        history: int = 20,
        extractor: Extractor | None = None,
    ) -> None:
        self.store = store
        self.client = client
        self.history = history
        self.extractor = extractor
        self.last_outcome: Outcome | None = None
        if speaker == ASSISTANT:
            raise ValueError(f'"{ASSISTANT}" is reserved for the model; choose another id')
        self.speaker_id = speaker
        self.speaker_name = speaker_name or store.holder_label(speaker) or speaker
        self.speaker = store.add_perspective(speaker, self.speaker_name)
        self.assistant = store.add_perspective(ASSISTANT, ASSISTANT_NAME)

    def messages(self) -> list[ChatCompletionMessageParam]:
        """System prompt plus the last ``history`` utterances, as chat messages.

        When more than one person has spoken in this graph, their messages start
        with their names, so the model can tell them apart.
        """
        utterances = self.store.conversation()
        people = {u["perspective"] for u in utterances} - {self.assistant.value}
        named = len(people) > 1
        system = SYSTEM_PROMPT.read_text(encoding="utf-8")
        if named:
            system += MULTI_SPEAKER_NOTE
        messages: list[ChatCompletionMessageParam] = [{"role": "system", "content": system}]
        for u in utterances[-self.history :]:
            if u["perspective"] == self.assistant.value:
                messages.append({"role": "assistant", "content": u["text"]})
            else:
                text = f"{u['speaker']}: {u['text']}" if named else u["text"]
                messages.append({"role": "user", "content": text})
        return messages

    def turn(self, text: str) -> str:
        """Store ``text``, extract it if an extractor is set, then get and store the answer.

        A failed extraction is kept in ``last_outcome``; if the model cannot answer, the
        message stays stored and the error is raised.
        """
        utterance = self.store.add_utterance(text, perspective=self.speaker)
        self.store.flush()
        if self.extractor is not None:
            self.last_outcome = self.extractor.process(
                text, speaker=self.speaker_id, speaker_name=self.speaker_name, utterance=utterance
            )
        answer = self.client.chat(self.messages())
        self.store.add_utterance(answer, perspective=self.assistant)
        self.store.flush()
        return answer

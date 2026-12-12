import json

import pytest

from horizons_nkg.config import LLMSettings
from horizons_nkg.graph import NKGStore
from horizons_nkg.llm import LLMClient, LLMError
from horizons_nkg.loop import Chat


def make_chat(fake_server, store=None, **kwargs) -> Chat:
    client = LLMClient(LLMSettings(), client=fake_server.client())
    return Chat(store or NKGStore.in_memory(), client, speaker="ola", speaker_name="Ola", **kwargs)


def sent_messages(fake_server) -> list[dict]:
    return json.loads(fake_server.requests[-1].content)["messages"]


def test_turn_stores_message_and_answer(fake_server):
    fake_server.reply = "How long has this been going on?"
    chat = make_chat(fake_server)
    assert chat.turn("I am always tired.") == "How long has this been going on?"
    assert [(u["speaker"], u["text"]) for u in chat.store.conversation()] == [
        ("Ola", "I am always tired."),
        ("Horizons assistant", "How long has this been going on?"),
    ]
    assert chat.store.check() == []


def test_model_sees_system_prompt_and_history(fake_server):
    chat = make_chat(fake_server)
    chat.turn("First.")
    chat.turn("Second.")
    messages = sent_messages(fake_server)
    assert messages[0]["role"] == "system"
    assert [(m["role"], m["content"]) for m in messages[1:]] == [
        ("user", "First."),
        ("assistant", "ready"),
        ("user", "Second."),
    ]


def test_messages_are_named_when_several_people_speak(fake_server):
    store = NKGStore.in_memory()
    client = LLMClient(LLMSettings(), client=fake_server.client())
    Chat(store, client, speaker="kyrylo", speaker_name="Kyrylo").turn("I sleep badly.")
    Chat(store, client, speaker="ola", speaker_name="Ola").turn("So do I.")
    messages = sent_messages(fake_server)
    assert "Several people take part" in messages[0]["content"]
    assert [m["content"] for m in messages[1:]] == [
        "Kyrylo: I sleep badly.",
        "ready",
        "Ola: So do I.",
    ]


def test_single_speaker_messages_are_not_named(fake_server):
    chat = make_chat(fake_server)
    chat.turn("Hello.")
    messages = sent_messages(fake_server)
    assert "Several people" not in messages[0]["content"]
    assert messages[1]["content"] == "Hello."


def test_history_limit(fake_server):
    chat = make_chat(fake_server, history=2)
    chat.turn("One.")
    chat.turn("Two.")
    assert [m["content"] for m in sent_messages(fake_server)[1:]] == ["ready", "Two."]


def test_restart_without_a_name_keeps_the_stored_name(fake_server):
    store = NKGStore.in_memory()
    client = LLMClient(LLMSettings(), client=fake_server.client())
    Chat(store, client, speaker="kyrylo", speaker_name="Kyrylo").turn("Hi.")
    again = Chat(store, client, speaker="kyrylo")
    assert again.speaker_name == "Kyrylo"
    assert store.conversation()[0]["speaker"] == "Kyrylo"


def test_new_speaker_without_a_name_is_named_by_id(fake_server):
    client = LLMClient(LLMSettings(), client=fake_server.client())
    assert Chat(NKGStore.in_memory(), client, speaker="kyrylo").speaker_name == "kyrylo"


def test_assistant_is_not_a_speaker_id(fake_server):
    client = LLMClient(LLMSettings(), client=fake_server.client())
    with pytest.raises(ValueError, match="reserved for the model"):
        Chat(NKGStore.in_memory(), client, speaker="assistant")


def test_failed_answer_keeps_the_message(fake_server):
    chat = make_chat(fake_server)
    fake_server.down = True
    with pytest.raises(LLMError):
        chat.turn("Hello?")
    assert [u["text"] for u in chat.store.conversation()] == ["Hello?"]


def test_conversation_continues_in_a_reopened_store(fake_server, isolated):
    path = isolated / "graph"
    chat = make_chat(fake_server, NKGStore.open(path))
    chat.turn("Before the break.")
    del chat
    chat = make_chat(fake_server, NKGStore.open(path))
    chat.turn("After the break.")
    texts = [u["text"] for u in chat.store.conversation()]
    assert texts == ["Before the break.", "ready", "After the break.", "ready"]

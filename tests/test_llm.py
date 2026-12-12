import json

import pytest

from horizons_nkg.config import LLMSettings
from horizons_nkg.llm import PING_PROMPT, LLMClient, LLMError, strip_thinking


def make_client(fake_server, **settings) -> LLMClient:
    return LLMClient(LLMSettings(**settings), client=fake_server.client())


def test_strip_thinking():
    assert strip_thinking("<think>\nhmm, one word\n</think>\n\nready") == "ready"
    assert strip_thinking("  ready \n") == "ready"


def test_list_models_sorted(fake_server):
    fake_server.models = ["qwen3:8b", "gpt-oss:20b"]
    assert make_client(fake_server).list_models() == ["gpt-oss:20b", "qwen3:8b"]


def test_chat_sends_configured_model_and_returns_text(fake_server):
    fake_server.reply = "Hello."
    reply = make_client(fake_server).chat([{"role": "user", "content": "Hi"}])
    assert reply == "Hello."
    body = json.loads(fake_server.requests[-1].content)
    assert body["model"] == "qwen3:8b"
    assert body["messages"] == [{"role": "user", "content": "Hi"}]


def test_chat_removes_reasoning(fake_server):
    fake_server.reply = "<think>The user wants one word.</think>ready"
    assert make_client(fake_server).chat([{"role": "user", "content": "x"}]) == "ready"


def test_ping(fake_server):
    result = make_client(fake_server).ping()
    assert result.model == "qwen3:8b"
    assert result.reply == "ready"
    assert result.seconds >= 0
    body = json.loads(fake_server.requests[-1].content)
    assert body["messages"][0]["content"] == PING_PROMPT
    assert body["temperature"] == 0


def test_missing_model_explains_how_to_pull_it(fake_server):
    client = make_client(fake_server, model="llama3.2")
    with pytest.raises(LLMError, match="ollama pull llama3.2"):
        client.ping()


def test_server_down_explains_how_to_start_it(fake_server):
    fake_server.down = True
    with pytest.raises(LLMError, match="Cannot reach a model server"):
        make_client(fake_server).list_models()


def test_retries_come_from_settings():
    assert LLMClient(LLMSettings())._client.max_retries == 0
    assert LLMClient(LLMSettings(max_retries=2))._client.max_retries == 2


@pytest.mark.parametrize("reply", ["", "   \n", "<think>Long reasoning, no answer.</think>"])
def test_empty_reply_is_an_error(fake_server, reply):
    fake_server.reply = reply
    with pytest.raises(LLMError, match="empty reply"):
        make_client(fake_server).chat([{"role": "user", "content": "x"}])

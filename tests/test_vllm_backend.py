"""The generator is the vLLM server, called over its OpenAI-compatible API
(src/llm/model_provider.py VLLMChatLLM). No server is needed here:
httpx.post is replaced by a fake that returns a recorded reply."""
import logging
from unittest.mock import patch

import pytest
from llama_index.core import Settings
from llama_index.core.llms import ChatMessage, MessageRole

from src.config import settings
from src.llm.model_provider import VLLMChatLLM, configure_llamaindex_llm

# shape of a real reply of the vLLM test server (Qwen/Qwen2.5-7B-Instruct-AWQ, 2026-10-26)
REPLY = {
    "id": "chatcmpl-b04cad2a22cc3128",
    "object": "chat.completion",
    "model": "Qwen/Qwen2.5-7B-Instruct-AWQ",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello!"},
                 "finish_reason": "stop", "stop_reason": None}],
    "usage": {"prompt_tokens": 25, "total_tokens": 28, "completion_tokens": 3},
}


class FakeResponse:
    def __init__(self, data, status=200):
        self.data, self.status_code = data, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self.data


def _llm():
    return VLLMChatLLM(api_base="http://vllm.test:8010/v1/", api_key="sk-test",
                       model="Qwen/Qwen2.5-7B-Instruct-AWQ", max_tokens=512, repetition_penalty=1.05)


def test_chat_sends_the_messages_to_the_chat_completions_endpoint():
    with patch("src.llm.model_provider.httpx.post", return_value=FakeResponse(REPLY)) as post:
        response = _llm().chat([ChatMessage(role=MessageRole.SYSTEM, content="Use only the context."),
                                ChatMessage(role=MessageRole.USER, content="Say hello.")])

    assert response.message.content == "Hello!"
    assert response.raw == REPLY
    url = post.call_args.args[0]
    assert url == "http://vllm.test:8010/v1/chat/completions"        # no double slash
    assert post.call_args.kwargs["headers"] == {"Authorization": "Bearer sk-test"}
    body = post.call_args.kwargs["json"]
    assert body["model"] == "Qwen/Qwen2.5-7B-Instruct-AWQ"
    assert body["messages"] == [{"role": "system", "content": "Use only the context."},
                                {"role": "user", "content": "Say hello."}]
    assert body["temperature"] == 0 and body["max_tokens"] == 512 and body["repetition_penalty"] == 1.05


def test_an_http_error_is_raised_not_hidden():
    with patch("src.llm.model_provider.httpx.post", return_value=FakeResponse({}, status=401)):
        with pytest.raises(RuntimeError, match="401"):
            _llm().chat([ChatMessage(role=MessageRole.USER, content="Say hello.")])


def test_configure_uses_the_vllm_server(monkeypatch):
    monkeypatch.setattr(settings, "llm_api_base", "http://vllm.test:8010/v1")
    monkeypatch.setattr(settings, "llm_api_key", "sk-test")
    monkeypatch.setattr(settings, "llm_api_model", "Qwen/Qwen2.5-7B-Instruct-AWQ")
    configure_llamaindex_llm()
    assert isinstance(Settings.llm, VLLMChatLLM)
    assert Settings.llm.model == "Qwen/Qwen2.5-7B-Instruct-AWQ"


def test_the_servers_have_no_defaults():
    from src.config import Settings as AppSettings

    for name in ("llm_api_base", "llm_api_key", "llm_api_model", "chroma_host", "chroma_port", "chroma_ssl"):
        assert AppSettings.model_fields[name].is_required(), name
    for removed in ("llm_backend", "hf_model_repo", "llm_device_map", "db_dir"):
        assert removed not in AppSettings.model_fields, removed


def test_chroma_embedding_model_is_loaded_only_when_used():
    from src.embeddings.embeddings import LazySentenceTransformerEmbeddingFunction

    ef = LazySentenceTransformerEmbeddingFunction(model_name="BAAI/bge-m3", device="cpu",
                                                  normalize_embeddings=True)
    assert ef._model is None                                   # nothing loaded yet
    assert ef.get_config()["model_name"] == "BAAI/bge-m3"      # what ChromaDB checks
    assert ef.name() == "sentence_transformer"


def test_stop_reason_is_read_from_the_vllm_reply(caplog):
    from src.retrieval.retrieval import _log_stop_reason

    with caplog.at_level(logging.INFO):
        with patch("src.llm.model_provider.httpx.post", return_value=FakeResponse(REPLY)):
            _log_stop_reason(_llm().chat([ChatMessage(role=MessageRole.USER, content="Say hello.")]))
    assert "finish_reason=stop (3 answer tokens)" in caplog.text

    cut = {**REPLY, "choices": [{**REPLY["choices"][0], "finish_reason": "length"}]}
    caplog.clear()
    with caplog.at_level(logging.INFO):
        with patch("src.llm.model_provider.httpx.post", return_value=FakeResponse(cut)):
            _log_stop_reason(_llm().chat([ChatMessage(role=MessageRole.USER, content="Say hello.")]))
    assert "may be cut off" in caplog.text

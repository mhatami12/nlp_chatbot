import logging
from typing import Any, Sequence

import httpx
import torch
from llama_index.core import Settings
from llama_index.core.llms import (
    ChatMessage,
    ChatResponse,
    CompletionResponse,
    CompletionResponseGen,
    CustomLLM,
    LLMMetadata,
    MessageRole,
)
from llama_index.core.llms.callbacks import llm_chat_callback, llm_completion_callback

from src.config import settings
from src.utils.request_id import get_request_id, new_request_id

logger = logging.getLogger(__name__)


def _select_best_cuda_device() -> str:
    device_count = torch.cuda.device_count()
    if device_count <= 1:
        return "cuda"
    best_index, best_free_bytes = 0, -1
    for index in range(device_count):
        free_bytes, _total_bytes = torch.cuda.mem_get_info(index)
        if free_bytes > best_free_bytes:
            best_index, best_free_bytes = index, free_bytes
    logger.info(
        "Selected cuda:%d as the least busy of %d visible GPU(s) (%.2f GiB free)",
        best_index,
        device_count,
        best_free_bytes / (1024 ** 3),
    )
    return f"cuda:{best_index}"


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return _select_best_cuda_device()
    if torch.backends.mps.is_available():
        return "mps"
    logger.info("No CUDA or MPS accelerator detected; embedding and reranking run on CPU.")
    return "cpu"


class VLLMChatLLM(CustomLLM):

    api_base: str
    api_key: str = ""
    model: str
    max_tokens: int = 512
    repetition_penalty: float = 1.0
    timeout: float = 90.0

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(num_output=self.max_tokens, is_chat_model=True, model_name=self.model)

    def _post_chat(self, messages: list[dict]) -> dict:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        # the same id as in our logs, so a request can also be found in the vLLM server's logs
        headers["X-Request-Id"] = f"{get_request_id()}-{new_request_id()}"
        response = httpx.post(
            f"{self.api_base.rstrip('/')}/chat/completions",
            headers=headers,
            json={
                "model": self.model,
                "messages": messages,
                "temperature": 0,
                "max_tokens": self.max_tokens,
                # vLLM accepts this sampling parameter in addition to the OpenAI ones
                "repetition_penalty": self.repetition_penalty,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    @llm_chat_callback()
    def chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        reply = self._post_chat([{"role": m.role.value, "content": m.content or ""} for m in messages])
        content = reply["choices"][0]["message"].get("content") or ""
        return ChatResponse(message=ChatMessage(role=MessageRole.ASSISTANT, content=content), raw=reply)

    @llm_completion_callback()
    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        reply = self._post_chat([{"role": "user", "content": prompt}])
        return CompletionResponse(text=reply["choices"][0]["message"].get("content") or "", raw=reply)

    @llm_completion_callback()
    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponseGen:
        # no streaming here: the whole answer is needed for the grounding check anyway
        response = self.complete(prompt, formatted=formatted, **kwargs)
        yield CompletionResponse(text=response.text, delta=response.text, raw=response.raw)


def configure_llamaindex_llm() -> None:

    Settings.llm = VLLMChatLLM(
        api_base=settings.llm_api_base,
        api_key=settings.llm_api_key,
        model=settings.llm_api_model,
        max_tokens=settings.max_new_tokens,
        repetition_penalty=settings.repetition_penalty,
        timeout=settings.generation_timeout_s,
    )
    logger.info("LLM: vLLM server %s, model %s", settings.llm_api_base, settings.llm_api_model)


def warm_up_llm() -> None:

    Settings.llm.chat([ChatMessage(role=MessageRole.USER, content="Say OK.")])

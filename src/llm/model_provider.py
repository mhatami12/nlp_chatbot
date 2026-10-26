"""Device/dtype resolution shared across embedding and LLM setup, plus the generator
(LlamaIndex Settings.llm) for src/retrieval/retrieval.py's pipeline: either a model loaded
in this process (settings.llm_backend "local") or a vLLM server called over its
OpenAI-compatible API ("vllm", see VLLMChatLLM).
"""
import logging
from typing import Any, Sequence

import httpx
import torch
import transformers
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
from packaging import version

from src.config import settings

logger = logging.getLogger(__name__)

# `torch_dtype` was renamed to `dtype` in transformers 4.56; `torch_dtype` still works but
# logs a noisy deprecation warning on every load, so pick the right kwarg name at import time.
_DTYPE_KWARG = "dtype" if version.parse(transformers.__version__) >= version.parse("4.56.0") else "torch_dtype"


def _select_best_cuda_device() -> str:
    """Picks the visible GPU with the most free memory, to avoid landing on a busy one on a shared server."""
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
    logger.warning("No CUDA or MPS accelerator detected; falling back to CPU. Generation will be slow.")
    return "cpu"


def _dtype_for_device(device: str) -> torch.dtype:
    if device == "cpu":
        return torch.float32
    return torch.bfloat16


def _resolve_stopping_ids(model_repo: str) -> list[int]:
    """Reads eos_token_id from the given repo's own generation_config.json (the same
    file model.generate() itself reads), falling back to the tokenizer's eos_token_id
    for repos that don't ship one. Normalized to a list: some chat models (e.g.
    Qwen2.5) declare multiple valid end-of-turn tokens (e.g. both <|im_end|> and
    <|endoftext|>) as a list rather than a single int - and that list only shows up
    in generation_config.json, not on the tokenizer itself.
    """
    source = "generation_config.json"
    try:
        eos_token_id = transformers.GenerationConfig.from_pretrained(model_repo).eos_token_id
    except OSError:
        eos_token_id = None
    if eos_token_id is None:
        source = "tokenizer"
        tokenizer = transformers.AutoTokenizer.from_pretrained(model_repo)
        eos_token_id = tokenizer.eos_token_id
    if eos_token_id is None:
        logger.warning("No eos_token_id found for %s; generation stops only at max_new_tokens", model_repo)
        return []
    stopping_ids = eos_token_id if isinstance(eos_token_id, list) else [eos_token_id]
    try:  # only for the log line: show which tokens these ids are
        tokens = transformers.AutoTokenizer.from_pretrained(model_repo).convert_ids_to_tokens(stopping_ids)
    except Exception:  # noqa: BLE001 - the log must never break model loading
        tokens = "?"
    logger.info("Stopping ids for %s (from %s): %s = %s", model_repo, source, stopping_ids, tokens)
    return stopping_ids


class VLLMChatLLM(CustomLLM):
    """A model served by vLLM, called over its OpenAI-compatible chat API.

    One request per chat() call: POST <api_base>/chat/completions with the system and user
    messages. Generation is greedy (temperature 0, like do_sample=False locally) with the same
    max_new_tokens and repetition_penalty as the local model. vLLM applies the model's own
    chat template, so the messages are sent as they are. The whole JSON reply is kept in
    ChatResponse.raw (retrieval._log_stop_reason reads finish_reason from it)."""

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


def configure_llamaindex_llm(device: str) -> None:
    """Configures Settings.llm: the vLLM server when settings.llm_backend is "vllm", otherwise
    the chat model settings.hf_model_repo points at, loaded in this process."""
    if settings.llm_backend == "vllm":
        missing = [name for name in ("llm_api_base", "llm_api_model") if not getattr(settings, name)]
        if missing:
            raise ValueError(f"llm_backend is 'vllm' but {', '.join(missing)} is not set "
                             "(CHATBOT_LLM_API_BASE / CHATBOT_LLM_API_MODEL in .env)")
        Settings.llm = VLLMChatLLM(
            api_base=settings.llm_api_base,
            api_key=settings.llm_api_key,
            model=settings.llm_api_model,
            max_tokens=settings.max_new_tokens,
            repetition_penalty=settings.repetition_penalty,
            timeout=settings.generation_timeout_s,
        )
        logger.info("LLM: vLLM server %s, model %s", settings.llm_api_base, settings.llm_api_model)
        return
    if settings.llm_backend != "local":
        raise ValueError(f"unknown llm_backend {settings.llm_backend!r} (expected 'local' or 'vllm')")
    # imported only here: the vllm backend does not need it
    from llama_index.llms.huggingface import HuggingFaceLLM

    Settings.llm = HuggingFaceLLM(
        model_name=settings.hf_model_repo,
        tokenizer_name=settings.hf_model_repo,
        device_map=settings.llm_device_map or device,
        model_kwargs={_DTYPE_KWARG: _dtype_for_device(device)},
        generate_kwargs={"do_sample": False, "repetition_penalty": settings.repetition_penalty},
        stopping_ids=_resolve_stopping_ids(settings.hf_model_repo),
        max_new_tokens=settings.max_new_tokens,
        is_chat_model=True,
    )


def warm_up_llm() -> None:
    """Runs a tiny dummy generation so hardware kernel compilation happens at
    startup, not on the first real request.
    """
    Settings.llm.chat([ChatMessage(role=MessageRole.USER, content="Say OK.")])

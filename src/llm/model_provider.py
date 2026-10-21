"""Device/dtype resolution shared across embedding and LLM setup, plus
LlamaIndex's Qwen2.5-3B-Instruct setup (Settings.llm) for
src/retrieval/retrieval.py's retrieval pipeline.
"""
import logging

import torch
import transformers
from llama_index.core import Settings
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.llms.huggingface import HuggingFaceLLM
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


def configure_llamaindex_llm(device: str) -> None:
    """Configures Settings.llm with whatever chat model settings.hf_model_repo points at."""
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

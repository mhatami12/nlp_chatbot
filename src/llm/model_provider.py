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


def configure_llamaindex_llm(device: str) -> None:
    """Configures Settings.llm with Qwen2.5-3B-Instruct on the given device."""
    Settings.llm = HuggingFaceLLM(
        model_name=settings.hf_model_repo,
        tokenizer_name=settings.hf_model_repo,
        device_map=device,
        model_kwargs={_DTYPE_KWARG: _dtype_for_device(device)},
        generate_kwargs={"do_sample": False, "repetition_penalty": settings.repetition_penalty},
        max_new_tokens=settings.max_new_tokens,
        is_chat_model=True,
    )


def warm_up_llm() -> None:
    """Runs a tiny dummy generation so hardware kernel compilation happens at
    startup, not on the first real request.
    """
    Settings.llm.chat([ChatMessage(role=MessageRole.USER, content="Say OK.")])

import logging
import os
import re
import time
from functools import lru_cache

import torch
import transformers
from packaging import version
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import settings

os.environ["HF_HOME"] = str(settings.cache_dir / "huggingface")

logger = logging.getLogger(__name__)

# `torch_dtype` was renamed to `dtype` in transformers 4.56; `torch_dtype` still works but
# logs a noisy deprecation warning on every load, so pick the right kwarg name at import time.
_DTYPE_KWARG = "dtype" if version.parse(transformers.__version__) >= version.parse("4.56.0") else "torch_dtype"

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class ModelLoadError(RuntimeError):
    """Raised when the configured model cannot be loaded for generation."""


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


def _strip_thinking_tags(text: str) -> str:
    return _THINK_BLOCK_RE.sub("", text).strip()


class ModelProvider:
    """Loads a Hugging Face decoder-only causal LM and runs chat-templated inference."""

    def __init__(
        self,
        model_repo: str,
        device: str,
        max_new_tokens: int,
        repetition_penalty: float,
        generation_timeout_s: float,
    ):
        self.model_repo = model_repo
        self.device = _resolve_device(device)
        self.max_new_tokens = max_new_tokens
        self.repetition_penalty = repetition_penalty
        self.generation_timeout_s = generation_timeout_s
        self._tokenizer = None
        self._model = None

    @property
    def model_name(self) -> str:
        """Alias for model_repo, kept for log/error messages that refer to "the model name"."""
        return self.model_repo

    def load_tokenizer(self):
        if self._tokenizer is None:
            logger.info("Loading tokenizer for %r", self.model_repo)
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_repo)
        return self._tokenizer

    def load_model(self):
        if self._model is None:
            logger.info("Loading model %r onto device %r", self.model_repo, self.device)
            try:
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_repo, **{_DTYPE_KWARG: _dtype_for_device(self.device)}
                ).to(self.device)
            except RuntimeError as exc:
                if self.device == "cpu":
                    raise ModelLoadError(f"Failed to load model on {self.device}: {exc}") from exc
                logger.warning(
                    "Falling back to CPU because loading on %s failed: %s", self.device, exc
                )
                self.device = "cpu"
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_repo, **{_DTYPE_KWARG: torch.float32}
                ).to("cpu")
            self._model.eval()
        return self._model

    def _run_generation(self, model, inputs, max_new_tokens: int, eos_token_id, pad_token_id):
        with torch.no_grad():
            return model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=self.repetition_penalty,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
                max_time=self.generation_timeout_s,
            )

    def generate_chat(self, system_prompt: str, user_message: str, max_new_tokens: int | None = None) -> str:
        """Runs chat-templated causal-LM inference and returns the decoded answer text."""
        tokenizer = self.load_tokenizer()
        model = self.load_model()

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(model.device)

        eos_token_id = tokenizer.eos_token_id
        pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_token_id
        resolved_max_new_tokens = max_new_tokens or self.max_new_tokens

        started = time.monotonic()
        try:
            output_ids = self._run_generation(model, inputs, resolved_max_new_tokens, eos_token_id, pad_token_id)
        except RuntimeError as exc:
            if self.device == "cpu":
                raise
            logger.warning("Generation failed on %s, retrying on CPU: %s", self.device, exc)
            model = model.to("cpu")
            self._model = model
            self.device = "cpu"
            inputs = inputs.to("cpu")
            output_ids = self._run_generation(model, inputs, resolved_max_new_tokens, eos_token_id, pad_token_id)

        elapsed = time.monotonic() - started
        if elapsed >= self.generation_timeout_s * 0.95:
            logger.warning(
                "Generation took %.1fs, close to the %.0fs timeout; the answer may have been cut short.",
                elapsed,
                self.generation_timeout_s,
            )

        new_token_ids = output_ids[0][inputs["input_ids"].shape[-1]:]
        text = tokenizer.decode(new_token_ids, skip_special_tokens=True).strip()
        return _strip_thinking_tags(text)

    def warm_up(self) -> None:
        """Runs a tiny dummy generation so hardware kernel compilation happens at startup, not on the first real request."""
        logger.info("Warming up model %r on %r ...", self.model_repo, self.device)
        started = time.monotonic()
        self.generate_chat(
            system_prompt="You are a helpful assistant.",
            user_message="Say OK.",
            max_new_tokens=4,
        )
        logger.info("Warm-up completed in %.2fs", time.monotonic() - started)


@lru_cache
def get_model_provider() -> ModelProvider:
    """Process-wide singleton ModelProvider, configured entirely from settings."""
    return ModelProvider(
        model_repo=settings.hf_model_repo,
        device=settings.device,
        max_new_tokens=settings.max_new_tokens,
        repetition_penalty=settings.repetition_penalty,
        generation_timeout_s=settings.generation_timeout_s,
    )

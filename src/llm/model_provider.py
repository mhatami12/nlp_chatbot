import logging
import os
from functools import lru_cache

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.config import settings

os.environ["HF_HOME"] = str(settings.cache_dir / "huggingface")

logger = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    """Raised when the configured model cannot be loaded for generation."""


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ModelProvider:
    """Loads a Hugging Face seq2seq model/tokenizer for a given model name and runs inference."""

    def __init__(self, model_name: str, device: str, max_new_tokens: int):
        self.model_name = model_name
        self.device = _resolve_device(device)
        self.max_new_tokens = max_new_tokens
        self._actual_device = self.device
        self._tokenizer = None
        self._model = None

    def load_tokenizer(self):
        if self._tokenizer is None:
            logger.info("Loading tokenizer for %r", self.model_name)
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        return self._tokenizer

    def load_model(self):
        if self._model is None:
            logger.info("Loading model %r onto device %r", self.model_name, self.device)
            try:
                self._model = AutoModelForSeq2SeqLM.from_pretrained(
                    self.model_name,
                    low_cpu_mem_usage=False,
                ).to(self.device)
                self._actual_device = self.device
            except RuntimeError as exc:
                if self.device in {"mps", "cuda"}:
                    logger.warning(
                        "Falling back to CPU because %s model loading failed: %s",
                        self.device,
                        exc,
                    )
                    self._model = AutoModelForSeq2SeqLM.from_pretrained(
                        self.model_name,
                        low_cpu_mem_usage=False,
                    ).to("cpu")
                    self._actual_device = "cpu"
                else:
                    raise ModelLoadError(f"Failed to load model on {self.device}: {exc}") from exc
            self._model.eval()
        return self._model

    def _run_generation(self, model, inputs):
        with torch.no_grad():
            return model.generate(**inputs, max_new_tokens=self.max_new_tokens)

    def generate(self, prompt: str) -> str:
        """Runs real Hugging Face inference and returns the decoded answer text."""
        tokenizer = self.load_tokenizer()
        model = self.load_model()
        device = self._actual_device
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)

        try:
            output_ids = self._run_generation(model, inputs)
        except RuntimeError as exc:
            if device == "cpu":
                raise
            logger.warning("Generation failed on %s, retrying on CPU: %s", device, exc)
            model = model.to("cpu")
            self._model = model
            self._actual_device = "cpu"
            inputs = inputs.to("cpu")
            output_ids = self._run_generation(model, inputs)

        return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


@lru_cache
def get_model_provider() -> ModelProvider:
    """Process-wide singleton ModelProvider, configured entirely from settings."""
    return ModelProvider(
        model_name=settings.model_name,
        device=settings.device,
        max_new_tokens=settings.max_new_tokens,
    )

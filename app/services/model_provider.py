import logging
from functools import lru_cache

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from app.config import settings

logger = logging.getLogger(__name__)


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
            self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(self.device)
            self._model.eval()
        return self._model

    def generate(self, prompt: str) -> str:
        """Runs real Hugging Face inference and returns the decoded answer text."""
        tokenizer = self.load_tokenizer()
        model = self.load_model()
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


@lru_cache
def get_model_provider() -> ModelProvider:
    """Process-wide singleton ModelProvider, configured entirely from settings."""
    return ModelProvider(
        model_name=settings.model_name,
        device=settings.device,
        max_new_tokens=settings.max_new_tokens,
    )

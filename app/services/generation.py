import logging

import requests

from app.config import settings

logger = logging.getLogger(__name__)


class GenerationError(Exception):
    """Raised when the Ollama server can't be reached or returns an error."""


def generate_answer(prompt: str) -> str:
    """Sends the prompt to a local Ollama server and returns the generated answer."""
    logger.info("Generating answer with model %r", settings.ollama_model)
    try:
        response = requests.post(
            f"{settings.ollama_host}/api/generate",
            json={"model": settings.ollama_model, "prompt": prompt, "stream": False},
            timeout=settings.ollama_timeout,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        logger.error("Ollama request failed: %s", exc)
        raise GenerationError(
            f"Could not reach Ollama at {settings.ollama_host}. "
            "Is it running (`ollama serve`) with the model pulled "
            f"(`ollama pull {settings.ollama_model}`)?"
        ) from exc

    return response.json()["response"].strip()

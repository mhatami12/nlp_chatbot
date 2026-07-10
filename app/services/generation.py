import logging

from app.services.model_provider import get_model_provider

logger = logging.getLogger(__name__)


class GenerationError(Exception):
    """Raised when the Hugging Face model fails to produce an answer."""


def generate_answer(prompt: str) -> str:
    """Runs the prompt through the configured Hugging Face model and returns the answer."""
    provider = get_model_provider()
    logger.info("Generating answer with model %r on device %r", provider.model_name, provider.device)
    try:
        return provider.generate(prompt)
    except Exception as exc:
        logger.error("Model generation failed: %s", exc)
        raise GenerationError(f"Failed to generate an answer with {provider.model_name}: {exc}") from exc

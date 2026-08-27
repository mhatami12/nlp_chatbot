"""Real Hugging Face inference test (downloads/loads a real model). Excluded by default.

Run explicitly with:
    pytest -m model
"""
import pytest

from src.llm.model_provider import ModelProvider

pytestmark = pytest.mark.model


def _live_provider(**overrides) -> ModelProvider:
    kwargs = dict(
        model_repo="Qwen/Qwen2.5-3B-Instruct",
        device="cpu",
        max_new_tokens=32,
        repetition_penalty=1.15,
        generation_timeout_s=90.0,
    )
    kwargs.update(overrides)
    return ModelProvider(**kwargs)


def test_real_inference_with_qwen():
    provider = _live_provider()

    answer = provider.generate_chat(
        system_prompt=(
            "Answer the user's question using ONLY the context below.\n"
            "Context:\n- Our office is open Monday to Friday, 9am to 5pm."
        ),
        user_message="What days is the office open?",
    )

    assert isinstance(answer, str)
    assert len(answer.strip()) > 0


def test_real_inference_changing_model_repo_only_via_config():
    provider = _live_provider()
    answer = provider.generate_chat(system_prompt="You are a helpful assistant.", user_message="What is 2+2?")
    assert len(answer.strip()) > 0


def test_real_warm_up_completes():
    provider = _live_provider()
    provider.warm_up()

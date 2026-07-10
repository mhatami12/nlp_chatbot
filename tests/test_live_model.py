"""Real Hugging Face inference test (downloads a model). Excluded by default.

Run explicitly with:
    pytest -m model
"""
import pytest

from app.services.model_provider import ModelProvider

pytestmark = pytest.mark.model


def test_real_inference_with_flan_t5_small():
    provider = ModelProvider(model_name="google/flan-t5-small", device="cpu", max_new_tokens=16)

    answer = provider.generate(
        "Answer the user's question using ONLY the context below.\n"
        "Context:\n- Our office is open Monday to Friday, 9am to 5pm.\n\n"
        "Question: What days is the office open?\nAnswer:"
    )

    assert isinstance(answer, str)
    assert len(answer.strip()) > 0


def test_real_inference_changing_model_name_only_via_config():
    small = ModelProvider(model_name="google/flan-t5-small", device="cpu", max_new_tokens=16)
    answer = small.generate("Question: What is 2+2?\nAnswer:")
    assert len(answer.strip()) > 0

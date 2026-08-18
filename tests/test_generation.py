from unittest.mock import MagicMock, patch

import pytest

from src.llm.generation import GenerationError, generate_answer


def test_generate_answer_delegates_to_model_provider():
    fake_provider = MagicMock()
    fake_provider.model_name = "google/flan-t5-small"
    fake_provider.device = "cpu"
    fake_provider.generate.return_value = "Paris"

    with patch("src.llm.generation.get_model_provider", return_value=fake_provider):
        assert generate_answer("Question: capital of France?\nAnswer:") == "Paris"

    fake_provider.generate.assert_called_once_with("Question: capital of France?\nAnswer:")


def test_generate_answer_wraps_model_failures_in_generation_error():
    fake_provider = MagicMock()
    fake_provider.model_name = "google/flan-t5-small"
    fake_provider.device = "cpu"
    fake_provider.generate.side_effect = RuntimeError("out of memory")

    with patch("src.llm.generation.get_model_provider", return_value=fake_provider):
        with pytest.raises(GenerationError):
            generate_answer("prompt")

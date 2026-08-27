from unittest.mock import MagicMock, patch

import pytest

from src.llm.generation import GenerationError, generate_answer


def test_generate_answer_delegates_to_model_provider():
    fake_provider = MagicMock()
    fake_provider.model_name = "Qwen/Qwen2.5-3B-Instruct"
    fake_provider.device = "cpu"
    fake_provider.generate_chat.return_value = "Paris"

    with patch("src.llm.generation.get_model_provider", return_value=fake_provider):
        assert generate_answer("Answer using only the context.", "capital of France?") == "Paris"

    fake_provider.generate_chat.assert_called_once_with(
        "Answer using only the context.", "capital of France?"
    )


def test_generate_answer_wraps_model_failures_in_generation_error():
    fake_provider = MagicMock()
    fake_provider.model_name = "Qwen/Qwen2.5-3B-Instruct"
    fake_provider.device = "cpu"
    fake_provider.generate_chat.side_effect = RuntimeError("out of memory")

    with patch("src.llm.generation.get_model_provider", return_value=fake_provider):
        with pytest.raises(GenerationError):
            generate_answer("system prompt", "user question")

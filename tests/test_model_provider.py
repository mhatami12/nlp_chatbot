from unittest.mock import MagicMock, patch

import torch

from src.llm.model_provider import ModelProvider, _resolve_device, get_model_provider


class FakeBatchEncoding(dict):
    """Minimal stand-in for a HF BatchEncoding: dict-unpackable via **, with a no-op .to()."""

    def to(self, device):
        return self


def _make_provider(**overrides):
    kwargs = dict(
        model_repo="Qwen/Qwen2.5-3B-Instruct",
        device="cpu",
        max_new_tokens=32,
        repetition_penalty=1.15,
        generation_timeout_s=90.0,
    )
    kwargs.update(overrides)
    return ModelProvider(**kwargs)


def test_resolve_device_passes_through_explicit_device():
    assert _resolve_device("cpu") == "cpu"
    assert _resolve_device("cuda") == "cuda"


def test_resolve_device_auto_falls_back_to_cpu_when_no_accelerator():
    with patch("src.llm.model_provider.torch.cuda.is_available", return_value=False), patch(
        "src.llm.model_provider.torch.backends.mps.is_available", return_value=False
    ):
        assert _resolve_device("auto") == "cpu"


def test_resolve_device_auto_prefers_cuda_single_gpu():
    with patch("src.llm.model_provider.torch.cuda.is_available", return_value=True), patch(
        "src.llm.model_provider.torch.cuda.device_count", return_value=1
    ):
        assert _resolve_device("auto") == "cuda"


def test_resolve_device_auto_picks_cuda_device_with_most_free_memory():
    # Three visible GPUs; index 1 has the most free memory, so it should be selected
    # instead of always landing on cuda:0 (which may be busy on a shared server).
    free_memory_by_index = {0: (2 * 1024**3, 16 * 1024**3), 1: (12 * 1024**3, 16 * 1024**3), 2: (4 * 1024**3, 16 * 1024**3)}
    with patch("src.llm.model_provider.torch.cuda.is_available", return_value=True), patch(
        "src.llm.model_provider.torch.cuda.device_count", return_value=3
    ), patch(
        "src.llm.model_provider.torch.cuda.mem_get_info", side_effect=lambda i: free_memory_by_index[i]
    ):
        assert _resolve_device("auto") == "cuda:1"


def test_resolve_device_auto_prefers_mps_over_cpu():
    with patch("src.llm.model_provider.torch.cuda.is_available", return_value=False), patch(
        "src.llm.model_provider.torch.backends.mps.is_available", return_value=True
    ):
        assert _resolve_device("auto") == "mps"


def test_model_provider_loads_tokenizer_and_model_lazily_and_caches():
    fake_tokenizer = MagicMock()
    fake_model = MagicMock()
    fake_model.to.return_value = fake_model

    with patch(
        "src.llm.model_provider.AutoTokenizer.from_pretrained", return_value=fake_tokenizer
    ) as mock_tok, patch(
        "src.llm.model_provider.AutoModelForCausalLM.from_pretrained", return_value=fake_model
    ) as mock_model:
        provider = _make_provider()

        assert mock_tok.call_count == 0
        assert mock_model.call_count == 0

        provider.load_tokenizer()
        provider.load_tokenizer()
        provider.load_model()
        provider.load_model()

    mock_tok.assert_called_once_with("Qwen/Qwen2.5-3B-Instruct")
    mock_model.assert_called_once()
    fake_model.to.assert_called_once_with("cpu")
    fake_model.eval.assert_called_once()


def test_model_provider_falls_back_to_cpu_when_gpu_load_fails():
    fake_model = MagicMock()
    fake_model.to.side_effect = [RuntimeError("out of memory"), fake_model]

    with patch(
        "src.llm.model_provider.AutoModelForCausalLM.from_pretrained", return_value=fake_model
    ) as mock_model:
        provider = _make_provider(device="mps")
        model = provider.load_model()

    assert model is fake_model
    assert provider.device == "cpu"
    assert mock_model.call_count == 2


def test_model_provider_generate_chat_uses_chat_template_and_dynamic_special_tokens():
    fake_tokenizer = MagicMock()
    fake_inputs = FakeBatchEncoding(input_ids=torch.tensor([[1, 2, 3, 4, 5, 6, 7]]), attention_mask=torch.ones((1, 7), dtype=torch.long))
    fake_tokenizer.apply_chat_template.return_value = fake_inputs
    fake_tokenizer.eos_token_id = 999
    fake_tokenizer.pad_token_id = 111
    fake_tokenizer.decode.return_value = "  a real generated answer  "

    fake_model = MagicMock()
    fake_model.to.return_value = fake_model
    fake_model.device = "cpu"
    fake_model.generate.return_value = [[1, 2, 3, 4, 5, 6, 7, 8, 9]]

    with patch(
        "src.llm.model_provider.AutoTokenizer.from_pretrained", return_value=fake_tokenizer
    ), patch("src.llm.model_provider.AutoModelForCausalLM.from_pretrained", return_value=fake_model):
        provider = _make_provider()
        answer = provider.generate_chat(system_prompt="You are helpful.", user_message="what time do you open?")

    assert answer == "a real generated answer"
    fake_tokenizer.apply_chat_template.assert_called_once()
    called_messages = fake_tokenizer.apply_chat_template.call_args.args[0]
    assert called_messages == [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "what time do you open?"},
    ]

    fake_model.generate.assert_called_once()
    _, kwargs = fake_model.generate.call_args
    assert kwargs["max_new_tokens"] == 32
    assert kwargs["do_sample"] is False
    assert kwargs["repetition_penalty"] == 1.15
    assert kwargs["eos_token_id"] == 999
    assert kwargs["pad_token_id"] == 111
    assert kwargs["max_time"] == 90.0


def test_model_provider_generate_chat_strips_think_tags():
    fake_tokenizer = MagicMock()
    fake_inputs = FakeBatchEncoding(input_ids=torch.tensor([[1, 2, 3]]), attention_mask=torch.ones((1, 3), dtype=torch.long))
    fake_tokenizer.apply_chat_template.return_value = fake_inputs
    fake_tokenizer.eos_token_id = 1
    fake_tokenizer.pad_token_id = None
    fake_tokenizer.decode.return_value = "<think>reasoning about the answer</think>The office is open 9-5."

    fake_model = MagicMock()
    fake_model.to.return_value = fake_model
    fake_model.device = "cpu"
    fake_model.generate.return_value = [[1, 2, 3]]

    with patch(
        "src.llm.model_provider.AutoTokenizer.from_pretrained", return_value=fake_tokenizer
    ), patch("src.llm.model_provider.AutoModelForCausalLM.from_pretrained", return_value=fake_model):
        provider = _make_provider()
        answer = provider.generate_chat(system_prompt="sys", user_message="when open?")

    assert answer == "The office is open 9-5."
    # pad_token_id falls back to eos_token_id when the tokenizer has no pad token configured.
    _, kwargs = fake_model.generate.call_args
    assert kwargs["pad_token_id"] == 1


def test_get_model_provider_reads_settings_not_hardcoded():
    get_model_provider.cache_clear()
    with patch("src.llm.model_provider.settings") as fake_settings:
        fake_settings.hf_model_repo = "Qwen/Qwen2.5-3B-Instruct"
        fake_settings.device = "cpu"
        fake_settings.max_new_tokens = 512
        fake_settings.repetition_penalty = 1.15
        fake_settings.generation_timeout_s = 90.0

        provider = get_model_provider()

    assert provider.model_repo == "Qwen/Qwen2.5-3B-Instruct"
    assert provider.max_new_tokens == 512
    assert provider.repetition_penalty == 1.15
    assert provider.generation_timeout_s == 90.0
    get_model_provider.cache_clear()

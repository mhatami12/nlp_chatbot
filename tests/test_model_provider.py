from unittest.mock import MagicMock, patch

from app.services.model_provider import ModelProvider, _resolve_device, get_model_provider


def test_resolve_device_passes_through_explicit_device():
    assert _resolve_device("cpu") == "cpu"
    assert _resolve_device("cuda") == "cuda"


def test_resolve_device_auto_falls_back_to_cpu_when_no_accelerator():
    with patch("app.services.model_provider.torch.cuda.is_available", return_value=False), patch(
        "app.services.model_provider.torch.backends.mps.is_available", return_value=False
    ):
        assert _resolve_device("auto") == "cpu"


def test_resolve_device_auto_prefers_cuda():
    with patch("app.services.model_provider.torch.cuda.is_available", return_value=True):
        assert _resolve_device("auto") == "cuda"


def test_model_provider_loads_tokenizer_and_model_lazily_and_caches():
    fake_tokenizer = MagicMock()
    fake_model = MagicMock()
    fake_model.to.return_value = fake_model

    with patch(
        "app.services.model_provider.AutoTokenizer.from_pretrained", return_value=fake_tokenizer
    ) as mock_tok, patch(
        "app.services.model_provider.AutoModelForSeq2SeqLM.from_pretrained", return_value=fake_model
    ) as mock_model:
        provider = ModelProvider(model_name="google/flan-t5-small", device="cpu", max_new_tokens=32)

        assert mock_tok.call_count == 0
        assert mock_model.call_count == 0

        provider.load_tokenizer()
        provider.load_tokenizer()
        provider.load_model()
        provider.load_model()

    mock_tok.assert_called_once_with("google/flan-t5-small")
    mock_model.assert_called_once_with("google/flan-t5-small", low_cpu_mem_usage=False)
    fake_model.to.assert_called_once_with("cpu")
    fake_model.eval.assert_called_once()


def test_model_provider_generate_uses_configured_model_name_no_hardcoding():
    fake_tokenizer = MagicMock()
    fake_inputs = MagicMock()
    fake_inputs.to.return_value = fake_inputs
    fake_tokenizer.return_value = fake_inputs
    fake_tokenizer.decode.return_value = "  a real generated answer  "

    fake_model = MagicMock()
    fake_model.to.return_value = fake_model
    fake_model.generate.return_value = [[1, 2, 3]]

    with patch(
        "app.services.model_provider.AutoTokenizer.from_pretrained", return_value=fake_tokenizer
    ), patch("app.services.model_provider.AutoModelForSeq2SeqLM.from_pretrained", return_value=fake_model):
        provider = ModelProvider(model_name="google/flan-t5-base", device="cpu", max_new_tokens=64)
        answer = provider.generate("Question: what time do you open?\nAnswer:")

    assert answer == "a real generated answer"
    fake_model.generate.assert_called_once()
    _, kwargs = fake_model.generate.call_args
    assert kwargs["max_new_tokens"] == 64


def test_get_model_provider_reads_model_name_from_settings_not_hardcoded():
    get_model_provider.cache_clear()
    with patch("app.services.model_provider.settings") as fake_settings:
        fake_settings.model_name = "google/flan-t5-base"
        fake_settings.device = "cpu"
        fake_settings.max_new_tokens = 128

        provider = get_model_provider()

    assert provider.model_name == "google/flan-t5-base"
    assert provider.max_new_tokens == 128
    get_model_provider.cache_clear()


def test_model_provider_falls_back_to_cpu_when_mps_load_fails():
    fake_model = MagicMock()
    fake_model.to.side_effect = [RuntimeError("meta tensor"), fake_model]

    with patch(
        "app.services.model_provider.AutoModelForSeq2SeqLM.from_pretrained", return_value=fake_model
    ) as mock_model:
        provider = ModelProvider(model_name="google/flan-t5-small", device="mps", max_new_tokens=32)
        model = provider.load_model()

    assert model is fake_model
    assert fake_model.to.call_args_list == [(("mps",),), (("cpu",),)]
    mock_model.assert_called_with("google/flan-t5-small", low_cpu_mem_usage=False)


def test_model_provider_falls_back_to_cpu_when_mps_generation_fails():
    fake_tokenizer = MagicMock()
    fake_inputs = MagicMock()
    fake_inputs.to.side_effect = lambda device: fake_inputs
    fake_tokenizer.return_value = fake_inputs
    fake_tokenizer.decode.return_value = "fallback answer"

    fake_model = MagicMock()
    fake_model.to.return_value = fake_model
    fake_model.generate.side_effect = [RuntimeError("meta tensor"), [[1, 2, 3]]]

    with patch(
        "app.services.model_provider.AutoTokenizer.from_pretrained", return_value=fake_tokenizer
    ), patch(
        "app.services.model_provider.AutoModelForSeq2SeqLM.from_pretrained", return_value=fake_model
    ):
        provider = ModelProvider(model_name="google/flan-t5-small", device="mps", max_new_tokens=32)
        answer = provider.generate("Question: test?\nAnswer:")

    assert answer == "fallback answer"
    assert provider._actual_device == "cpu"

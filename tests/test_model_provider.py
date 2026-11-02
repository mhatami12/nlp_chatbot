from unittest.mock import MagicMock, patch

from src.llm.model_provider import _resolve_device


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


def test_the_default_device_is_cpu_so_no_gpu_is_taken_unless_asked():
    from src.config import Settings

    assert Settings.model_fields["device"].default == "cpu"

import src.embeddings.embeddings as embeddings
from src.config import settings


def test_chroma_embedding_function_is_loaded_on_the_cpu_by_default():
    # 2026-10-16: the second bge-m3 copy (ChromaDB's) was loaded on the GPU and ran an 11 GB
    # card out of memory; it is only used at ingestion time, so it stays on the CPU
    embeddings.get_embedding_function.cache_clear()
    ef = embeddings.get_embedding_function()
    assert settings.chroma_embedding_device == "cpu"
    assert isinstance(ef, embeddings.LazySentenceTransformerEmbeddingFunction)
    assert ef.device == "cpu"
    assert ef.model_name == "BAAI/bge-m3"
    assert ef.normalize_embeddings is True
    assert ef._model is None
    embeddings.get_embedding_function.cache_clear()


def test_query_embedding_model_is_float16_on_a_gpu_and_float32_otherwise():
    # 2026-12-04: on the 2080 Ti next to vLLM (75%) only about 2.5 GB are free; bge-m3 in
    # float32 takes about 2.2 GB, in float16 about 1.1 GB
    import torch
    from types import SimpleNamespace
    from unittest.mock import patch

    for device, expected in (("cuda", {"model_kwargs": {"torch_dtype": torch.float16}}),
                             ("cuda:0", {"model_kwargs": {"torch_dtype": torch.float16}}),
                             ("cpu", {}), ("mps", {})):
        with patch.object(embeddings, "HuggingFaceEmbedding") as hf, \
                patch.object(embeddings, "Settings", SimpleNamespace(embed_model=None)):
            embeddings.configure_llamaindex_embed_model(device)
        kwargs = hf.call_args.kwargs
        assert kwargs["device"] == device
        assert {k: v for k, v in kwargs.items() if k == "model_kwargs"} == expected

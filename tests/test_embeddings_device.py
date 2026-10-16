from unittest.mock import patch

import src.embeddings.embeddings as embeddings
from src.config import settings


def test_chroma_embedding_function_is_loaded_on_the_cpu_by_default():
    # 2026-10-16: the second bge-m3 copy (ChromaDB's) was loaded on the GPU and ran an 11 GB
    # card out of memory; it is only used at ingestion time, so it stays on the CPU
    embeddings.get_embedding_function.cache_clear()
    with patch.object(embeddings, "SentenceTransformerEmbeddingFunction") as ef:
        embeddings.get_embedding_function()
    assert settings.chroma_embedding_device == "cpu"
    assert ef.call_args.kwargs["device"] == "cpu"
    assert ef.call_args.kwargs["model_name"] == "BAAI/bge-m3"
    assert ef.call_args.kwargs["normalize_embeddings"] is True
    embeddings.get_embedding_function.cache_clear()

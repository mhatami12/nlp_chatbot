from functools import lru_cache

from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from src.config import settings
from src.llm.model_provider import _resolve_device


@lru_cache
def get_embedding_function() -> SentenceTransformerEmbeddingFunction:
    return SentenceTransformerEmbeddingFunction(
        model_name="BAAI/bge-m3",
        device=_resolve_device(settings.device),
        normalize_embeddings=True,
    )

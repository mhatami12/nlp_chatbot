from functools import lru_cache

from chromadb.utils.embedding_functions import DefaultEmbeddingFunction


@lru_cache
def get_embedding_function() -> DefaultEmbeddingFunction:
    return DefaultEmbeddingFunction()

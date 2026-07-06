from functools import lru_cache

import chromadb

from app.config import settings


@lru_cache
def get_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(path=settings.db_dir)
    return client.get_or_create_collection(
        name=settings.collection_name,
        metadata={"hnsw:space": "cosine"},
    )

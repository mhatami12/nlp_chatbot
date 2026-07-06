import chromadb

from app.chroma_client import get_collection


def get_chroma_collection() -> chromadb.Collection:
    """FastAPI dependency that provides the Chroma collection to route handlers."""
    return get_collection()

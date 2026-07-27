from typing import TYPE_CHECKING

from app.chroma_client import get_collection

if TYPE_CHECKING:
    import chromadb


def get_chroma_collection() -> "chromadb.Collection":
    """FastAPI dependency that provides the Chroma collection to route handlers."""
    return get_collection()

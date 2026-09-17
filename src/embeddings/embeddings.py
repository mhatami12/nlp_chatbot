"""bge-m3 embedding setup, for two distinct consumers with two distinct
interfaces: get_embedding_function() provides Chroma's embedding-function
protocol, used at ingestion time to embed and write documents (see
src/vectordb/chroma_client.py::get_collection). configure_llamaindex_embed_model()
/ warm_up_embed_model() provide LlamaIndex's BaseEmbedding interface
(Settings.embed_model), used at query time by src/retrieval/retrieval.py's
retrieval pipeline. Same underlying model, different interfaces, different
consumers - neither can substitute for the other.
"""
from functools import lru_cache

from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from src.config import settings
from src.llm.model_provider import _resolve_device


@lru_cache
def get_embedding_function() -> SentenceTransformerEmbeddingFunction:
    return SentenceTransformerEmbeddingFunction(
        model_name="BAAI/bge-m3",
        device=_resolve_device(settings.device),
        normalize_embeddings=True,
    )


def configure_llamaindex_embed_model(device: str) -> None:
    """Configures Settings.embed_model with bge-m3 on the given device.

    normalize=True is passed explicitly to match get_embedding_function()'s
    normalize_embeddings=True used at ingestion time - both must embed on the
    same (normalized) scale for cosine distance to be meaningful. Relying on
    HuggingFaceEmbedding's own default (currently also True) would silently
    desync the two if that default ever changes across a version bump.
    """
    Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-m3", device=device, normalize=True)


def warm_up_embed_model() -> None:
    """Runs a tiny dummy embedding so hardware kernel compilation happens at
    startup, not on the first real request.
    """
    Settings.embed_model.get_query_embedding("Say OK.")

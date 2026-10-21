"""bge-m3 embedding setup, for two distinct consumers with two distinct
interfaces: get_embedding_function() provides Chroma's embedding-function
protocol, used at ingestion time to embed and write documents (see
src/vectordb/chroma_client.py::get_collection). configure_llamaindex_embed_model()
/ warm_up_embed_model() provide LlamaIndex's BaseEmbedding interface
(Settings.embed_model), used at query time by src/retrieval/retrieval.py's
retrieval pipeline. Same underlying model, different interfaces, different
consumers - neither can substitute for the other. The Chroma copy runs on the CPU by
default (settings.chroma_embedding_device), so only one copy takes GPU memory.
"""
from functools import lru_cache

from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from src.config import settings
from src.llm.model_provider import _resolve_device


@lru_cache
def get_embedding_function() -> SentenceTransformerEmbeddingFunction:
    """Chroma's copy of bge-m3, used only to embed documents at ingestion time. It runs on
    settings.chroma_embedding_device (CPU by default), so it does not take GPU memory next to
    the generator; questions are embedded by the LlamaIndex copy below. ChromaDB checks only
    the embedding function's NAME against the collection's stored config, not the device, so
    this does not conflict with the shared collection."""
    device = settings.chroma_embedding_device
    if device == "auto":
        device = _resolve_device(device)
    return SentenceTransformerEmbeddingFunction(
        model_name="BAAI/bge-m3",
        device=device,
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
    # cache_folder = the Hugging Face hub cache (HF_HOME/hub, set in chroma_client), where Chroma's
    # copy of bge-m3 is already stored. Without it LlamaIndex downloads the same 4.3 GB model a
    # second time into .cache/llama_index (2026-10-21: home directory over the 20 GB quota).
    Settings.embed_model = HuggingFaceEmbedding(
        model_name="BAAI/bge-m3",
        device=device,
        normalize=True,
        cache_folder=str(settings.cache_dir / "huggingface" / "hub"),
    )


def warm_up_embed_model() -> None:
    """Runs a tiny dummy embedding so hardware kernel compilation happens at
    startup, not on the first real request.
    """
    Settings.embed_model.get_query_embedding("Say OK.")

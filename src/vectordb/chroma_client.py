import os
from functools import lru_cache
from pathlib import Path

from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.config import settings


def _configure_cache_paths() -> Path:
    """Point Chroma/Hugging Face caches at the project directory."""
    project_root = settings.cache_dir.parent
    cache_dir = settings.cache_dir / "chroma"
    cache_dir.mkdir(parents=True, exist_ok=True)
    huggingface_cache_dir = settings.cache_dir / "huggingface"
    huggingface_cache_dir.mkdir(parents=True, exist_ok=True)
    onnx_model_dir = cache_dir / "onnx_models" / "all-MiniLM-L6-v2"
    onnx_model_dir.mkdir(parents=True, exist_ok=True)

    os.environ["HOME"] = str(project_root)
    os.environ["USERPROFILE"] = str(project_root)
    os.environ["XDG_CACHE_HOME"] = str(settings.cache_dir)
    os.environ["CHROMA_HOME"] = str(cache_dir)
    os.environ["HF_HOME"] = str(huggingface_cache_dir)

    return onnx_model_dir


def _patch_chroma_onnx_cache(onnx_model_dir: Path) -> None:
    """Chroma resolves the ONNX model path at import time; patch it to our cache."""
    from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

    ONNXMiniLM_L6_V2.DOWNLOAD_PATH = onnx_model_dir


_onnx_model_dir = _configure_cache_paths()

import chromadb

_patch_chroma_onnx_cache(_onnx_model_dir)

from src.embeddings.embeddings import get_embedding_function


def _build_client() -> chromadb.ClientAPI:
    """Connects to a remote ChromaDB server when CHATBOT_CHROMA_HOST is set, else uses the local on-disk store."""
    if settings.chroma_host:
        headers = {"Authorization": f"Bearer {settings.chroma_api_key}"} if settings.chroma_api_key else None
        return chromadb.HttpClient(
            host=settings.chroma_host,
            port=settings.chroma_port,
            ssl=settings.chroma_ssl,
            headers=headers,
        )
    return chromadb.PersistentClient(path=settings.db_dir)


@lru_cache
def get_collection() -> chromadb.Collection:
    client = _build_client()
    return client.get_or_create_collection(
        name=settings.collection_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=get_embedding_function(),
    )


def build_llamaindex_vector_index(collection: chromadb.Collection) -> VectorStoreIndex:
    vector_store = ChromaVectorStore(chroma_collection=collection)
    return VectorStoreIndex.from_vector_store(vector_store)

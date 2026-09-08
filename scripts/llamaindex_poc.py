"""Standalone LlamaIndex proof-of-concept.

Connects to the EXISTING remote ChromaDB collection (already populated by the
custom pipeline) and runs one query through LlamaIndex's own VectorStoreIndex
/ query engine, using our existing bge-m3 embedding model and existing
Qwen2.5-3B-Instruct weights via LlamaIndex's wrapper classes.

Read-only against the collection - does not ingest, does not touch
src/api or main.py. Run with: python -m scripts.llamaindex_poc
"""
import logging

import chromadb
from llama_index.core import Settings, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.huggingface import HuggingFaceLLM
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.config import settings as app_settings
from src.llm.model_provider import _DTYPE_KWARG, _dtype_for_device, _resolve_device

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def build_chroma_client() -> chromadb.ClientAPI:
    """Mirrors src.vectordb.chroma_client._build_client so we hit the same server."""
    if app_settings.chroma_host:
        headers = (
            {"Authorization": f"Bearer {app_settings.chroma_api_key}"}
            if app_settings.chroma_api_key
            else None
        )
        return chromadb.HttpClient(
            host=app_settings.chroma_host,
            port=app_settings.chroma_port,
            ssl=app_settings.chroma_ssl,
            headers=headers,
        )
    return chromadb.PersistentClient(path=app_settings.db_dir)


def main() -> None:
    device = _resolve_device(app_settings.device)
    logger.info("Resolved device: %s", device)

    client = build_chroma_client()
    collection = client.get_collection(name=app_settings.collection_name)
    logger.info("Connected to existing collection %r (%d chunks)", collection.name, collection.count())

    vector_store = ChromaVectorStore(chroma_collection=collection)

    logger.info("Loading bge-m3 embedding model via LlamaIndex HuggingFaceEmbedding...")
    Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-m3", device=device)

    logger.info("Loading %s via LlamaIndex HuggingFaceLLM...", app_settings.hf_model_repo)
    Settings.llm = HuggingFaceLLM(
        model_name=app_settings.hf_model_repo,
        tokenizer_name=app_settings.hf_model_repo,
        device_map=device,
        model_kwargs={_DTYPE_KWARG: _dtype_for_device(device)},
        generate_kwargs={"do_sample": False, "repetition_penalty": app_settings.repetition_penalty},
        max_new_tokens=app_settings.max_new_tokens,
        is_chat_model=True,
    )

    index = VectorStoreIndex.from_vector_store(vector_store)
    query_engine = index.as_query_engine(similarity_top_k=app_settings.default_k)

    question = "What is the application fee?"
    print(f"\n=== Query: {question} ===")
    response = query_engine.query(question)

    print("\n=== LlamaIndex Answer ===")
    print(response)

    print("\n=== Source nodes ===")
    for node in response.source_nodes:
        preview = " ".join(node.text.split())[:150]
        print(f"- score={node.score!r} source={node.metadata.get('source')!r}")
        print(f"  {preview!r}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Read-only retrieval diagnostic: traces a single query through every stage of
the hybrid pipeline (raw dense candidates, raw keyword candidates, post-fusion
pool, post-rerank top-k) against the live shared ChromaDB, plus environment
fingerprint (git commit, package versions, resolved device).

Deliberately does NOT call ensure_ingested() or answer_question() - both can
trigger a full re-ingestion of the shared collection (ensure_ingested rebuilds
automatically on chunk-strategy or category-drift mismatch; see
src/ingestion/ingestion.py). This script only ever reads from the collection
via retrieve()'s component retrievers, so it's safe to run on either
environment without coordinating a rebuild first.

Settings.llm is stubbed with MockLLM rather than loading the real Qwen model:
QueryFusionRetriever resolves Settings.llm at construction time even though it
never calls it when num_queries=1 (no LLM query-expansion), and skipping the
real model load keeps this script fast and independent of GPU/MPS memory
state - useful for a quick side-by-side between machines.

Usage: python scripts/diagnose_retrieval.py "How can I apply?" [k]
"""
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llama_index.core import Settings
from llama_index.core.llms import MockLLM
from llama_index.core.schema import QueryBundle

Settings.llm = MockLLM()

from src.config import settings
from src.embeddings.embeddings import configure_llamaindex_embed_model
from src.llm.model_provider import _resolve_device
from src.retrieval.postprocessors import (
    VECTOR_DISTANCE_METADATA_KEY,
    CategoryFilterPostprocessor,
    DistanceThresholdPostprocessor,
    _detect_question_categories,
)
from src.retrieval.retrieval import (
    ChromaKeywordRetriever,
    VectorDistanceTaggingRetriever,
    _build_fusion_retriever,
    _extract_keywords,
    _rerank_nodes,
)
from src.vectordb.chroma_client import build_llamaindex_vector_index, get_collection


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent.parent, text=True
        ).strip()
    except Exception as exc:
        return f"<unavailable: {exc}>"


def _pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "<not installed>"


def _print_header(title: str) -> None:
    print(f"\n=== {title} ===")


def main() -> None:
    question = sys.argv[1] if len(sys.argv) > 1 else "How can I apply?"
    k = int(sys.argv[2]) if len(sys.argv) > 2 else settings.default_k

    _print_header("Environment fingerprint")
    print("git commit:", _git_commit())
    print("chroma_host:", settings.chroma_host, "collection:", settings.collection_name)
    print("max_retrieval_distance:", settings.max_retrieval_distance)
    print("rerank_candidate_pool_size:", settings.rerank_candidate_pool_size, "default_k:", settings.default_k)
    for pkg in [
        "llama-index-embeddings-huggingface",
        "llama-index-core",
        "llama-index-vector-stores-chroma",
        "chromadb",
        "transformers",
        "sentence-transformers",
        "torch",
    ]:
        print(f"{pkg}: {_pkg_version(pkg)}")

    device = _resolve_device(settings.device)
    print("resolved device:", device)
    configure_llamaindex_embed_model(device)

    collection = get_collection()
    print("collection count:", collection.count())
    sample = collection.peek(limit=1)
    metadatas = sample.get("metadatas") or []
    print("chunk_strategy sample:", metadatas[0].get("chunk_strategy") if metadatas else "<empty collection>")

    print(f"\nQuestion: {question!r}  (k={k})")
    qb = QueryBundle(question)
    detected_categories = _detect_question_categories(question)
    print("Detected question categories:", detected_categories)
    keywords = _extract_keywords(question, collection=collection)
    print("Extracted keywords:", keywords)

    index = build_llamaindex_vector_index(collection)
    pool_size = settings.rerank_candidate_pool_size

    _print_header(f"Raw dense candidates (top {pool_size})")
    vector_retriever = VectorDistanceTaggingRetriever(index=index, similarity_top_k=pool_size)
    vector_nodes = vector_retriever.retrieve(qb)
    for node in vector_nodes:
        dist = node.node.metadata.get(VECTOR_DISTANCE_METADATA_KEY)
        dist_str = f"{dist:.4f}" if dist is not None else "n/a"
        print(f"{node.node.id_:80s} dist={dist_str} cat={node.node.metadata.get('category')}")

    _print_header(f"Raw keyword candidates (top {pool_size})")
    keyword_retriever = ChromaKeywordRetriever(collection=collection, similarity_top_k=pool_size)
    keyword_nodes = keyword_retriever.retrieve(qb)
    if not keyword_nodes:
        print("(none)")
    for node in keyword_nodes:
        print(f"{node.node.id_:80s} score={node.score} cat={node.node.metadata.get('category')}")

    _print_header(f"Post-fusion pool (top {pool_size}, RELATIVE_SCORE, weights [0.8, 0.2])")
    fusion_retriever = _build_fusion_retriever(collection)
    fused_nodes = fusion_retriever.retrieve(qb)
    for node in fused_nodes:
        print(f"{node.node.id_:80s} fused_score={node.score:.4f} cat={node.node.metadata.get('category')}")

    _print_header(f"Post-rerank top-{k} (CrossEncoder)")
    reranked_nodes = _rerank_nodes(question, fused_nodes, top_n=k)
    for node in reranked_nodes:
        dist = node.node.metadata.get(VECTOR_DISTANCE_METADATA_KEY)
        dist_str = f"{dist:.4f}" if dist is not None else "n/a"
        print(
            f"{node.node.id_:80s} rerank_score={node.score:.4f} "
            f"raw_vector_dist={dist_str} cat={node.node.metadata.get('category')}"
        )

    _print_header("Final hits after category filter + distance threshold")
    filtered_nodes = CategoryFilterPostprocessor().postprocess_nodes(reranked_nodes, qb)
    final_nodes = DistanceThresholdPostprocessor(
        max_distance=settings.max_retrieval_distance
    ).postprocess_nodes(filtered_nodes, qb)
    if not final_nodes:
        print("(no hits survived - answer would be the no-relevant-context fallback)")
    for node in final_nodes:
        print(f"{node.node.id_:80s} cat={node.node.metadata.get('category')}")
        print(f"    {node.node.get_content()[:150]!r}")


if __name__ == "__main__":
    main()

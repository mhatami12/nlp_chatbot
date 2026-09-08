"""Runs the Step-2 parity test questions through the retrieval pipeline
(src/retrieval/retrieval.py) against the live collection.

Usage:
    python -m scripts.parity_test
"""
import json
import time

import chromadb

from src.config import settings

SCRATCHPAD_DIR = "/private/tmp/claude-501/-Users-maryamhatami-Desktop-University-Project-nlp-chatbot-nlp-chatbot/fae8c85a-a97d-41f2-8830-477c6bd87bad/scratchpad"

QUESTIONS = [
    "What is the application fee?",
    "what is application fee?",
    "Which mandatory modules are part of the program?",
    "What English proficiency proof is required?",
    "How many semesters and how many total ECTS?",
    "What's the weather on Mars?",
]


def _build_chroma_client() -> chromadb.ClientAPI:
    if settings.chroma_host:
        headers = (
            {"Authorization": f"Bearer {settings.chroma_api_key}"}
            if settings.chroma_api_key
            else None
        )
        return chromadb.HttpClient(
            host=settings.chroma_host,
            port=settings.chroma_port,
            ssl=settings.chroma_ssl,
            headers=headers,
        )
    return chromadb.PersistentClient(path=settings.db_dir)


def _record(question: str, result, elapsed: float) -> dict:
    return {
        "question": question,
        "answer": result.answer,
        "categories_used": result.categories_used,
        "sources": [
            {"source": h.source, "distance": h.distance, "category": h.category}
            for h in result.sources
        ],
        "elapsed_s": round(elapsed, 1),
    }


def run() -> list[dict]:
    from src.embeddings.embeddings import configure_llamaindex_embed_model
    from src.llm.model_provider import _resolve_device, configure_llamaindex_llm
    from src.retrieval.retrieval import answer_question

    client = _build_chroma_client()
    collection = client.get_collection(name=settings.collection_name)
    print(f"collection={collection.name!r} count={collection.count()}")

    device = _resolve_device(settings.device)
    configure_llamaindex_embed_model(device)
    configure_llamaindex_llm(device)
    print(f"resolved device: {device}")

    results = []
    for question in QUESTIONS:
        started = time.monotonic()
        result = answer_question(collection, question, settings.default_k)
        elapsed = time.monotonic() - started
        print(f"\n=== {question!r} ({elapsed:.1f}s) ===")
        print(result.answer)
        results.append(_record(question, result, elapsed))
    return results


def main() -> None:
    results = run()
    out_path = f"{SCRATCHPAD_DIR}/parity_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()

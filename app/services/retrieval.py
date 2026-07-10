import logging
from dataclasses import dataclass

import chromadb

from app.schemas import SourceHit
from app.services.generation import generate_answer

logger = logging.getLogger(__name__)


class EmptyCollectionError(Exception):
    """Raised when a query is attempted before any documents have been ingested."""


@dataclass
class AnswerResult:
    answer: str
    prompt: str
    sources: list[SourceHit]


def retrieve(collection: chromadb.Collection, question: str, k: int) -> list[SourceHit]:
    """Embeds the question and returns the k most similar chunks.

    This only reads from the already-persisted collection — it never fetches or
    re-embeds source documents, so it stays fast regardless of ingestion cost.
    """
    logger.info("Querying collection %r for top %d hit(s)", collection.name, k)
    results = collection.query(query_texts=[question], n_results=k)
    hits = [
        SourceHit(text=doc, source=meta["source"], distance=dist)
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )
    ]
    logger.info("Retrieved %d hit(s): sources=%s", len(hits), [hit.source for hit in hits])
    return hits


def build_prompt(question: str, hits: list[SourceHit]) -> str:
    logger.info("Building prompt from %d hit(s)", len(hits))
    context = "\n".join(f"- {hit.text}" for hit in hits)
    return (
        "Answer the user's question using ONLY the context below.\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\nAnswer:"
    )


def answer_question(collection: chromadb.Collection, question: str, k: int) -> AnswerResult:
    """Orchestrates a full retrieval pass: validate -> retrieve -> build prompt."""
    logger.info("Answering question: %r", question)
    if collection.count() == 0:
        logger.error("Collection is empty, cannot answer question")
        raise EmptyCollectionError("Collection is empty and automatic ingestion did not populate it.")

    hits = retrieve(collection, question, k)
    prompt = build_prompt(question, hits)
    answer = generate_answer(prompt)
    logger.info("Answer pipeline complete")
    return AnswerResult(answer=answer, prompt=prompt, sources=hits)

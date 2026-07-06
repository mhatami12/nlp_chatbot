import logging
from dataclasses import dataclass
from pathlib import Path

import chromadb

from app.config import settings

logger = logging.getLogger(__name__)


@dataclass
class IngestionResult:
    documents: int
    chunks: int


def load_documents(data_dir: Path) -> list[dict]:
    """Reads every .txt file in the data folder into a document dictionary."""
    logger.info("Loading documents from %s", data_dir.resolve())
    documents = []
    for path in sorted(data_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            documents.append({
                "id": path.stem,
                "text": text,
                "source": path.name,
            })
            logger.info("Loaded document %s (%d chars)", path.name, len(text))
        else:
            logger.info("Skipped empty document %s", path.name)
    if not documents:
        logger.error("No .txt files found in %s", data_dir.resolve())
        raise FileNotFoundError(
            f"No .txt files found in {data_dir.resolve()}. "
            "Add your documents there first."
        )
    logger.info("Loaded %d document(s) total", len(documents))
    return documents


def chunk_text(text: str, chunk_size: int = settings.chunk_size, overlap: int = settings.chunk_overlap) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        start += chunk_size - overlap
    return chunks


def ingest_documents(collection: chromadb.Collection, documents: list[dict]) -> int:
    """Chunks, embeds (via Chroma's built-in embedder), and upserts documents. Returns chunk count."""
    ids, texts, metadatas = [], [], []
    for doc in documents:
        doc_chunks = chunk_text(doc["text"])
        logger.info("Chunked %s into %d chunk(s)", doc["source"], len(doc_chunks))
        for i, chunk in enumerate(doc_chunks):
            ids.append(f"{doc['id']}_chunk{i}")
            texts.append(chunk)
            metadatas.append({"source": doc["source"]})

    logger.info("Upserting %d chunk(s) into collection %r", len(ids), collection.name)
    collection.upsert(ids=ids, documents=texts, metadatas=metadatas)
    logger.info("Upsert complete")
    return len(ids)


def run_ingestion(collection: chromadb.Collection, data_dir: Path) -> IngestionResult:
    """Orchestrates a full ingestion pass: load -> chunk -> store."""
    logger.info("Starting ingestion run")
    documents = load_documents(data_dir)
    chunks_stored = ingest_documents(collection, documents)
    logger.info(
        "Ingestion run complete: %d document(s), %d chunk(s)",
        len(documents),
        chunks_stored,
    )
    return IngestionResult(documents=len(documents), chunks=chunks_stored)

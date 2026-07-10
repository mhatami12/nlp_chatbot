import logging
from dataclasses import dataclass
from pathlib import Path

import chromadb

from app.config import settings
from app.services.web_loader import CrawlConfig, crawl_web_documents, load_source_urls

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


def load_all_documents(data_dir: Path) -> list[dict]:
    """Crawls from every configured seed URL, merging whatever pages are reachable.

    Each seed is treated as a starting point: internal uni-trier.de links found on
    a page are recursively followed up to the configured crawl depth. Local .txt
    files are only used as a fallback if nothing could be crawled.
    """
    urls = load_source_urls(settings.data_sources_file)
    documents = crawl_web_documents(urls, CrawlConfig.from_settings()) if urls else []
    if documents:
        logger.info("Using %d document(s) collected from crawling configured sources", len(documents))
        return documents

    logger.warning(
        "No configured sources were reachable; falling back to local data in %s",
        data_dir.resolve(),
    )
    return load_documents(data_dir)


def chunk_text(text: str, chunk_size: int = settings.chunk_size, overlap: int = settings.chunk_overlap) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        start += chunk_size - overlap
    return chunks


def ingest_documents(collection: chromadb.Collection, documents: list[dict]) -> int:
    """Chunks, embeds, and upserts documents in batches. Returns chunk count.

    Embedding is done as an explicit step (rather than left implicit inside
    `upsert`) so both stages can be batched instead of running per-document.
    """
    ids, texts, metadatas = [], [], []
    for doc in documents:
        doc_chunks = chunk_text(doc["text"])
        logger.info("Chunked %s into %d chunk(s)", doc["source"], len(doc_chunks))
        for i, chunk in enumerate(doc_chunks):
            ids.append(f"{doc['id']}_chunk{i}")
            texts.append(chunk)
            metadatas.append({"source": doc["source"]})

    if not ids:
        return 0

    max_batch_size = collection._client.get_max_batch_size()
    embedding_function = collection._embedding_function

    for start in range(0, len(ids), max_batch_size):
        end = start + max_batch_size
        batch_ids = ids[start:end]
        batch_texts = texts[start:end]
        batch_metadatas = metadatas[start:end]

        batch_embeddings = embedding_function(batch_texts)

        logger.info(
            "Upserting batch of %d chunk(s) (offset %d) into collection %r",
            len(batch_ids),
            start,
            collection.name,
        )
        collection.upsert(
            ids=batch_ids,
            embeddings=batch_embeddings,
            documents=batch_texts,
            metadatas=batch_metadatas,
        )

    logger.info("Upsert complete: %d chunk(s) total", len(ids))
    return len(ids)


def run_ingestion(collection: chromadb.Collection, data_dir: Path) -> IngestionResult:
    """Orchestrates a full ingestion pass: load -> chunk -> embed -> store."""
    logger.info("Starting ingestion run")
    documents = load_all_documents(data_dir)
    chunks_stored = ingest_documents(collection, documents)
    logger.info(
        "Ingestion run complete: %d document(s), %d chunk(s)",
        len(documents),
        chunks_stored,
    )
    return IngestionResult(documents=len(documents), chunks=chunks_stored)


def needs_ingestion(collection: chromadb.Collection) -> bool:
    """The knowledge base needs ingesting if it has no documents yet."""
    return collection.count() == 0


def ensure_ingested(collection: chromadb.Collection, data_dir: Path) -> IngestionResult | None:
    """Makes sure the knowledge base has documents in it, ingesting if empty.

    Called automatically before answering a question, so the knowledge base is
    built on first use without a separate ingestion step.
    """
    if not needs_ingestion(collection):
        logger.info("Knowledge base already has documents; skipping ingestion")
        return None

    logger.info("Knowledge base is empty; running ingestion")
    return run_ingestion(collection, data_dir)

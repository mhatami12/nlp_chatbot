import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from src.chunking.chunking import (
    chunk_text,
    extract_audience_specific_notes,
    extract_english_proficiency_facts,
    extract_fee_facts,
    extract_module_list_facts,
    find_evaluation_fee_source,
)
from src.config import settings

# Extractors that scan a single document's raw text for a specific fact pattern and
# synthesize one dense, self-contained chunk. Each fails closed (returns None) when
# its expected pattern isn't found, so most documents are unaffected.
# extract_fee_facts is handled separately (see ingest_documents) since it scans
# across all documents rather than one page at a time.
PER_DOCUMENT_FACT_EXTRACTORS = [extract_english_proficiency_facts, extract_module_list_facts]

if TYPE_CHECKING:
    import chromadb
from src.ingestion.web_loader import CrawlConfig, crawl_web_documents, load_source_urls

logger = logging.getLogger(__name__)

CHUNK_STRATEGY_VERSION = "paragraph_v8"


@dataclass
class IngestionResult:
    documents: int
    chunks: int


class RemoteSourcesUnavailableError(RuntimeError):
    """Raised when configured remote sources cannot be reached during a refresh."""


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


def load_all_documents(data_dir: Path, allow_local_fallback: bool = True) -> list[dict]:
    """Crawls from every configured seed URL, merging whatever pages are reachable.

    Each seed is treated as a starting point: internal uni-trier.de links found on
    a page are recursively followed up to the configured crawl depth. Local .txt
    files are only used as a fallback if nothing could be crawled.
    """
    sources = load_source_urls(settings.data_sources_file)
    documents = crawl_web_documents(sources, CrawlConfig.from_settings()) if sources else []
    if documents:
        logger.info("Using %d document(s) collected from crawling configured sources", len(documents))
        return documents

    if sources and not allow_local_fallback:
        raise RemoteSourcesUnavailableError(
            "Configured web sources were unreachable during refresh; keeping the existing knowledge base."
        )

    logger.warning(
        "No configured sources were reachable; falling back to local data in %s",
        data_dir.resolve(),
    )
    return load_documents(data_dir)


def _clear_collection(collection: "chromadb.Collection") -> None:
    """Delete all existing chunks before re-ingestion to prevent stale fragments."""
    existing = collection.get(include=[])
    ids = existing.get("ids", []) if existing else []
    if ids:
        collection.delete(ids=ids)


def _needs_reingestion_for_chunk_strategy(collection: "chromadb.Collection") -> bool:
    """Detect old collections that were built before chunk strategy metadata existed."""
    try:
        sample = collection.peek(limit=1)
        metadatas = sample.get("metadatas", []) if sample else []
        if not metadatas:
            return False
        metadata = metadatas[0] or {}
        current_strategy = metadata.get("chunk_strategy")
        return current_strategy != CHUNK_STRATEGY_VERSION
    except Exception as exc:
        logger.warning("Could not validate chunk strategy metadata; skipping forced re-ingestion: %s", exc)
        return False


def ingest_documents(collection: "chromadb.Collection", documents: list[dict]) -> int:
    """Chunks, embeds, and upserts documents in batches. Returns chunk count.

    Embedding is done as an explicit step (rather than left implicit inside
    `upsert`) so both stages can be batched instead of running per-document.
    
    Also stores category metadata for improved retrieval filtering.
    """
    ids, texts, metadatas = [], [], []

    combined_fee_facts = extract_fee_facts(documents)
    if combined_fee_facts:
        source_doc = find_evaluation_fee_source(documents) or {}
        logger.info("Synthesized combined fee-facts chunk from %d document(s)", len(documents))
        ids.append("fee_facts_combined_chunk0")
        texts.append(combined_fee_facts)
        metadatas.append({
            "source": source_doc.get("source", "synthesized:fee-facts"),
            "category": "tuition",
            "url": source_doc.get("url", ""),
            "chunk_strategy": CHUNK_STRATEGY_VERSION,
            "synthesized": True,
        })

    for doc in documents:
        cleaned_text, audience_notes = extract_audience_specific_notes(doc["text"])
        doc_chunks = chunk_text(cleaned_text)
        synthesized_facts = [
            fact for fact in (extractor(doc["text"]) for extractor in PER_DOCUMENT_FACT_EXTRACTORS) if fact
        ]
        if synthesized_facts:
            logger.info("Synthesized %d fact chunk(s) for %s", len(synthesized_facts), doc["source"])
        if audience_notes:
            logger.info(
                "Extracted %d audience-specific note(s) for %s: %s",
                len(audience_notes), doc["source"], [n["audience"] for n in audience_notes],
            )
        doc_chunks = doc_chunks + synthesized_facts
        logger.info("Chunked %s into %d chunk(s) [category: %s]",
                    doc["source"], len(doc_chunks), doc.get("category", "general"))
        for i, chunk in enumerate(doc_chunks):
            ids.append(f"{doc['id']}_chunk{i}")
            texts.append(chunk)
            metadatas.append({
                "source": doc["source"],
                "category": doc.get("category", "general"),
                "url": doc.get("url", doc["source"]),
                "chunk_strategy": CHUNK_STRATEGY_VERSION,
                "synthesized": chunk in synthesized_facts,
            })
        for i, note in enumerate(audience_notes):
            ids.append(f"{doc['id']}_audience_{note['audience']}_{i}")
            texts.append(note["text"])
            metadatas.append({
                "source": doc["source"],
                "category": doc.get("category", "general"),
                "url": doc.get("url", doc["source"]),
                "chunk_strategy": CHUNK_STRATEGY_VERSION,
                "synthesized": False,
                "audience": note["audience"],
            })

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


def run_ingestion(
    collection: "chromadb.Collection",
    data_dir: Path,
    allow_local_fallback: bool = True,
) -> IngestionResult:
    """Orchestrates a full ingestion pass: load -> chunk -> embed -> store."""
    logger.info("Starting ingestion run")
    documents = load_all_documents(data_dir, allow_local_fallback=allow_local_fallback)
    _clear_collection(collection)
    chunks_stored = ingest_documents(collection, documents)
    logger.info(
        "Ingestion run complete: %d document(s), %d chunk(s)",
        len(documents),
        chunks_stored,
    )
    return IngestionResult(documents=len(documents), chunks=chunks_stored)


def needs_ingestion(collection: "chromadb.Collection") -> bool:
    """The knowledge base needs ingesting if it has no documents yet."""
    return collection.count() == 0


def ensure_ingested(collection: "chromadb.Collection", data_dir: Path) -> IngestionResult | None:
    """Makes sure the knowledge base has documents in it, ingesting if empty.

    Called automatically before answering a question, so the knowledge base is
    built on first use without a separate ingestion step.
    """
    if not needs_ingestion(collection):
        if _needs_reingestion_for_chunk_strategy(collection):
            logger.info(
                "Detected legacy chunk strategy in collection; rebuilding knowledge base with %s",
                CHUNK_STRATEGY_VERSION,
            )
            try:
                return run_ingestion(collection, data_dir, allow_local_fallback=False)
            except RemoteSourcesUnavailableError as exc:
                logger.warning("Skipping refresh: %s", exc)
                return None
        logger.info("Knowledge base already has documents; skipping ingestion")
        return None

    logger.info("Knowledge base is empty; running ingestion")
    return run_ingestion(collection, data_dir)

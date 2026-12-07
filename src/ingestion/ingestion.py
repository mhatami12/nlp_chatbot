import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from src.chunking.chunking import (
    chunk_text,
    extract_audience_specific_notes,
    extract_fee_facts,
    extract_module_list_facts,
    extract_program_duration_facts,
    find_evaluation_fee_source,
    find_program_duration_source,
)
from src.config import settings
from src.retrieval.corpus_frequency import invalidate_cache as invalidate_corpus_frequency_cache

# Extractors that scan a single document's raw text for a specific fact pattern and
# synthesize one dense, self-contained chunk. Each fails closed (returns None) when
# its expected pattern isn't found, so most documents are unaffected.
# extract_fee_facts is handled separately (see ingest_documents) since it scans
# across all documents rather than one page at a time.
# extract_english_proficiency_facts is no longer used (2026-10-12): it was written when the
# proof-of-English page was cut into many small fragments. With section-aware chunking the page
# is 3 chunks in page order, and the synthesized summary (with wording not on the page, e.g.
# "accepted as proof with no additional score requirement", and without the MOI rule) became
# the chunk the model answered from - dropping MOI, the TOEFL report rules and the exemptions.
PER_DOCUMENT_FACT_EXTRACTORS = [extract_module_list_facts]

if TYPE_CHECKING:
    import chromadb
from src.ingestion.web_loader import CrawlConfig, crawl_web_documents, load_source_urls
from src.ingestion.structured_html import DOCUMENT_TYPE as WEB_PAGE_DOCUMENT_TYPE
from src.ingestion.structured_html import build_structured_html_chunks
from src.ingestion.structured_pdf import (
    DOCUMENT_TYPES,
    build_structured_chunks,
    chunk_id,
    structured_metadata,
)

logger = logging.getLogger(__name__)

CHUNK_STRATEGY_VERSION = "paragraph_v9"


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
    """Delete all existing chunks before re-ingestion to prevent stale fragments.

    TODO: this wipes the ENTIRE collection, including any manually-ingested chunks
    (see scripts/ingest_manual_qa.py) - there's no automatic recovery. Re-run
    scripts/ingest_manual_qa.py after any full re-ingestion to restore them.
    """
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


def _declared_source_categories(data_sources_file: Path) -> dict[str, str]:
    """Maps each data_sources.yaml source URL to its explicitly declared category.

    Sources without an explicit category (plain URL strings, or a mapping entry
    with no `category:` key) are excluded - there's no declared value to compare
    the live collection against for those, so they can never register as "drift".
    """
    return {
        source.url: source.category
        for source in load_source_urls(data_sources_file)
        if source.category
    }


def _needs_reingestion_for_category_drift(
    collection: "chromadb.Collection", data_sources_file: Path
) -> bool:
    """Detects a source whose data_sources.yaml-declared category no longer matches
    what's actually stored on that source's chunks in the live collection - e.g. the
    collection was built by an older crawl that mis-detected a category before a
    detection-logic fix landed, or an operator changed a source's declared category
    in data_sources.yaml without forcing a re-ingestion. Synthesized fact chunks
    (see PER_DOCUMENT_FACT_EXTRACTORS / combined_fee_facts in ingest_documents) are
    excluded from the comparison: their category is deliberately hardcoded to the
    fact's own domain (e.g. a fee fact chunk tagged "tuition") independent of the
    source page's general declared category, so treating that as drift would be a
    false positive.
    """
    declared_categories = _declared_source_categories(data_sources_file)
    if not declared_categories:
        return False

    for url, declared_category in declared_categories.items():
        try:
            result = collection.get(where={"url": url}, include=["metadatas"])
        except Exception as exc:
            logger.warning("Could not check category drift for %s; skipping: %s", url, exc)
            continue
        stored_categories = {
            metadata.get("category")
            for metadata in (result.get("metadatas") or [])
            if not (metadata or {}).get("synthesized")
        }
        if stored_categories and stored_categories != {declared_category}:
            logger.info(
                "Category drift detected for %s: data_sources.yaml declares %r, "
                "collection has %s",
                url, declared_category, stored_categories,
            )
            return True
    return False


def _document_type(url: str) -> str:
    return DOCUMENT_TYPES[url] if url in DOCUMENT_TYPES else WEB_PAGE_DOCUMENT_TYPE


def _structured_chunks(doc: dict) -> list[tuple[str, dict]] | None:
    """Structure-aware chunks for the few PDFs whose output was verified by hand
    (structured_pdf.DOCUMENT_TYPES) and for uni-trier.de web pages (structured_html);
    None for everything else.

    Fails closed: any problem (layout not recognised, a word missing from the structured
    output, ...) logs a warning and returns None, so the document goes through the
    normal chunk_text() path exactly as before.
    """
    url = doc.get("url")
    try:
        if url in DOCUMENT_TYPES and doc.get("pdf_bytes"):
            return build_structured_chunks(doc["pdf_bytes"], DOCUMENT_TYPES[url])
        if doc.get("html_bytes"):
            return build_structured_html_chunks(doc["html_bytes"], url)
        return None
    except Exception as exc:
        logger.warning("Structured extraction failed for %s; using normal chunking: %s", url, exc)
        return None


def _excluded_section(doc: dict, extra: dict) -> bool:
    """True if the chunk's section title contains one of the exclude_sections of its
    data_sources.yaml entry (case-insensitive). Structured chunks only: plain chunks have no
    section title. Page-level chunks have the section "(page)"."""
    section = (extra.get("section") or "").lower()
    return any(pattern.lower() in section for pattern in doc.get("exclude_sections") or ())


def contact_cards(doc: dict) -> list[str]:
    """An English chunk for a page that data_sources.yaml names as a contact (contact_name + label).
    The study advisory and the dean's office pages are German ("Studienberatung", "Dekanat"), so
    "who is the contact person for NLP?" and "who is the dean of the faculty?" never retrieved them
    (2026-11-26); this chunk gives such questions the name and the page."""
    name, label = doc.get("contact_name"), doc.get("label") or ""
    if not name:
        return []
    # question-shaped, like the curated Q&A entries: "Contact: Contact Dean of Faculty II" stayed
    # beyond the distance threshold for "who is the dean of the faculty?" (0.51). One card per
    # question of the entry: all questions in one card put "who is the dean?" at 0.4527, just
    # beyond the threshold
    questions = doc.get("questions") or [f"Who is the contact for: {label}?"]
    # the model copies the answer line literally, and URLs are cut from answers (the page is shown
    # as the source link): "A: <label>: <name>. Contact details: <url>" came out as "... Contact
    # details" with nothing after it, so the answer is one clean sentence and the URL stays out
    return [f"{label}\nQ: {q}\nA: {name}. The contact details are on the page linked below." for q in questions]


def _with_scope(doc: dict, metadata: dict) -> dict:
    """scope and note of the page's data_sources.yaml entry. The note ("General information for all
    study programmes ...") is shown to the model in front of the page's text (format_context) but is
    NOT part of the embedded chunk text: in the text, "MSc Natural Language Processing" in the notes
    made both application pages match almost every NLP question (2026-11-23 run: 68 changed sources)."""
    if doc.get("scope"):
        metadata["scope"] = doc["scope"]
    if doc.get("note"):
        metadata["source_note"] = doc["note"]
    return metadata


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

    combined_duration_facts = extract_program_duration_facts(documents)
    if combined_duration_facts:
        duration_source_doc = find_program_duration_source(documents) or {}
        logger.info("Synthesized combined program-duration chunk from %d document(s)", len(documents))
        ids.append("program_duration_facts_combined_chunk0")
        texts.append(combined_duration_facts)
        metadatas.append({
            "source": duration_source_doc.get("source", "synthesized:program-duration"),
            "category": "programs",
            "url": duration_source_doc.get("url", ""),
            "chunk_strategy": CHUNK_STRATEGY_VERSION,
            "synthesized": True,
        })

    for doc in documents:
        cleaned_text, audience_notes = extract_audience_specific_notes(doc["text"])
        structured = _structured_chunks(doc)
        if structured is not None:
            # Replaces only the plain text chunks of this document. doc["text"] is
            # unchanged, so fact extractors / audience notes / categories behave as before.
            logger.info("Structured chunking for %s: %d chunk(s)", doc["source"], len(structured))
            for i, (chunk, extra) in enumerate(structured):
                # skipped after numbering, so the kept chunks keep their ids
                if _excluded_section(doc, extra):
                    continue
                ids.append(chunk_id(doc["url"], i))
                texts.append(chunk)
                metadatas.append(_with_scope(doc, structured_metadata(
                    doc["url"], doc.get("category", "general"), _document_type(doc["url"]),
                    extra, CHUNK_STRATEGY_VERSION,
                )))
            doc_chunks = []
        else:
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
            metadatas.append(_with_scope(doc, {
                "source": doc["source"],
                "category": doc.get("category", "general"),
                "url": doc.get("url", doc["source"]),
                "chunk_strategy": CHUNK_STRATEGY_VERSION,
                "synthesized": chunk in synthesized_facts,
            }))
        for i, card in enumerate(contact_cards(doc)):
            ids.append(f"{doc['id']}_contact_card{i}")
            texts.append(card)
            metadatas.append(_with_scope(doc, {
                "source": doc["source"],
                "category": doc.get("category", "general"),
                "url": doc.get("url", doc["source"]),
                "chunk_strategy": CHUNK_STRATEGY_VERSION,
                "synthesized": True,
                # the cards of one page say the same: one slot in the retrieval results
                "dedupe_key": f"{doc['id']}_contact_card",
            }))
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

    if settings.translate_german_chunks:
        from src.ingestion.translation import english_companions

        extra_ids, extra_texts, extra_metadatas = english_companions(ids, texts, metadatas)
        ids, texts, metadatas = ids + extra_ids, texts + extra_texts, metadatas + extra_metadatas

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
    """Orchestrates a full ingestion pass: load -> chunk -> embed -> store.

    TODO: this calls _clear_collection(), which wipes the entire collection
    including any manually-ingested chunks (see scripts/ingest_manual_qa.py) -
    with no automatic recovery. Re-run scripts/ingest_manual_qa.py after any
    full re-ingestion (whether triggered here, via ensure_ingested()'s drift
    checks, or manually) to restore them.
    """
    logger.info("Starting ingestion run")
    documents = load_all_documents(data_dir, allow_local_fallback=allow_local_fallback)
    _clear_collection(collection)
    chunks_stored = ingest_documents(collection, documents)
    invalidate_corpus_frequency_cache()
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
        if _needs_reingestion_for_category_drift(collection, settings.data_sources_file):
            logger.info(
                "Detected category drift between data_sources.yaml and the live collection; "
                "rebuilding knowledge base to resync categories"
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

"""Corpus-wide word document-frequency, for filtering generic keyword-search terms
in src/retrieval/retrieval.py's _extract_keywords() - a word that shows up in a
large fraction of chunks regardless of topic (e.g. "university", "degree") makes a
poor $contains discriminator no matter what part of speech or entity type it is,
so this replaces guessing at a fixed stopword list with a threshold computed from
what the actual corpus looks like.

Computing this is a full collection scan, so it's cached in memory rather than
re-run per request. The cache has no TTL: it's invalidated explicitly by
invalidate_cache(), which src/ingestion/ingestion.py calls once a re-ingestion
finishes, since that's the only event that can change corpus-wide frequencies -
a TTL would either recompute needlessly often between ingestions or go stale
right after one.
"""
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import chromadb

_WORD_PATTERN = re.compile(r"[a-zA-Z]+")

# word (lowercased) -> fraction of chunks it appears in at least once.
_document_frequency_cache: dict[str, float] | None = None
# Lowercased chunk texts backing the cache above, kept alongside it so a
# multi-word candidate (e.g. a two-word named entity) can still be scored by
# substring containment without a second full collection fetch.
_chunk_texts_cache: list[str] | None = None


def _tokenize(text: str) -> set[str]:
    return {w.lower() for w in _WORD_PATTERN.findall(text) if len(w) > 2}


def compute_document_frequencies(collection: "chromadb.Collection") -> tuple[dict[str, float], list[str]]:
    """Scans every chunk in the collection once. Returns (word -> document-frequency
    ratio, lowercased chunk texts) - the texts are returned alongside so callers
    needing multi-word phrase frequency don't have to re-fetch the collection.
    """
    result = collection.get(include=["documents"])
    documents = result.get("documents") or []
    total = len(documents)
    if total == 0:
        return {}, []

    lowered_texts = [doc.lower() for doc in documents]
    counts: dict[str, int] = {}
    for text in lowered_texts:
        for word in _tokenize(text):
            counts[word] = counts.get(word, 0) + 1

    return {word: count / total for word, count in counts.items()}, lowered_texts


def _ensure_cache(collection: "chromadb.Collection") -> None:
    global _document_frequency_cache, _chunk_texts_cache
    if _document_frequency_cache is None:
        _document_frequency_cache, _chunk_texts_cache = compute_document_frequencies(collection)


def get_document_frequency(word: str, collection: "chromadb.Collection") -> float:
    """Document-frequency ratio for a single lowercased word, computing and caching
    the corpus-wide scan on first use. Returns 0.0 for a word never seen in the
    corpus (rather than KeyError), since an unseen word is trivially a good
    discriminator, not an error case.
    """
    _ensure_cache(collection)
    return (_document_frequency_cache or {}).get(word.lower().strip(), 0.0)


def get_phrase_document_frequency(phrase: str, collection: "chromadb.Collection") -> float:
    """Document-frequency ratio for a multi-word phrase (e.g. a named entity span),
    scored by substring containment rather than the precomputed single-word map -
    entity phrases are rare among keyword candidates, so this is a linear scan over
    the already-cached chunk texts rather than a second precomputation pass.
    """
    _ensure_cache(collection)
    texts = _chunk_texts_cache or []
    if not texts:
        return 0.0
    lowered_phrase = phrase.lower().strip()
    matches = sum(1 for text in texts if lowered_phrase in text)
    return matches / len(texts)


def invalidate_cache() -> None:
    """Clears the cached frequencies so the next lookup recomputes from scratch.
    Call after any re-ingestion changes what's in the collection.
    """
    global _document_frequency_cache, _chunk_texts_cache
    _document_frequency_cache = None
    _chunk_texts_cache = None

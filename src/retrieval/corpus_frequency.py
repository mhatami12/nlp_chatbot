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
    _ensure_cache(collection)
    return (_document_frequency_cache or {}).get(word.lower().strip(), 0.0)


def get_phrase_document_frequency(phrase: str, collection: "chromadb.Collection") -> float:
    _ensure_cache(collection)
    texts = _chunk_texts_cache or []
    if not texts:
        return 0.0
    lowered_phrase = phrase.lower().strip()
    matches = sum(1 for text in texts if lowered_phrase in text)
    return matches / len(texts)


def get_vocabulary(collection: "chromadb.Collection") -> tuple[dict[str, float], int]:
    # every word of the knowledge base (lowercased, letters only, 3+ letters) with its
    # document-frequency ratio, and the number of chunks; used by spelling.correct_typos
    _ensure_cache(collection)
    return _document_frequency_cache or {}, len(_chunk_texts_cache or [])


def invalidate_cache() -> None:
    global _document_frequency_cache, _chunk_texts_cache
    _document_frequency_cache = None
    _chunk_texts_cache = None

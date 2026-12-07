"""A readable, step-by-step log of one question.

Every step is one log record: a separator line, the step number and title, one line that says
what the numbers mean, then one line per chunk:

    ----------------------------------------------------------------------------------------------------
    [2] VECTOR SEARCH (bge-m3 embedding in ChromaDB) - 25 closest chunks, 0.21s
        query: 'how can i apply?'
        distance = cosine distance between question and chunk: lower = closer (above 0.45 is dropped in step 6)
         1. dist 0.312 | /en/studies/application-admission/... | Application: Applicants ...

Steps: 1 rewrite, 2 vector search, 3 keyword search, 4 fusion, 5 rerank, 6 filter (= the context),
7 prompt, 8 answer. A multi-part question repeats steps 2-6 for every sub-question.
"""
import logging

logger = logging.getLogger("src.pipeline")

REWRITE, VECTOR_SEARCH, KEYWORD_SEARCH, FUSION, RERANK, FILTER, PROMPT, ANSWER = range(1, 9)

SEPARATOR = "-" * 100
CHUNK_TEXT_CHARS = 90
SOURCE_CHARS = 60
SHOWN_CHUNKS = 25      # vector and keyword search: chunks shown per search (the pool size is 25)


def step(number: int, title: str, lines: list[str]) -> None:
    body = "\n".join(f"    {line}" for line in lines)
    logger.info("\n%s\n[%d] %s\n%s", SEPARATOR, number, title, body)


def source_of(metadata: dict | None) -> str:
    """Where a chunk comes from: the page path on uni-trier.de, another URL, or a Q&A entry id."""
    metadata = metadata or {}
    source = str(metadata.get("url") or metadata.get("source") or "?")
    for prefix in ("https://www.uni-trier.de", "https://"):
        if source.startswith(prefix):
            source = source[len(prefix):]
            break
    return source if len(source) <= SOURCE_CHARS else "..." + source[-(SOURCE_CHARS - 3):]


def chunk_line(rank: int, number: str, metadata: dict | None, text: str, mark: str = "") -> str:
    """' 1. dist 0.312 | <source> | <start of the text>' (mark: e.g. 'KEPT' in front)."""
    text = " ".join(text.split())
    if len(text) > CHUNK_TEXT_CHARS:
        text = text[:CHUNK_TEXT_CHARS] + "..."
    return f"{mark:<6}{rank:>2}. {number} | {source_of(metadata)} | {text}"


def distance_text(metadata: dict | None, key: str) -> str:
    distance = (metadata or {}).get(key)
    return "dist   -  " if distance is None else f"dist {distance:.3f}"

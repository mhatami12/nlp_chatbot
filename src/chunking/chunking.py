import re

from src.config import settings


def _split_long_paragraph(paragraph: str, chunk_size: int, overlap: int) -> list[str]:
    """Split very long paragraphs while trying to preserve sentence boundaries."""
    if len(paragraph) <= chunk_size:
        return [paragraph]

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", paragraph) if s.strip()]
    if len(sentences) <= 1:
        # Fallback when no sentence boundaries are available.
        chunks = []
        start = 0
        step = max(1, chunk_size - overlap)
        while start < len(paragraph):
            chunks.append(paragraph[start : start + chunk_size].strip())
            start += step
        return [c for c in chunks if c]

    chunks = []
    current = ""
    for sentence in sentences:
        candidate = sentence if not current else f"{current} {sentence}"
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            chunks.append(current.strip())
        current = sentence

    if current:
        chunks.append(current.strip())

    return chunks


def chunk_text(text: str, chunk_size: int = settings.chunk_size, overlap: int = settings.chunk_overlap) -> list[str]:
    """Chunk text by paragraph first to avoid mid-word/mid-sentence fragments."""
    normalized = re.sub(r"\r\n?", "\n", text).strip()
    if not normalized:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", normalized) if p.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        paragraph_chunks = _split_long_paragraph(paragraph, chunk_size, overlap)
        for paragraph_chunk in paragraph_chunks:
            candidate = paragraph_chunk if not current else f"{current}\n\n{paragraph_chunk}"
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current.strip())
                current = paragraph_chunk

    if current:
        chunks.append(current.strip())

    return chunks

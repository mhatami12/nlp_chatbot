"""LlamaIndex-based hybrid retrieval pipeline: keyword+vector hybrid
search, category-aware filtering, and a distance-threshold cutoff that
declines to answer instead of forcing a response from irrelevant context.

Built on LlamaIndex's retriever/postprocessor primitives (see
src/retrieval/postprocessors.py for the two custom NodePostprocessors),
with embedding-model setup in src/embeddings/embeddings.py, LLM setup in
src/llm/model_provider.py, and vector-store wiring in
src/vectordb/chroma_client.py.

This module also owns the deterministic, text-only answer-correction
helpers below (_strip_fabricated_amounts, _strip_fabricated_ects_conversion,
_ensure_mandatory_module_list_complete): they operate purely on the
generated answer text and retrieved hits, independent of retrieval
mechanics, so they live alongside the orchestration that calls them.
"""
import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever, VectorIndexRetriever
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

from src.api.schemas import SourceHit
from src.chunking.chunking import extract_mandatory_module_entries
from src.config import settings
from src.prompts.prompts import build_prompt
from src.retrieval.postprocessors import (
    CategoryFilterPostprocessor,
    DistanceThresholdPostprocessor,
    _detect_question_categories,
)
from src.vectordb.chroma_client import build_llamaindex_vector_index

if TYPE_CHECKING:
    import chromadb

logger = logging.getLogger(__name__)


class EmptyCollectionError(Exception):
    """Raised when a query is attempted before any documents have been ingested."""


NO_RELEVANT_CONTEXT_ANSWER = (
    "I don't have information about that in the University of Trier knowledge base, "
    "so I can't answer this question."
)


@dataclass
class AnswerResult:
    answer: str
    prompt: str
    sources: list[SourceHit]
    categories_used: list[str] = None

    def __post_init__(self):
        if self.categories_used is None:
            self.categories_used = []


# Minimal stopword list for cheap keyword extraction (no model call).
_KEYWORD_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "what", "which", "who", "whom", "how", "why",
    "when", "where", "can", "could", "will", "would", "should", "shall",
    "may", "might", "must", "i", "you", "he", "she", "it", "we", "they",
    "my", "your", "his", "her", "its", "our", "their", "this", "that",
    "these", "those", "of", "in", "on", "at", "to", "for", "with",
    "about", "as", "by", "from", "and", "or", "but", "if", "not", "no",
    "so", "than", "then", "there", "here",
}

import spacy

nlp = spacy.load("en_core_web_sm")


def _extract_keywords(question: str, max_keywords: int = 6) -> list[str]:
    doc = nlp(question)

    keywords = []

    # 1. Named Entities
    for ent in doc.ents:
        text = ent.text.lower().strip()

        if len(text) > 2 and text not in _KEYWORD_STOPWORDS:
            keywords.append(text)

    # 2. Important POS tags
    important_pos = {"NOUN", "PROPN", "ADJ"}

    for token in doc:
        word = token.text.lower().strip()

        if (
            token.pos_ in important_pos
            and len(word) > 2
            and word not in _KEYWORD_STOPWORDS
            and word.isalpha()
        ):
            keywords.append(word)

    # 3. Remove duplicates while preserving order
    unique_keywords = []

    for keyword in keywords:
        if keyword not in unique_keywords:
            unique_keywords.append(keyword)

    return unique_keywords[:max_keywords]


AMOUNT_VALUE_PATTERN = re.compile(
    r"(?:[$€£]\s*\d+(?:[.,]\d+)?)|(?:\b\d+(?:[.,]\d+)?\s*(?:€|eur|euros?|usd|dollars?|gbp|pounds?)\b)",
    re.IGNORECASE,
)
_AMOUNT_DIGITS_PATTERN = re.compile(r"\d+(?:[.,]\d+)?")


def _normalize_amount_digits(amount_text: str) -> str:
    match = _AMOUNT_DIGITS_PATTERN.search(amount_text)
    return match.group(0) if match else amount_text


def _extract_amount_mentions(hits: list[SourceHit]) -> list[str]:
    mentions: list[str] = []
    for hit in hits:
        normalized_text = re.sub(r"\s+", " ", hit.text)
        for match in AMOUNT_VALUE_PATTERN.findall(normalized_text):
            cleaned = match.strip()
            if cleaned and cleaned not in mentions:
                mentions.append(cleaned)
    return mentions


def _strip_fabricated_amounts(hits: list[SourceHit], answer: str) -> str:
    """Deletes any sentence in the answer that states a specific currency amount not
    found anywhere in the retrieved context - observed failure mode: the model
    prepending a fabricated "$0" sentence even when context expresses "no fee" as a
    plain negation rather than a numeral, which survives even an explicit
    verbatim-quoting instruction in the system prompt (verbatim-quoting only
    constrains how real numbers get copied, not whether the model invents one to
    stand in for a negation). Removes the whole sentence rather than just the digit,
    so a broken fragment isn't left behind in its place.

    Fails safe: if every sentence would be removed, returns the answer unchanged
    rather than returning an empty string.
    """
    genuine_digit_values = {_normalize_amount_digits(a) for a in _extract_amount_mentions(hits)}
    if not genuine_digit_values:
        return answer

    sentences = re.split(r"(?<=[.!?])\s+", answer.strip())
    kept = []
    for sentence in sentences:
        amount_matches = AMOUNT_VALUE_PATTERN.findall(sentence)
        if amount_matches and not any(
            _normalize_amount_digits(match) in genuine_digit_values for match in amount_matches
        ):
            logger.info("Dropping sentence with fabricated amount not found in context: %r", sentence)
            continue
        kept.append(sentence)

    if not kept:
        return answer
    return " ".join(kept)


_LATEX_MARKER_PATTERN = re.compile(r"\\\[|\\frac|\\text\{")
_CONVERSION_VERB_PATTERN = re.compile(
    r"\b(?:equals?|correspond\w*|conversion|divide[sd]?|multipl\w*|convert\w*)\b", re.IGNORECASE
)
_ECTS_WORD_PATTERN = re.compile(r"\bECTS\b", re.IGNORECASE)


def _is_fabricated_conversion_segment(segment: str) -> bool:
    """A segment is treated as a fabricated ECTS<->LP conversion if it contains a
    LaTeX-style formula, OR mentions ECTS alongside a conversion verb (equals,
    corresponds, divide, multiply, ...) - deliberately not also requiring the literal
    text "LP", since the observed fabrications phrase the invented ratio in terms of
    "credits" ("10 credits correspond to one semester") without ever spelling out "LP".
    ECTS never appears anywhere in the source data, so any attempt to relate it to
    anything via a conversion verb is fabricated regardless of the exact wording used.
    """
    if _LATEX_MARKER_PATTERN.search(segment):
        return True
    return bool(_ECTS_WORD_PATTERN.search(segment) and _CONVERSION_VERB_PATTERN.search(segment))


def _strip_fabricated_ects_conversion(answer: str) -> str:
    """Removes any sentence or paragraph that invents an ECTS<->LP conversion formula
    or performs arithmetic to translate between them - confirmed (see investigation)
    that no such conversion factor exists anywhere in the source data (ECTS never
    appears in any raw source page, only LP), so any segment presenting one is
    fabricated by definition, even if its resulting number happens to coincide with a
    real LP figure elsewhere in context - a system-prompt instruction telling the model
    not to do this was confirmed present in the literal prompt but did not reliably
    stop the model from doing it anyway, so this is a deterministic backstop rather
    than relying on prompt compliance alone.

    Splits on BOTH blank lines and sentence-ending punctuation, not just one or the
    other: a fabrication can show up as its own blank-line-separated paragraph (with a
    LaTeX block), or as a second sentence glued onto the correct answer with no line
    break at all ("...120 LP overall. Since 1 LP equals 6 ECTS credits, the total
    would be 120 * 6 = 720 ECTS.").

    Unlike _strip_fabricated_amounts, this doesn't cross-check the resulting number
    against genuine context values: the presence of a conversion apparatus at all is
    the reliable fabrication signal, not whether its output happens to look plausible.

    Once a fabricated-conversion segment is found, any later segment that still names
    an ECTS figure is dropped too, since that number is a product of the same invented
    reasoning even if presented as a plain "therefore" conclusion.

    Fails safe: if every segment would be removed, returns the answer unchanged rather
    than returning an empty string.
    """
    segments = [s for s in re.split(r"\n\s*\n+|(?<=[.!?])\s+", answer.strip()) if s.strip()]
    kept = []
    conversion_seen = False
    for segment in segments:
        if _is_fabricated_conversion_segment(segment):
            conversion_seen = True
            logger.info("Dropping fabricated ECTS<->LP conversion segment: %r", segment)
            continue
        if conversion_seen and _ECTS_WORD_PATTERN.search(segment):
            logger.info("Dropping ECTS conclusion downstream of fabricated conversion: %r", segment)
            continue
        kept.append(segment)

    if not kept:
        return answer
    return " ".join(kept)


MANDATORY_MODULES_QUESTION_PATTERN = re.compile(
    r"\b(mandatory|compulsory|required)\b[^.?!\n]*\bmodules?\b|\bpflichtmodule",
    re.IGNORECASE,
)


def _question_asks_about_mandatory_modules(question: str) -> bool:
    return bool(MANDATORY_MODULES_QUESTION_PATTERN.search(question))


def _ensure_mandatory_module_list_complete(question: str, hits: list[SourceHit], answer: str) -> str:
    """Rebuilds the answer directly from the synthesized Pflichtmodule chunk when the
    model's summary drops one of the five mandatory modules or miscounts the total -
    confirmed (see investigation) to happen even though the complete, verified list is
    present in context: a second, vaguer chunk about "ten mandatory core courses" from
    an unrelated overview page is also retrieved, and the model has been observed to
    truncate the real 5-module list to four items and misstate the total instead of
    using the correct chunk. Only ever uses module names/credits pulled verbatim from
    the synthesized chunk, never a fabricated one.
    """
    if not _question_asks_about_mandatory_modules(question):
        return answer

    for hit in hits:
        entries = extract_mandatory_module_entries(hit.text)
        if not entries:
            continue
        if all(name in answer for _, name, _ in entries):
            return answer

        total_lp = sum(int(lp) for _, _, lp in entries)
        lines = ["The mandatory modules (Pflichtmodule) are:"]
        lines.extend(f"{nr}. {name} ({lp} LP)" for nr, name, lp in entries)
        lines.append(f"Together these {len(entries)} modules total {total_lp} LP (credit points).")
        return "\n".join(lines)

    return answer


class ChromaKeywordRetriever(BaseRetriever):
    """Full-corpus $contains keyword search - the keyword half of hybrid search.

    The $contains filter shape mirrors, but can't literally reuse, a
    vector-search re-ranking pass: this needs to search the full corpus
    independently. It is fused with the vector retriever below by
    QueryFusionRetriever.

    Chroma's $contains is a boolean substring filter with no relevance score
    of its own, so this fetches every match unranked and unlimited (no
    `limit=` on the get() call - a limit there would truncate in whatever
    arbitrary order Chroma returns matches in, potentially dropping the most
    relevant one before we ever see it), scores each by how many times the
    matched keywords occur in it, and only truncates to similarity_top_k
    *after* sorting by that score. Fusion (see _build_fusion_retriever) now
    min-max normalizes this score against this retriever's own list before
    weighting it low relative to the vector retriever, so it only ever acts
    as a minor tie-breaker - but it still needs a real internal ranking
    rather than a flat tie that left result order at the mercy of Chroma's
    internal
    ordering (confirmed via the parity test: a generic overview-page chunk
    was outranking the actual proof-of-english-language-proficiency page
    because it happened to come back first from Chroma, not because it
    matched better).

    Match strength is counted with a case-insensitive \\b word-boundary
    regex, not a raw substring count. Chroma's $contains itself is a plain
    substring filter, which let a lowercased short acronym like "ects"
    (from "ECTS") false-positive-match completely unrelated pages purely
    because they contained ordinary words ending in those four letters -
    "proj-ects", "eff-ects", "cont-acts" is a near miss but "aspects" /
    "projects" both contain "ects" verbatim. A page about "Research &
    Projects" scored as a top keyword hit for an ECTS question purely from
    "projects" appearing three times, confirmed by inspecting that chunk's
    raw text directly. Word-boundary scoring reduces that page's score for
    "ects" to zero, and documents whose only $contains hit turns out to be
    such an artifact (total match strength 0 across all keywords) are
    dropped entirely rather than returned as a zero-relevance "match".
    """

    def __init__(self, collection: "chromadb.Collection", similarity_top_k: int):
        self._collection = collection
        self._similarity_top_k = similarity_top_k
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        keywords = _extract_keywords(query_bundle.query_str)
        logger.info(f"Retrieving keywords: {keywords}")
        if not keywords:
            return []

        where_document = ( {"$contains": keywords[0]}
            if len(keywords) == 1
            else {"$or": [{"$contains": kw} for kw in keywords]}
        )
        logger.info(f"where document: {where_document}")
        try:
            result = self._collection.get(where_document=where_document,include=["documents", "metadatas"],)
        except Exception as exc:
            logger.warning("Keyword retrieval failed (continuing with vector-only results): %s", exc)
            return []

        scored_nodes = []
        for doc_id, text, metadata in zip(result["ids"], result["documents"], result["metadatas"]):
            match_strength = sum(
                len(re.findall(rf"\b{re.escape(kw)}\b", text, re.IGNORECASE)) for kw in keywords
            )
            if match_strength == 0:
                # Chroma's $contains fetched this as a candidate via a raw
                # substring hit (e.g. "ects" inside "projects"), but no
                # keyword actually occurs in it as a whole word - not a real
                # keyword match, so don't return it as one.
                continue
            node = TextNode(id_=doc_id, text=text, metadata=metadata or {})
            logger.info(f"Retrieving node: {node}")
            scored_nodes.append(NodeWithScore(node=node, score=float(match_strength)))
        logger.info(f"score_node: {scored_nodes}")
        scored_nodes.sort(key=lambda n: n.score, reverse=True)
        return scored_nodes[: self._similarity_top_k]


class ScoreThresholdVectorRetriever(BaseRetriever):
    """Vector-only leg of hybrid search: VectorIndexRetriever with
    DistanceThresholdPostprocessor applied immediately to its own (real,
    pre-fusion) similarity scores. See DistanceThresholdPostprocessor's
    docstring for why the threshold has to be enforced here rather than as a
    query-engine-level postprocessor.
    """

    def __init__(self, index: VectorStoreIndex, similarity_top_k: int, max_distance: float):
        self._inner = VectorIndexRetriever(index=index, similarity_top_k=similarity_top_k)
        self._distance_postprocessor = DistanceThresholdPostprocessor(max_distance=max_distance)
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        nodes = self._inner.retrieve(query_bundle)
        return self._distance_postprocessor.postprocess_nodes(nodes, query_bundle)


def _build_fusion_retriever(collection: "chromadb.Collection", k: int) -> QueryFusionRetriever:
    index = build_llamaindex_vector_index(collection)

    vector_retriever = ScoreThresholdVectorRetriever(
        index=index,
        similarity_top_k=k * 2,
        max_distance=settings.max_retrieval_distance,
    )
    keyword_retriever = ChromaKeywordRetriever(collection=collection, similarity_top_k=k * 2)

    return QueryFusionRetriever(
        retrievers=[vector_retriever, keyword_retriever],
        # RECIPROCAL_RANK ranks purely by list position, discarding how close the
        # underlying scores actually are - confirmed via the parity test to let a
        # single incidental keyword hit (e.g. "semesters" appearing, entirely
        # coincidentally, in an admission-deadline or exam-retake chunk that has
        # nothing to do with the question) out-vote the genuinely best vector
        # result, since a node present in *both* lists sums two rank-scores
        # while the best vector-only node only gets one. RELATIVE_SCORE instead
        # min-max normalizes each retriever's real scores and scales by
        # retriever_weights before summing, so the keyword signal can nudge a
        # tie but can no longer arithmetically overtake a vector result that's
        # clearly stronger. retriever_weights is silently ignored in
        # RECIPROCAL_RANK mode (see fusion_retriever.py's
        # _reciprocal_rerank_fusion) - RELATIVE_SCORE is required for it to do
        # anything at all.
        mode=FUSION_MODES.RELATIVE_SCORE,
        retriever_weights=[0.8, 0.2],  # vector is the primary signal; keyword is a minority tie-breaker
        similarity_top_k=k,
        num_queries=1,  # no LLM query-expansion - fuse exactly the two signals we have
        use_async=False,
    )


def _node_to_source_hit(node_with_score: NodeWithScore) -> SourceHit:
    metadata = node_with_score.node.metadata or {}
    # Not a true cosine distance once fusion has run (fused nodes carry a
    # weighted, min-max-normalized relative-score, not exp(-distance)) -
    # informational only.
    score = node_with_score.score
    return SourceHit(
        text=node_with_score.node.get_content(),
        source=metadata.get("source", ""),
        distance=float(score) if score is not None else float("nan"),
        category=metadata.get("category", "general"),
        url=metadata.get("url", ""),
    )


def retrieve(
    collection: "chromadb.Collection", question: str, k: int | None = None
) -> tuple[list[SourceHit], list[str]]:
    """Fused hybrid search, then category filtering. Returns (hits, categories_used)."""
    k = k or settings.default_k
    retriever = _build_fusion_retriever(collection, k)
    query_bundle = QueryBundle(question)

    nodes = retriever.retrieve(query_bundle)
    categories_used = _detect_question_categories(question)
    nodes = CategoryFilterPostprocessor().postprocess_nodes(nodes, query_bundle)

    hits = [_node_to_source_hit(n) for n in nodes]
    logger.info("Retrieved %d hit(s) via LlamaIndex hybrid pipeline", len(hits))
    return hits, categories_used


def answer_question(collection: "chromadb.Collection", question: str, k: int | None = None) -> AnswerResult:
    """Orchestrates a full retrieval pass: validate -> hybrid retrieve ->
    category filter -> empty-context short circuit (never forces an answer
    from irrelevant context) -> build_prompt -> Settings.llm.chat -> answer
    fabrication guards.
    """
    logger.info("Answering question via LlamaIndex pipeline: %r", question)
    if collection.count() == 0:
        raise EmptyCollectionError("Collection is empty and automatic ingestion did not populate it.")

    hits, categories_used = retrieve(collection, question, k)

    if not hits:
        logger.info(
            "No chunks passed the distance threshold (%.4f); declining to answer: %r",
            settings.max_retrieval_distance,
            question,
        )
        return AnswerResult(
            answer=NO_RELEVANT_CONTEXT_ANSWER,
            prompt="[No chunk was relevant enough to pass the distance threshold; the LLM was not queried.]",
            sources=[],
            categories_used=categories_used,
        )

    chat_prompt = build_prompt(question, hits)
    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content=chat_prompt.system),
        ChatMessage(role=MessageRole.USER, content=chat_prompt.user),
    ]
    response = Settings.llm.chat(messages)
    answer = (response.message.content or "").strip()
    answer = _strip_fabricated_amounts(hits, answer)
    answer = _strip_fabricated_ects_conversion(answer)
    answer = _ensure_mandatory_module_list_complete(question, hits, answer)

    return AnswerResult(
        answer=answer,
        prompt=chat_prompt.as_text(),
        sources=hits,
        categories_used=categories_used,
    )

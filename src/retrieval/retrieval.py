import logging
import math
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever, VectorIndexRetriever
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from sentence_transformers import CrossEncoder

from src.api.schemas import SourceHit
from src.chunking.chunking import extract_mandatory_module_entries
from src.config import settings
from src.llm.model_provider import _resolve_device
from src.prompts.prompts import SUBQUESTION_NOT_ANSWERED, ChatPrompt, build_prompt
from src.retrieval.accepted_items import list_question
from src.retrieval.conflicts import conflicting_pages, with_conflict_note
from src.retrieval.multipart import (
    NOTHING_COVERED_TEXT,
    _SENTENCE_BOUNDARY,
    answer_multipart,
    quote_relevant_context,
    decompose_question,
    grounded_lines,
    is_multipart,
    merge_hits,
    retrieve_contexts,
    with_accepted_list,
    without_absence_no,
    without_programme_not_among,
    without_other_groups,
)
from src.retrieval.postprocessors import (
    VECTOR_DISTANCE_METADATA_KEY,
    CategoryFilterPostprocessor,
    DistanceThresholdPostprocessor,
    RelevancePostprocessor,
    _detect_question_categories,
)
from src.vectordb.chroma_client import build_llamaindex_vector_index

if TYPE_CHECKING:
    import chromadb

logger = logging.getLogger(__name__)


class EmptyCollectionError(Exception):
    """Raised when a query is attempted before any documents have been ingested."""


# Same single message as an answer with nothing grounded (see multipart.NOTHING_COVERED_TEXT).
NO_RELEVANT_CONTEXT_ANSWER = NOTHING_COVERED_TEXT


@dataclass
class AnswerResult:
    answer: str
    prompt: str
    sources: list[SourceHit]
    categories_used: list[str] = None
    multipart: bool = False       # answered item by item - every item carries its own "Source:" link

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

from src.retrieval.corpus_frequency import get_document_frequency, get_phrase_document_frequency

nlp = spacy.load("en_core_web_sm")

_MAX_KEYWORD_DOCUMENT_FREQUENCY = 0.05


def _is_too_common(candidate: str, collection: "chromadb.Collection") -> bool:
    frequency = (
        get_phrase_document_frequency(candidate, collection)
        if " " in candidate
        else get_document_frequency(candidate, collection)
    )
    return frequency > _MAX_KEYWORD_DOCUMENT_FREQUENCY


def _extract_keywords(
    question: str,
    max_keywords: int = 6,
    collection: "chromadb.Collection | None" = None,
) -> list[str]:
    doc = nlp(question)

    keywords: list[str] = []

    excluded_gpe_token_texts = {
        token.text.lower().strip()
        for ent in doc.ents
        if ent.label_ == "GPE"
        for token in ent
    }

    # 1. Named Entities (non-GPE)
    for ent in doc.ents:
        if ent.label_ == "GPE":
            continue

        text = ent.text.lower().strip()

        if len(text) > 2 and text not in _KEYWORD_STOPWORDS:
            keywords.append(text)

    # 2. Important POS tags
    #
    # Include VERB as well as NOUN/PROPN because action-oriented questions
    # such as "How can I apply?" may contain no useful noun.
    important_pos = {"NOUN", "PROPN", "VERB"}

    # Generic verbs are usually poor lexical discriminators.
    generic_verbs = {
        "be",
        "have",
        "do",
        "get",
        "make",
        "go",
        "come",
        "know",
        "want",
        "need",
        "like",
        "think",
        "see",
        "look",
        "find",
        "tell",
        "give",
        "take",
        "let",
        "ask",
        "say",
        "mean",
        "show",
        "use",
    }

    for token in doc:
        word = token.text.lower().strip()

        if (
            token.pos_ in important_pos
            and len(word) > 2
            and word not in _KEYWORD_STOPWORDS
            and word not in excluded_gpe_token_texts
            and word.isalpha()
        ):
            if token.pos_ == "VERB" and word in generic_verbs:
                continue

            keywords.append(word)

    # 3. Remove duplicates while preserving order
    unique_keywords: list[str] = []
    seen: set[str] = set()

    for keyword in keywords:
        if keyword not in seen:
            seen.add(keyword)
            unique_keywords.append(keyword)

    # Keep a copy before corpus-frequency filtering so that an aggressive
    # frequency filter cannot make the keyword retriever completely empty.
    pre_frequency_filter_keywords = unique_keywords.copy()

    # 4. Corpus-wide document-frequency filter
    if collection is not None and unique_keywords:
        unique_keywords = [
            keyword
            for keyword in unique_keywords
            if not _is_too_common(keyword, collection)
        ]

        # Fallback: preserve the extracted keywords if the corpus-wide
        # filter removes everything.
        if not unique_keywords:
            unique_keywords = pre_frequency_filter_keywords

    # 5. Limit number of keywords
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



_SENTENCE_SPLIT = re.compile(r"((?<=[.!?])\s+)")


def _split_keeping_separators(text: str, pattern: re.Pattern = _SENTENCE_SPLIT) -> list[tuple[str, str]]:
    """[(separator_before, segment), ...]; `pattern` must capture the separator."""
    pieces = pattern.split(text)
    return list(zip([""] + pieces[1::2], pieces[0::2]))


def _join_kept(items: list[tuple[str, str, bool]]) -> str:
    """items: (separator_before, segment, keep). Returns the kept segments, re-joined."""
    out, carry = "", ""
    # (newlines, length): on a tie in newlines, " " must win over "" - otherwise the
    # space after every sentence is lost ("semester.Due to ...").
    def strongest(a: str, b: str) -> str:
        return max(a, b, key=lambda x: (x.count("\n"), len(x)))

    for sep, segment, keep in items:
        carry = strongest(carry, sep)
        if not segment.strip():
            continue
        if keep:
            out += (carry if out else "") + segment
            carry = ""
    return out

_ECTS_SEGMENT_SPLIT = re.compile(r"(\n\s*\n+|(?<=[.!?])\s+)")


def _strip_fabricated_amounts(hits: list[SourceHit], answer: str) -> str:
    genuine_digit_values = {_normalize_amount_digits(a) for a in _extract_amount_mentions(hits)}
    if not genuine_digit_values:
        return answer

    items = []
    for sep, sentence in _split_keeping_separators(answer.strip()):
        amount_matches = AMOUNT_VALUE_PATTERN.findall(sentence)
        keep = not (amount_matches and not any(
            _normalize_amount_digits(match) in genuine_digit_values for match in amount_matches
        ))
        if not keep:
            logger.info("Dropping sentence with fabricated amount not found in context: %r", sentence)
        items.append((sep, sentence, keep))

    if not any(keep for _, _, keep in items):
        return answer
    return _join_kept(items)


_LATEX_MARKER_PATTERN = re.compile(r"\\\[|\\frac|\\text\{")
_CONVERSION_VERB_PATTERN = re.compile(
    r"\b(?:equals?|correspond\w*|conversion|divide[sd]?|multipl\w*|convert\w*)\b", re.IGNORECASE
)
_ECTS_WORD_PATTERN = re.compile(r"\bECTS\b", re.IGNORECASE)


def _is_fabricated_conversion_segment(segment: str) -> bool:
    if _LATEX_MARKER_PATTERN.search(segment):
        return True
    return bool(_ECTS_WORD_PATTERN.search(segment) and _CONVERSION_VERB_PATTERN.search(segment))


def _strip_fabricated_ects_conversion(answer: str) -> str:
    items = []
    conversion_seen = False
    for sep, segment in _split_keeping_separators(answer.strip(), _ECTS_SEGMENT_SPLIT):
        keep = True
        if not segment.strip():
            pass
        elif _is_fabricated_conversion_segment(segment):
            conversion_seen = True
            keep = False
            logger.info("Dropping fabricated ECTS<->LP conversion segment: %r", segment)
        elif conversion_seen and _ECTS_WORD_PATTERN.search(segment):
            keep = False
            logger.info("Dropping ECTS conclusion downstream of fabricated conversion: %r", segment)
        items.append((sep, segment, keep))

    if not any(keep and segment.strip() for _, segment, keep in items):
        return answer
    return _join_kept(items)


_FALSE_ACKNOWLEDGMENT_PATTERN = re.compile(
    r"\bthank you\b[^.?!]{0,80}"
    r"\b(?:for\s+(?:providing|sharing|including)|for\s+your)\b[^.?!]{0,80}"
    r"\b(?:application\s+id|date\s+of\s+birth|matriculation\s+number|"
    r"registration\s+number|student\s+id(?:\s+number)?|id\s+number)\b",
    re.IGNORECASE,
)
_ID_LIKE_NUMBER_PATTERN = re.compile(r"\d{4,}")
_DATE_LIKE_PATTERN = re.compile(
    r"\b\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}\b|"
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2}"
    r"(?:st|nd|rd|th)?,?\s*\d{0,4}\b",
    re.IGNORECASE,
)


def _sentence_falsely_acknowledges_user_detail(sentence: str, question: str) -> bool:
    if not _FALSE_ACKNOWLEDGMENT_PATTERN.search(sentence):
        return False
    return not (_ID_LIKE_NUMBER_PATTERN.search(question) or _DATE_LIKE_PATTERN.search(question))


def _strip_false_acknowledgment_of_user_details(answer: str, question: str) -> str:
    items = []
    for sep, sentence in _split_keeping_separators(answer.strip()):
        keep = not _sentence_falsely_acknowledges_user_detail(sentence, question)
        if not keep:
            logger.info("Dropping false acknowledgment-of-user-detail sentence: %r", sentence)
        items.append((sep, sentence, keep))

    if not any(keep for _, _, keep in items):
        return answer
    return _join_kept(items)


MANDATORY_MODULES_QUESTION_PATTERN = re.compile(
    r"\b(mandatory|compulsory|required)\b[^.?!\n]*\bmodules?\b|\bpflichtmodule",
    re.IGNORECASE,
)


def _question_asks_about_mandatory_modules(question: str) -> bool:
    return bool(MANDATORY_MODULES_QUESTION_PATTERN.search(question))


def _ensure_mandatory_module_list_complete(question: str, hits: list[SourceHit], answer: str) -> str:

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


# manual-qa:23 ("after enrollment, can I apply for late arrival due to a visa delay")
# and manual-qa:10 ("visa delayed - can I enroll late") describe related but distinct
# scenarios - see build_prompt's cross-entry synthesis instruction in
# src/prompts/prompts.py. Confirmed (see investigation) that even an explicit,
# example-driven prompt instruction to pull relevant facts from other retrieved
# entries does not reliably make the model include manual-qa:10's grace-period figure
# when manual-qa:23 is the top-ranked/primary source, so this is a deterministic
# backstop rather than relying on prompt compliance alone (same rationale as
# _strip_fabricated_ects_conversion). Narrowly scoped to this one chunk-id pair, not a
# general blend-everything mechanism, to avoid the blending/fabrication risk a broader
# rule would carry (see §9.2/§9.3).
RELATED_ENTRY_FACT_PRIMARY_SOURCE = "manual-qa:23"
RELATED_ENTRY_FACT_SECONDARY_SOURCE = "manual-qa:10"
RELATED_ENTRY_FACT_MARKER = "two to three weeks"


def _ensure_related_entry_facts_included(answer: str, hits: list[SourceHit]) -> str:
    if not hits or hits[0].source != RELATED_ENTRY_FACT_PRIMARY_SOURCE:
        return answer
    if RELATED_ENTRY_FACT_MARKER in answer.lower():
        return answer

    secondary_hit = next(
        (h for h in hits if h.source == RELATED_ENTRY_FACT_SECONDARY_SOURCE), None
    )
    if secondary_hit is None:
        return answer

    secondary_answer = secondary_hit.text.split("\nA:", 1)[-1].strip()
    sentences = re.split(r"(?<=[.!?])\s+", secondary_answer)
    grace_period_sentence = next(
        (s.strip() for s in sentences if RELATED_ENTRY_FACT_MARKER in s.lower()), None
    )
    if grace_period_sentence is None:
        return answer

    return (
        f"{answer.rstrip()}\n\n"
        "Note: that specific policy is about formally applying for late-arrival status "
        "after enrollment. If you are instead referring to simply arriving a little "
        "later than the semester start, a related but different situation applies: "
        f"{grace_period_sentence}"
    )

_SEMESTER_NAMES = {"Wi": "winter", "Su": "summer"}
_URL_PATTERN = re.compile(r"https?://\S+")
_SEMESTER_PAIR = re.compile(r"\b(Wi|Su)\s*(?:/|\+|and|&)\s*(Wi|Su)\b(?:\s+(?:semesters?|terms?))?")
# "winter semester (Wi)" / "Winter semester (Sem.: Wi)": the abbreviation in brackets adds nothing
_SEMESTER_REDUNDANT = re.compile(r"\b(winter|summer)\s+semester\s*\((?:Sem\.?\s*:?\s*)?(Wi|Su)\)", re.IGNORECASE)
_SEMESTER_IN_PARENS = re.compile(r"\((Wi|Su)\)")
_SEMESTER_AFTER_IN = re.compile(r"\bin\s+(Wi|Su)\b(?!\s+(?:semester|term))")
_SEMESTER_SINGLE = re.compile(r"\b(Wi|Su)\b(\s+(?:semesters?|terms?)\b)?")


def _expand_semester_text(text: str) -> str:
    text = _SEMESTER_PAIR.sub(
        lambda m: f"{_SEMESTER_NAMES[m.group(1)]} and {_SEMESTER_NAMES[m.group(2)]} semesters", text)
    # "the winter semester (Wi)" -> "the winter semester" (the abbreviation adds nothing)
    text = _SEMESTER_REDUNDANT.sub(
        lambda m: m.group(0) if _SEMESTER_NAMES[m.group(2)] != m.group(1).lower()
        else m.group(0)[: m.group(0).rfind("(")].rstrip(), text)
    text = _SEMESTER_IN_PARENS.sub(lambda m: f"({_SEMESTER_NAMES[m.group(1)]} semester)", text)
    text = _SEMESTER_AFTER_IN.sub(lambda m: f"in the {_SEMESTER_NAMES[m.group(1)]} semester", text)
    return _SEMESTER_SINGLE.sub(
        lambda m: _SEMESTER_NAMES[m.group(1)] + (m.group(2) or " semester"), text)


def _expand_semester_abbreviations(answer: str) -> str:
    """"Wi" -> winter semester, "Su" -> summer semester; URLs are left untouched."""
    out, last = [], 0
    for url in _URL_PATTERN.finditer(answer):
        out.append(_expand_semester_text(answer[last:url.start()]))
        out.append(url.group(0))
        last = url.end()
    out.append(_expand_semester_text(answer[last:]))
    return "".join(out)



# No URL inside the answer text (2026-10-12: the model copied the markdown link of
# manual-qa:23 into its sentence - "contact the Admissions Office ([Trier University ...]
# (https://www.uni-trier.de/...)) directly"). Links are shown only as source chips: the
# chip under a single answer and the "Source: <url>" lines under multi-part items, which
# are kept. A markdown link keeps its label verbatim, a bare URL is dropped together with
# a dangling "see" / "at" / ":" in front of it. Done in code, after grounding and the guards.
_MARKDOWN_LINK = re.compile(r"\[([^\]\n]+)\]\(\s*(?:https?://|mailto:|www\.)[^)\s]*\s*\)")
_BARE_URL = re.compile(
    r"(?P<pre>(?:\s+(?:see|visit|at|under|on|via|here))?\s*:?\s*)"
    r"(?P<open>[(<]?)(?P<url>(?:https?://|www\.)[^\s)\]>]+)(?P<close>[)>]?)",
    re.IGNORECASE,
)


def _drop_bare_url(match: re.Match) -> str:
    url = match.group("url")
    punctuation = url[len(url.rstrip(".,;:!?")):]
    rest = match.string[match.end():]
    if punctuation or not rest.strip():
        # the URL ends the sentence: drop it with its "see" / "at" / ":" lead-in
        return punctuation
    # inside a sentence: keep one space so the words around it stay apart
    return " " if match.group("pre") else ""


_SOURCE_LINE = re.compile(r"^\s*Source:\s")


# The label put on a semester's own period at ingestion (src/ingestion/structured_html.py). A
# sentence repeating it is about when the semester runs, never an answer: 2026-11-23 "When does the
# application period for the summer semester end?" began "... ends on September 30th, which is the
# end of the semester and not an application deadline" before giving the real deadlines.
_SEMESTER_PERIOD_ECHO = re.compile(r"not an application deadline", re.IGNORECASE)


def _strip_semester_period_sentences(answer: str) -> str:
    lines = []
    for line in answer.split("\n"):
        if not _SEMESTER_PERIOD_ECHO.search(line):
            lines.append(line)
            continue
        kept = [s for s in _SENTENCE_BOUNDARY.split(line) if not _SEMESTER_PERIOD_ECHO.search(s)]
        if kept:
            lines.append(" ".join(kept))
    return "\n".join(lines).strip() or answer


_DANGLING_AVAILABLE = re.compile(
    r",?\s+(?:which|that)\s+(?:is|are)\s+(?:available|accessible)(?:\s+online)?(?=[.!?])",
    re.IGNORECASE)


def _strip_urls_from_text(answer: str) -> str:
    """Removes URLs from the answer text; "Source: <url>" lines stay (they become chips)."""
    lines = []
    for line in answer.split("\n"):
        if _SOURCE_LINE.match(line):
            lines.append(line)
            continue
        cleaned = _MARKDOWN_LINK.sub(lambda m: m.group(1), line)
        cleaned = _BARE_URL.sub(_drop_bare_url, cleaned)
        if cleaned == line:
            lines.append(line)                            # no URL: the line stays exactly as it was
            continue
        # only lines that had a URL: brackets left empty, double spaces, ", ." after the cut
        cleaned = re.sub(r"\(\s*\)", "", cleaned)
        # double spaces inside the line, not the indent of a nested list item ("  - APS Certificate
        # ... (url)" became " - APS ...", one step out of its list, 2026-12-01)
        indent = cleaned[:len(cleaned) - len(cleaned.lstrip(" \t"))]
        cleaned = indent + re.sub(r"[ \t]{2,}", " ", cleaned[len(indent):])
        cleaned = re.sub(r"\s+([.,;:!?)])", r"\1", cleaned)
        cleaned = re.sub(r"[,;:]+(?=[.!?])", "", cleaned).rstrip()
        # "the study plan, which is available at <url>." left "..., which is available."
        # (2026-12-07): the clause only pointed at the link, which is a chip now
        cleaned = _DANGLING_AVAILABLE.sub("", cleaned)
        logger.info("URL guard: %r -> %r", line[:160], cleaned[:160])
        if line.strip() and not cleaned.strip(" -*•:"):
            continue                                      # the line was only a URL
        lines.append(cleaned)
    return "\n".join(lines)

class ChromaKeywordRetriever(BaseRetriever):

    def __init__(self, collection: "chromadb.Collection", similarity_top_k: int):
        self._collection = collection
        self._similarity_top_k = similarity_top_k
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        keywords = _extract_keywords(query_bundle.query_str, collection=self._collection)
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
        scored_nodes.sort(key=lambda n: n.score, reverse=True)
        scored_nodes = diverse_candidates(scored_nodes, self._similarity_top_k)
        logger.info("score_node (keyword leg, %d node(s)):%s", len(scored_nodes), _format_scored_nodes(scored_nodes))
        return scored_nodes


_CANDIDATE_OVERFETCH = 3


def diverse_candidates(nodes: list[NodeWithScore], limit: int) -> list[NodeWithScore]:
    """The best node of each dedupe_key, at most settings.max_augmented_candidates augmented
    ones, `limit` in all (input best first).

    The paraphrases of one e-mail question (up to ~15 per question, all with the same dedupe_key)
    sit close together in the embedding space: 2026-11-30 the 25 vector candidates for an
    eligibility e-mail were all augmented chunks, so the official "Prerequisites" section never
    reached the reranker (the max_augmented_hits cap only applies after it)."""
    kept, seen, augmented = [], set(), 0
    for node in nodes:
        metadata = node.node.metadata or {}
        key = metadata.get("dedupe_key") or node.node.node_id
        if key in seen:
            continue
        if metadata.get("augmented"):
            if augmented >= settings.max_augmented_candidates:
                continue
            augmented += 1
        seen.add(key)
        kept.append(node)
        if len(kept) == limit:
            break
    return kept


class VectorDistanceTaggingRetriever(BaseRetriever):

    def __init__(self, index: VectorStoreIndex, similarity_top_k: int):
        self._top_k = similarity_top_k
        self._inner = VectorIndexRetriever(index=index, similarity_top_k=similarity_top_k * _CANDIDATE_OVERFETCH)
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        nodes = diverse_candidates(self._inner.retrieve(query_bundle), self._top_k)
        for node in nodes:
            # ChromaVectorStore encodes similarity as exp(-distance); invert it
            # back to the real distance (see DistanceThresholdPostprocessor).
            if node.score is not None and node.score > 0:
                node.node.metadata[VECTOR_DISTANCE_METADATA_KEY] = -math.log(node.score)
        logger.info("score_node (vector leg, %d node(s)):%s", len(nodes), _format_scored_nodes(nodes))
        return nodes


def _format_scored_nodes(nodes: list[NodeWithScore]) -> str:

    lines = []
    for n in nodes:
        metadata = n.node.metadata or {}
        distance = metadata.get(VECTOR_DISTANCE_METADATA_KEY)
        score = "-" if n.score is None else f"{n.score:.3f}"
        text = " ".join(n.node.get_content().split())
        if len(text) > _LOG_TEXT_CHARS:
            text = text[:_LOG_TEXT_CHARS] + "..."
        lines.append(f"\n    score={score} distance={'-' if distance is None else f'{distance:.3f}'} "
                     f"{metadata.get('url') or metadata.get('source', '')}"
                     f"\n        {text}")
    return "".join(lines)


_LOG_TEXT_CHARS = 200   # chunk text shown per node in the score_node logs


def _build_fusion_retriever(collection: "chromadb.Collection") -> QueryFusionRetriever:

    index = build_llamaindex_vector_index(collection)
    pool_size = settings.rerank_candidate_pool_size

    vector_retriever = VectorDistanceTaggingRetriever(index=index, similarity_top_k=pool_size)
    keyword_retriever = ChromaKeywordRetriever(collection=collection, similarity_top_k=pool_size)

    return QueryFusionRetriever(
        retrievers=[vector_retriever, keyword_retriever],
        mode=FUSION_MODES.RELATIVE_SCORE,
        retriever_weights=[0.8, 0.2],  # vector is the primary signal; keyword is a minority tie-breaker
        similarity_top_k=pool_size,
        num_queries=1,  # no LLM query-expansion - fuse exactly the two signals we have
        use_async=False,
    )


# Local, CPU/MPS-friendly cross-encoder - no server or API dependency. Loaded
# once at import time (same pattern as the spaCy `nlp` model above) rather than
# per-request, since model loading dominates latency far more than a single
# rerank call does.
# reranker_max_length (None = the model's own 512 tokens) caps each (question, chunk) pair; the
# cost grows with it, which matters on CPU.
_reranker = CrossEncoder(settings.reranker_model, device=_resolve_device(settings.device),
                         max_length=settings.reranker_max_length)


def _rerank_nodes(question: str, nodes: list[NodeWithScore], top_n: int) -> list[NodeWithScore]:
    if not nodes:
        return []
    pairs = [(question, node.node.get_content()) for node in nodes]
    started = time.monotonic()
    scores = _reranker.predict(pairs, show_progress_bar=False)
    logger.info("Reranked %d candidate(s) in %.2fs", len(pairs), time.monotonic() - started)
    reranked = sorted(zip(nodes, scores), key=lambda pair: pair[1], reverse=True)
    # one chunk per dedupe key: a German chunk and its English companion (the companion's
    # dedupe_key is the original's id), or the paraphrases of one curated question, would otherwise
    # fill the k slots with the same content
    kept, seen, augmented = [], set(), 0
    for node, score in reranked:
        metadata = node.node.metadata or {}
        key = metadata.get("dedupe_key") or node.node.node_id
        if key in seen:
            continue
        if metadata.get("augmented"):
            # augmented email Q&A complements the official pages, it must not crowd them out
            if augmented >= settings.max_augmented_hits:
                continue
            augmented += 1
        seen.add(key)
        kept.append(NodeWithScore(node=node.node, score=float(score)))
        if len(kept) == top_n:
            break
    return kept


def _node_to_source_hit(node_with_score: NodeWithScore) -> SourceHit:
    metadata = node_with_score.node.metadata or {}
    # Cross-encoder relevance score, not a true cosine distance (see
    # _rerank_nodes) - informational only, higher is better rather than lower.
    score = node_with_score.score
    return SourceHit(
        text=node_with_score.node.get_content(),
        source=metadata.get("source", ""),
        distance=float(score) if score is not None else float("nan"),
        category=metadata.get("category", "general"),
        url=metadata.get("url", ""),
        chunk_id=node_with_score.node.node_id or "",
        note=metadata.get("source_note", ""),
        scope=metadata.get("scope", ""),
    )


def _filter_reranked_nodes(nodes: list[NodeWithScore], query_bundle: QueryBundle) -> list[NodeWithScore]:
    # distance threshold first, category filter second: the category filter falls back to all
    # nodes only when none matches, so filtering by category first could keep only matching but
    # distant chunks and drop the one close chunk ("Is TOEFL accepted?" was filtered to
    # "admission" and lost the English proficiency page at distance 0.415, 2026-11-22)
    # relevance (cross-encoder score, or a very close vector distance) first, category filter second
    nodes = RelevancePostprocessor().postprocess_nodes(nodes, query_bundle)
    return CategoryFilterPostprocessor().postprocess_nodes(nodes, query_bundle)


def retrieve(
    collection: "chromadb.Collection", question: str, k: int | None = None
) -> tuple[list[SourceHit], list[str]]:
    k = k or settings.default_k
    # the search uses the question in lower case, so that "How"/"how" or "Natural"/"natural"
    # give the same embedding, the same keywords and therefore the same sources
    question = question.lower()
    retriever = _build_fusion_retriever(collection)
    query_bundle = QueryBundle(question)

    started = time.monotonic()
    candidate_nodes = retriever.retrieve(query_bundle)
    logger.info("Hybrid search (embedding + vector + keyword) took %.2fs", time.monotonic() - started)
    reranked_nodes = _rerank_nodes(question, candidate_nodes, top_n=k)

    categories_used = _detect_question_categories(question)
    nodes = _filter_reranked_nodes(reranked_nodes, query_bundle)

    hits = [_node_to_source_hit(n) for n in nodes]
    logger.info(
        "Retrieved %d hit(s) via LlamaIndex hybrid pipeline (reranked from %d candidate(s))",
        len(hits),
        len(candidate_nodes),
    )
    return hits, categories_used


# A long e-mail-like message with no "?" sub-questions: its background (interests, motivation)
# outweighs the actual request in the embedding. Load test id 2 (2026-11-30, "I have a Bachelor's
# degree in Chinese Literature ... I would like to know if I am eligible") retrieved the
# programme's "Competences" and "Course content" sections instead of its "Prerequisites".
LONG_MESSAGE_CHARS = 300
_REQUEST_CUE = re.compile(
    r"\?|\b(?:would like to (?:know|ask|inquire|enquire)|wanted to (?:know|ask)|want to (?:know|ask)"
    r"|wonder(?:ing)?|inquir|enquir|could you|can you|please (?:let|tell|advise|confirm|inform)"
    r"|let me know|whether|am i eligible|eligib)",
    re.IGNORECASE,
)
_MESSAGE_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def request_sentences(message: str) -> str:
    """The sentences of a long message that ask for something ("" for a short message)."""
    if len(message) < LONG_MESSAGE_CHARS:
        return ""
    sentences = [s.strip() for s in _MESSAGE_SENTENCE.split(" ".join(message.split()))]
    asking = [s for s in sentences if _REQUEST_CUE.search(s)]
    return " ".join(asking) if asking and len(asking) < len(sentences) else ""


def _focused_first(focused: list[SourceHit], general: list[SourceHit], limit: int) -> list[SourceHit]:
    merged, seen = [], set()
    for hit in [*focused, *general]:
        key = hit.chunk_id or (hit.url, hit.text)
        if key not in seen:
            seen.add(key)
            merged.append(hit)
    return merged[:limit]


def _chat(prompt: ChatPrompt) -> str:
    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content=prompt.system),
        ChatMessage(role=MessageRole.USER, content=prompt.user),
    ]
    started = time.monotonic()
    response = Settings.llm.chat(messages)
    logger.info("LLM call took %.2fs", time.monotonic() - started)
    _log_stop_reason(response)
    return (response.message.content or "").strip()


def _log_stop_reason(response) -> None:

    try:
        raw = response.raw if isinstance(response.raw, dict) else {}
        if "choices" not in raw:
            return
        finish_reason = raw["choices"][0].get("finish_reason")
        n_tokens = (raw.get("usage") or {}).get("completion_tokens", "?")
        if finish_reason == "length":
            logger.warning("LLM stopped WITHOUT an end token (vLLM finish_reason=length, %s answer "
                           "tokens): max_new_tokens=%d reached, the answer may be cut off",
                           n_tokens, settings.max_new_tokens)
        else:
            logger.info("LLM stopped: vLLM finish_reason=%s (%s answer tokens)", finish_reason, n_tokens)
    except Exception:  # noqa: BLE001 - a log line must never break answering
        logger.debug("could not determine the stop reason", exc_info=True)


def answer_question(
    collection: "chromadb.Collection", question: str, k: int | None = None,
) -> AnswerResult:
    logger.info("Answering question via LlamaIndex pipeline: %r", question)
    if collection.count() == 0:
        raise EmptyCollectionError("Collection is empty and automatic ingestion did not populate it.")

    hits, categories_used = retrieve(collection, question, k)

    # Multi-part message (see src/retrieval/multipart.py for the whole flow):
    # stage 1 decomposition + stage 2 one retrieval pass per sub-question happen here,
    # so the empty-context short circuit below still applies before any model call.
    preface, sub_questions = decompose_question(question)
    if is_multipart(sub_questions):
        general_hits = hits
        retrieve_contexts(
            sub_questions,
            lambda sub_question, sub_k: retrieve(collection, sub_question, sub_k)[0],
            settings.multipart_k_per_subquestion,
            settings.multipart_max_subquestions,
            fallback_hits=general_hits,
            message=question,
        )
        # the situation described before the questions (visa delay, planned modules, ...)
        preface_hits = retrieve(collection, preface, settings.multipart_k_per_subquestion)[0] if preface else []
        hits = merge_hits(sub_questions, list(general_hits) + list(preface_hits))
    else:
        sub_questions = []
        focus = request_sentences(question)
        if focus:
            # what the message asks for first, then the whole message's best chunks (k + 2 in
            # all, so the background's sources are not all pushed out)
            k_used = k or settings.default_k
            focused_hits = retrieve(collection, focus, k_used)[0]
            logger.info("Long message: also searched with its request sentences %r (%d hit(s))",
                        focus, len(focused_hits))
            hits = _focused_first(focused_hits, hits, k_used + 2)
        if not hits:
            # "Is Duolingo accepted?": nothing names the item - retrieve the accepted items of its kind
            # so the answer can say it is not among them and name those that are (accepted_items.py)
            fallback = list_question(question, _chat)
            if fallback:
                hits = retrieve(collection, fallback, k)[0]
                logger.info("Retrieved the accepted items with %r: %d hit(s)", fallback, len(hits))

    if not hits:
        logger.info(
            "No chunk was relevant enough (rerank score >= %.1f or distance <= %.2f); declining to answer: %r",
            settings.min_rerank_score, settings.confident_max_distance,
            question,
        )
        return AnswerResult(
            answer=NO_RELEVANT_CONTEXT_ANSWER,
            prompt="[No chunk was relevant enough (rerank score / distance); the LLM was not queried.]",
            sources=[],
            categories_used=categories_used,
        )

    if sub_questions:
        # Stages 3-5: one answer per sub-question, grounding validation, deterministic
        # final assembly (see src/retrieval/multipart.py).
        prompts_sent: list[ChatPrompt] = []

        def chat(prompt: ChatPrompt) -> str:
            prompts_sent.append(prompt)
            return _chat(prompt)

        answer = answer_multipart(preface, sub_questions, chat, preface_hits)
        answer = _strip_fabricated_amounts(hits, answer)
        answer = _strip_fabricated_ects_conversion(answer)
        answer = _strip_false_acknowledgment_of_user_details(answer, question)
        # The mandatory-module guard rebuilds the WHOLE answer, so it only runs for single
        # questions; the grace-period guard checks the whole-question rank-#1 hit.
        answer = _ensure_related_entry_facts_included(answer, general_hits)
        answer = without_other_groups(answer, question)
        answer = _expand_semester_abbreviations(answer)
        answer = _strip_urls_from_text(answer)
        prompt_text = "\n\n".join(p.as_text() for p in prompts_sent)
    else:
        # Same flow with a single question: Q -> retrieval -> context -> answer ->
        # grounding validation (every sentence checked against the context; lists keep
        # their lines). Nothing grounded left -> NOTHING_COVERED_TEXT instead of a guess.
        chat_prompt = build_prompt(question, hits)
        raw_answer = without_programme_not_among(without_absence_no(_chat(chat_prompt)))
        if SUBQUESTION_NOT_ANSWERED in raw_answer:
            # clearly relevant context but no literal answer: quote it (see multipart.py)
            raw_answer = quote_relevant_context(question, hits, _chat) or raw_answer
        dropped: list[str] = []
        answer = (
            ""
            if SUBQUESTION_NOT_ANSWERED in raw_answer
            else grounded_lines(raw_answer, "\n".join(hit.text for hit in hits), dropped=dropped, question=question)
        )
        logger.info("Grounding validation: %d sentence(s) dropped%s", len(dropped),
                    "" if answer else " - nothing grounded left, answering NOTHING_COVERED_TEXT")
        answer = answer or NOTHING_COVERED_TEXT
        answer = with_accepted_list(answer, [hit.text for hit in hits])
        answer = without_other_groups(answer, question)
        answer = _strip_fabricated_amounts(hits, answer)
        answer = _strip_fabricated_ects_conversion(answer)
        answer = _strip_false_acknowledgment_of_user_details(answer, question)
        answer = _ensure_mandatory_module_list_complete(question, hits, answer)
        answer = _ensure_related_entry_facts_included(answer, hits)
        answer = _expand_semester_abbreviations(answer)
        answer = _strip_urls_from_text(answer)
        prompt_text = chat_prompt.as_text()

    answer = _strip_semester_period_sentences(answer)
    # two official pages with different dates for the same thing: name both and ask the user
    # to verify (after the URL stripping above, so the two links stay; see conflicts.py)
    if answer != NOTHING_COVERED_TEXT:
        answer = with_conflict_note(answer, conflicting_pages(question, answer, hits, _chat))

    return AnswerResult(
        answer=answer,
        prompt=prompt_text,
        sources=hits,
        categories_used=categories_used,
        multipart=bool(sub_questions),
    )

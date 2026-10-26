"""LlamaIndex-based hybrid retrieval pipeline: keyword+vector hybrid search
over a widened candidate pool, local CrossEncoder reranking down to the
final context size, category-aware filtering, and a distance-threshold
cutoff that declines to answer instead of forcing a response from
irrelevant context.

Pipeline order: hybrid fusion retrieval (candidate pool, see
rerank_candidate_pool_size) -> CrossEncoder rerank -> top-k -> category
filter + distance threshold (on the reranked top-k, not before - see
DistanceThresholdPostprocessor's docstring for why the distance check has
to read from node metadata rather than node.score to survive both fusion
and reranking) -> context -> build_prompt -> Settings.llm.chat -> answer
fabrication guards.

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
import math
import re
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
from src.retrieval.multipart import (
    NOTHING_COVERED_TEXT,
    answer_multipart,
    quote_relevant_context,
    decompose_question,
    grounded_lines,
    is_multipart,
    merge_hits,
    retrieve_contexts,
)
from src.retrieval.postprocessors import (
    VECTOR_DISTANCE_METADATA_KEY,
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

# Measured against the live collection (1951 chunks, single-institution corpus):
# almost every word falls under 5% - "degree" 3.4%, "programme" 3.5%, "application"
# 2.9%, "semester" 3.0%, "english" 2.2%, "admission" 1.3% all sit well below this and
# stay eligible. Only a small top cluster clears 5%: "trier" 40.6%, "university"
# 10.7%, "campus" 6.9%, "students" 5.1%, "information" 5.3% - words that describe the
# corpus itself (every page is a Trier University page) rather than what a specific
# question is about. The 20-25% suggested as a starting point turned out too high for
# a corpus this topically narrow: at that threshold only "trier" would be excluded,
# and "university" (10.7%) would still pass through as if it were a good
# discriminator. 5% is the actual cut point in the real distribution between that
# generic top cluster and everything else - not a round-number guess.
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



# The sentence-level guards below drop whole sentences. They used to re-join the kept
# sentences with " ", which also turned every line break of the answer into a space -
# so a correctly formatted bulleted / structured answer reached the UI as one line.
# These two helpers keep each original separator (the one with the most line breaks
# wins when a dropped sentence sat between two kept ones).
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
    """Removes any sentence that thanks the user for "providing" identifying details
    (application ID, date of birth, matriculation/registration number, ...) that the
    user never actually supplied - confirmed (see investigation) as a reproducible
    fabrication where the model misreads a retrieved chunk's INSTRUCTION ("include your
    application ID and date of birth when contacting the Admissions Office") as if it
    were an acknowledgment that the user already provided those details, even though
    the office chunk is itself telling the *reader* what to include, not confirming
    receipt of anything. A system-prompt instruction not to do this was added
    alongside this check, but per the project's existing pattern
    (_strip_fabricated_ects_conversion, _strip_fabricated_amounts) prompt-only fixes
    for this class of model behavior have not proven reliable, so this deterministic
    backstop is the one actually relied upon.

    Only strips sentences matching the "thank you ... for providing/your ... <detail>"
    acknowledgment shape and only when no ID-like number or date appears anywhere in
    the user's own question - a correctly-phrased instructional sentence elsewhere in
    the same answer (e.g. "you should include your application ID ... when contacting
    them") doesn't match the acknowledgment shape and is left untouched.

    Fails safe: if every sentence would be removed, returns the answer unchanged rather
    than returning an empty string.
    """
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
    """Appends manual-qa:10's grace-period sentence, copied verbatim (not paraphrased,
    not reconstructed), when manual-qa:23 is the primary (rank #1) source, manual-qa:10
    is also present among the retrieved hits, and the generated answer doesn't already
    mention the grace period.
    """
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


# The study plan abbreviates the semester as "Wi" / "Su" ("Sem.: Wi", "1. Semester (Wi)"),
# and the model copies that verbatim: "Applied Linguistics (P) is usually offered in the Wi
# semester." The study plan's own legend defines them ("Wi Winter term", "So Summer term";
# the table itself writes "Su"), so the answer spells them out. Done in code, after the
# grounding check and the guards, so it changes nothing about which sentences are kept.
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
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"\s+([.,;:!?)])", r"\1", cleaned)
        cleaned = re.sub(r"[,;:]+(?=[.!?])", "", cleaned).rstrip()
        logger.info("URL guard: %r -> %r", line[:160], cleaned[:160])
        if line.strip() and not cleaned.strip(" -*•:"):
            continue                                      # the line was only a URL
        lines.append(cleaned)
    return "\n".join(lines)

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
        logger.info("score_node (keyword leg, %d node(s)):%s", len(scored_nodes), _format_scored_nodes(scored_nodes))
        return scored_nodes[: self._similarity_top_k]


class VectorDistanceTaggingRetriever(BaseRetriever):
    """Vector-only leg of hybrid search. Doesn't threshold by distance itself -
    see retrieve() for why that check now happens after reranking instead. Its
    job here is narrower: tag each node's real cosine distance into metadata
    (under VECTOR_DISTANCE_METADATA_KEY) before returning it, since both
    QueryFusionRetriever and the CrossEncoder reranker overwrite
    NodeWithScore.score downstream, and DistanceThresholdPostprocessor needs
    the original value to still be recoverable by the time it finally runs.
    """

    def __init__(self, index: VectorStoreIndex, similarity_top_k: int):
        self._inner = VectorIndexRetriever(index=index, similarity_top_k=similarity_top_k)
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        nodes = self._inner.retrieve(query_bundle)
        for node in nodes:
            # ChromaVectorStore encodes similarity as exp(-distance); invert it
            # back to the real distance (see DistanceThresholdPostprocessor).
            if node.score is not None and node.score > 0:
                node.node.metadata[VECTOR_DISTANCE_METADATA_KEY] = -math.log(node.score)
        logger.info("score_node (vector leg, %d node(s)):%s", len(nodes), _format_scored_nodes(nodes))
        return nodes


def _format_scored_nodes(nodes: list[NodeWithScore]) -> str:
    """Two lines per node for the score_node logs: score, cosine distance (only nodes
    from the vector leg have one) and url, then the start of the chunk text."""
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
    """Builds the hybrid candidate-pool retriever. Sized to
    settings.rerank_candidate_pool_size (~20-30) rather than to the final
    context size - reranking needs real material to choose from, not just a
    re-sort of an already-narrow top-k. The final cut to top-k happens in
    retrieve(), after CrossEncoder reranking.
    """
    index = build_llamaindex_vector_index(collection)
    pool_size = settings.rerank_candidate_pool_size

    vector_retriever = VectorDistanceTaggingRetriever(index=index, similarity_top_k=pool_size)
    keyword_retriever = ChromaKeywordRetriever(collection=collection, similarity_top_k=pool_size)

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
        similarity_top_k=pool_size,
        num_queries=1,  # no LLM query-expansion - fuse exactly the two signals we have
        use_async=False,
    )


# Local, CPU/MPS-friendly cross-encoder - no server or API dependency. Loaded
# once at import time (same pattern as the spaCy `nlp` model above) rather than
# per-request, since model loading dominates latency far more than a single
# rerank call does.
_reranker = CrossEncoder(settings.reranker_model, device=_resolve_device(settings.device))


def _rerank_nodes(question: str, nodes: list[NodeWithScore], top_n: int) -> list[NodeWithScore]:
    """Cross-encoder reranking: unlike the bi-encoder dense retriever (which
    embeds the question and each chunk independently, then compares vectors),
    a cross-encoder scores the (question, chunk) pair jointly through one
    forward pass, which is slower per-pair but a substantially stronger
    relevance signal - viable here specifically because it only has to run
    over the widened candidate pool (~20-30 nodes), not the whole corpus.

    Overwrites each returned node's .score with the cross-encoder's own
    relevance score (previously the fused relative-score from
    QueryFusionRetriever) - by this point in the pipeline the fused score has
    already done its job of picking the candidate pool, and the cross-encoder
    score is the more meaningful signal for whatever reads SourceHit.distance
    afterward (see _node_to_source_hit).
    """
    if not nodes:
        return []
    pairs = [(question, node.node.get_content()) for node in nodes]
    scores = _reranker.predict(pairs)
    reranked = sorted(zip(nodes, scores), key=lambda pair: pair[1], reverse=True)
    return [
        NodeWithScore(node=node.node, score=float(score))
        for node, score in reranked[:top_n]
    ]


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
    )


def retrieve(
    collection: "chromadb.Collection", question: str, k: int | None = None
) -> tuple[list[SourceHit], list[str]]:
    """Fused hybrid search over a widened candidate pool -> CrossEncoder rerank
    down to k -> category filter + distance threshold on that reranked top-k
    (not before - a chunk that reranking correctly surfaced shouldn't have
    already been discarded by a pre-rerank filter working off cruder signals).
    Returns (hits, categories_used).
    """
    k = k or settings.default_k
    retriever = _build_fusion_retriever(collection)
    query_bundle = QueryBundle(question)

    candidate_nodes = retriever.retrieve(query_bundle)
    reranked_nodes = _rerank_nodes(question, candidate_nodes, top_n=k)

    categories_used = _detect_question_categories(question)
    nodes = CategoryFilterPostprocessor().postprocess_nodes(reranked_nodes, query_bundle)
    nodes = DistanceThresholdPostprocessor(
        max_distance=settings.max_retrieval_distance
    ).postprocess_nodes(nodes, query_bundle)

    hits = [_node_to_source_hit(n) for n in nodes]
    logger.info(
        "Retrieved %d hit(s) via LlamaIndex hybrid pipeline (reranked from %d candidate(s))",
        len(hits),
        len(candidate_nodes),
    )
    return hits, categories_used


def _chat(prompt: ChatPrompt) -> str:
    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content=prompt.system),
        ChatMessage(role=MessageRole.USER, content=prompt.user),
    ]
    response = Settings.llm.chat(messages)
    _log_stop_reason(response)
    return (response.message.content or "").strip()


def _log_stop_reason(response) -> None:
    """Logs why generation stopped: the model produced one of its end tokens
    (stopping_ids, e.g. Qwen2.5's <|im_end|> 151645 / <|endoftext|> 151643), or it hit
    max_new_tokens and the answer may be cut off. The end token is removed from the
    answer text (skip_special_tokens), so it is read from the raw generated ids
    (HuggingFaceLLM puts them in response.raw["model_output"]). With the vLLM backend the
    server reports it itself: finish_reason "stop" (end token) or "length" (max_tokens
    reached), in response.raw = the JSON reply. Logging only."""
    try:
        raw = response.raw if isinstance(response.raw, dict) else {}
        if "choices" in raw:  # vLLM (OpenAI-compatible) reply
            finish_reason = raw["choices"][0].get("finish_reason")
            n_tokens = (raw.get("usage") or {}).get("completion_tokens", "?")
            if finish_reason == "length":
                logger.warning("LLM stopped WITHOUT an end token (vLLM finish_reason=length, %s answer "
                               "tokens): max_new_tokens=%d reached, the answer may be cut off",
                               n_tokens, settings.max_new_tokens)
            else:
                logger.info("LLM stopped: vLLM finish_reason=%s (%s answer tokens)", finish_reason, n_tokens)
            return
        output = raw.get("model_output")
        if output is None:
            return
        last_id = int(output[0][-1])
        llm = Settings.llm
        tokenizer = getattr(llm, "_tokenizer", None)
        n_tokens = len(tokenizer(response.message.content or "")["input_ids"]) if tokenizer else "?"
        if last_id in (getattr(llm, "stopping_ids", None) or []):
            token = tokenizer.convert_ids_to_tokens(last_id) if tokenizer else "?"
            logger.info("LLM stopped at end token %d %s (~%s answer tokens)", last_id, token, n_tokens)
        else:
            logger.warning("LLM stopped WITHOUT an end token (last id %d, ~%s answer tokens): "
                           "max_new_tokens=%d reached, the answer may be cut off",
                           last_id, n_tokens, settings.max_new_tokens)
    except Exception:  # noqa: BLE001 - a log line must never break answering
        logger.debug("could not determine the stop reason", exc_info=True)


def answer_question(
    collection: "chromadb.Collection", question: str, k: int | None = None, attachment_text: str | None = None,
) -> AnswerResult:
    """Orchestrates a full retrieval pass: validate -> hybrid retrieve (widened
    pool -> CrossEncoder rerank -> category filter + distance threshold, see
    retrieve()) -> empty-context short circuit (never forces an answer from
    irrelevant context) -> build_prompt -> Settings.llm.chat -> answer
    fabrication guards.

    attachment_text: text of a PDF the user attached. It is added to the answer prompts so
    the model knows the user's situation; retrieval and the grounding check still use only
    the knowledge base, so every sentence of the answer is still backed by an official source.
    """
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
        )
        # the situation described before the questions (visa delay, planned modules, ...)
        preface_hits = retrieve(collection, preface, settings.multipart_k_per_subquestion)[0] if preface else []
        hits = merge_hits(sub_questions, list(general_hits) + list(preface_hits))
    else:
        sub_questions = []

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

    if sub_questions:
        # Stages 3-5: one answer per sub-question, grounding validation, deterministic
        # final assembly (see src/retrieval/multipart.py).
        prompts_sent: list[ChatPrompt] = []

        def chat(prompt: ChatPrompt) -> str:
            prompts_sent.append(prompt)
            return _chat(prompt)

        answer = answer_multipart(preface, sub_questions, chat, preface_hits, attachment_text)
        answer = _strip_fabricated_amounts(hits, answer)
        answer = _strip_fabricated_ects_conversion(answer)
        answer = _strip_false_acknowledgment_of_user_details(answer, question)
        # The mandatory-module guard rebuilds the WHOLE answer, so it only runs for single
        # questions; the grace-period guard checks the whole-question rank-#1 hit.
        answer = _ensure_related_entry_facts_included(answer, general_hits)
        answer = _expand_semester_abbreviations(answer)
        answer = _strip_urls_from_text(answer)
        prompt_text = "\n\n".join(p.as_text() for p in prompts_sent)
    else:
        # Same flow with a single question: Q -> retrieval -> context -> answer ->
        # grounding validation (every sentence checked against the context; lists keep
        # their lines). Nothing grounded left -> NOTHING_COVERED_TEXT instead of a guess.
        chat_prompt = build_prompt(question, hits, attachment_text)
        raw_answer = _chat(chat_prompt)
        if SUBQUESTION_NOT_ANSWERED in raw_answer:
            # clearly relevant context but no literal answer: quote it (see multipart.py)
            raw_answer = quote_relevant_context(question, hits, _chat) or raw_answer
        dropped: list[str] = []
        answer = (
            ""
            if SUBQUESTION_NOT_ANSWERED in raw_answer
            else grounded_lines(raw_answer, "\n".join(hit.text for hit in hits), dropped=dropped)
        )
        logger.info("Grounding validation: %d sentence(s) dropped%s", len(dropped),
                    "" if answer else " - nothing grounded left, answering NOTHING_COVERED_TEXT")
        answer = answer or NOTHING_COVERED_TEXT
        answer = _strip_fabricated_amounts(hits, answer)
        answer = _strip_fabricated_ects_conversion(answer)
        answer = _strip_false_acknowledgment_of_user_details(answer, question)
        answer = _ensure_mandatory_module_list_complete(question, hits, answer)
        answer = _ensure_related_entry_facts_included(answer, hits)
        answer = _expand_semester_abbreviations(answer)
        answer = _strip_urls_from_text(answer)
        prompt_text = chat_prompt.as_text()

    return AnswerResult(
        answer=answer,
        prompt=prompt_text,
        sources=hits,
        categories_used=categories_used,
        multipart=bool(sub_questions),
    )

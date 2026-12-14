import logging
import re
import time

from fastapi import APIRouter, Depends, HTTPException

from src.api.rate_limit import limit_questions
from src.api.schemas import AskRequest, AskResponse, PrimarySource
from src.config import settings
from src.retrieval.multipart import (
    MAX_SOURCE_LINKS,
    NOTHING_COVERED_TEXT,
    answer_support,
    citable_url,
    document_frequencies,
    embedded_url,
    referenced_links,
    source_urls,
)
from src.retrieval.follow_up import standalone_question
from src.retrieval.retrieval import EmptyCollectionError, _chat, answer_question
from src.retrieval.rewrite import rewrite_query
from src.retrieval.spelling import correct_typos
from src.services.contact_fallback import FALLBACK, answer_outcome, fallback_reason, with_fallback
from src.services.default_contact import with_default_contact
from src.services.link_check import gone_links
from src.services.gpa_conversion import (
    grade_reply_as_conversion,
    is_grade_only_reply,
    try_answer_gpa_conversion,
    with_gpa_context,
)
from src.vectordb.chroma_client import get_collection

logger = logging.getLogger(__name__)

router = APIRouter(tags=["ask"])

AMOUNT_VALUE_PATTERN = re.compile(
    r"(?:[$€£]\s*\d+(?:[.,]\d+)?)|(?:\b\d+(?:[.,]\d+)?\s*(?:€|eur|euros?|usd|dollars?|gbp|pounds?)\b)",
    re.IGNORECASE,
)

MANUAL_QA_URL_PREFIX = "manual-qa:"
def _extract_markdown_link_url(text: str) -> str | None:
    """The link cited in a manual-QA entry's text - a markdown link or a written-out URL,
    uni-trier.de first (see multipart.embedded_url). Name kept for existing callers."""
    return embedded_url(text) or None


# "How can I apply (for/to) (the) (MSc) Natural Language Processing (programme)?" is asked as
# "How can I apply?": the chatbot is only about this programme, and with the name in it the
# question matched the NLP application-deadline Q&A entry so strongly that the general
# application pages were filtered out (answer: only the deadlines). The programme page is then
# added as a second link.
_APPLY_FOR_PROGRAMME = re.compile(
    r"\b(apply(?:ing)?)\s+(?:(?:for|to|into|in)\s+)?(?:the\s+)?"
    r"(?:(?:M\.?\s?Sc\.?|M\.?\s?A\.?|master'?s?)\s+(?:(?:programme|program|degree)\s+)?(?:in\s+|of\s+)?)?"
    r"(?:natural\s+language\s+processing|NLP)"
    r"(?:\s+(?:master'?s?|programme|program|degree|course|studies))*\b",
    re.IGNORECASE,
)


# "NLP" / "nlp" is written out, so a question gives the same answer whether it says "NLP" or
# "Natural Language Processing"
_NLP_ABBREVIATION = re.compile(r"\bNLP\b", re.IGNORECASE)


def with_full_programme_name(query: str) -> str:
    return _NLP_ABBREVIATION.sub("Natural Language Processing", query)


# "your program in MA Natural Language Processing" (load test id 2): the programme is a Master of
# Science, which the answer says first (the model silently wrote "MSc" and left the user unsure).
# "MA" only in capitals, so "ma" in other words or languages does not count.
_ARTS_DEGREE = r"(?:\bM\.\s?A\.|\bMA\b|(?i:master of arts|master in arts))"
_PROGRAMME = r"(?i:natural language processing|\bnlp\b)"
_ARTS_DEGREE_FOR_PROGRAMME = re.compile(
    rf"{_ARTS_DEGREE}[^.?!\n]{{0,30}}?{_PROGRAMME}|{_PROGRAMME}[^.?!\n]{{0,15}}?{_ARTS_DEGREE}")
MSC_NOTE = "The programme is the MSc (Master of Science) Natural Language Processing, not an MA."


def with_degree_note(query: str, answer: str) -> str:
    if not _ARTS_DEGREE_FOR_PROGRAMME.search(query) or answer.startswith(MSC_NOTE):
        return answer
    return f"{MSC_NOTE} {answer}"


# "what are the english requirements for nlp" was answered "the sources do not include English
# requirements" (2026-12-08): the proof-of-English page did not reach the reranker, and the NLP
# "Prerequisites" section that links it was dropped by the category filter. Asked with the page's own
# words, the question finds the page. Not when a test is named ("Is a Duolingo English Test
# accepted?"): such questions already find it and are answered about that test.
_ENGLISH_REQUIREMENT = re.compile(
    r"\benglish(?:\s+language)?\s+(?:proficiency\s+)?(?:requirements?|tests?|exams?|certificates?|certifications?)\b",
    re.IGNORECASE,
)
_NAMED_ENGLISH_TEST = re.compile(
    r"\b(?:toefl|ielts|cambridge|cae|unicert|duolingo|pte|moi|medium of instruction|c1|b2)\b", re.IGNORECASE)
ENGLISH_PROFICIENCY_TERMS = "proof of English language proficiency (accepted tests and certificates)"


def with_english_proficiency_terms(query: str) -> str:
    if _NAMED_ENGLISH_TEST.search(query):
        return query
    return _ENGLISH_REQUIREMENT.sub(ENGLISH_PROFICIENCY_TERMS, query, count=1)


def without_programme_name(query: str) -> str:

    if not _APPLY_FOR_PROGRAMME.search(query):
        return query
    return re.sub(r"\s+([?.!,])", r"\1", _APPLY_FOR_PROGRAMME.sub(r"\1", query)).strip()


def _score_primary_source_candidate(
    source, categories_used: list[str], question: str, answer: str = "",
    doc_freq: dict[str, int] | None = None, n_sources: int = 0,
) -> tuple[int, int, float, int, float]:
    text = source.text or ""
    source_url = source.url or source.source or ""
    category_match = 1 if source.category in categories_used else 0
    amount_question = bool(re.search(r"\b(how much|fee|fees|cost|costs|price|pricing|tuition|payment)\b", question, re.IGNORECASE))
    amount_match = 1 if amount_question and (AMOUNT_VALUE_PATTERN.search(text) or "fee" in source_url.lower()) else 0
    text_amount_match = 1 if amount_question and AMOUNT_VALUE_PATTERN.search(text) else 0
    support = round(answer_support(answer, text, doc_freq or {}, n_sources), 1) if answer else 0.0
    return (
        text_amount_match,
        amount_match,
        support,
        category_match,
        float(source.distance),
    )


def _select_primary_source(result, question: str) -> PrimarySource | None:
    best_source = None
    best_score = None
    seen_urls: set[str] = set()

    doc_freq = document_frequencies([source.text or "" for source in result.sources])

    for source in result.sources:
        source_url = source.url or source.source
        if not source_url or source_url in seen_urls:
            continue
        seen_urls.add(source_url)
        score = _score_primary_source_candidate(
            source, result.categories_used, question, result.answer, doc_freq, len(result.sources)
        )
        if best_score is None or score > best_score:
            best_score = score
            best_source = source

    if best_source is None:
        return None

    source_url = best_source.url or best_source.source
    title = best_source.source or source_url
    if source_url.startswith(MANUAL_QA_URL_PREFIX):
        # A curated Q&A entry is never itself a link (manual-qa:<id> is an internal id): it is
        # cited by the link written in its own text, or not at all. Taking another retrieved
        # page instead linked pages the answer did not come from.
        source_url = _extract_markdown_link_url(best_source.text)
        if not source_url:
            return None
        title = source_url

    return PrimarySource(
        title=title,
        url=source_url,
        category=best_source.category,
    )


def _select_cited_sources(result, primary: PrimarySource | None,
                          without_primary: bool = False) -> list[PrimarySource]:
    # without_primary: the best source was a curated Q&A entry with no link of its own; the pages
    # the answer is supported by (source_urls) are still cited, so an answer copied from the
    # official page is not left without any link (load test id 2, 2026-11-30)
    if primary is None and not without_primary:
        return []
    cited = [primary] if primary else []
    hit_for_url = {}
    for hit in result.sources:
        hit_for_url.setdefault(citable_url(hit), hit)
    for url in source_urls(result.answer, result.sources):
        if len(cited) == MAX_SOURCE_LINKS:
            break
        if url in {c.url for c in cited} or url not in hit_for_url:
            continue
        hit = hit_for_url[url]
        cited.append(PrimarySource(title=hit.source or url, url=url, category=hit.category))
    # a page the answer tells the user to visit ("the website for applicants who completed their
    # Bachelor in India") comes right after the primary source; its link is only in a source's text
    known = {c.url for c in cited}
    referenced = [PrimarySource(title=url, url=url, category="")
                  for url in referenced_links(result.answer, result.sources) if url not in known]
    if referenced:
        head = cited[:1] if primary else []
        cited = (head + referenced + cited[len(head):])[:MAX_SOURCE_LINKS]
    return cited


def _answer(query: str, k: int, history: list[dict] | None = None,
            answer_outcomes: list[str] | None = None) -> AskResponse:
    request_started = time.monotonic()
    nothing_covered = False
    collection = get_collection()

    # "9.98/10" answering the calculator's "which scale?" is read with the question it belongs to
    gpa_answer = try_answer_gpa_conversion(with_gpa_context(query, history))
    if gpa_answer is None and is_grade_only_reply(query):
        # a bare grade whose chat names no programme: convert it rather than search the sources
        gpa_answer = try_answer_gpa_conversion(grade_reply_as_conversion(query))
    if gpa_answer is not None:
        ask_response = AskResponse(
            question=query,
            answer=gpa_answer,
            prompt="Deterministic GPA conversion",
            sources=[],
            primary_source=None,
            source=None,
            cited_sources=[],
            categories_used=["calculator"],
        )
    else:
        # the knowledge base is checked once at startup (main.py, check_knowledge_base)
        # a follow-up ("and for the winter semester?") becomes a standalone question with the chat
        resolved = standalone_question(query, history, _chat)
        rewritten = rewrite_query(resolved, collection)
        retrieval_query = rewritten.question
        programme_name_left_out = rewritten.programme_name_left_out
        # "english requirements": searched with the proof-of-English page's own words
        search_query = with_english_proficiency_terms(rewritten.retrieval)
        if search_query != rewritten.retrieval:
            logger.info("English requirement searched with the page's words: %r -> %r", rewritten.retrieval, search_query)
        try:
            result = answer_question(collection, retrieval_query, k, search_query=search_query)
        except EmptyCollectionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        logger.info(
            "Answered /ask request with %d source(s) from categories: %s",
            len(result.sources),
            result.categories_used,
        )
        nothing_covered = result.answer == NOTHING_COVERED_TEXT
        primary_source = (
            None
            if result.multipart or nothing_covered
            else _select_primary_source(result, retrieval_query)
        )
        cited_sources = _select_cited_sources(result, primary_source,
                                              without_primary=not (result.multipart or nothing_covered))
        if (programme_name_left_out and not result.multipart and not nothing_covered
                and settings.programme_page_url not in {c.url for c in cited_sources}):
            cited_sources.append(PrimarySource(title=settings.programme_page_url,
                                               url=settings.programme_page_url, category="programs"))
        # a link only written in a source's text was never opened by the crawler: one whose page no
        # longer exists (404) is not shown (src/services/link_check.py)
        page_urls = {hit.url for hit in result.sources if (hit.url or "").startswith("http")}
        to_check = [c.url for c in cited_sources] + ([primary_source.url] if primary_source else [])
        gone = gone_links([url for url in to_check if url not in page_urls])
        if gone:
            logger.info("Source links dropped, the page does not exist (404/410): %s", sorted(gone))
            cited_sources = [c for c in cited_sources if c.url not in gone]
            if primary_source and primary_source.url in gone:
                primary_source = None
        logger.info("Source links shown: %s", [c.url for c in cited_sources])
        # the question matched nothing: add the study advisor (data_sources.yaml
        # "default contact", see src/services/default_contact.py) so the user has someone to ask
        answer = with_default_contact(result.answer) if nothing_covered else with_degree_note(query, result.answer)
        ask_response = AskResponse(
            question=query,
            answer=answer,
            prompt=result.prompt,
            sources=result.sources,
            primary_source=primary_source,
            source=primary_source,
            cited_sources=cited_sources,
            categories_used=result.categories_used,
            resolved_question=resolved if resolved != query else "",
        )

    ask_response = with_outcome(ask_response, nothing_covered, answer_outcomes or [])
    logger.info("Whole /ask request took %.2fs", time.monotonic() - request_started)
    return ask_response


def with_outcome(response: AskResponse, nothing_covered: bool, previous: list[str]) -> AskResponse:
    """The response with its outcome, and with the NLP Study Advisor when the chat has had too many
    answers without a result or a link (src/services/contact_fallback.py)."""
    links = [c.url for c in response.cited_sources] + ([response.primary_source.url] if response.primary_source else [])
    outcome = answer_outcome(response.answer, links, nothing_covered,
                             calculator=response.categories_used == ["calculator"])
    reason = fallback_reason(previous, outcome)
    if not reason:
        logger.info("Answer outcome: %s (earlier answers: %s)", outcome, previous[-10:])
        return response.model_copy(update={"outcome": outcome})
    logger.info("Answer outcome: fallback to the NLP Study Advisor (%s)", reason)
    return response.model_copy(update={"outcome": FALLBACK,
                                       "answer": with_fallback(response.answer, nothing_covered)})


@router.post("/ask", response_model=AskResponse, dependencies=[Depends(limit_questions)])
def ask(request: AskRequest) -> AskResponse:
    logger.info(
        "Received /ask request: query=%r k=%d use_category_filter=%s",
        request.query[:200],
        request.k,
        request.use_category_filter,
    )
    history = [turn.model_dump() for turn in request.history]
    log_history(history)
    return _answer(request.query, request.k, history, list(request.answer_outcomes))


# earlier answers are cut: their topic is enough to follow the chat, and the full answer is already
# logged with the request that produced it
_HISTORY_LOG_ANSWER_CHARS = 300


def log_history(history: list[dict]) -> None:
    """The chat the UI sent with the question, one line per message (oldest first), so each line
    carries the request id and the whole conversation can be found with grep."""
    if not history:
        logger.info("Chat history: none (first question of the chat)")
        return
    logger.info("Chat history: %d earlier message(s)", len(history))
    for i, turn in enumerate(history, 1):
        text = " ".join(str(turn.get("text", "")).split())
        if turn.get("role") == "assistant" and len(text) > _HISTORY_LOG_ANSWER_CHARS:
            text = text[:_HISTORY_LOG_ANSWER_CHARS] + " ..."
        logger.info("Chat history %d/%d %s: %r", i, len(history), turn.get("role"), text)


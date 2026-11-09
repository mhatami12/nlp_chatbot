import logging
import re
import time

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from src.api.schemas import MAX_QUERY_CHARS, AskRequest, AskResponse, PrimarySource
from src.config import settings
from src.services.input_processing import sanitize_query
from src.ingestion.ingestion import ensure_ingested
from src.retrieval.multipart import (
    MAX_SOURCE_LINKS,
    NOTHING_COVERED_TEXT,
    answer_support,
    citable_url,
    document_frequencies,
    embedded_url,
    source_urls,
)
from src.retrieval.retrieval import EmptyCollectionError, answer_question
from src.services.attachments import AttachmentError, validate_and_extract_pdf
from src.services.gpa_conversion import try_answer_gpa_conversion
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


def without_programme_name(query: str) -> str:
    """The question without the programme name after "apply" (see _APPLY_FOR_PROGRAMME),
    unchanged if it has none."""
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


def _select_cited_sources(result, primary: PrimarySource | None) -> list[PrimarySource]:
    """Every page the answer is drawn from: primary first, then each further page that one
    sentence of the answer comes from (see multipart.source_urls). Empty without a primary."""
    if primary is None:
        return []
    cited = [primary]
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
    return cited


def _answer(
    query: str, k: int,
    attachment_text: str | None = None, attachment_names: list[str] = (),
) -> AskResponse:
    """The answer to one question (POST /ask and POST /ask/attachment). Nothing is stored.
    attachment_text: text of the attached PDFs, used in the answer prompts only."""
    request_started = time.monotonic()
    query = sanitize_query(query)
    if not query:
        raise HTTPException(status_code=400, detail="The question is empty after removing special characters.")
    collection = get_collection()

    gpa_answer = try_answer_gpa_conversion(query)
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
        started = time.monotonic()
        try:
            ensure_ingested(collection, settings.data_dir)
            logger.info("Knowledge base check (ensure_ingested) took %.2fs", time.monotonic() - started)
        except FileNotFoundError as exc:
            logger.error("Automatic ingestion failed: %s", exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        retrieval_query = without_programme_name(query)
        if retrieval_query != query:
            logger.info("Programme name after 'apply' left out: %r -> %r", query, retrieval_query)
        try:
            result = answer_question(collection, retrieval_query, k, attachment_text=attachment_text)
        except EmptyCollectionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        logger.info(
            "Answered /ask request with %d source(s) from categories: %s",
            len(result.sources),
            result.categories_used,
        )
        primary_source = (
            None
            if result.multipart or result.answer == NOTHING_COVERED_TEXT
            else _select_primary_source(result, retrieval_query)
        )
        cited_sources = _select_cited_sources(result, primary_source)
        if (retrieval_query != query and not result.multipart and result.answer != NOTHING_COVERED_TEXT
                and settings.programme_page_url not in {c.url for c in cited_sources}):
            cited_sources.append(PrimarySource(title=settings.programme_page_url,
                                               url=settings.programme_page_url, category="programs"))
        ask_response = AskResponse(
            question=query,
            answer=result.answer,
            prompt=result.prompt,
            sources=result.sources,
            primary_source=primary_source,
            source=primary_source,
            cited_sources=cited_sources,
            categories_used=result.categories_used,
        )

    ask_response.attachments_used = list(attachment_names)
    logger.info("Whole /ask request took %.2fs", time.monotonic() - request_started)
    return ask_response


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    logger.info(
        "Received /ask request: query=%r k=%d use_category_filter=%s",
        request.query,
        request.k,
        request.use_category_filter,
    )
    return _answer(request.query, request.k)


@router.post("/ask/attachment", response_model=AskResponse)
def ask_with_attachment(
    query: str = Form(..., min_length=1, max_length=MAX_QUERY_CHARS),
    k: int = Form(default=settings.default_k, ge=1, le=20),
    files: list[UploadFile] = File(...),
) -> AskResponse:
    """A question with up to settings.max_attachments PDFs attached (multipart/form-data:
    query, files, optional k). The PDFs are read in memory for this request only; an unusable
    file -> 400 with the reason (naming the file)."""
    names = [f.filename or f"attachment{i}.pdf" for i, f in enumerate(files, 1)]
    logger.info("Received /ask/attachment request: query=%r files=%r", query, names)
    if len(files) > settings.max_attachments:
        raise HTTPException(status_code=400,
                            detail=f"You can attach up to {settings.max_attachments} PDFs.")
    blocks = []
    for name, file in zip(names, files):
        # read at most one byte more than allowed, so a huge upload is never read whole
        content = file.file.read(settings.max_attachment_size_bytes + 1)
        try:
            text = validate_and_extract_pdf(name, file.content_type or "", content)
        except AttachmentError as exc:
            raise HTTPException(status_code=400, detail=f"{name}: {exc}") from exc
        blocks.append(f"[{name}]\n{text}")
    return _answer(query, k, "\n\n".join(blocks), names)

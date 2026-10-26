import logging
import re

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from src.api.deps import DeviceSession, get_device_and_session
from src.api.schemas import AskRequest, AskResponse, PrimarySource
from src.config import settings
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
from src.services.db import ensure_session, insert_message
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

    # How much of the generated answer this chunk actually contains (the same measure
    # as the grounding validation). Without it the link was simply the rank-#1
    # retrieved chunk, which is not always the chunk the answer came from - e.g.
    # "Applied Linguistics (P) is usually offered in the winter semester (Wi)." came
    # from the study-plan chunk, but an FAQ chunk about application periods was #1 and
    # became the link. Rounded so near-ties still fall through to the rerank score.
    support = round(answer_support(answer, text, doc_freq or {}, n_sources), 1) if answer else 0.0
    return (
        text_amount_match,
        amount_match,
        support,
        category_match,
        # source.distance holds the CrossEncoder relevance score by the time it
        # reaches this response layer (see _node_to_source_hit in retrieval.py) -
        # higher is better, not a true distance, so this must NOT be negated. A
        # negated tiebreak here previously caused the lowest-scored (worst) match
        # to win ties over the actual rank-#1 reranked chunk.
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
    if source_url.startswith(MANUAL_QA_URL_PREFIX):
        # manual-qa:<id> is an internal placeholder (see §12 / ingest_manual_qa.py) -
        # it must stay that way in ChromaDB and in result.sources so drift-detection
        # exclusion keeps working, but the user-facing response can surface a real
        # URL when the underlying chunk embeds one. Extracted from best_source.text
        # (the static, curated chunk text), not result.answer (the model's generated
        # text) - confirmed in live testing that the model doesn't reliably preserve
        # the markdown link verbatim in its own phrasing (e.g. paraphrasing to
        # "contact the Admissions Office directly" drops it), which made this
        # non-deterministic even though the underlying chunk and its link never
        # change. Reading the chunk directly removes the dependency on model
        # behavior entirely (most manual-QA entries don't embed a URL at all, so this
        # is a best-effort upgrade, not a requirement).
        embedded_url = _extract_markdown_link_url(best_source.text)
        if embedded_url:
            source_url = embedded_url
        else:
            # No embedded link in the manual-qa chunk itself - if a real crawled
            # source (not another manual-qa placeholder) is already among this
            # query's retrieved sources, prefer its URL as a citable fallback over
            # the internal manual-qa:<id> placeholder, which isn't clickable for the
            # end user. Only draws from sources already retrieved for THIS query
            # (they've already passed the category/distance filters to get there),
            # never fetched or guessed from elsewhere. title/category stay
            # attributed to the manual-qa entry - it's still the actual source of
            # the answer content, only the citation url changes.
            crawled_fallback = max(
                (
                    source
                    for source in result.sources
                    if (source.url or source.source)
                    and not (source.url or source.source).startswith(MANUAL_QA_URL_PREFIX)
                ),
                key=lambda source: float(source.distance),
                default=None,
            )
            if crawled_fallback is not None:
                source_url = crawled_fallback.url or crawled_fallback.source

    return PrimarySource(
        title=best_source.source or source_url,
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


def _persist_exchange(
    ids: DeviceSession, question: str, answer: str, source: PrimarySource | None,
    cited: list[PrimarySource] = (),
) -> None:
    ensure_session(ids.session_id, ids.device_id, question)
    insert_message(ids.session_id, "en", "user", question)
    insert_message(
        ids.session_id,
        "en",
        "assistant",
        answer,
        source_label=source.title if source else None,
        source_url=source.url if source else None,
        source_links=[{"title": c.title, "url": c.url, "category": c.category} for c in cited],
    )


def _answer(
    query: str, k: int, ids: DeviceSession,
    attachment_text: str | None = None, attachment_names: list[str] = (),
) -> AskResponse:
    """The answer to one question (POST /ask and POST /ask/attachment), saved to the chat
    history. attachment_text: text of the attached PDFs, used in the answer prompts only."""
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
        try:
            ensure_ingested(collection, settings.data_dir)
        except FileNotFoundError as exc:
            logger.error("Automatic ingestion failed: %s", exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        try:
            result = answer_question(collection, query, k, attachment_text=attachment_text)
        except EmptyCollectionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        logger.info(
            "Answered /ask request with %d source(s) from categories: %s",
            len(result.sources),
            result.categories_used,
        )
        # A multi-part answer cites a source under every item; one extra chip for the whole
        # answer would just repeat the link of whichever item happened to score best
        # (observed: the German course PDF under the 7-part answer).
        # Nothing covered: the reply is only the not-covered text + contact, so no source chip.
        primary_source = (
            None
            if result.multipart or result.answer == NOTHING_COVERED_TEXT
            else _select_primary_source(result, query)
        )
        ask_response = AskResponse(
            question=query,
            answer=result.answer,
            prompt=result.prompt,
            sources=result.sources,
            primary_source=primary_source,
            source=primary_source,
            cited_sources=_select_cited_sources(result, primary_source),
            categories_used=result.categories_used,
        )

    ask_response.attachments_used = list(attachment_names)
    # the history shows the attached files' names under the question (never their content)
    saved_question = "\n".join([query] + [f"\U0001F4CE {name}" for name in attachment_names])
    _persist_exchange(ids, saved_question, ask_response.answer, ask_response.source, ask_response.cited_sources)
    return ask_response


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, ids: DeviceSession = Depends(get_device_and_session)) -> AskResponse:
    logger.info(
        "Received /ask request: query=%r k=%d use_category_filter=%s",
        request.query,
        request.k,
        request.use_category_filter,
    )
    return _answer(request.query, request.k, ids)


@router.post("/ask/attachment", response_model=AskResponse)
def ask_with_attachment(
    query: str = Form(..., min_length=1),
    k: int = Form(default=settings.default_k, ge=1, le=20),
    files: list[UploadFile] = File(...),
    ids: DeviceSession = Depends(get_device_and_session),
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
    return _answer(query, k, ids, "\n\n".join(blocks), names)

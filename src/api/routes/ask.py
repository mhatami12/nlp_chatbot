import logging
import re

from fastapi import APIRouter, Depends, HTTPException

from src.api.deps import DeviceSession, get_device_and_session
from src.api.schemas import AskRequest, AskResponse, PrimarySource
from src.config import settings
from src.ingestion.ingestion import ensure_ingested
from src.retrieval.retrieval import EmptyCollectionError, answer_question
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
MARKDOWN_LINK_PATTERN = re.compile(r"\[[^\]]+\]\((https?://[^\s)]+)\)")


def _extract_markdown_link_url(text: str) -> str | None:
    match = MARKDOWN_LINK_PATTERN.search(text or "")
    return match.group(1) if match else None


def _score_primary_source_candidate(source, categories_used: list[str], question: str) -> tuple[int, int, int, float]:
    text = source.text or ""
    source_url = source.url or source.source or ""
    category_match = 1 if source.category in categories_used else 0
    amount_question = bool(re.search(r"\b(how much|fee|fees|cost|costs|price|pricing|tuition|payment)\b", question, re.IGNORECASE))
    amount_match = 1 if amount_question and (AMOUNT_VALUE_PATTERN.search(text) or "fee" in source_url.lower()) else 0
    text_amount_match = 1 if amount_question and AMOUNT_VALUE_PATTERN.search(text) else 0

    return (
        text_amount_match,
        amount_match,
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

    for source in result.sources:
        source_url = source.url or source.source
        if not source_url or source_url in seen_urls:
            continue
        seen_urls.add(source_url)
        score = _score_primary_source_candidate(source, result.categories_used, question)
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
        # URL when the generated answer happens to have quoted one verbatim from the
        # source chunk (most manual-QA entries don't embed one, so this is a
        # best-effort upgrade, not a requirement).
        embedded_url = _extract_markdown_link_url(result.answer)
        if embedded_url:
            source_url = embedded_url

    return PrimarySource(
        title=best_source.source or source_url,
        url=source_url,
        category=best_source.category,
    )


def _persist_exchange(
    ids: DeviceSession, question: str, answer: str, source: PrimarySource | None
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
    )


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, ids: DeviceSession = Depends(get_device_and_session)) -> AskResponse:
    logger.info(
        "Received /ask request: query=%r k=%d use_category_filter=%s",
        request.query,
        request.k,
        request.use_category_filter,
    )
    collection = get_collection()

    gpa_answer = try_answer_gpa_conversion(request.query)
    if gpa_answer is not None:
        ask_response = AskResponse(
            question=request.query,
            answer=gpa_answer,
            prompt="Deterministic GPA conversion",
            sources=[],
            primary_source=None,
            source=None,
            categories_used=["calculator"],
        )
    else:
        try:
            ensure_ingested(collection, settings.data_dir)
        except FileNotFoundError as exc:
            logger.error("Automatic ingestion failed: %s", exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        try:
            result = answer_question(collection, request.query, request.k)
        except EmptyCollectionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        logger.info(
            "Answered /ask request with %d source(s) from categories: %s",
            len(result.sources),
            result.categories_used,
        )
        primary_source = _select_primary_source(result, request.query)
        ask_response = AskResponse(
            question=request.query,
            answer=result.answer,
            prompt=result.prompt,
            sources=result.sources,
            primary_source=primary_source,
            source=primary_source,
            categories_used=result.categories_used,
        )

    _persist_exchange(ids, request.query, ask_response.answer, ask_response.source)
    return ask_response

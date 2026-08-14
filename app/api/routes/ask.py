import logging
import re

from fastapi import APIRouter, HTTPException

from app.chroma_client import get_collection
from app.config import settings
from app.schemas import AskRequest, AskResponse, PrimarySource
from app.services.generation import GenerationError
from app.services.gpa_conversion import try_answer_gpa_conversion
from app.services.ingestion import ensure_ingested
from app.services.retrieval import EmptyCollectionError, answer_question

logger = logging.getLogger(__name__)

router = APIRouter(tags=["ask"])

AMOUNT_VALUE_PATTERN = re.compile(
    r"(?:[$€£]\s*\d+(?:[.,]\d+)?)|(?:\b\d+(?:[.,]\d+)?\s*(?:€|eur|euros?|usd|dollars?|gbp|pounds?)\b)",
    re.IGNORECASE,
)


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
        -float(source.distance),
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
    return PrimarySource(
        title=best_source.source or source_url,
        url=source_url,
        category=best_source.category,
    )


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    logger.info(
        "Received /ask request: question=%r k=%d use_category_filter=%s",
        request.question,
        request.k,
        request.use_category_filter,
    )
    collection = get_collection()

    gpa_answer = try_answer_gpa_conversion(request.question)
    if gpa_answer is not None:
        return AskResponse(
            question=request.question,
            answer=gpa_answer,
            prompt="Deterministic GPA conversion",
            sources=[],
            primary_source=None,
            categories_used=["calculator"],
        )

    try:
        ensure_ingested(collection, settings.data_dir)
    except FileNotFoundError as exc:
        logger.error("Automatic ingestion failed: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        result = answer_question(collection, request.question, request.k, request.use_category_filter)
    except EmptyCollectionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except GenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    logger.info(
        "Answered /ask request with %d source(s) from categories: %s",
        len(result.sources),
        result.categories_used,
    )
    return AskResponse(
        question=request.question,
        answer=result.answer,
        prompt=result.prompt,
        sources=result.sources,
        primary_source=_select_primary_source(result, request.question),
        categories_used=result.categories_used,
    )

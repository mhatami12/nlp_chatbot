import logging

from fastapi import APIRouter, HTTPException

from app.chroma_client import get_collection
from app.config import settings
from app.schemas import AskRequest, AskResponse
from app.services.generation import GenerationError
from app.services.ingestion import ensure_ingested
from app.services.retrieval import EmptyCollectionError, answer_question

logger = logging.getLogger(__name__)

router = APIRouter(tags=["ask"])


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    logger.info("Received /ask request: question=%r k=%d", request.question, request.k)
    collection = get_collection()

    try:
        ensure_ingested(collection, settings.data_dir)
    except FileNotFoundError as exc:
        logger.error("Automatic ingestion failed: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        result = answer_question(collection, request.question, request.k)
    except EmptyCollectionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except GenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    logger.info("Answered /ask request with %d source(s)", len(result.sources))
    return AskResponse(
        question=request.question,
        answer=result.answer,
        prompt=result.prompt,
        sources=result.sources,
    )

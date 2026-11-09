import logging

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.chroma_client import get_collection
from app.config import settings
from app.schemas import AskResponse
from app.services.attachments import AttachmentError, validate_and_extract_pdf
from app.services.generation import GenerationError
from app.services.ingestion import ensure_ingested
from app.services.information_extraction import _select_primary_source
from app.services.retrieval import EmptyCollectionError, answer_question

logger = logging.getLogger(__name__)

router = APIRouter(tags=["attachments"])


@router.post("/ask/attachment", response_model=AskResponse)
def ask_with_attachment(
    question: str = Form(...),
    k: int = Form(default=settings.default_k),
    use_category_filter: bool = Form(default=True),
    file: UploadFile = File(...),
) -> AskResponse:
    logger.info(
        "Received /ask/attachment request: question=%r filename=%r",
        question,
        file.filename,
    )

    content = file.file.read()
    try:
        attachment_text = validate_and_extract_pdf(file.filename or "", file.content_type or "", content)
    except AttachmentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    collection = get_collection()

    try:
        ensure_ingested(collection, settings.data_dir)
    except FileNotFoundError as exc:
        logger.error("Automatic ingestion failed: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        result = answer_question(collection, question, k, use_category_filter, attachment_text=attachment_text)
    except EmptyCollectionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except GenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    logger.info(
        "Answered /ask/attachment request with %d source(s) using attachment %r",
        len(result.sources),
        file.filename,
    )
    return AskResponse(
        question=question,
        answer=result.answer,
        prompt=result.prompt,
        sources=result.sources,
        primary_source=_select_primary_source(result, question),
        categories_used=result.categories_used,
        attachment_used=file.filename,
    )

import logging

import chromadb
from fastapi import APIRouter, Depends, HTTPException

from app.api.deps import get_chroma_collection
from app.config import settings
from app.schemas import IngestResponse
from app.services.ingestion import run_ingestion

logger = logging.getLogger(__name__)

router = APIRouter(tags=["ingest"])


@router.post("/ingest", response_model=IngestResponse)
def ingest(collection: chromadb.Collection = Depends(get_chroma_collection)) -> IngestResponse:
    logger.info("Received /ingest request")
    try:
        result = run_ingestion(collection, settings.data_dir)
    except FileNotFoundError as exc:
        logger.error("Ingestion failed: %s", exc)
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    logger.info(
        "Ingestion succeeded: %d document(s), %d chunk(s)",
        result.documents,
        result.chunks,
    )
    return IngestResponse(status="success", documents=result.documents, chunks=result.chunks)

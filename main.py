import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import src.vectordb.chroma_client  # noqa: F401 - configure Chroma cache paths before other imports

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from src.api.routes import ask, health, suggested_questions
from src.config import settings
from src.ingestion.ingestion import check_knowledge_base
from src.embeddings.embeddings import configure_llamaindex_embed_model, warm_up_embed_model
from src.llm.model_provider import _resolve_device, configure_llamaindex_llm, warm_up_llm
from src.utils.logging_config import setup_logging
from src.utils.request_id import RequestIdMiddleware
from src.vectordb.chroma_client import get_collection

setup_logging()

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = _resolve_device(settings.device)
    configure_llamaindex_embed_model(device)
    configure_llamaindex_llm()
    started = time.monotonic()
    warm_up_embed_model()
    warm_up_llm()
    logger.info("LlamaIndex model ready on %r (warm-up %.2fs)", device, time.monotonic() - started)
    check_knowledge_base(get_collection(), settings.data_dir)
    yield


app = FastAPI(title="NLP Chatbot", version="0.1.0", lifespan=lifespan)
app.add_middleware(RequestIdMiddleware)

app.include_router(health.router)
app.include_router(ask.router, prefix="/api")
app.include_router(suggested_questions.router, prefix="/api")

app.mount(
    "/",
    StaticFiles(directory=Path(__file__).resolve().parent / "static", html=True),
    name="static",
)

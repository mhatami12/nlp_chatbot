import logging
from contextlib import asynccontextmanager
from pathlib import Path

import src.vectordb.chroma_client  # noqa: F401 - configure Chroma cache paths before other imports

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from src.api.routes import ask, health, sessions, suggested_questions
from src.llm.model_provider import get_model_provider
from src.services.db import init_db
from src.utils.logging_config import setup_logging

setup_logging()
init_db()

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    provider = get_model_provider()
    provider.load_model()
    provider.warm_up()
    logger.info("Model %r ready on %r", provider.model_name, provider.device)
    yield


app = FastAPI(title="NLP Chatbot", version="0.1.0", lifespan=lifespan)

app.include_router(health.router)
app.include_router(ask.router, prefix="/api")
app.include_router(sessions.router, prefix="/api")
app.include_router(suggested_questions.router, prefix="/api")

app.mount(
    "/",
    StaticFiles(directory=Path(__file__).resolve().parent / "static", html=True),
    name="static",
)

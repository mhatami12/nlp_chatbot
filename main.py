from pathlib import Path

import src.vectordb.chroma_client  # noqa: F401 - configure Chroma cache paths before other imports

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from src.api.routes import ask, health, sessions, suggested_questions
from src.services.db import init_db
from src.utils.logging_config import setup_logging

setup_logging()
init_db()

app = FastAPI(title="NLP Chatbot", version="0.1.0")

app.include_router(health.router)
app.include_router(ask.router, prefix="/api")
app.include_router(sessions.router, prefix="/api")
app.include_router(suggested_questions.router, prefix="/api")

app.mount(
    "/",
    StaticFiles(directory=Path(__file__).resolve().parent / "static", html=True),
    name="static",
)

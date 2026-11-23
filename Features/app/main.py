import app.chroma_client  # noqa: F401 - configure Chroma cache paths before other imports

from fastapi import FastAPI

from app.api.routes import ask, attachments, health, web
from app.logging_config import setup_logging

setup_logging()

app = FastAPI(title="NLP Chatbot", version="0.1.0")

app.include_router(health.router)
app.include_router(ask.router)
app.include_router(attachments.router)
app.include_router(web.router)

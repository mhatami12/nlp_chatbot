from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.templating import Jinja2Templates

from app.config import settings
from app.services.disclaimer import DISCLAIMER_LABEL, DISCLAIMER_TEXT

router = APIRouter(tags=["web"])

templates = Jinja2Templates(directory=Path(__file__).resolve().parent.parent.parent / "templates")


@router.get("/")
def index(request: Request):
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "default_k": settings.default_k,
            "disclaimer_label": DISCLAIMER_LABEL,
            "disclaimer_text": DISCLAIMER_TEXT,
        },
    )

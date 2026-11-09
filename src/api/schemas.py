from typing import Annotated

from pydantic import AfterValidator, BaseModel, Field
from pydantic_core import PydanticCustomError

from src.config import settings
from src.services.input_processing import meaningless_reason, sanitize_query


MAX_QUERY_CHARS = 5000


def clean_question(value: str) -> str:
    """Validator of every question: the sanitized text, or a validation error if nothing
    answerable is left (empty, only symbols, the same word over and over). FastAPI checks it
    while reading the request, so an invalid question gets a 422 before the endpoint runs:
    no retrieval, no model call, no PDF parsing."""
    cleaned = sanitize_query(value)
    if not cleaned:
        raise PydanticCustomError("empty_question", "The question is empty after removing special characters.")
    reason = meaningless_reason(cleaned)
    if reason:
        raise PydanticCustomError("not_a_question", reason)
    return cleaned


# the length is checked on the raw input, the content after sanitizing
Question = Annotated[str, Field(min_length=1, max_length=MAX_QUERY_CHARS), AfterValidator(clean_question)]


class AskRequest(BaseModel):
    query: Question
    k: int = Field(default_factory=lambda: settings.default_k, ge=1, le=20)
    use_category_filter: bool = Field(default=True, description="Use category-aware retrieval")


class SourceHit(BaseModel):
    text: str
    source: str
    distance: float
    category: str = Field(default="general", description="Document category")
    url: str = Field(default="", description="Source URL")
    chunk_id: str = Field(default="", description="Chunk id in ChromaDB (orders the chunks of one page)")


class PrimarySource(BaseModel):
    title: str
    url: str
    category: str = Field(default="general", description="Document category")


class AskResponse(BaseModel):
    question: str
    answer: str
    prompt: str
    sources: list[SourceHit]
    primary_source: PrimarySource | None = None
    source: PrimarySource | None = None
    # every page the answer is drawn from, primary_source first (empty when there is none)
    cited_sources: list[PrimarySource] = Field(default_factory=list)
    # file names of the PDFs attached to the question (POST /api/ask/attachment)
    attachments_used: list[str] = Field(default_factory=list)
    categories_used: list[str] = Field(default_factory=list, description="Categories used for retrieval")


class SuggestedQuestion(BaseModel):
    emoji: str
    text: str


class SuggestedQuestionsResponse(BaseModel):
    questions: list[SuggestedQuestion]

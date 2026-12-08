from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field
from pydantic_core import PydanticCustomError

from src.config import settings
from src.services.input_processing import meaningless_reason, sanitize_query


MAX_QUERY_CHARS = 1500


def clean_question(value: str) -> str:
    
    cleaned = sanitize_query(value)
    if not cleaned:
        raise PydanticCustomError("empty_question", "The question is empty after removing special characters.")
    reason = meaningless_reason(cleaned)
    if reason:
        raise PydanticCustomError("not_a_question", reason)
    return cleaned


# the length is checked on the raw input, the content after sanitizing
Question = Annotated[str, Field(min_length=1, max_length=MAX_QUERY_CHARS), AfterValidator(clean_question)]


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(default="", max_length=MAX_QUERY_CHARS * 4)


class AskRequest(BaseModel):
    query: Question
    k: int = Field(default_factory=lambda: settings.default_k, ge=1, le=20)
    use_category_filter: bool = Field(default=True, description="Use category-aware retrieval")
    # the earlier messages of this chat, oldest first (the UI sends the last 5 question/answer
    # pairs); used only to understand a follow-up such as "and for the winter semester?"
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)
    # the outcome of every earlier answer of this chat, oldest first, as the response gave it
    # ("answered" / "none" / "fallback", src/services/contact_fallback.py)
    answer_outcomes: list[Literal["answered", "none", "fallback"]] = Field(default_factory=list, max_length=500)


class SourceHit(BaseModel):
    text: str
    source: str
    distance: float
    category: str = Field(default="general", description="Document category")
    url: str = Field(default="", description="Source URL")
    chunk_id: str = Field(default="", description="Chunk id in ChromaDB (orders the chunks of one page)")
    note: str = Field(default="", description="data_sources.yaml note of the page, shown to the model only")
    scope: str = Field(default="", description='"general": information for all programmes (data_sources.yaml)')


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
    categories_used: list[str] = Field(default_factory=list, description="Categories used for retrieval")
    # the follow-up rewritten with the chat ("and for the winter semester?" -> a full question);
    # empty when the question was answered as it was asked
    resolved_question: str = ""
    # "answered" / "none" / "fallback": the UI sends it back in answer_outcomes
    outcome: str = "answered"


class SuggestedQuestion(BaseModel):
    emoji: str
    text: str


class SuggestedQuestionsResponse(BaseModel):
    questions: list[SuggestedQuestion]

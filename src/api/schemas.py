from pydantic import BaseModel, Field

from src.config import settings


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1)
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


class MessageOut(BaseModel):
    role: str
    content: str
    source_label: str | None = None
    source_url: str | None = None
    source_links: list[PrimarySource] = Field(default_factory=list)
    created_at: str


class HistoryResponse(BaseModel):
    session_id: str | None
    messages: list[MessageOut]


class SessionSummary(BaseModel):
    session_id: str
    created_at: str
    preview: str | None = None


class SessionsResponse(BaseModel):
    sessions: list[SessionSummary]


class NewSessionResponse(BaseModel):
    session_id: str


class DeleteSessionResponse(BaseModel):
    was_active: bool


class SuggestedQuestion(BaseModel):
    emoji: str
    text: str


class SuggestedQuestionsResponse(BaseModel):
    questions: list[SuggestedQuestion]

from pydantic import BaseModel, Field

from app.config import settings


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    k: int = Field(default=settings.default_k, ge=1, le=20)
    use_category_filter: bool = Field(default=True, description="Use category-aware retrieval")


class SourceHit(BaseModel):
    text: str
    source: str
    distance: float
    category: str = Field(default="general", description="Document category")
    url: str = Field(default="", description="Source URL")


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
    categories_used: list[str] = Field(default_factory=list, description="Categories used for retrieval")

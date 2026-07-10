from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    k: int = Field(default=2, ge=1, le=20)


class SourceHit(BaseModel):
    text: str
    source: str
    distance: float


class AskResponse(BaseModel):
    question: str
    answer: str
    prompt: str
    sources: list[SourceHit]

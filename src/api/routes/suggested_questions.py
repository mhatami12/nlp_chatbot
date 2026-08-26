from fastapi import APIRouter

from src.api.schemas import SuggestedQuestion, SuggestedQuestionsResponse

router = APIRouter(tags=["suggested-questions"])

SUGGESTED_QUESTIONS: list[SuggestedQuestion] = [
    SuggestedQuestion(emoji="📝", text="How can I apply?"),
    SuggestedQuestion(emoji="🌐", text="What English proficiency proof is required?"),
    SuggestedQuestion(emoji="📚", text="Which modules are part of the program?"),
]


@router.get("/suggested-questions", response_model=SuggestedQuestionsResponse)
def get_suggested_questions() -> SuggestedQuestionsResponse:
    return SuggestedQuestionsResponse(questions=SUGGESTED_QUESTIONS)

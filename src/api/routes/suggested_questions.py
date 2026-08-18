from fastapi import APIRouter

from src.api.schemas import SuggestedQuestion, SuggestedQuestionsResponse

router = APIRouter(tags=["suggested-questions"])

SUGGESTED_QUESTIONS: dict[str, list[SuggestedQuestion]] = {
    "de": [
        SuggestedQuestion(emoji="📝", text="Wie kann ich mich bewerben?"),
        SuggestedQuestion(emoji="🌐", text="Welcher Englischnachweis wird benötigt?"),
        SuggestedQuestion(emoji="📚", text="Welche Module gehören zum Studiengang?"),
    ],
    "en": [
        SuggestedQuestion(emoji="📝", text="How can I apply?"),
        SuggestedQuestion(emoji="🌐", text="What English proficiency proof is required?"),
        SuggestedQuestion(emoji="📚", text="Which modules are part of the program?"),
    ],
}


@router.get("/suggested-questions", response_model=SuggestedQuestionsResponse)
def get_suggested_questions(lang: str = "de") -> SuggestedQuestionsResponse:
    questions = SUGGESTED_QUESTIONS.get(lang, SUGGESTED_QUESTIONS["de"])
    return SuggestedQuestionsResponse(questions=questions)

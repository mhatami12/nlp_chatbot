from src.api.schemas import SourceHit
from src.prompts.prompts import build_prompt
from src.retrieval.retrieval import _make_answer_more_robust


def test_build_prompt_requires_missing_information_when_context_is_incomplete():
    chat_prompt = build_prompt(
        "How much is the admission fee?",
        [SourceHit(text="An evaluation fee applies.", source="https://example.com", distance=0.1)],
    )

    assert "do not guess" in chat_prompt.system
    assert "do not specify the amount" in chat_prompt.system
    assert chat_prompt.user == "How much is the admission fee?"


def test_amount_questions_fall_back_to_explicit_missing_amount_answer():
    answer = _make_answer_more_robust(
        "How much is the admission fee?",
        [SourceHit(text="An evaluation fee applies.", source="https://example.com", distance=0.1)],
        "The application is completed after you press submit.",
    )

    assert answer == "The available sources mention that a fee applies, but they do not specify the amount."


def test_amount_questions_keep_answers_when_context_contains_numeric_amount():
    answer = _make_answer_more_robust(
        "How much is the admission fee?",
        [SourceHit(text="The admission fee is 75 EUR.", source="https://example.com", distance=0.1)],
        "The admission fee is 75 EUR.",
    )

    assert answer == "The admission fee is 75 EUR."


def test_amount_questions_override_incorrect_missing_info_when_context_has_amount():
    answer = _make_answer_more_robust(
        "How much is the evaluation fee?",
        [
            SourceHit(
                text=(
                    "Evaluation fee for international students. "
                    "The University of Trier charges an evaluation fee of 70 Euro."
                ),
                source="https://www.uni-trier.de/example",
                distance=0.1,
            )
        ],
        "The available sources do not specify the amount.",
    )

    assert answer == "The available sources indicate an evaluation fee of 70 Euro."
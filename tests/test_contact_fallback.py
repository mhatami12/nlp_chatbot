from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from main import app
from src.retrieval.multipart import NOTHING_COVERED_TEXT
from src.retrieval.retrieval import AnswerResult
from src.services.contact_fallback import (
    ANSWERED, FALLBACK, NONE, answer_outcome, fallback_reason, fallback_response, with_fallback,
)


def test_outcome_of_an_answer():
    assert answer_outcome("Text", ["https://x.de"], nothing_covered=False) == ANSWERED
    assert answer_outcome("See https://x.de/page.", [], nothing_covered=False) == ANSWERED
    assert answer_outcome("Text without link", [], nothing_covered=False) == NONE
    # the not-covered reply carries the advisor's contact link, but it is no result
    assert answer_outcome("Not covered. Contact details: https://x.de", ["https://x.de"], nothing_covered=True) == NONE
    assert answer_outcome("Your German grade is 1.7.", [], nothing_covered=False, calculator=True) == ANSWERED


def test_two_in_a_row_trigger_the_fallback():
    assert fallback_reason([], NONE) == ""
    assert fallback_reason([ANSWERED, NONE], NONE).startswith("2 answers in a row")
    assert fallback_reason([NONE, ANSWERED], NONE) == ""
    assert fallback_reason([NONE], ANSWERED) == ""


def test_five_in_a_chat_trigger_the_fallback():
    previous = [NONE, ANSWERED, NONE, ANSWERED, NONE, ANSWERED, NONE, ANSWERED]
    assert fallback_reason(previous, NONE).startswith("5 answers in this chat")
    assert fallback_reason(previous[:-2], NONE) == ""


def test_counts_start_again_after_a_fallback():
    assert fallback_reason([NONE, FALLBACK], NONE) == ""
    assert fallback_reason([NONE, FALLBACK, NONE], NONE).startswith("2 answers in a row")
    previous = [NONE, ANSWERED, NONE, ANSWERED, NONE, ANSWERED, NONE, ANSWERED, FALLBACK, ANSWERED]
    assert fallback_reason(previous, NONE) == ""


def test_fallback_text():
    assert "nlp@uni-trier.de" in fallback_response()
    assert with_fallback("anything", nothing_covered=True) == fallback_response()
    assert with_fallback("Some answer.", nothing_covered=False) == (
        "Some answer.\n\nPlease contact the NLP Study Advisor: nlp@uni-trier.de")


def _not_covered():
    return AnswerResult(answer=NOTHING_COVERED_TEXT, prompt="", sources=[], categories_used=[])


def _ask(outcomes):
    with patch("src.api.routes.ask.get_collection", return_value=Mock()), \
         patch("src.api.routes.ask.ensure_ingested"), \
         patch("src.api.routes.ask.correct_typos", side_effect=lambda q, c: q), \
         patch("src.api.routes.ask.answer_question", return_value=_not_covered()):
        return TestClient(app).post("/api/ask", json={"query": "What is the cafeteria menu?",
                                                      "answer_outcomes": outcomes}).json()


def test_route_gives_the_outcome_and_the_fallback():
    first = _ask([])
    assert first["outcome"] == NONE and "nlp@uni-trier.de" not in first["answer"]
    second = _ask([NONE])
    assert second["outcome"] == FALLBACK and second["answer"] == fallback_response()


def test_answer_saying_the_sources_do_not_counts_as_none_even_with_links():
    for answer in ("The available sources do not mention the number of students admitted.",
                   "1. Fee\nNo fee.\n2. Housing\nThe available sources don't cover housing.",
                   "the available sources do not include Duolingo among the accepted tests."):
        assert answer_outcome(answer, ["https://x.de"], nothing_covered=False) == NONE
    assert answer_outcome("Other sources do not say more. See https://x.de", [], nothing_covered=False) == ANSWERED

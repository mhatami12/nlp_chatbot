from src.api.schemas import SourceHit
from src.prompts.prompts import build_prompt
from src.retrieval.retrieval import (
    _ensure_mandatory_module_list_complete,
    _ensure_toefl_mentioned,
    _is_audience_relevant,
    _make_answer_more_robust,
)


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


def test_audience_scoped_chunk_excluded_for_generic_question():
    assert _is_audience_relevant("How can I apply?", {"audience": "india"}) is False


def test_audience_scoped_chunk_included_when_question_names_the_audience():
    assert _is_audience_relevant("How do applicants from India apply?", {"audience": "india"}) is True


def test_chunk_without_audience_tag_is_always_relevant():
    assert _is_audience_relevant("How can I apply?", {}) is True


ENGLISH_PROFICIENCY_CHUNK_TEXT = (
    "Accepted proof of English language proficiency for ETM applicants: applicants "
    "must prove proficiency at a level equivalent to C1 of the CEF. IELTS / IELTS "
    "Academic Online: total score of at least 6.5 points. UNIcert III: accepted as "
    "proof with no additional score requirement. Cambridge Certificate in Advanced "
    "English (CAE): accepted as proof with no additional score requirement. TOEFL: at "
    "least 215 points (computer-based), 550 points (paper-based), or 80 points "
    "(internet-based)."
)


def test_ensure_toefl_mentioned_appends_toefl_when_model_drops_it():
    hits = [SourceHit(text=ENGLISH_PROFICIENCY_CHUNK_TEXT, source="https://example.com", distance=0.1)]
    answer = (
        "The required proof of English language proficiency includes an IELTS score "
        "of at least 6.5 points, a UNIcert III certificate, or a Cambridge Certificate "
        "in Advanced English (CAE)."
    )

    result = _ensure_toefl_mentioned("What English proficiency proof is required?", hits, answer)

    assert "TOEFL" in result
    assert "215 points" in result
    assert answer in result


def test_ensure_toefl_mentioned_leaves_answer_alone_when_toefl_already_present():
    hits = [SourceHit(text=ENGLISH_PROFICIENCY_CHUNK_TEXT, source="https://example.com", distance=0.1)]
    answer = "Accepted tests include IELTS, UNIcert III, CAE, and TOEFL (215/550/80 points)."

    result = _ensure_toefl_mentioned("What English proficiency proof is required?", hits, answer)

    assert result == answer


def test_ensure_toefl_mentioned_ignores_unrelated_questions():
    hits = [SourceHit(text=ENGLISH_PROFICIENCY_CHUNK_TEXT, source="https://example.com", distance=0.1)]
    answer = "Applications open in mid-December for the summer semester."

    result = _ensure_toefl_mentioned("How can I apply?", hits, answer)

    assert result == answer


def test_ensure_toefl_mentioned_leaves_answer_alone_when_context_lacks_toefl():
    hits = [SourceHit(text="Applicants must prove English proficiency at C1 level.", source="https://example.com", distance=0.1)]
    answer = "You need to prove English proficiency at a C1 level."

    result = _ensure_toefl_mentioned("What English proficiency proof is required?", hits, answer)

    assert result == answer


MODULE_LIST_CHUNK_TEXT = (
    "The Natural Language Processing M.Sc. programme (1-Fach) has 5 mandatory modules "
    "(Pflichtmodule), totaling 75 LP (credit points): Module 1: Machine Learning for "
    "Natural Language Understanding (10 LP). Module 2: Natural Language Processing "
    "(10 LP). Module 3: Advanced Topics in Computational Text and Media Science "
    "(10 LP). Module 4: Research Case Studies (15 LP). Module 5: Master's Thesis "
    "(30 LP). In addition to the mandatory modules, students complete Compulsory "
    "Elective Modules (Wahlpflichtmodule) totaling 25 LP and Free Elective Modules "
    "(Wahlmodule) totaling 20 LP, for 120 LP overall."
)


def test_ensure_mandatory_module_list_complete_rebuilds_answer_when_model_drops_a_module():
    # Reproduces the observed failure: the model truncates the real 5-module list to
    # four and misstates the total, even though the complete list is in context.
    hits = [SourceHit(text=MODULE_LIST_CHUNK_TEXT, source="https://example.com", distance=0.1)]
    answer = (
        "The mandatory modules for the program are as follows:\n"
        "1. Machine Learning for Natural Language Understanding - 10 LP\n"
        "2. Natural Language Processing - 10 LP\n"
        "3. Advanced Topics in Computational Text and Media Science - 10 LP\n"
        "4. Research Case Studies - 15 LP\n"
        "These four modules together total 75 LP (credit points)."
    )

    result = _ensure_mandatory_module_list_complete(
        "Which mandatory modules are part of the program?", hits, answer
    )

    assert "Master's Thesis" in result
    assert "5 modules" in result
    assert "75 LP" in result


def test_ensure_mandatory_module_list_complete_leaves_answer_alone_when_all_modules_present():
    hits = [SourceHit(text=MODULE_LIST_CHUNK_TEXT, source="https://example.com", distance=0.1)]
    answer = (
        "The mandatory modules are Machine Learning for Natural Language Understanding, "
        "Natural Language Processing, Advanced Topics in Computational Text and Media "
        "Science, Research Case Studies, and Master's Thesis."
    )

    result = _ensure_mandatory_module_list_complete(
        "Which mandatory modules are part of the program?", hits, answer
    )

    assert result == answer


def test_ensure_mandatory_module_list_complete_ignores_unrelated_questions():
    hits = [SourceHit(text=MODULE_LIST_CHUNK_TEXT, source="https://example.com", distance=0.1)]
    answer = "Applications open in mid-December for the summer semester."

    result = _ensure_mandatory_module_list_complete("How can I apply?", hits, answer)

    assert result == answer


def test_ensure_mandatory_module_list_complete_leaves_answer_alone_when_context_lacks_module_list():
    hits = [SourceHit(text="These consist of ten mandatory core courses.", source="https://example.com", distance=0.1)]
    answer = "There are ten mandatory core courses."

    result = _ensure_mandatory_module_list_complete(
        "Which mandatory modules are part of the program?", hits, answer
    )

    assert result == answer
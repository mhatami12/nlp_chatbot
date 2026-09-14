from src.api.schemas import SourceHit
from src.prompts.prompts import build_prompt
from src.retrieval.retrieval import _ensure_mandatory_module_list_complete


def test_build_prompt_requires_missing_information_when_context_is_incomplete():
    chat_prompt = build_prompt(
        "How much is the admission fee?",
        [SourceHit(text="An evaluation fee applies.", source="https://example.com", distance=0.1)],
    )

    assert "do not guess" in chat_prompt.system
    assert "do not specify the amount" in chat_prompt.system
    assert chat_prompt.user == "How much is the admission fee?"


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

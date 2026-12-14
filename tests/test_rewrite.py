from src.retrieval.rewrite import (ENGLISH_PROOF_TERMS, STUDY_PLAN_TERMS, with_dean, with_english_proof_terms,
                                   with_study_plan_terms)


def test_head_of_the_faculty_is_asked_as_the_dean():
    assert with_dean("who is the head of the faculty?") == "who is the dean of the faculty?"
    assert with_dean("Who is the faculty head") == "Who is the dean of the faculty"
    assert with_dean("who is the head of the department?") == "who is the head of the department?"
    assert with_dean("who is the dean?") == "who is the dean?"


def test_module_handbook_and_programme_structure_search_the_study_plan():
    assert with_study_plan_terms("Where can I find the module handbook?") == (
        f"Where can I find the module handbook {STUDY_PLAN_TERMS}?")
    assert with_study_plan_terms("Where can the programme structure be found online?") == (
        f"Where can the programme structure {STUDY_PLAN_TERMS} be found online?")
    for q in ("what modules are there?", "where is the study plan and module handbook?",
              "Which modules are in the first semester?"):
        assert with_study_plan_terms(q) == q


def test_a_medium_of_instruction_question_searches_the_english_proof_page():
    # 2026-12-14: "certificate ... contain" found the examination office's medical certificate rule
    for question in ["What does the MOI certificate have to contain?", "Is a moi letter accepted?",
                     "Can I use a Medium of Instruction certificate?", "is a mode-of-instruction letter enough"]:
        assert with_english_proof_terms(question) == f"{question} {ENGLISH_PROOF_TERMS}", question
    # every other question is searched as it is
    for question in ["What does the medical certificate have to contain?", "Is TOEFL accepted?",
                     "Is MOI enough as proof of English language proficiency?", "What is the moisture?",
                     "instruction for the application"]:
        assert with_english_proof_terms(question) == question, question


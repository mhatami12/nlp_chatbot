from src.retrieval.rewrite import STUDY_PLAN_TERMS, with_dean, with_study_plan_terms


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

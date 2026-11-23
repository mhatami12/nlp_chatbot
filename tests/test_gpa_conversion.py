from src.services.gpa_conversion import try_answer_gpa_conversion


def test_non_gpa_question_returns_none():
    assert try_answer_gpa_conversion("What are the admission requirements?") is None


def test_gpa_question_without_numbers_prompts_for_scale():
    answer = try_answer_gpa_conversion("Can you convert my GPA to German GPA?")
    assert answer is not None
    assert "Please provide your GPA" in answer
    assert "Quick options:" in answer
    assert "1) Use 4.0 scale" in answer


def test_gpa_conversion_with_fraction_format():
    answer = try_answer_gpa_conversion("Convert 3.5/4.0 GPA to German GPA")
    assert answer is not None
    assert "approximately 1.75" in answer


def test_gpa_conversion_honors_explicit_pass_grade():
    answer = try_answer_gpa_conversion(
        "Convert 3.2/4.0 GPA to German GPA, minimum passing grade is 1.0"
    )
    assert answer is not None
    assert "approximately 1.80" in answer
    assert "I assumed the minimum passing grade" not in answer


def test_gpa_conversion_flags_invalid_scale():
    answer = try_answer_gpa_conversion("Convert 4.5/4.0 GPA to German GPA")
    assert answer is not None
    assert "must be within the stated scale" in answer


def test_grade_only_question_asks_for_missing_scale():
    answer = try_answer_gpa_conversion(
        "I am from Bangladesh. The grade for my bachelor is 3.98. What would be my equivalent grade in german grading system?"
    )
    assert answer is not None
    assert "I still need your grading scale" in answer
    assert "3.98/4.0" in answer
    assert "Since you mentioned Bangladesh" in answer
    assert "4.0 or 5.0" in answer
    assert "Estimated German GPA" in answer
    assert "1.03 on 4.0 scale" in answer
    assert "2.22 on 5.0 scale" in answer
    assert "1) Use 4.0 scale -> '3.98/4.0'" in answer
    assert "2) Use 5.0 scale -> '3.98/5.0'" in answer


def test_nlp_eligibility_without_scale_asks_for_the_scale_and_shows_outcomes():
    answer = try_answer_gpa_conversion(
        "I am student. I want NLP study. I graduate CS. gpa: 2.9. Can I do master NLP?"
    )
    assert "Which scale" in answer
    assert "minimum German grade of 2.3" in answer
    assert "If 2.9 is already a German grade" in answer
    assert "about 2.65" in answer


def test_nlp_eligibility_with_scale_converts_and_compares():
    answer = try_answer_gpa_conversion("CS bachelor, 3.4/4.0 GPA. Can I apply for the NLP master?")
    assert "about 1.90" in answer
    assert "meets the minimum grade of 2.3" in answer


def test_nlp_eligibility_with_german_grade_is_compared_directly():
    answer = try_answer_gpa_conversion("My German grade is 2.4 in linguistics, can I apply to the NLP master?")
    assert "worse than the minimum grade of 2.3" in answer


def test_questions_without_a_grade_value_are_not_intercepted():
    assert try_answer_gpa_conversion("Can I apply to the NLP master with a minimum GPA?") is None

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


# --- 2026-12-01: special characters of GPA input ---

def test_grade_inputs_pass_the_question_check_and_keep_their_scale():
    from src.services.input_processing import meaningless_reason, sanitize_query

    for raw, cleaned in [("(9.98/10)", "(9.98/10)"), ("9.98/10", "9.98/10"), ("9.98 out of 10", "9.98 out of 10"),
                         ("GPA: 3,75/4,00", "GPA: 3,75/4,00"), ("9.98⁄10", "9.98/10"),
                         ("9.98／10", "9.98/10"), ("3.5 ÷ 4", "3.5 / 4")]:
        assert sanitize_query(raw) == cleaned
        assert meaningless_reason(cleaned) is None, raw
    # still rejected: symbols, a bare number, the same word over and over
    assert meaningless_reason(sanitize_query("^^^^.--^-----"))
    assert meaningless_reason("12345")
    assert meaningless_reason("hello " * 25)


def test_grades_in_a_sentence_with_brackets_and_decimal_commas():
    from src.services.gpa_conversion import try_answer_gpa_conversion

    answer = try_answer_gpa_conversion("My GPA is (9.98/10), what is it in the German system?")
    assert "approximately 1.01" in answer and "9.98/10.00" in answer
    assert "approximately 1.38" in try_answer_gpa_conversion("Convert my GPA 3,75/4,00 to the German grade")


def test_a_bare_grade_reply_is_read_with_the_question_that_asked_for_it():
    from src.services.gpa_conversion import try_answer_gpa_conversion, with_gpa_context

    history = [
        {"role": "user", "text": "I have a GPA of 9.98 in computer science, can I apply for NLP?"},
        {"role": "assistant", "text": "A GPA of 9.98 means different things in different grading systems. "
                                      "Which scale is your grade on? Please reply with your grade and scale, "
                                      "for example '2.9/4.0'."},
    ]
    combined = with_gpa_context("(9.98/10)", history)
    assert combined.startswith("(9.98/10)") and "computer science, can I apply for NLP" in combined
    answer = try_answer_gpa_conversion(combined)
    assert "computer science needs a minimum German grade of 2.3" in answer and "about 1.01" in answer
    # without the calculator's question: a plain conversion
    assert "approximately 1.01" in try_answer_gpa_conversion(with_gpa_context("9.98/10", []))
    # anything else is left alone
    assert with_gpa_context("Is module 1 of 2 mandatory?", history) == "Is module 1 of 2 mandatory?"


def test_a_grade_follow_up_uses_the_programme_and_country_of_the_chat():
    # 2026-12-01: "i am a student from india. I want to apply for nlp ..." then "my gpa is 7.8. can I apply?"
    from src.services.gpa_conversion import try_answer_gpa_conversion, with_gpa_context

    history = [{"role": "user", "text": "i am a student from india. I want to apply for nlp. what is the procedure?"},
               {"role": "assistant", "text": "First, you need to register in PORTA."}]
    answer = try_answer_gpa_conversion(with_gpa_context("my gpa is 7.8. can I apply?", history))
    assert "fits only the 10-point scale, which is common in India" in answer
    assert "about 2.32" in answer and "meets the minimum only for a computational linguistics degree" in answer
    assert "minimum passing grade is 4 instead: about 2.10" in answer
    assert "already a German grade" not in answer          # 7.8 cannot be one
    # an earlier grade in the chat is never taken for the new one
    history[0]["text"] = "My GPA was 3.1/4 last year, I want to apply for nlp"
    assert "3.1" not in with_gpa_context("my gpa is 7.8. can I apply?", history)
    # without the chat the message is not about the programme: left to the normal pipeline
    assert try_answer_gpa_conversion(with_gpa_context("my gpa is 7.8. can I apply?", [])) is None


def test_a_grade_reply_keeps_the_programme_from_further_back_in_the_chat():
    # 2026-12-01: "... from india ... apply for nlp", "my gpa is 7.8. can I apply?", then "it's 7.8/10"
    from src.services.gpa_conversion import try_answer_gpa_conversion, with_gpa_context

    history = [
        {"role": "user", "text": "i am a student from india. I want to apply for nlp. what is the procedure?"},
        {"role": "assistant", "text": "First, you need to register in PORTA."},
        {"role": "user", "text": "my gpa is 7.8. can I apply?"},
        {"role": "assistant", "text": "A GPA of 7.8 means different things in different grading systems. "
                                      "Please reply with your grade and scale, for example '2.9/4.0'."},
    ]
    answer = try_answer_gpa_conversion(with_gpa_context("it's 7.8/10", history))
    assert "Your 7.8/10 converts to a German grade of about 2.32" in answer
    assert "meets the minimum only for a computational linguistics degree" in answer
    assert "minimum passing grade is 4 instead: about 2.10" in answer
    assert "Tell me your Bachelor's subject" in answer

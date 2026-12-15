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


def _words(text: str) -> list[str]:
    return [w for w in text.split() if w != "-"]


# --- line breaks survive the sentence-dropping guards -------------------------------
from src.retrieval.retrieval import (  # noqa: E402
    _strip_false_acknowledgment_of_user_details,
    _strip_fabricated_ects_conversion,
)


def test_sentence_guards_keep_line_breaks_of_a_formatted_answer():
    # Before: the guards re-joined sentences with " ", so a bulleted answer reached
    # the UI as a single line.
    answer = "- The programme has 120 LP.\n- It starts in the winter semester.\n\nNext steps\nApply online."
    assert _strip_fabricated_ects_conversion(answer) == answer
    assert _strip_false_acknowledgment_of_user_details(answer, "How many LP?") == answer


def test_ects_guard_drops_conversion_but_keeps_line_breaks():
    answer = "- The programme has 120 LP.\n- Since 1 LP equals 6 ECTS, that is 720 ECTS.\n- It starts in winter."
    result = _strip_fabricated_ects_conversion(answer)
    assert "720" not in result
    assert result == "- The programme has 120 LP.\n- It starts in winter."


# --- multi-part questions ----------------------------------------------------------
from src.retrieval.multipart import (  # noqa: E402
    NOT_COVERED_TEXT,
    NOTHING_COVERED_TEXT,
    SubQuestion,
    answer_multipart,
    grounded_text,
    regarding_heading,
    split_sub_questions,
)
from src.prompts.prompts import SUBQUESTION_NOT_ANSWERED  # noqa: E402

STUDENT_EMAIL = (
    "I am an admitted MSc student. Questions about my late arrival: 1. Is it possible to follow "
    "these modules online? 2. Can I still register for the exams? Questions about my study plan: "
    "3. In which semester is Applied Linguistics usually offered?"
)


def test_split_sub_questions_finds_numbered_items_and_group_headings():
    preface, subs = split_sub_questions(STUDENT_EMAIL)
    assert preface == "I am an admitted MSc student."
    assert [(s.label, s.text, s.heading) for s in subs] == [
        ("1", "Is it possible to follow these modules online?", "Questions about my late arrival"),
        ("2", "Can I still register for the exams?", "Questions about my late arrival"),
        ("3", "In which semester is Applied Linguistics usually offered?", "Questions about my study plan"),
    ]


def test_split_sub_questions_single_question_is_not_multipart():
    _, subs = split_sub_questions("How many LP does the programme have?")
    assert len(subs) == 1


def test_regarding_heading():
    assert regarding_heading("Questions about my late arrival") == "Regarding your late arrival"
    assert regarding_heading("Housing") == "Regarding: Housing"


# Real context / answers from the 7-part test question of 2026-10-05.
ALM_CONTEXT = (
    "In their third semester ALM students also take one linguistics seminar with a focus on language "
    "and media or on contemporary global varieties of English. study M.A. Anglophone Literatures and Media"
)
PORTA_CONTEXT = (
    "Q: I missed the PORTA registration deadline for my courses because I arrived late - what can I do?\n"
    "A: If you arrive within a reasonable timeframe (generally up to about three weeks after the start "
    "of the lecture period), the programme can manually register you for the core module and its "
    "associated courses. Contact the study advisor with your Matrikelnummer once you have arrived and "
    "received your credentials."
)


def test_grounded_text_drops_an_invented_semester():
    assert grounded_text("Applied Linguistics is usually offered in the second semester.", ALM_CONTEXT) == ""


def test_grounded_text_drops_invented_content_but_keeps_copied_sentences():
    reply = (
        "Contact the study advisor with your Matrikelnummer once you have arrived and received your "
        "credentials. They can assist you in completing the attendance or presentation requirements."
    )
    assert grounded_text(reply, PORTA_CONTEXT) == (
        "Contact the study advisor with your Matrikelnummer once you have arrived and received your credentials."
    )


def test_grounded_text_drops_pasted_faq_questions():
    reply = "Subsequent registration is not possible. When and where do I find out the result of an exam?"
    support = "No. Subsequent registration is not possible. When and where do I find out the result of an exam?"
    assert grounded_text(reply, support) == "Subsequent registration is not possible."


def _hit(text):
    return SourceHit(text=text, source="s", distance=0.1)


def test_answer_multipart_builds_the_layout_and_never_answers_without_context():
    _, subs = split_sub_questions(STUDENT_EMAIL)
    subs[0].hits = [_hit(PORTA_CONTEXT)]
    subs[1].hits = []                              # nothing retrieved
    subs[2].hits = [_hit(ALM_CONTEXT)]             # wrong context -> invented answer

    def fake_chat(prompt):
        if "short title" in prompt.system:
            return "1: Online participation\n2: Exam registration\n3: Applied Linguistics"
        if "Restate" in prompt.system:
            raise AssertionError("the user's situation is no longer restated")
        if "action-oriented" in prompt.system:
            # second sentence names an office the answers never mention -> dropped
            return ("Arrive within about three weeks after the start of the lecture period. "
                    "Contact the International Office for a visa letter.")
        if "Applied Linguistics" in prompt.user:
            return "Applied Linguistics is usually offered in the second semester."
        return ("If you arrive within a reasonable timeframe (generally up to about three weeks after the "
                "start of the lecture period), the programme can manually register you for the core module "
                "and its associated courses.")

    answer = answer_multipart("I am an admitted MSc student.", subs, fake_chat)
    # no fact about the situation in the sources -> no General information section
    assert answer == (
        "Regarding your late arrival\n\n"
        "1. Online participation\nIf you arrive within a reasonable timeframe (generally up to about three "
        "weeks after the start of the lecture period), the programme can manually register you for the core "
        "module and its associated courses.\n\n"
        f"2. Exam registration\n{NOT_COVERED_TEXT}\n\n"
        "Regarding your study plan\n\n"
        f"3. Applied Linguistics\n{NOT_COVERED_TEXT}\n\n"
        "Next steps\nArrive within about three weeks after the start of the lecture period."
    )


def test_answer_multipart_respects_not_answered_reply():
    _, subs = split_sub_questions(STUDENT_EMAIL)
    for sq in subs:
        sq.hits = [_hit(PORTA_CONTEXT)]

    def fake_chat(prompt):
        if "short title" in prompt.system:
            return "garbage"
        if "Restate" in prompt.system:
            raise AssertionError("the user's situation is no longer restated")
        return SUBQUESTION_NOT_ANSWERED

    answer = answer_multipart("I am an admitted MSc student.", subs, fake_chat)
    # nothing covered at all -> the not-covered sentence ONCE + the admission office e-mail,
    # no layout with the same sentence under every item
    assert answer == NOTHING_COVERED_TEXT
    assert answer.count(NOT_COVERED_TEXT) == 1
    assert answer.endswith("\nAdmission Office: admission@uni-trier.de")
    assert all(sq.source_url == "" for sq in subs)


from src.retrieval.multipart import decompose_question, run_multipart_pipeline  # noqa: E402


def test_decompose_question_without_numbering_uses_question_marks():
    preface, subs = decompose_question(
        "Hi. Really? When does the winter semester start? How much is the semester fee?"
    )
    assert preface == ""
    assert [s.text for s in subs] == [
        "When does the winter semester start?",
        "How much is the semester fee?",
    ]


def test_run_multipart_pipeline_runs_all_stages_with_separate_contexts():
    contexts = {
        "Is it possible to follow these modules online?": [],
        "Can I still register for the exams?": [_hit("No. Subsequent registration is not possible.")],
        "In which semester is Applied Linguistics usually offered?": [_hit(ALM_CONTEXT)],
    }
    seen_contexts = []

    def fake_retrieve(text, k):
        assert k == 3
        return contexts[text]

    def fake_chat(prompt):
        if "short title" in prompt.system:
            return "1: Online participation\n2: Exam registration\n3: Applied Linguistics"
        if "Restate" in prompt.system:
            raise AssertionError("the user's situation is no longer restated")
        if "action-oriented" in prompt.system:
            return "NONE"
        seen_contexts.append((prompt.user, prompt.system.split("Context:\n", 1)[1]))
        if "register" in prompt.user:
            return "No. Subsequent registration is not possible."
        return "Applied Linguistics is usually offered in the second semester."

    answer, subs = run_multipart_pipeline(STUDENT_EMAIL, fake_retrieve, fake_chat, k=3, max_sub_questions=10)

    # stage 3: each model call saw only its own context; no call without context
    assert seen_contexts == [
        ("Can I still register for the exams?", "[Source 1]\nNo. Subsequent registration is not possible."),
        ("In which semester is Applied Linguistics usually offered?", f"[Source 1]\n{ALM_CONTEXT}"),
    ]
    # stage 4: the invented semester was dropped
    assert subs[2].dropped == ["Applied Linguistics is usually offered in the second semester."]
    assert [s.answer for s in subs] == [NOT_COVERED_TEXT, "No. Subsequent registration is not possible.", NOT_COVERED_TEXT]
    # stage 5: fixed layout (no General information: nothing about the situation in the sources)
    assert answer.startswith("Regarding your late arrival\n\n1. Online participation\n")
    assert answer.endswith("Next steps\nFor anything not covered above, please contact the responsible "
                           "office or your programme coordinator directly.")


def test_run_multipart_pipeline_leaves_single_questions_to_the_normal_path():
    assert run_multipart_pipeline("How many LP does the programme have?", None, None, 3, 10) is None


# --- single questions go through grounding validation too -----------------------------
from src.retrieval.multipart import grounded_lines  # noqa: E402

ML_NLU_CONTEXT = (
    "Q: What is the core compulsory module for first-semester students, and what course numbers does it "
    "include?\nA: The compulsory core module for first-semester students is 'Machine Learning for Natural "
    "Language Understanding' (module MA2NLP2001), consisting of a lecture, an exercise, and a 'Trends in "
    "Machine Learning' seminar."
)


def test_grounded_lines_removes_the_answer_observed_on_2026_10_05():
    # Real answer to "Is there an alternative way to complete the attendance or presentation
    # requirements if I arrive late?" - the context says nothing about late arrival; the
    # first sentence was copied from an example in the system prompt itself.
    answer = (
        "- If you are already enrolled and later than expected due to a visa delay, note that there is no "
        "formal process available for late arrival status.\n"
        "- However, you can try reaching out to the responsible department or office for any specific grace "
        "periods or arrangements that might apply to your situation.\n"
        "- Please provide your student ID and enrollment details for assistance."
    )
    assert grounded_lines(answer, ML_NLU_CONTEXT) == ""


def test_grounded_lines_keeps_a_grounded_list_line_by_line():
    answer = (
        "The core module is 'Machine Learning for Natural Language Understanding' (module MA2NLP2001).\n"
        "- It consists of a lecture, an exercise, and a 'Trends in Machine Learning' seminar.\n"
        "- It is taught online in the summer."
    )
    assert grounded_lines(answer, ML_NLU_CONTEXT) == (
        "The core module is 'Machine Learning for Natural Language Understanding' (module MA2NLP2001).\n"
        "- It consists of a lecture, an exercise, and a 'Trends in Machine Learning' seminar."
    )


def test_build_prompt_no_longer_contains_a_quotable_visa_example():
    system = build_prompt("q", [SourceHit(text="x", source="s", distance=0.1)]).system
    assert "later than expected due to a visa delay" not in system
    assert SUBQUESTION_NOT_ANSWERED in system


def test_grounded_text_keeps_a_statement_that_the_sources_do_not_cover_something():
    reply = "An evaluation fee applies. The available sources do not specify the amount."
    assert grounded_text(reply, "An evaluation fee applies.") == reply
    # ...but not when it smuggles in a figure
    assert grounded_text("The sources do not mention fees above 70 Euro.", "An evaluation fee applies.") == ""


def test_build_prompt_asks_for_a_list_only_when_the_answer_is_a_list():
    system = build_prompt("q", [SourceHit(text="x", source="s", distance=0.1)]).system
    assert "never turn ordinary sentences into a list" in system


from src.retrieval.multipart import focus_hits, name_bigrams  # noqa: E402


def test_name_bigrams_skip_question_words_and_connectors():
    assert name_bigrams("In which semester is Applied Linguistics usually offered?") == ["Applied Linguistics"]
    assert name_bigrams("For Machine Learning for NLU, the module includes a seminar.") == ["Machine Learning"]
    assert name_bigrams("Can additional Computer Science electives be counted in the 20 CP of Elective Modules?") == [
        "Computer Science", "Elective Modules"]
    assert name_bigrams("Can I still register for the exams?") == []


def test_focus_hits_keeps_only_chunks_that_mention_the_named_module():
    faq = SourceHit(text="For German taught programs: application period starts in May for the winter semester.",
                    source="faq", distance=4.0)
    plan = SourceHit(text="Applied Linguistics (P)\nModule code: MA2ELI3005\nSem.: Wi", source="plan", distance=3.0)
    assert focus_hits("In which semester is Applied Linguistics usually offered?", [faq, plan]) == [plan]
    # nothing mentions the name -> everything is kept
    assert focus_hits("Is Quantum Basket Weaving offered?", [faq, plan]) == [faq, plan]


from src.retrieval.multipart import best_source_url  # noqa: E402


def test_each_answered_item_ends_with_its_own_source():
    plan = SourceHit(text="Applied Linguistics (P)\nModule code: MA2ELI3005\nSem.: Wi\nStudy plan | Start in winter term",
                     source="https://x.de/study-plan.pdf", url="https://x.de/study-plan.pdf", distance=3.0)
    faq = SourceHit(text="No. Subsequent registration is not possible.",
                    source="https://x.de/faq", url="https://x.de/faq", distance=4.0)
    contexts = {
        "Is it possible to follow these modules online?": [],
        "Can I still register for the exams?": [faq],
        "In which semester is Applied Linguistics usually offered?": [plan],
    }

    def fake_chat(prompt):
        if "short title" in prompt.system:
            return "1: Online participation\n2: Exam registration\n3: Applied Linguistics"
        if "Restate" in prompt.system:
            raise AssertionError("the user's situation is no longer restated")
        if "action-oriented" in prompt.system:
            return "NONE"
        if "register" in prompt.user:
            return "No. Subsequent registration is not possible."
        return "Applied Linguistics (P) is offered in the winter semester (Sem.: Wi)."

    answer, _ = run_multipart_pipeline(STUDENT_EMAIL, lambda q, k: contexts[q], fake_chat, k=3, max_sub_questions=10)
    assert "2. Exam registration\nNo. Subsequent registration is not possible.\nSource: https://x.de/faq" in answer
    assert "\nSource: https://x.de/study-plan.pdf" in answer
    assert f"1. Online participation\n{NOT_COVERED_TEXT}\n\n" in answer       # no source without an answer


def test_best_source_url_uses_link_inside_a_manual_qa_entry():
    qa = SourceHit(text="Q: How do I enrol?\nA: Contact the [Admissions Office](https://x.de/admission).",
                   source="manual-qa:23", url="manual-qa:23", distance=5.0)
    assert best_source_url("Contact the Admissions Office.", [qa]) == "https://x.de/admission"
    no_link = SourceHit(text="Q: x\nA: Contact the Admissions Office.", source="manual-qa:4", url="manual-qa:4", distance=5.0)
    assert best_source_url("Contact the Admissions Office.", [no_link]) == ""


def test_grounded_text_removes_answer_labels():
    support = "Applied Linguistics (P)\nSem.: Wi\nModule title: Applied Linguistics (P) Study plan | Start in winter term"
    reply = 'Semester: Wi Explanation: The module title "Applied Linguistics (P)" is specified for the Wi semester.'
    out = grounded_text(reply, support)
    # the label is gone and the two parts are separate sentences ("Semester: Wi." itself is
    # then dropped: the source writes "Sem.", never "semester")
    assert out == 'The module title "Applied Linguistics (P)" is specified for the Wi semester.'



from src.retrieval.multipart import answer_multipart  # noqa: E402,F811


def test_general_information_adds_grounded_facts_about_the_situation():
    letters = SourceHit(text="Q: Can the university provide an official letter confirming late arrival for my visa?\n"
                             "A: No. The university does not issue late-arrival letters for visa purposes.",
                        source="https://x.de/faq", url="https://x.de/faq", distance=5.0)
    _, subs = split_sub_questions(STUDENT_EMAIL)
    for sq in subs:
        sq.hits = []
    # one item answered (with nothing answered the reply is NOTHING_COVERED_TEXT alone)
    subs[1].hits = [_hit("No. Subsequent registration is not possible.")]

    def fake_chat(prompt):
        if "short title" in prompt.system:
            return "1: Online\n2: Exams\n3: Applied Linguistics"
        if "Restate" in prompt.system:
            raise AssertionError("the user's situation is no longer restated")
        if "give the ONE fact" in prompt.system:
            return ("The university does not issue late-arrival letters for visa purposes.\n"
                    "You can follow all lectures online from home.")          # invented -> dropped
        if "action-oriented" in prompt.system:
            return "NONE"
        if "register" in prompt.user:
            return "No. Subsequent registration is not possible."
        return "NONE"

    answer = answer_multipart("I am an admitted MSc student with a visa delay.", subs, fake_chat, [letters])
    general = answer.split("\n\n")[0]
    # only the fact from the sources, not a restatement of the student's own message
    assert general == ("General information\n"
                       "The university does not issue late-arrival letters for visa purposes.\n"
                       "Source: https://x.de/faq")


def test_grounded_text_does_not_split_after_titles():
    support = "No. Please contact [Prof. Dr. Achim Rettinger](https://x.de/rettinger) about your situation."
    reply = "No. Please contact Prof. Dr. Achim Rettinger about your situation."
    assert grounded_text(reply, support) == reply


def test_focus_hits_always_keeps_curated_manual_qa_entries():
    ml = SourceHit(text="Machine Learning for Natural Language Understanding (P) Sem.: Wi", source="plan", distance=3.0)
    qa = SourceHit(text="Q: Are there separate arrangements for late arrivals?\nA: No.", source="manual-qa:24", distance=5.0)
    other = SourceHit(text="Application periods.", source="faq", distance=2.0)
    q = "For Machine Learning for NLU, the module includes a practical course and a seminar. Is there an alternative?"
    assert focus_hits(q, [ml, qa, other]) == [ml, qa]


def test_expand_semester_abbreviations_spells_out_wi_and_su():
    # Observed 2026-10-12: "Applied Linguistics (P) is usually offered in the Wi semester."
    # The study plan's legend defines "Wi Winter term" / "So Summer term" (table: "Su").
    from src.retrieval.retrieval import _expand_semester_abbreviations as expand

    assert expand("Applied Linguistics (P) is usually offered in the Wi semester.") == (
        "Applied Linguistics (P) is usually offered in the winter semester.")
    assert expand("It is usually offered in the winter semester (Wi).") == (
        "It is usually offered in the winter semester.")
    # observed on the server: "... offered in the Winter semester (Sem.: Wi)."
    assert expand("Applied Linguistics is usually offered in the Winter semester (Sem.: Wi).") == (
        "Applied Linguistics is usually offered in the Winter semester.")
    assert expand("The Master's Thesis is in the Su semester.") == "The Master's Thesis is in the summer semester."
    assert expand("It is offered in Wi.") == "It is offered in the winter semester."
    assert expand("Research Case Studies: 3. Semester (Wi).") == "Research Case Studies: 3. Semester (winter semester)."
    assert expand("Electives can be taken in Wi/Su.") == "Electives can be taken in winter and summer semesters."


def test_expand_semester_abbreviations_leaves_urls_and_other_words_alone():
    from src.retrieval.retrieval import _expand_semester_abbreviations as expand

    text = "Wishes, Suggestions and WI stay.\nSource: https://www.uni-trier.de/Wi/Su/plan.pdf"
    assert expand(text) == text


def test_embedded_url_accepts_markdown_and_written_out_links_uni_trier_first():
    from src.retrieval.multipart import citable_url, embedded_url

    assert embedded_url("Contact [Prof. Dr. Achim Rettinger](https://www.uni-trier.de/x/rettinger).") == (
        "https://www.uni-trier.de/x/rettinger")
    # entry 28: written-out URL, trailing full stop not part of it
    assert embedded_url("Further details: https://www.uni-trier.de/index.php?id=18269.") == (
        "https://www.uni-trier.de/index.php?id=18269")
    # entry 26: a github template link comes first, the uni-trier.de link is preferred
    assert embedded_url("Template: https://github.com/cl-trier/thesis/a.pdf. See https://www.uni-trier.de/y") == (
        "https://www.uni-trier.de/y")
    assert embedded_url("Template: https://github.com/cl-trier/thesis/a.pdf") == "https://github.com/cl-trier/thesis/a.pdf"
    assert embedded_url("No link here.") == ""
    hit = SourceHit(text="A: Further details: https://www.uni-trier.de/index.php?id=18269",
                    source="manual-qa:28", url="manual-qa:28", distance=1.0)
    assert citable_url(hit) == "https://www.uni-trier.de/index.php?id=18269"


def test_format_context_groups_chunks_of_one_page_in_page_order():
    from src.prompts.prompts import format_context

    page = "https://www.uni-trier.de/en/proof-of-english"
    hits = [
        SourceHit(text="Intro: tests accepted: IELTS", source=page, url=page, distance=5.0, chunk_id="p_s1_000"),
        SourceHit(text="- Abitur exemption", source=page, url=page, distance=4.0, chunk_id="p_s1_002"),
        SourceHit(text="Q: other entry", source="manual-qa:7", url="manual-qa:7", distance=3.0, chunk_id="manual_qa_7_chunk0"),
        SourceHit(text="- TOEFL ... exemptions:", source=page, url=page, distance=2.0, chunk_id="p_s1_001"),
    ]
    assert format_context(hits) == (
        "[Source 1]\nIntro: tests accepted: IELTS\n- TOEFL ... exemptions:\n- Abitur exemption\n\n"
        "[Source 2]\nQ: other entry")
    # hits without chunk ids keep their order
    plain = [SourceHit(text="b", source=page, distance=1.0), SourceHit(text="a", source=page, distance=0.5)]
    assert format_context(plain) == "[Source 1]\nb\na"


def test_item_with_two_questions_answers_each_part_and_names_the_uncovered_one():
    # items 3 and 4 of the 7-part test: asked both questions at once, the model replied
    # NOT_ANSWERED for the whole item although the context answered one of them
    from src.retrieval.multipart import (NOT_COVERED_PART_TEXT, SubQuestion, generate_answers,
                                         question_parts, validate_grounding)

    q = ("Can I still register for and take the exams in this semester if I arrive late? "
         "Are there any registration deadlines I should be aware of?")
    assert len(question_parts(q)) == 2
    assert question_parts("In which semester is Applied Linguistics usually offered?") == [
        "In which semester is Applied Linguistics usually offered?"]
    ctx = "The deadline to register is a minimum of 14 days before the exam."
    sq = SubQuestion(label="3", text=q, hits=[SourceHit(text=ctx, source="x", url="x", distance=1.0)])

    def chat(prompt):
        part = prompt.user.split("Answer only this part of the question: ")[-1]
        return "NOT_ANSWERED" if "arrive late" in part else ctx

    generate_answers([sq], chat)
    validate_grounding([sq])
    assert sq.answer == (ctx + " " + NOT_COVERED_PART_TEXT +
                         '"Can I still register for and take the exams in this semester if I arrive late?"')


def test_yes_no_verdict_not_in_context_is_dropped():
    # server answer 2026-10-12, item 4: "No, it would not be helpful ..." - entry 33 only says
    # whom to contact; it never answers yes or no
    from src.retrieval.multipart import grounded_text

    ctx = ("Q: Should I contact the lecturers of my modules directly, and whom should I contact?\n"
           "A: Questions specific to the programme's structure should go to the programme's study advisor.")
    dropped = []
    out = grounded_text("No, it would not be helpful to contact the lecturers directly. Questions specific to "
                        "the programme's structure should go to the programme's study advisor.", ctx, dropped=dropped)
    assert out == "Questions specific to the programme's structure should go to the programme's study advisor."
    assert dropped == ["No, it would not be helpful to contact the lecturers directly."]
    # a "No." that the context itself gives is kept
    assert grounded_text("No. Subsequent registration is not possible.",
                         "A: No. Subsequent registration is not possible.") == "No. Subsequent registration is not possible."


def test_yes_whose_claim_stands_in_one_context_line_is_kept():
    # 2026-11-30: "Is NLP taught in English?" - the model's correct answer was dropped because the
    # context never says "Yes"; the page heading states it
    from src.retrieval.multipart import unsupported_yes_no

    ctx = ("English taught Master's courses – Natural Language Processing (Master of Science):\n"
           "Automation is bringing about profound changes in all areas of social and professional life.")
    assert not unsupported_yes_no("Yes, Natural Language Processing is taught in English.", ctx)
    # the claim's words spread over two lines are not enough
    assert unsupported_yes_no("Yes, Natural Language Processing brings changes in English.", ctx)
    # a claim with a word the context lacks is not enough
    assert unsupported_yes_no("Yes, Natural Language Processing is taught online in English.", ctx)
    # "No" stays strict even when its words are in one line
    assert unsupported_yes_no("No, Natural Language Processing is not taught in English.", ctx)
    # too short a claim says nothing
    assert unsupported_yes_no("Yes, it is.", "It is English.")
    # a question line holds the words but asserts nothing (2026-11-30, 300-question run)
    faq = ("Can I work part-time while studying?\n"
           "Q: Can I work part-time while studying?\n"
           "A: The programme is not offered on a part-time basis.")
    assert unsupported_yes_no("Yes, you can work part-time while studying.", faq)


def test_second_part_repeating_the_first_is_not_repeated():
    from src.retrieval.multipart import SubQuestion, validate_grounding

    ctx = ("If you want to take an exam, you have to register in advance of the deadline, i.e. for written exams "
           "the deadline to register is a minimum of 14 days before the exam. For all other exams, the deadline "
           "is 24:00 the day before the exam.")
    sq = SubQuestion(label="3", text="a? b?", hits=[SourceHit(text=ctx, source="e", url="e", distance=1.0)])
    sq.part_answers = [
        ("Can I register late?", "You have to register in advance of the deadline, a minimum of 14 days before the "
                                 "exam, and 24:00 the day before the exam for all other exams."),
        ("Are there deadlines?", "For written exams the deadline to register is a minimum of 14 days before the exam. "
                                 "For all other exams, the deadline is 24:00 the day before the exam."),
    ]
    validate_grounding([sq])
    assert sq.answer.count("14 days") == 1


def test_strip_urls_from_text_keeps_labels_and_source_lines():
    # Observed 2026-10-12: the model copied manual-qa:23's markdown link into its sentence
    from src.retrieval.retrieval import _strip_urls_from_text as strip
    answer = ("If you are dealing with this situation, contact the Admissions Office ([Trier University "
              "Student Secretariat / Admissions Office](https://www.uni-trier.de/en/studies/during-your-studies/"
              "organizing-your-studies/re-registration)) directly.")
    assert strip(answer) == ("If you are dealing with this situation, contact the Admissions Office (Trier "
                             "University Student Secretariat / Admissions Office) directly.")
    assert strip("1. Exams\nNo.\nSource: https://x.de/faq") == "1. Exams\nNo.\nSource: https://x.de/faq"
    assert strip("For details, see https://www.uni-trier.de/en/x.") == "For details."
    assert strip("The page (https://x.de/p) lists all dates.") == "The page lists all dates."
    assert strip("Use the template https://github.com/a/b for your thesis.") == "Use the template for your thesis."
    assert strip("Write to [admission@uni-trier.de](mailto:admission@uni-trier.de).") == "Write to admission@uni-trier.de."
    assert strip("- one\n- https://x.de/only\n- two") == "- one\n- two"
    # lines without a URL are not touched at all (verbatim quotes stay verbatim)
    assert strip("Admission Office: admission@uni-trier.de\n(Sem.: Wi )") == "Admission Office: admission@uni-trier.de\n(Sem.: Wi )"


def test_grounded_lines_drops_a_list_whose_lead_in_was_dropped():
    # Observed 2026-10-12: one item of a list was left hanging at the end of the answer
    from src.retrieval.multipart import grounded_lines
    context = ("The program requires a Bachelor's degree in one of the following subjects: "
               "Computational linguistics (minimum grade 2.5). Computer science (minimum grade 2.3). "
               "Applicants submit a letter about their motivation for pursuing the Natural Language "
               "Processing program.")
    reply = ("The program requires a Bachelor's degree in one of the following subjects:\n"
             "- Computational linguistics (minimum grade 2.5)\n"
             "- Computer science (minimum grade 2.3)\n\n"
             "Your Chinese Literature background makes you a strong candidate if you highlight:\n"
             "- Your motivation for pursuing the Natural Language Processing program\n"
             "- Your knowledge of Python")
    dropped = []
    answer = grounded_lines(reply, context, dropped=dropped)
    assert answer == ("The program requires a Bachelor's degree in one of the following subjects:\n"
                      "- Computational linguistics (minimum grade 2.5)\n"
                      "- Computer science (minimum grade 2.3)")
    assert "Your motivation for pursuing the Natural Language Processing program" in dropped
    # a list without any lead-in line keeps its grounded items
    assert grounded_lines("- Computer science (minimum grade 2.3)", context) == "- Computer science (minimum grade 2.3)"


def test_not_answered_with_clearly_relevant_context_quotes_the_relevant_sentences():
    # Observed 2026-10-12: the three proof-of-English chunks (rerank 3.63 / 3.06 / 2.71) came
    # back NOT_ANSWERED for "Would a Bachelor's degree completed in English count as sufficient
    # proof of English proficiency?" - the page states the rule but no literal yes/no
    from src.retrieval.multipart import SubQuestion, generate_answers, validate_grounding
    proof = SourceHit(text="Proof of English language proficiency: All applicants to ETMs have to provide a proof "
                           "of their English language proficiency. A MOI (mode of instruction) letter / paper is "
                           "not sufficient.", source="proof", distance=3.63)
    unrelated = SourceHit(text="Q: Do you offer any German classes prior to starting the studies? A: No.",
                          source="faq", distance=-7.48)
    calls = []

    def fake_chat(prompt):
        calls.append(prompt.system)
        if "Copy, word for word" in prompt.system:
            assert "German classes" not in prompt.system          # only the high-scoring chunks
            return "A MOI (mode of instruction) letter / paper is not sufficient."
        return SUBQUESTION_NOT_ANSWERED

    q = "Would a Bachelor's degree completed in English count as sufficient proof of English proficiency?"
    sq = SubQuestion(label="2", text=q)
    sq.hits = [proof, unrelated]
    generate_answers([sq], fake_chat)
    validate_grounding([sq])
    assert sq.answer == "A MOI (mode of instruction) letter / paper is not sufficient."
    assert len(calls) == 2

    # low scores only: no second call, the item stays "not covered"
    calls.clear()
    low = SubQuestion(label="1", text="Is there a minimum GPA requirement for non-EU degree holders?")
    low.hits = [unrelated]
    generate_answers([low], fake_chat)
    validate_grounding([low])
    assert low.answer == NOT_COVERED_TEXT
    assert len(calls) == 1


def test_parse_titles_drops_a_leftover_colon():
    # 2026-10-12 (3B): "1. : Course registration deadlines" was shown as "1. : Course ..."
    from src.retrieval.multipart import _parse_titles
    reply = "1.: Course registration deadlines\n2. : Registration deadline information\n3) - **Fees**"
    assert _parse_titles(reply, ["1", "2", "3"]) == {
        "1": "Course registration deadlines", "2": "Registration deadline information", "3": "Fees"}


def test_validate_grounding_keeps_a_quoted_list_on_separate_lines():
    # 2026-10-13: the exemptions came out as one line "... is met: - Native speaker ... - Two years ..."
    from src.retrieval.multipart import SubQuestion, validate_grounding
    context = ("Applicants are exempt from providing above proof of English language proficiency if at least "
               "one of the following conditions is met:\n"
               "- Native speaker coming from Great Britain, North Ireland, Ireland, USA, Canada, Australia, "
               "New Zealand or Malta\n"
               "- Two years of full time study in an English taught program, undertaken within the past two "
               "years, in one of these countries: Great Britain, North Ireland, Ireland, USA, Canada, Australia, "
               "New Zealand or Malta.")
    sq = SubQuestion(label="2", text="Would a Bachelor's degree completed in English count as proof?")
    sq.hits = [SourceHit(text=context, source="proof", distance=3.0)]
    sq.part_answers = [(sq.text, context)]
    validate_grounding([sq])
    assert sq.answer == context


def test_not_mentioned_sentence_for_a_specific_group_passes_grounding():
    # the per-item prompt now answers "minimum GPA for non-EU degree holders?" with the general
    # rule plus "The available sources do not mention ..." - that sentence must survive grounding
    from src.prompts.prompts import build_subquestion_prompt
    from src.retrieval.multipart import grounded_text
    context = ("Bachelor's degree in one of the following subjects:\n- computational linguistics (minimum grade 2.5)\n"
               "- computer science (minimum grade 2.3)")
    prompt = build_subquestion_prompt("Is there a minimum GPA requirement for non-EU degree holders?",
                                      [SourceHit(text=context, source="nlp", distance=-8.4)])
    assert "for all applicants or all students DOES answer" in prompt.system
    reply = ("Applicants need a Bachelor's degree in computational linguistics (minimum grade 2.5) or computer "
             "science (minimum grade 2.3). The available sources do not mention a separate requirement for "
             "non-EU degree holders.")
    assert grounded_text(reply, context) == reply


def test_format_context_skips_lines_a_chunk_repeats_from_the_chunk_before():
    # 2026-10-13: the prompt for the English-proof question had the heading and two lead
    # sentences twice, because consecutive chunks of the page start with them again
    from src.prompts.prompts import format_context
    url = "https://x.de/proof"
    c0 = ("Proof of English language proficiency:\nAll applicants to ETMs have to provide a proof.\n"
          "Applicants must prove C1. The test must have been taken within the last three years:\n- IELTS")
    c1 = ("Proof of English language proficiency:\nApplicants must prove C1. The test must have been taken "
          "within the last three years:\n- TOEFL\nApplicants are exempt if one of the following conditions is met:")
    c2 = ("Proof of English language proficiency:\nApplicants are exempt if one of the following conditions is met:\n"
          "- Native speaker")
    hits = [SourceHit(text=t_, source=url, url=url, chunk_id=cid, distance=1.0)    # rerank order
            for cid, t_ in [("p_s1_001", c1), ("p_s1_002", c2), ("p_s1_000", c0)]]
    assert format_context(hits) == (
        "[Source 1]\nProof of English language proficiency:\nAll applicants to ETMs have to provide a proof.\n"
        "Applicants must prove C1. The test must have been taken within the last three years:\n- IELTS\n"
        "- TOEFL\nApplicants are exempt if one of the following conditions is met:\n- Native speaker")
    # a later line that happens to repeat (a study-plan field) is kept
    m1 = "Module A\nSem.: Wi\nCP: 5"
    m2 = "Module B\nSem.: Wi\nCP: 5"
    plan = [SourceHit(text=m, source="plan", url="plan", chunk_id=f"s_00{i}", distance=1.0) for i, m in enumerate([m1, m2])]
    assert format_context(plan) == "[Source 1]\n" + m1 + "\n" + m2


from src.retrieval.multipart import MAX_SOURCE_LINKS, source_urls  # noqa: E402


def _deadline_and_documents_hits():
    deadlines = SourceHit(text="Application period for the winter term: May 1st to May 31st.",
                          source="https://x.de/application", url="https://x.de/application", distance=4.0)
    documents = SourceHit(text="Upload your Bachelor transcript and your English certificate in the portal.",
                          source="https://x.de/faq", url="https://x.de/faq", distance=3.0)
    return deadlines, documents


def test_source_urls_cites_every_page_one_sentence_comes_from():
    deadlines, documents = _deadline_and_documents_hits()
    answer = ("The application period for the winter term is May 1st to May 31st. "
              "Upload your Bachelor transcript and your English certificate in the portal.")
    # first the page holding most of the whole answer, then the page of the other sentence
    assert source_urls(answer, [deadlines, documents]) == ["https://x.de/faq", "https://x.de/application"]


def test_source_urls_gives_one_link_when_the_answer_comes_from_one_page():
    deadlines, documents = _deadline_and_documents_hits()
    answer = "The application period for the winter term is May 1st to May 31st."
    assert source_urls(answer, [deadlines, documents]) == ["https://x.de/application"]
    assert source_urls("", [deadlines, documents]) == []


def test_source_urls_never_repeats_a_page_and_stops_at_the_limit():
    hits = [SourceHit(text=f"Topic{c}word appears here only.", source=f"https://x.de/{c}", url=f"https://x.de/{c}",
                      distance=1.0) for c in "abcde"]
    # same page twice (two chunks of one page) -> one link
    hits.append(SourceHit(text="Topicaword appears here only.", source="https://x.de/a", url="https://x.de/a", distance=0.5))
    answer = " ".join(f"Topic{c}word appears here only." for c in "abcde")
    urls = source_urls(answer, hits)
    assert len(urls) == MAX_SOURCE_LINKS and len(set(urls)) == len(urls)


def test_multipart_item_lists_every_source_line():
    deadlines, documents = _deadline_and_documents_hits()
    contexts = {"When can I apply and what do I upload?": [deadlines, documents],
                "Is there an interview?": []}

    def fake_chat(prompt):
        if "short title" in prompt.system:
            return "1: Application\n2: Interview"
        if "Restate" in prompt.system:
            raise AssertionError("the user's situation is no longer restated")
        if "action-oriented" in prompt.system:
            return "NONE"
        if "interview" in prompt.user.lower():
            return "NOT_ANSWERED"
        if "upload" in prompt.user.lower() and "apply" not in prompt.user.lower():
            return "Upload your Bachelor transcript and your English certificate in the portal."
        return ("The application period for the winter term is May 1st to May 31st. "
                "Upload your Bachelor transcript and your English certificate in the portal.")

    question = "I want to apply.\n1. When can I apply and what do I upload?\n2. Is there an interview?"
    answer, subs = run_multipart_pipeline(question, lambda q, k: contexts[q], fake_chat, k=3, max_sub_questions=10)
    assert "\nSource: https://x.de/faq\nSource: https://x.de/application" in answer
    assert subs[0].source_url == "https://x.de/faq"
    assert subs[1].source_urls == []


from src.retrieval import corpus_frequency  # noqa: E402
from src.retrieval.spelling import correct_typos  # noqa: E402


class _FakeCollection:
    def __init__(self, documents):
        self._documents = documents

    def get(self, include):
        return {"documents": self._documents}


_KNOWLEDGE_BASE = _FakeCollection([
    "Apply for the Natural Language Processing programme in PORTA.",
    "The application deadline for the winter semester is 15 July.",
    "Admission requirements: a Bachelor's degree in linguistics or computer science.",
    "Natural Language Processing (M.Sc.): admission, application and modules.",
    "The deadline for the summer semester application is 15 January. Apply early.",
    "Admission requirements and the application fee are explained on the programme page.",
])


def _correct(text):
    corpus_frequency.invalidate_cache()
    try:
        return correct_typos(text, _KNOWLEDGE_BASE)
    finally:
        corpus_frequency.invalidate_cache()


def test_typos_are_corrected_to_words_of_the_knowledge_base():
    assert _correct("How can I aply for Natural Langeage Processing?") == (
        "How can I apply for Natural Language Processing?")
    assert _correct("What are the admision requirments?") == "What are the admission requirements?"


def test_correct_words_names_acronyms_and_urls_are_left_alone():
    for text in [
        "Can you recommend a restaurant near the campus?",
        "I couldn't find the TOEFL and CGPA rules on StudIP",
        "See https://www.uni-trier.de/en/studium or mail aply@uni-trier.de",
    ]:
        assert _correct(text) == text


def test_typo_correction_never_breaks_a_question_when_the_vocabulary_cannot_be_read():
    class Broken:
        def get(self, include):
            raise RuntimeError("Chroma is down")

    corpus_frequency.invalidate_cache()
    assert correct_typos("Natural Langeage Processing", Broken()) == "Natural Langeage Processing"


def test_a_list_lead_in_that_restates_the_question_keeps_its_grounded_list():
    # 2026-11-16: "The modules part of the program include:" failed the support check (its
    # words come from the question), and the 5 correct module items were dropped with it
    answer = (
        "The modules part of the program include:\n"
        "- Module 1: Machine Learning for Natural Language Understanding (10 LP)\n"
        "- Module 4: Research Case Studies (15 LP)"
    )
    question = "Which modules are part of the program?"
    assert grounded_lines(answer, MODULE_LIST_CHUNK_TEXT, question=question) == answer
    # without the question the old behaviour stays: no lead-in, no list
    assert grounded_lines(answer, MODULE_LIST_CHUNK_TEXT) == ""


def test_a_list_lead_in_with_a_number_or_a_yes_no_is_still_dropped():
    item = "\n- Module 1: Machine Learning for Natural Language Understanding (10 LP)"
    for lead_in, question in [
        ("The program has 13 modules:", "Does the program have 13 modules?"),
        ("Yes, you can take all modules online:", "Can I take the modules online?"),
    ]:
        assert grounded_lines(lead_in + item, MODULE_LIST_CHUNK_TEXT, question=question) == ""


from src.retrieval.postprocessors import _detect_question_categories  # noqa: E402


def test_the_programme_name_does_not_make_a_question_a_language_requirements_question():
    # "Natural Language Processing" contains "language"; 2026-11-22 the advisor question was
    # filtered down to English-proficiency chunks
    for question in ["give me Natural Language Processing advisor of university of trier",
                     "give me nlp advisor of university of trier"]:
        categories = _detect_question_categories(question)
        assert "requirements" not in categories
        assert "contact" in categories
    # a real language question still is one
    assert "requirements" in _detect_question_categories("Which English language tests do you accept?")


from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode  # noqa: E402

from src.retrieval.postprocessors import VECTOR_DISTANCE_METADATA_KEY  # noqa: E402
from src.retrieval.retrieval import _filter_reranked_nodes  # noqa: E402


def _node(category: str, distance: float | None, score: float = 1.0) -> NodeWithScore:
    metadata = {"category": category}
    if distance is not None:
        metadata[VECTOR_DISTANCE_METADATA_KEY] = distance
    return NodeWithScore(node=TextNode(text=category, metadata=metadata), score=score)


def test_language_test_names_make_a_question_a_requirements_question():
    for question in ["is toefl accepted?", "do you accept ielts?", "is cambridge c1 enough?"]:
        assert "requirements" in _detect_question_categories(question)


def test_re_registration_questions_have_their_own_category():
    # "student" alone made such questions campus_life only, and the filter could drop the page
    for question in ["When do students re-register?", "What is the re-registration deadline?",
                     "When is the reregistration for the summer semester?", "Wann ist die Rückmeldung?",
                     "Bis wann muss ich die Rueckmeldung machen?", "How much is the semester fee?"]:
        assert "re_registration" in _detect_question_categories(question)
    # registering for an exam is not re-registration
    assert "re_registration" not in _detect_question_categories("How do I register for the exam?")
    # 2026-11-23: as "admission", the re-registration periods were given as the application deadline
    for question in ["Until when can I apply for the winter semester?",
                     "When does the application period for the summer semester end?"]:
        categories = _detect_question_categories(question)
        assert "admission" in categories and "re_registration" not in categories


def test_a_close_chunk_of_another_category_is_not_lost_to_distant_matching_chunks():
    # 2026-11-22 "Is TOEFL accepted?": only "admission" was detected; the English proficiency
    # page (requirements, 0.415) was dropped and the admission chunks were all above 0.45
    close = _node("requirements", 0.415, score=3.0)
    distant = [_node("admission", 0.47, score=-8.0), _node("admission", 0.50, score=-9.0)]
    kept = _filter_reranked_nodes([close, *distant], QueryBundle("accepted?"))
    assert kept == [close]


def test_category_filter_still_applies_among_close_chunks():
    matching, other = _node("admission", 0.40), _node("campus_life", 0.41)
    assert _filter_reranked_nodes([other, matching], QueryBundle("how do i apply?")) == [matching]


def test_the_filter_step_logs_why_each_chunk_was_kept_or_dropped(caplog):
    # 2026-12-14: step 5 kept 4 chunks, step 7 sent 1 to the model, and the log did not say why
    import logging
    best = _node("programs", 0.51, score=3.8)            # dropped: the question is a contact question
    contact = _node("contact", 0.51, score=-3.6)          # kept
    weak = _node("general", 0.53, score=-7.0)             # dropped: score and distance too low
    with caplog.at_level(logging.INFO):
        kept = _filter_reranked_nodes([best, contact, weak], QueryBundle("what is his phone number?"))
    assert kept == [contact]
    lines = [line.strip() for record in caplog.records for line in record.getMessage().splitlines()]
    assert any("FILTER (relevance, then category) - 1 chunk(s) go to the model" in line for line in lines)
    marks = [line.split()[0] for line in lines if ". score" in line]
    assert marks == ["CAT", "KEPT", "REL"]


def test_a_test_missing_from_the_accepted_list_is_answered_with_the_list():
    # 2026-11-22 "Is a Duolingo English Test accepted?" got NOT_ANSWERED; the prompt now asks for
    # a not-included sentence plus the accepted tests, and that answer must survive grounding
    from src.prompts.prompts import NOT_IN_ACCEPTED_LIST_RULE, build_subquestion_prompt
    context = ("The following tests are accepted as proof of English proficiency:\n"
               "- IELTS / IELTS Academic Online (total score of at least 6.5 points)\n"
               "- Cambridge Certificate in Advanced English (CAE)")
    hits = [SourceHit(text=context, source="english", distance=1.0)]
    for prompt in (build_prompt("Is a Duolingo English Test accepted?", hits),
                   build_subquestion_prompt("Is a Duolingo English Test accepted?", hits)):
        assert NOT_IN_ACCEPTED_LIST_RULE in prompt.system
    reply = ("The available sources do not include the Duolingo English Test among the accepted tests.\n"
             "- IELTS / IELTS Academic Online (total score of at least 6.5 points)\n"
             "- Cambridge Certificate in Advanced English (CAE)")
    assert grounded_lines(reply, context, question="Is a Duolingo English Test accepted?") == reply



from src.retrieval.multipart import unsupported_facts  # noqa: E402


def test_a_written_out_month_is_grounded_by_its_abbreviation():
    # 2026-11-23 "until July 15th for EU nationals" was dropped: the source says "May 1st - Jul 15th"
    support = "the application period is May 1st - May 31st for non-EU and May 1st - Jul 15th for EU."
    assert unsupported_facts("You can apply until July 15th for EU nationals.", support) == []
    assert unsupported_facts("Enrolment closes in Sept.", "deadline: Sept. 15th") == []
    # a month the source does not name is still caught, and "mar" in "marks" is no March
    assert unsupported_facts("The deadline is in August.", support) == ["August"]
    assert unsupported_facts("It ends in March.", "the marks are published") == ["March"]


from src.retrieval.retrieval import _strip_semester_period_sentences  # noqa: E402


def test_sentences_repeating_the_semester_period_label_are_dropped():
    answer = ("For the summer semester, the application period ends on September 30th, which is the end of "
              "the semester and not an application deadline. The deadlines are as follows:\n"
              "- For admission free courses: German and EU applicants must apply by Mar 15th.")
    assert _strip_semester_period_sentences(answer) == (
        "The deadlines are as follows:\n- For admission free courses: German and EU applicants must apply by Mar 15th.")
    assert _strip_semester_period_sentences("Apply by May 31st.") == "Apply by May 31st."


def test_dean_questions_have_the_contact_dean_category():
    for question in ["who is the dean of the faculty?", "Wer ist der Dekan?", "How do I contact the dean's office?"]:
        assert "Contact Dean" in _detect_question_categories(question)



def test_a_chunk_is_kept_when_the_cross_encoder_finds_it_relevant_or_it_is_very_close():
    from src.retrieval.postprocessors import RelevancePostprocessor
    keep = RelevancePostprocessor(min_rerank_score=-5.0, confident_max_distance=0.40)
    relevant_but_far = _node("admission", 0.456, score=2.1)     # "how to apply" (2026-11-26)
    very_close = _node("admission", 0.39, score=-7.0)
    keyword_only_irrelevant = _node("admission", None, score=-8.5)  # used to pass with no distance
    far_and_irrelevant = _node("admission", 0.44, score=-9.0)
    kept = keep.postprocess_nodes([relevant_but_far, very_close, keyword_only_irrelevant, far_and_irrelevant],
                                  QueryBundle("how to apply"))
    assert kept == [relevant_but_far, very_close]


def test_rerank_keeps_one_chunk_per_dedupe_key(monkeypatch):
    from src.retrieval import retrieval as r

    class FakeReranker:
        def predict(self, pairs, show_progress_bar=False):
            return [float(len(text)) for _, text in pairs]   # longer text = better

    monkeypatch.setattr(r, "_reranker", FakeReranker())
    german = TextNode(id_="page_s1_000", text="Studienberatung", metadata={})
    english = TextNode(id_="page_s1_000_en", text="Study advisory office", metadata={"dedupe_key": "page_s1_000"})
    para_a = TextNode(id_="qa_1_c0", text="thesis reg how pls", metadata={"dedupe_key": "q1"})
    para_b = TextNode(id_="qa_1_c1", text="how to register the thesis", metadata={"dedupe_key": "q1"})
    other = TextNode(id_="other", text="x", metadata={})
    kept = r._rerank_nodes("q", [NodeWithScore(node=n, score=0) for n in (german, english, para_a, para_b, other)], 3)
    assert [n.node.node_id for n in kept] == ["qa_1_c1", "page_s1_000_en", "other"]


def test_rerank_keeps_at_most_max_augmented_hits_augmented_chunks(monkeypatch):
    from src.retrieval import retrieval as r

    class FakeReranker:
        def predict(self, pairs, show_progress_bar=False):
            return [float(len(text)) for _, text in pairs]

    monkeypatch.setattr(r, "_reranker", FakeReranker())
    monkeypatch.setattr(r.settings, "max_augmented_hits", 1)
    aug = [TextNode(id_=f"a{i}", text="augmented answer " * (5 - i), metadata={"augmented": True, "dedupe_key": f"q{i}"})
           for i in range(3)]
    page = TextNode(id_="page", text="official page", metadata={})
    kept = r._rerank_nodes("q", [NodeWithScore(node=n, score=0) for n in aug + [page]], 4)
    assert [n.node.node_id for n in kept] == ["a0", "page"]


# --- load test id 2 (2026-11-30): eligibility e-mail with a Chinese Literature degree ---

def test_advice_needs_strong_support_and_verdicts_on_the_user_are_dropped():
    from src.retrieval.multipart import grounded_lines, grounded_text

    ctx = ("Applicants to the MSc in Natural Language Processing programme must fulfil the following "
           "requirements:\nBachelor's degree in one of the following subjects:\n"
           "- computer science (minimum grade 2.3) with:\n"
           "A detailed checklist for potential applicants can be found here. Please consult this checklist "
           "and the programme website first.")
    dropped = []
    out = grounded_text("You should consider taking relevant courses or obtaining certifications in computer science. "
                        "Given your background in Chinese Literature, you are not eligible to apply for the programme. "
                        "You should consult the detailed checklist for potential applicants and the programme website.",
                        ctx, dropped=dropped)
    assert out == "You should consult the detailed checklist for potential applicants and the programme website."
    assert len(dropped) == 2
    # a condition is not a verdict
    assert grounded_text("If you meet the requirements, you can apply for the programme.",
                         ctx + "\nYou can apply for the programme if you meet the requirements.")
    # an advice lead-in is not kept as "restating the question", nor its list
    answer = ("You should include the following in your application:\n"
              "- Your Bachelor's degree in Chinese Literature\n"
              "- Any relevant coursework in computer science")
    assert grounded_lines(answer, ctx, question="Am I eligible with a Bachelor's degree in Chinese Literature?") == ""


def test_inline_arrow_lists_become_list_lines_in_the_prompt():
    from src.prompts.prompts import format_context

    hit = SourceHit(text="A: Bachelor's degree in one of the following subjects: -> computational linguistics "
                         "(minimum grade 2.5) -> computer science (minimum grade 2.3) with: at least 20 Credits",
                    source="manual-qa:x", distance=1.0, category="requirements", url="", chunk_id="manual-qa:x")
    assert ("subjects:\n- computational linguistics (minimum grade 2.5)\n- computer science (minimum grade 2.3) "
            "with: at least 20 Credits") in format_context([hit])


def test_request_sentences_of_a_long_message():
    from src.retrieval.retrieval import request_sentences

    email = ("I am writing to inquire about the eligibility criteria for your program. I have a Bachelor's degree "
             "in Chinese Literature. I am interested in how the program integrates artificial intelligence, "
             "knowledge graphs, machine learning and deep learning. The emphasis on practical skills is very "
             "appealing to me. Given my background, I would like to know if I am eligible to apply for your program.")
    assert request_sentences(email) == ("I am writing to inquire about the eligibility criteria for your program. "
                                        "Given my background, I would like to know if I am eligible to apply for "
                                        "your program.")
    assert request_sentences("Am I eligible with a degree in Chinese Literature?") == ""   # short: as it is


def test_paraphrases_of_one_question_do_not_fill_the_candidate_pool():
    from llama_index.core.schema import NodeWithScore, TextNode
    from src.retrieval.retrieval import diverse_candidates

    paraphrases = [NodeWithScore(node=TextNode(id_=f"aug{i}", text="q", metadata={
        "augmented": True, "dedupe_key": f"manual-qa:email-{i // 5}"}), score=1.0) for i in range(60)]
    official = [NodeWithScore(node=TextNode(id_=f"page{i}", text="p", metadata={}), score=0.5) for i in range(5)]
    kept = diverse_candidates(paraphrases + official, 25)
    ids = [n.node.node_id for n in kept]
    assert sum(i.startswith("aug") for i in ids) == 8             # max_augmented_candidates
    assert ids[:2] == ["aug0", "aug5"]                            # one per question
    assert all(f"page{i}" in ids for i in range(5))


def test_ma_for_the_programme_gets_the_msc_note():
    from src.api.routes.ask import MSC_NOTE, with_degree_note

    assert with_degree_note("your program in MA Natural Language Processing", "X") == f"{MSC_NOTE} X"
    assert with_degree_note("Master of Arts in NLP?", "X").startswith(MSC_NOTE)
    for query in ["I have an MA in history. Can I apply to NLP?", "MSc NLP", "ma nlp"]:
        assert with_degree_note(query, "X") == "X"


def test_steps_copied_from_the_context_under_an_advice_lead_in_stay():
    # 300-question run 2026-11-30: "NLP thesis registration" lost its whole list when advice lead-ins
    # were not kept at all
    from src.retrieval.multipart import grounded_lines

    ctx = ("The master thesis is written in English. The thesis is supervised by an examiner from "
           "Department II. Register the thesis with the examination office.")
    answer = ("To register for the thesis, you should follow these steps:\n"
              "- Ensure that your master thesis is written in English.\n"
              "- Register the thesis with the examination office.")
    assert grounded_lines(answer, ctx, question="thesis registration") == answer
    # a lead-in whose items all go is dropped with them; the sentence before it stays
    answer = ("The thesis is supervised by an examiner from Department II. You should also bring the following:\n"
              "- Your favourite pen\n- A laptop with a charger")
    assert grounded_lines(answer, ctx, question="thesis registration") == \
        "The thesis is supervised by an examiner from Department II."


def test_an_ordinal_semester_matches_the_numbered_semester_of_the_source():
    from src.retrieval.multipart import unsupported_facts

    plan = "Research Case Studies (P)\nSem.: Wi\nCP: 15\n3. Semester (Wi)M"
    assert unsupported_facts("The module is offered in the third semester (Wi).", plan) == []
    assert unsupported_facts("The module is offered in the second semester.", plan) == ["second"]
    # a "3" that is not a semester number does not count
    assert unsupported_facts("It is offered in the third semester.", "The module has 3 parts.") == ["third"]


def test_contact_details_under_an_advice_lead_in_stay():
    # chat follow-up 2026-11-30 "how can I contact him?": phone and e-mail were dropped as advice items
    from src.retrieval.multipart import grounded_lines

    ctx = "Dr. phil. Simon Werner\nTel.: +49 651 201-2265\nE-Mail: werners@uni-trier.de"
    answer = ("To contact Dr. phil. Simon Werner, you can use the following:\n"
              "- Phone: +49 651 201-2265\n- Email: werners@uni-trier.de")
    assert grounded_lines(answer, ctx, question="how can I contact Dr. phil. Simon Werner?") == answer
    # an invented address is still not a verified detail
    answer = "You should write to the following:\n- Email: advisor@example.org"
    assert grounded_lines(answer, ctx, question="how can I contact him?") == ""


def test_yes_for_a_list_item_is_read_with_the_list_lead_in():
    # 2026-11-30: "Is TOEFL accepted?" - "Yes, TOEFL is accepted ..." was dropped, the lead-in and the
    # TOEFL item are two lines
    from src.retrieval.multipart import unsupported_yes_no

    ctx = ("Proof of English language proficiency:\n"
           "Applicants must prove their English language proficiency at a level equivalent to C1. The following "
           "tests are accepted as proof of English proficiency. The test must have been taken within the last "
           "three years:\n"
           "- TOEFL (Code 9208): at least 80 points (internet based)\n"
           "- IELTS: at least 6.5 points\n"
           "Applicants are exempt from providing above proof if at least one of the following conditions is met:\n"
           "- a degree taught in English")
    assert not unsupported_yes_no("Yes, TOEFL is accepted as proof of English language proficiency.", ctx)
    assert not unsupported_yes_no("Yes, IELTS is accepted as proof of English proficiency.", ctx)
    # an item of another list does not inherit this lead-in
    assert unsupported_yes_no("Yes, a degree taught in English is accepted as proof of English proficiency.", ctx)
    # a test that is not listed
    assert unsupported_yes_no("Yes, Duolingo is accepted as proof of English proficiency.", ctx)
    # a negated lead-in does not make a "Yes"
    assert unsupported_yes_no("Yes, TOEFL ITP is accepted as proof of English proficiency.",
                              "The following tests are not accepted as proof of English proficiency:\n- TOEFL ITP")
    # nested items: the parent item carries over, a sibling does not
    plan = ("Bachelor's degree in one of the following subjects:\n"
            "- linguistics (minimum grade 2.3) with:\n"
            "  - at least 20 Credits in Computer Science\n"
            "- computer science (minimum grade 2.3)")
    assert not unsupported_yes_no("Yes, a Bachelor's degree in linguistics with at least 20 Credits in Computer "
                                  "Science is one of the subjects.", plan)
    from src.retrieval.multipart import _statements
    sibling = [s for s in _statements(plan, False) if s.endswith("- computer science (minimum grade 2.3)")]
    assert sibling == ["- computer science (minimum grade 2.3)",
                       "Bachelor's degree in one of the following subjects: - computer science (minimum grade 2.3)"]


def test_yes_claim_acronyms_must_be_in_the_source_and_the_university_name_adds_nothing():
    from src.retrieval.multipart import unsupported_yes_no

    ctx = ("The following tests are accepted as proof of English proficiency:\n"
           "- TOEFL (Code 9208): at least 80 points (internet based) Institutional Test report\n"
           "- IELTS / IELTS Academic Online (total score of at least 6.5 points)\n"
           "- Cambridge Certificate in Advanced English (CAE)")
    # "ITP" is nowhere in the source (2026-11-30 the TOEFL line made it a "Yes")
    assert unsupported_yes_no("Yes, TOEFL ITP is accepted as proof of English proficiency.", ctx)
    assert not unsupported_yes_no("Yes, the Cambridge Certificate in Advanced English (CAE) is accepted as proof "
                                  "of English proficiency.", ctx)
    assert not unsupported_yes_no("Yes, IELTS is accepted as proof of English proficiency for the University "
                                  "of Trier.", ctx)


def test_not_among_the_accepted_is_dropped_when_the_item_is_listed():
    from src.retrieval.multipart import false_not_among

    ctx = ("The following tests are accepted as proof of English proficiency:\n"
           "- TOEFL (Code 9208): at least 80 points (internet based)\n"
           "- Cambridge Certificate in Advanced English (CAE)")
    assert false_not_among("The available sources do not include TOEFL among the accepted tests.", ctx)
    assert not false_not_among("The available sources do not include Duolingo among the accepted tests.", ctx)
    # a word that only occurs in an item's details does not make it listed
    assert not false_not_among("The available sources do not include internet-based tests among the accepted "
                               "tests.", ctx)
    assert not false_not_among("The available sources do not include Chinese Literature among the accepted "
                               "degrees.", ctx)


def test_a_false_not_among_is_turned_around_with_the_source_line():
    from src.retrieval.multipart import grounded_text

    ctx = ("The following tests are accepted as proof of English proficiency:\n"
           "- TOEFL (Code 9208): at least 80 points (internet based)\n"
           "- Cambridge Certificate in Advanced English (CAE)")
    assert grounded_text("The available sources do not include TOEFL among the accepted tests.", ctx) == \
        "TOEFL is listed among the accepted tests: TOEFL (Code 9208): at least 80 points (internet based)."
    # a real "not among" stays
    assert grounded_text("The available sources do not include Duolingo among the accepted tests.", ctx) == \
        "The available sources do not include Duolingo among the accepted tests."


def test_not_among_gets_the_accepted_list_from_the_source():
    # 2026-11-30 "Is Duolingo accepted?": the model wrote only the "not among" sentence
    from src.retrieval.multipart import with_accepted_list

    english = ("Proof of English language proficiency:\n"
               "Applicants must prove their English language proficiency at level C1. The following tests are "
               "accepted as proof of English proficiency. The test must have been taken within the last three years:\n"
               "- TOEFL (Code 9208): at least 80 points (internet based)\n"
               "- IELTS / IELTS Academic Online (total score of at least 6.5 points)\n"
               "Applicants are exempt from providing above proof if at least one of the following conditions is met:\n"
               "- a degree taught in English")
    degrees = ("Bachelor's degree in one of the following subjects:\n"
               "- computational linguistics (minimum grade 2.5)\n"
               "- linguistics (minimum grade 2.3) with:\n  - at least 20 Credits in Computer Science")
    answer = "The available sources do not include Duolingo among the accepted tests for English language proficiency."
    assert with_accepted_list(answer, [degrees, english]) == (
        answer + "\n\nThe following tests are accepted as proof of English proficiency. The test must have been "
        "taken within the last three years:\n- TOEFL (Code 9208): at least 80 points (internet based)\n"
        "- IELTS / IELTS Academic Online (total score of at least 6.5 points)")
    answer = "The available sources do not include a Bachelor in history among the accepted degrees."
    assert with_accepted_list(answer, [english, degrees]).endswith(
        "Bachelor's degree in one of the following subjects:\n- computational linguistics (minimum grade 2.5)\n"
        "- linguistics (minimum grade 2.3) with:\n  - at least 20 Credits in Computer Science")
    # a list already there, or no "not among": unchanged
    listed = answer + "\n- computational linguistics (minimum grade 2.5)"
    assert with_accepted_list(listed, [degrees]) == listed
    assert with_accepted_list("TOEFL is accepted.", [english]) == "TOEFL is accepted."


def test_a_list_split_over_two_chunks_is_merged():
    from src.retrieval.multipart import with_accepted_list

    lead = "The following tests are accepted as proof of English proficiency:"
    first, second = f"{lead}\n- TOEFL: at least 80 points", f"{lead}\n- IELTS: at least 6.5 points\n- UNIcert III"
    out = with_accepted_list("The available sources do not include Duolingo among the accepted tests.", [first, second])
    assert out.endswith(f"{lead}\n- TOEFL: at least 80 points\n- IELTS: at least 6.5 points\n- UNIcert III")


# --- 2026-12-01: "i am a student from india. I want to apply for nlp. what is the procedure?" ---

CHECKLIST_ANSWER = (
    "Upload the required documents:\n"
    "  - Tabular resume (gap free)\n"
    " - APS Certificate for applicants from China, Vietnam and India\n"
    "  - For applicants from Pakistan: Ensure all certificates show the HEC stamp\n"
    "  - For applicants to Master of Data Science and Applied Statistics: Motivation letter")


def test_items_for_other_countries_and_programmes_are_dropped():
    from src.retrieval.multipart import without_other_groups

    out = without_other_groups(CHECKLIST_ANSWER, "i am a student from india. I want to apply for nlp.")
    assert out == ("Upload the required documents:\n  - Tabular resume (gap free)\n"
                   "  - APS Certificate for applicants from China, Vietnam and India")
    # no country given: every country item stays
    assert "Pakistan" in without_other_groups(CHECKLIST_ANSWER, "how do I apply?")
    assert "Data Science" not in without_other_groups(CHECKLIST_ANSWER, "how do I apply?")
    # a nationality, and a question about that programme
    out = without_other_groups(CHECKLIST_ANSWER, "I am Pakistani, how do I apply to the Master of Data Science "
                                                 "and Applied Statistics?")
    assert "APS" not in out and "Pakistan" in out and "Data Science" in out


def test_a_page_the_answer_points_to_is_linked():
    from src.retrieval.multipart import referenced_links

    india = "https://www.uni-trier.de/en/studium/bewerbung/application-english-taught-master-etm/applicants-with-bachelor-from-india"
    hit = SourceHit(text=f"Q: I completed my Bachelor course in India, are there any special requirements?\n"
                         f"A: Yes there are. Please check out our website for applicants who completed the Bachelor "
                         f"in India ({india}).\nQ: How can I apply?\nA: First you need to register in PORTA "
                         f"(https://porta-system.uni-trier.de/start).",
                    source="faq", distance=1.0, category="admission", url="https://www.uni-trier.de/faq")
    answer = ("First, you need to register in PORTA.\nFor more detailed information, please visit the website "
              "for applicants who completed their Bachelor in India.")
    assert referenced_links(answer, [hit]) == [india]     # PORTA: no "visit / website" sentence


def test_removing_a_url_keeps_the_indent_of_a_nested_item():
    from src.retrieval.retrieval import _strip_urls_from_text

    answer = ("- Upload the documents:\n  - Tabular resume\n"
              "  - APS Certificate for applicants from India (https://www.uni-trier.de/india)")
    assert _strip_urls_from_text(answer).splitlines()[-1] == "  - APS Certificate for applicants from India"


# 2026-12-07: "Is it possible to complete the degree in English?" in an email about the NLP master's
from src.retrieval.multipart import SUBQUESTION_NOT_ANSWERED, search_text, without_absence_no  # noqa: E402


def test_search_text_names_the_programme_for_a_vague_item():
    message = "Is it possible to complete the degree in English? I am interested in your Masters of NLP."
    assert search_text("Is it possible to complete the degree in English?", message) == \
        "Is it possible to complete the Natural Language Processing degree in English?"


def test_search_text_leaves_other_items_unchanged():
    nlp_message = "I want to apply for Natural Language Processing."
    # the message does not name the programme
    assert search_text("Is the degree taught in English?", "Is the degree taught in English?") == \
        "Is the degree taught in English?"
    # the item already names it, or says nothing vague
    assert search_text("Is NLP taught in English?", nlp_message) == "Is NLP taught in English?"
    assert search_text("When is the application deadline?", nlp_message) == "When is the application deadline?"
    # the thesis / certificate, not the programme
    assert search_text("How long is the master's thesis?", nlp_message) == "How long is the master's thesis?"
    assert search_text("When do I get the degree certificate?", nlp_message) == \
        "When do I get the degree certificate?"


def test_no_resting_on_silent_sources_is_not_covered():
    assert without_absence_no(
        "No. The available sources do not mention the possibility of completing the degree in English."
    ) == SUBQUESTION_NOT_ANSWERED
    # more follows: only the "No." goes
    assert without_absence_no(
        "No. The sources do not mention a fee waiver. Semester fees are 300 euros."
    ) == "The sources do not mention a fee waiver. Semester fees are 300 euros."


def test_a_real_no_stays():
    for reply in ("No. The programme requires physical, in-person attendance.",
                  "No, the programme is not offered part-time.",
                  "The available sources do not mention a deadline extension."):
        assert without_absence_no(reply) == reply


def test_url_strip_drops_the_dangling_available_clause():
    from src.retrieval.retrieval import _strip_urls_from_text

    answer = ("The modules can be found in the study plan, which is available at "
              "<https://www.uni-trier.de/fileadmin/plan.pdf>. Other text.")
    assert _strip_urls_from_text(answer) == "The modules can be found in the study plan. Other text."
    # without a URL nothing changes
    assert _strip_urls_from_text("The study plan, which is available.") == "The study plan, which is available."


def test_search_text_skips_a_describing_programme_word():
    message = "I am interested in your Masters of NLP."
    assert search_text("Where can the programme structure / modules be found online?", message) == \
        "Where can the programme structure / modules be found online?"


def test_yes_on_language_of_instruction_is_kept():
    from src.retrieval.multipart import unsupported_yes_no

    page = ("Natural Language Processing (Master): degree program natural language processing (master) | "
            "Length of study: 4 semester | Type: Master of Science | Language of instruction: English")
    assert not unsupported_yes_no("Yes, it is possible to complete the degree in English.", page)
    # another programme's English-taught heading does not support it
    ieep = "English taught Master's courses – International Economics and Public Policy (Master of Arts): ..."
    assert unsupported_yes_no("Yes, it is possible to complete the degree in English.", ieep)
    # a claim about something more than the language of the programme still needs the one-line rule
    assert unsupported_yes_no("Yes, the thesis can be written in English.", page)
    assert unsupported_yes_no("Yes, the degree can be completed in German.", page)


def test_search_text_skips_the_programme_after_a_preposition():
    message = "I want to apply for Natural Language Processing."
    for item in ("Would a Bachelor's degree completed in English count as proof of English proficiency for the programme?",
                 "What is the percentage of coding subjects taught through the program?"):
        assert search_text(item, message) == item
    assert search_text("Is the program offered part-time?", message) == \
        "Is the Natural Language Processing program offered part-time?"


def test_opening_denial_of_the_programme_is_removed_when_an_answer_follows():
    from src.retrieval.multipart import without_programme_not_among
    reply = ("The available sources do not include Natural Language Processing among the specific study "
             "programmes. However, the accepted tests and certificates for English language proficiency are:\n"
             "- IELTS (total score of at least 6.5 points)")
    assert without_programme_not_among(reply) == (
        "The accepted tests and certificates for English language proficiency are:\n"
        "- IELTS (total score of at least 6.5 points)")


def test_denial_alone_or_about_other_things_is_kept():
    from src.retrieval.multipart import without_programme_not_among
    for reply in ("The available sources do not include Natural Language Processing among the programmes.",
                  "The available sources do not include Duolingo among the accepted tests. TOEFL is accepted.",
                  "The sources do not mention Natural Language Processing. IELTS is accepted."):
        assert without_programme_not_among(reply) == reply


def test_link_only_line_from_the_context_becomes_a_source_line():
    # "Where can I find the module handbook?" came back empty: the lead-in was dropped as empty
    # and the URL guard removed the link line that it introduced
    from src.retrieval.multipart import _without_empty_lead_ins
    from src.retrieval.retrieval import _strip_urls_from_text
    url = "https://porta-system.uni-trier.de/qisserver/pages/x.xhtml?moduleDescription=45000"
    answer = f"You can find the module handbook at the following link:\n\n{url}"
    kept = "\n".join(_without_empty_lead_ins(answer.split("\n")))
    assert kept.startswith("You can find the module handbook")
    context = f"Module handbook (PO 2023) ({url})"
    assert _strip_urls_from_text(kept, context).splitlines()[-1] == f"Source: {url}"
    # a link the sources don't contain is still removed
    assert url not in _strip_urls_from_text(kept, "no links here")

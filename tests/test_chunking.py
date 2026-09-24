from src.chunking.chunking import (
    extract_audience_specific_notes,
    extract_english_proficiency_facts,
    extract_fee_facts,
    extract_mandatory_module_entries,
    extract_module_list_facts,
    extract_toefl_mention,
    find_evaluation_fee_source,
    snap_start_to_word,
)

EVALUATION_FEE_PAGE_TEXT = """
Evaluation fee for international students | Universitat Trier
The University of Trier charges an evaluation fee of 70 Euro if the admissions office
has to evaluate international certificates and diplomas.
The evaluation fee is charged only once, even if you apply for more than one programme.
Please transfer the fee of
70 Euro
+ all bank fees to the following account.
"""

FAQ_PAGE_TEXT = """
What does it cost to study? How much is the semester fee / tuition?
All students at Trier University pay each semester a semester fee.
Is there an application fee?
No, Trier University does not ask for an application fee.
Only for the evaluation of international school and/or University degrees Trier
University asks for a
evaluation fee
.
"""

ENGLISH_PROFICIENCY_PAGE_TEXT = """
Proof of English language proficiency | Universitat Trier
Applicants must prove their English language proficiency at a level equivalent to C1
of the CEF (Common European Framework). The following tests are accepted as proof:
IELTS / IELTS Academic Online (total score of at least 6.5 points)
UNIcert III (common certificate at European Universities)
Cambridge Certificate in Advanced English (CAE)
TOEFL (Code 9208): at least 215 points (computer based) or 550 points (paper based) or
80 points (internet based)
"""

ENGLISH_PROFICIENCY_PAGE_TEXT_WITH_EXEMPTIONS = ENGLISH_PROFICIENCY_PAGE_TEXT + """
The test must have been taken within the last three years.
The "Test Taker Score Report" is not sufficient as proof of the score.
Without a valid "Test Results Report" directly from TOEFL, enrolment is not possible.
Applicants are exempt from providing above proof of English language proficiency if at
least one of the following conditions is met:
Native speaker coming from Great Britain, North Ireland, Ireland, USA, Canada, Australia,
New Zealand or Malta
Two years of full time study in an English taught program, undertaken within the past two
years, in one of these countries: Great Britain, North Ireland, Ireland, USA, Canada,
Australia, New Zealand or Malta.
At least 5 school years of English in secondary education and at least 5 points in English
at "Abitur" level (only Germany and Luxembourg)
"""

UNRELATED_PAGE_TEXT = "This page is about the NLP master's program curriculum and modules."

# Mirrors the real FPO PDF's raw extraction produced by web_loader's pdfplumber
# table extraction: "Row: Nr.=N, Modulname=..., Sem.1=..., LP=X, ..." lines, with a
# footnote block landing between the "1.1 Pflichtmodule (75 LP)" heading and the
# first row.
FPO_MODULE_TABLE_TEXT = """
Anhang
Masterstudiengang "Natural Language Processing" (1-Fach)

1. Modulplan
Das Studium gliedert sich in folgende Module:

1.1 Pflichtmodule (75 LP)

_______________
1 Semester: Meint das so genannte Regelstudiensemester.
2 Voraussetzungen: Meint fuer das Ablegen der Pruefung vorausgesetzte Module.
3 Modulpruefung: Meint Art und Dauer der Modulpruefung(en).

Row: Nr.=1, Modulname=Machine Learning for Natural Language Understanding, Sem.1=1, LP=10, SWS=5, Voraussetzungen2=Keine, Modulpruefung3=Klausur (90 Min.) oder Muendliche Pruefung (20 Min.) (50%) und Posterpraesentation (50%)

Row: Nr.=2, Modulname=Natural Language Processing, Sem.1=2, LP=10, SWS=5, Voraussetzungen2=Keine, Modulpruefung3=Klausur (90 Min.) oder Muendliche Pruefung (20 Min.) (50%) und Posterpraesentation (50%)

Row: Nr.=3, Modulname=Advanced Topics in Computational Text and Media Science, Sem.1=2, LP=10, SWS=4, Voraussetzungen2=Keine, Modulpruefung3=Hausarbeit

Row: Nr.=4, Modulname=Research Case Studies, Sem.1=3, LP=15, SWS=4, Voraussetzungen2=Keine, Modulpruefung3=Portfolio

Row: Nr.=5, Modulname=Master's Thesis, Sem.1=4, LP=30, SWS=-, Voraussetzungen2=Keine, Modulpruefung3=Muendliche Pruefung (30 Min.) (20%) und Masterarbeit (80%)

1.2 Wahlpflichtmodule (25 LP)
Aus den Modulen 6-11 (Preparation Course) sind Module im Umfang von insgesamt 20 LP zu waehlen.

Row: Nr.=Preparation Course.

Row: Nr.=6, Modulname=Elements of Mathematics, Sem.1=1, LP=10, SWS=gemaess FPO Data Science (M.Sc., 1F)

1.3 Wahlmodule (20 LP)
Es sind Module im Umfange von insgesamt 20 LP zu waehlen.
"""

FAQ_DOC = {"id": "faq", "text": FAQ_PAGE_TEXT, "source": "faq-url", "url": "https://example.com/faq"}
EVALUATION_FEE_DOC = {
    "id": "eval",
    "text": EVALUATION_FEE_PAGE_TEXT,
    "source": "eval-url",
    "url": "https://example.com/evaluation-fee",
}
UNRELATED_DOC = {"id": "unrelated", "text": UNRELATED_PAGE_TEXT, "source": "x-url", "url": "https://example.com/x"}


def test_extract_fee_facts_combines_both_facts_into_one_chunk_when_both_pages_present():
    result = extract_fee_facts([FAQ_DOC, EVALUATION_FEE_DOC])
    assert result is not None
    assert "does not charge a general application fee" in result
    assert "70 Euro" in result
    assert "once" in result


def test_extract_fee_facts_returns_none_when_only_faq_page_present():
    # FAQ alone has the "no application fee" statement but never states the amount -
    # without the amount, the combined chunk must not be synthesized at all.
    assert extract_fee_facts([FAQ_DOC]) is None


def test_extract_fee_facts_returns_none_when_only_evaluation_fee_page_present():
    # Evaluation-fee page alone has the amount but never states "no application fee" -
    # without that statement, the combined chunk must not be synthesized at all.
    assert extract_fee_facts([EVALUATION_FEE_DOC]) is None


def test_extract_fee_facts_returns_none_when_pattern_absent():
    assert extract_fee_facts([UNRELATED_DOC]) is None
    assert extract_fee_facts([]) is None


def test_find_evaluation_fee_source_returns_the_matching_document():
    found = find_evaluation_fee_source([FAQ_DOC, EVALUATION_FEE_DOC, UNRELATED_DOC])
    assert found is EVALUATION_FEE_DOC


def test_find_evaluation_fee_source_returns_none_when_no_document_matches():
    assert find_evaluation_fee_source([FAQ_DOC, UNRELATED_DOC]) is None


def test_extract_english_proficiency_facts_lists_all_tests_with_scores():
    result = extract_english_proficiency_facts(ENGLISH_PROFICIENCY_PAGE_TEXT)
    assert result is not None
    assert "6.5 points" in result
    assert "215 points" in result
    assert "550 points" in result
    assert "80 points" in result
    assert "UNIcert III" in result
    assert "CAE" in result
    assert "C1" in result


def test_extract_english_proficiency_facts_returns_none_when_ielts_missing():
    text_without_ielts = ENGLISH_PROFICIENCY_PAGE_TEXT.replace(
        "IELTS / IELTS Academic Online (total score of at least 6.5 points)", ""
    )
    assert extract_english_proficiency_facts(text_without_ielts) is None


def test_extract_english_proficiency_facts_returns_none_when_toefl_missing():
    text_without_toefl = ENGLISH_PROFICIENCY_PAGE_TEXT.split("TOEFL")[0]
    assert extract_english_proficiency_facts(text_without_toefl) is None


def test_extract_english_proficiency_facts_returns_none_for_unrelated_text():
    assert extract_english_proficiency_facts(UNRELATED_PAGE_TEXT) is None
    assert extract_english_proficiency_facts("") is None


def test_extract_english_proficiency_facts_includes_validity_score_report_and_exemptions():
    result = extract_english_proficiency_facts(ENGLISH_PROFICIENCY_PAGE_TEXT_WITH_EXEMPTIONS)
    assert result is not None
    # original test-list facts still present
    assert "6.5 points" in result
    assert "215 points" in result
    # validity window
    assert "within the last three years" in result
    # both score-report caveats
    assert "Test Taker Score Report" in result and "not sufficient" in result
    assert "Test Results Report" in result and "enrolment is not possible" in result
    # exemptions
    assert "Great Britain, North Ireland, Ireland, USA, Canada, Australia, New Zealand or Malta" in result
    assert "two years of full-time study" in result
    assert "Abitur level" in result


def test_extract_english_proficiency_facts_omits_optional_subfacts_when_absent():
    # Base fixture has no validity/score-report/exemptions sentences - each added
    # sub-fact is independently gated on its own pattern, so the chunk must still be
    # produced (tests are present) without any of them being fabricated.
    result = extract_english_proficiency_facts(ENGLISH_PROFICIENCY_PAGE_TEXT)
    assert result is not None
    assert "exempt" not in result.lower()
    assert "within the last" not in result
    assert "Score Report" not in result


def test_extract_english_proficiency_facts_omits_abitur_when_only_native_speaker_exemption_present():
    text_without_abitur = ENGLISH_PROFICIENCY_PAGE_TEXT_WITH_EXEMPTIONS.split('At least 5 school years')[0]
    result = extract_english_proficiency_facts(text_without_abitur)
    assert result is not None
    assert "native speakers coming from" in result
    assert "Abitur" not in result


def test_extract_toefl_mention_returns_the_scores():
    mention = extract_toefl_mention(ENGLISH_PROFICIENCY_PAGE_TEXT)
    assert mention is not None
    assert "215" in mention
    assert "550" in mention
    assert "80" in mention


def test_extract_toefl_mention_returns_none_when_absent():
    assert extract_toefl_mention(UNRELATED_PAGE_TEXT) is None


def test_extract_audience_specific_notes_pulls_india_callout_out_of_general_faq_text():
    text = (
        "Please check out our website for applicants who completed the Bachelor in India"
        ". I am an international applicant. How can I apply? First you need to register "
        "in PORTA."
    )
    remaining, notes = extract_audience_specific_notes(text)

    assert len(notes) == 1
    assert notes[0]["audience"] == "india"
    assert "India" in notes[0]["text"]
    assert "Bachelor in India" not in remaining
    assert "How can I apply? First you need to register" in remaining


def test_extract_audience_specific_notes_matches_alternate_phrasing():
    text = "More information for applicants who completed their Bachelor in India."
    remaining, notes = extract_audience_specific_notes(text)

    assert len(notes) == 1
    assert notes[0]["audience"] == "india"
    assert remaining.strip() == ""


def test_extract_audience_specific_notes_matches_bachelor_from_india_phrasing():
    text = (
        "Please take a look at our website for applicants with a Bachelor from India"
        ". Any documents in original language other than German or English must be translated."
    )
    remaining, notes = extract_audience_specific_notes(text)

    assert len(notes) == 1
    assert notes[0]["audience"] == "india"
    assert "Bachelor from India" not in remaining
    assert "Any documents in original language" in remaining


def test_extract_audience_specific_notes_matches_bachelor_course_in_india_phrasing():
    text = (
        "If you completed your Bachelor course in India find here more detailed "
        "admission requirements."
    )
    remaining, notes = extract_audience_specific_notes(text)

    assert len(notes) == 1
    assert notes[0]["audience"] == "india"
    assert remaining.strip() == ""


def test_extract_audience_specific_notes_returns_no_notes_for_unrelated_text():
    remaining, notes = extract_audience_specific_notes(UNRELATED_PAGE_TEXT)
    assert notes == []
    assert remaining == UNRELATED_PAGE_TEXT


def test_extract_module_list_facts_lists_all_five_mandatory_modules_with_credits():
    result = extract_module_list_facts(FPO_MODULE_TABLE_TEXT)
    assert result is not None
    assert "5 mandatory" in result
    assert "75 LP" in result
    assert "Module 1: Machine Learning for Natural Language Understanding (10 LP)" in result
    assert "Module 2: Natural Language Processing (10 LP)" in result
    assert "Module 3: Advanced Topics in Computational Text and Media Science (10 LP)" in result
    assert "Module 4: Research Case Studies (15 LP)" in result
    assert "Module 5: Master's Thesis (30 LP)" in result


def test_extract_module_list_facts_includes_elective_category_totals():
    result = extract_module_list_facts(FPO_MODULE_TABLE_TEXT)
    assert result is not None
    assert "Wahlpflichtmodule" in result
    assert "25 LP" in result
    assert "Wahlmodule" in result
    assert "20 LP" in result
    assert "120 LP overall" in result


def test_extract_module_list_facts_ignores_elective_rows_outside_pflichtmodule_section():
    # The fixture's Wahlpflichtmodule rows ("Preparation Course.", "Elements of
    # Mathematics") sit after the "1.2 Wahlpflichtmodule" heading and must not be
    # mistaken for additional mandatory (Pflichtmodule) rows.
    result = extract_module_list_facts(FPO_MODULE_TABLE_TEXT)
    assert result is not None
    assert "Module 6" not in result
    assert "Elements of Mathematics" not in result


def test_extract_module_list_facts_skips_out_of_sequence_row():
    # An out-of-order Row (Nr.=9 injected before Module 4's Nr.=4) must be skipped
    # rather than accepted or treated as breaking the parse - the remaining modules
    # are still found in order and the credit total still checks out.
    injected = FPO_MODULE_TABLE_TEXT.replace(
        "Row: Nr.=4, Modulname=Research Case Studies",
        "Row: Nr.=9, Modulname=Bogus Injected Row, Sem.1=1, LP=1, SWS=1\n\n"
        "Row: Nr.=4, Modulname=Research Case Studies",
    )
    result = extract_module_list_facts(injected)
    assert result is not None
    assert "Bogus Injected Row" not in result
    assert "Module 4: Research Case Studies (15 LP)" in result
    assert "5 mandatory" in result
    assert "75 LP" in result


def test_extract_module_list_facts_returns_none_when_credit_sum_does_not_match_declared_total():
    # Corrupting one row's LP value breaks the 75 LP cross-check - the parse must be
    # treated as unreliable and fail closed rather than presenting a wrong total.
    corrupted = FPO_MODULE_TABLE_TEXT.replace(
        "Sem.1=3, LP=15, SWS=4, Voraussetzungen2=Keine, Modulpruefung3=Portfolio",
        "Sem.1=3, LP=99, SWS=4, Voraussetzungen2=Keine, Modulpruefung3=Portfolio",
    )
    assert extract_module_list_facts(corrupted) is None


def test_extract_module_list_facts_returns_none_when_pflichtmodule_header_absent():
    assert extract_module_list_facts(UNRELATED_PAGE_TEXT) is None
    assert extract_module_list_facts("") is None


def test_extract_mandatory_module_entries_parses_the_synthesized_chunk():
    chunk = extract_module_list_facts(FPO_MODULE_TABLE_TEXT)
    entries = extract_mandatory_module_entries(chunk)

    assert entries == [
        ("1", "Machine Learning for Natural Language Understanding", "10"),
        ("2", "Natural Language Processing", "10"),
        ("3", "Advanced Topics in Computational Text and Media Science", "10"),
        ("4", "Research Case Studies", "15"),
        ("5", "Master's Thesis", "30"),
    ]


def test_extract_mandatory_module_entries_returns_empty_list_for_unrelated_text():
    assert extract_mandatory_module_entries(UNRELATED_PAGE_TEXT) == []


def test_snap_start_to_word_moves_mid_word_start_back_to_word_boundary():
    text = "Module Free Elective Understanding"
    pos = text.index("ective")
    assert snap_start_to_word(text, pos) == text.index("Elective")


def test_snap_start_to_word_leaves_boundary_start_unchanged():
    text = "Module Free Elective Understanding"
    pos = text.index("Free")
    assert snap_start_to_word(text, pos) == pos


def test_snap_start_to_word_leaves_start_unchanged_when_no_whitespace_in_window():
    text = "a" * 50
    assert snap_start_to_word(text, 30, window=20) == 30

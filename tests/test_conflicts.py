from src.api.schemas import SourceHit
from src.retrieval.conflicts import CONFLICT_NOTE, CONFLICT_SYSTEM, conflicting_pages, has_date, with_conflict_note

ETM = "https://www.uni-trier.de/en/studies/application-admission/application-english-taught-master-programmes"
DATES = "https://www.uni-trier.de/en/studies/counselling-services/service-information/academic-calendar/current-application-dates"
FAQ = "https://www.uni-trier.de/en/studies/application-admission/faq"


def _hit(url: str, text: str, n: int = 0) -> SourceHit:
    return SourceHit(text=text, source=url, url=url, category="admission", chunk_id=f"{url}_{n}", distance=0.3)


HITS = [
    _hit(ETM, "Deadlines ETM start | Non-EU nationals | EU nationals\nWinter Semester | May 1st - May 31st | "
              "May 1st - Jul 15th"),
    _hit(DATES, "winter semester 2027/28 (semester runs Oct 1st 2027 - Mar 31th 2028) – Application deadlines:\n"
                "- Non-EU applicants: May 4th 2027 - May 31st 2027\n- German and EU applicants: May 4th 2027 - Sep 15th 2027"),
    _hit(FAQ, "The application period starts in the beginning of May for the winter semester."),
]
ANSWER = "For the winter semester, you can apply until May 31st for non-EU nationals and until July 15th for EU nationals."


class FakeChat:
    def __init__(self, reply: str):
        self.reply, self.prompts = reply, []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.reply


def test_has_date():
    assert has_date("until Jul 15th") and has_date("May 4th 2027") and has_date("15 September")
    assert has_date("bis 15.07.")
    assert not has_date("The period starts in the beginning of May.")
    assert not has_date("You need 120 credit points.")


def test_conflict_names_both_pages_the_answer_page_first():
    chat = FakeChat('{"conflict": true}')
    assert conflicting_pages("Until when can I apply?", ANSWER, HITS, chat) == [ETM, DATES]
    prompt = chat.prompts[0]
    assert prompt.system == CONFLICT_SYSTEM
    assert "Jul 15th" in prompt.user and "Sep 15th 2027" in prompt.user
    # the FAQ has no date: it is never compared
    assert all("beginning of May" not in p.user for p in chat.prompts)


def test_no_conflict_when_the_model_says_so_or_replies_nonsense():
    assert conflicting_pages("q", ANSWER, HITS, FakeChat('{"conflict": false}')) == []
    assert conflicting_pages("q", ANSWER, HITS, FakeChat("I am not sure.")) == []


def test_no_model_call_without_a_date_in_the_answer_or_a_second_dated_page():
    chat = FakeChat('{"conflict": true}')
    assert conflicting_pages("q", "Please contact the admission office.", HITS, chat) == []
    assert conflicting_pages("q", ANSWER, HITS[:1] + HITS[2:], chat) == []
    # two chunks of the SAME page are not two pages
    assert conflicting_pages("q", ANSWER, [HITS[1], _hit(DATES, "Summer: Dec 15th 2026 - Jan 15th 2027", 1)], chat) == []
    assert chat.prompts == []


def test_manual_qa_entries_count_as_the_page_they_link_to():
    manual = SourceHit(text=f"Q: Deadlines? A: May 1st - Jul 15th for EU nationals. More: [ETM]({ETM})",
                       source="manual-qa:3", url="manual-qa:3", category="admission", chunk_id="manual_qa_3_chunk0",
                       distance=0.3)
    chat = FakeChat('{"conflict": true}')
    assert conflicting_pages("q", ANSWER, [manual, HITS[1]], chat) == [ETM, DATES]


def test_with_conflict_note():
    text = with_conflict_note(ANSWER, [ETM, DATES], general=set())
    assert text == f"{ANSWER}\n\n{CONFLICT_NOTE}\n- {ETM}\n- {DATES}"
    assert with_conflict_note(ANSWER, [], general=set()) == ANSWER


def test_a_specific_page_comes_first_and_takes_precedence_over_a_general_one():
    from src.retrieval.conflicts import PRECEDENCE_NOTE
    # whichever page the answer came from, the NLP-specific page is listed first
    text = with_conflict_note(ANSWER, [DATES, ETM], general={DATES})
    assert text == (f"{ANSWER}\n\n{PRECEDENCE_NOTE}\n- Specific to the NLP master's: {ETM}\n"
                    f"- General information for all programmes: {DATES}")


def test_the_application_dates_page_is_configured_as_general():
    from src.retrieval.conflicts import general_pages
    assert DATES in general_pages() and ETM not in general_pages()


def test_only_pages_with_a_deadline_period_are_compared():
    from src.retrieval.conflicts import has_period
    assert has_period("Winter Semester | May 1st - May 31st | May 1st - Jul 15th")
    assert has_period("- Non-EU applicants: May 4th 2027 - May 31st 2027")
    # a semester start, or the labelled semester period, is no deadline
    assert not has_period("application period starts in May for the winter semester (starts Oct. 1st)")
    assert not has_period("winter semester 2027/28 (semester runs Oct 1st 2027 - Mar 31th 2028)")
    # 2026-11-23: the FAQ (semester starts only) was reported as conflicting with the ETM page
    faq = _hit(FAQ, "For German taught programs: application period starts in May (starts Oct. 1st) and "
                    "in December for the summer semester (starts April 1st).")
    chat = FakeChat('{"conflict": true}')
    assert conflicting_pages("q", ANSWER, [HITS[0], faq], chat) == []
    assert chat.prompts == []


def test_the_page_note_is_shown_in_the_context_once_per_page():
    from src.prompts.prompts import format_context
    note = "General information for all study programmes."
    hits = [_hit(DATES, "Deadlines A", 0).model_copy(update={"note": note}),
            _hit(DATES, "Deadlines B", 1).model_copy(update={"note": note}), HITS[0]]
    context = format_context(hits)
    assert context.startswith(f"[Source 1]\n[{note}]\nDeadlines A\nDeadlines B")
    assert context.count(note) == 1 and "[Source 2]\nDeadlines ETM" in context


def test_the_general_page_is_left_out_of_the_context_when_a_specific_page_gives_dates():
    from src.prompts.prompts import format_context
    general = _hit(DATES, HITS[1].text).model_copy(update={"scope": "general"})
    context = format_context([general, HITS[0], HITS[2]])
    assert "May 4th 2027" not in context and "Jul 15th" in context and "beginning of May" in context
    # without a specific page with dates, the general page is used
    assert "May 4th 2027" in format_context([general, HITS[2]])

import pytest

from src.ingestion.structured_html import applies_to, build_structured_html_chunks
from src.ingestion.structured_pdf import StructureError

URL = "https://www.uni-trier.de/some/programme-page"


def _frame(heading, body, level=1):
    header = f"<header><h{level}>{heading}</h{level}></header>" if heading else "<header></header>"
    return (f'<div class="frame frame-type-textmedia">{header}'
            f'<div class="ce-textmedia"><div class="ce-bodytext">{body}</div></div></div>')


def _page(*frames, title="Natural Language Processing (Master) | Universität Trier", widgets=""):
    return (f'<html><head><title>{title}</title></head><body><nav>Main menu</nav>'
            f'<div id="content">{"".join(frames)}</div><div id="widgets">{widgets}</div></body></html>')


PAGE = _page(
    _frame("degree program natural language processing (master)", ""),
    _frame("", "<p><strong>Length of study:</strong> 4 semester</p>"),
    _frame("", '<p><a href="https://x.de/page#c1">Competences</a> | <a href="https://x.de/page#c2">Prerequisites</a></p>'),
    _frame("Competences", "<p>Skills in <strong>high demand</strong>.</p>" + "<p>" + "More text here. " * 20 + "</p>"),
    _frame("Prerequisites", "<ul><li>computer science (minimum grade 2.3) with:<ul><li>at least 20 Credits</li></ul></li></ul>"
                            '<p>Contents <a href="/study-plan.pdf">in detail</a>:</p>'),
    _frame("Career Prospects", '<figure><figcaption>Foto: www.colourbox.de</figcaption></figure>'
                               "<p>An internship is <strong>not compulsory</strong> in this programme.</p>"),
)


def test_sections_get_title_and_heading_prefix_without_menus_or_image_credits():
    texts = [t for t, _ in build_structured_html_chunks(PAGE, URL)]
    joined = "\n".join(texts)
    assert any(t.startswith("Natural Language Processing (Master) – Competences:\nSkills in high demand.") for t in texts)
    assert "An internship is not compulsory in this programme." in joined          # inline text kept in sentence
    assert "Contents in detail (https://www.uni-trier.de/study-plan.pdf):" in joined  # links keep their url
    assert "- computer science (minimum grade 2.3) with:\n  - at least 20 Credits" in joined
    assert "Foto" not in joined and "Main menu" not in joined and " | " not in joined
    assert all(len(t) <= 1000 for t in texts)


def test_faq_pairs_tables_and_contact_cards_stay_together():
    page = _page(
        _frame("Application Process",
               '<div class="faq-question-wrapper"><div class="faq-question">What is PORTA?</div>'
               '<div class="faq-answer"><p>Your personal portal.</p></div></div>'),
        _frame("Fees", "<table><tr><th>Fee</th><th>Amount</th></tr><tr><td>Semester fee</td><td>350 Euro</td></tr></table>"),
        _frame("Contact", '<div class="businesscard"><div class="name">Dr. A</div><div class="email">Email: '
                          '<a data-mailto-token="x" href="#">a<i class="fa-at"></i>uni-trier<i class="fa-circle"></i>de</a>'
                          "</div></div>"),
        title="FAQ | Universität Trier",
    )
    joined = "\n".join(t for t, _ in build_structured_html_chunks(page, URL))
    assert "Q: What is PORTA?\nA: Your personal portal." in joined
    assert "Fee: Semester fee; Amount: 350 Euro" in joined
    assert "Dr. A; Email: a@uni-trier.de" in joined


def test_headings_without_content_are_not_lost():
    page = _page(_frame("Video interview with our president", ""), _frame("Profile", "<p>Text.</p>"),
                 title="President | Universität Trier")
    joined = "\n".join(t for t, _ in build_structured_html_chunks(page, URL))
    assert "Video interview with our president" in joined


def test_other_layouts_and_sites_fail_closed():
    with pytest.raises(StructureError):
        build_structured_html_chunks("<html><head><title>x</title></head><body><p>Hi</p></body></html>", URL)
    assert not applies_to("https://github.com/cl-trier")
    with pytest.raises(StructureError):
        build_structured_html_chunks(PAGE, "https://github.com/cl-trier")


def test_list_cut_by_size_limit_repeats_its_introduction():
    # proof-of-English page: the list of accepted tests is longer than one chunk; the
    # continuation ("- TOEFL ...") must start with the sentence that introduces the list
    from src.ingestion.structured_html import MAX_CHUNK_CHARS, _pack

    intro = "Applicants must prove C1. The following tests are accepted as proof of English proficiency:"
    units = ["All applicants have to provide a proof.", intro,
             "- IELTS " + "x" * 300, "- UNIcert III " + "y" * 300, "- TOEFL " + "z" * 300,
             "Applicants are exempt if one of the following conditions is met:", "- Native speaker"]
    chunks = _pack("Proof of English language proficiency:", units)
    assert len(chunks) >= 2 and all(len(c) <= MAX_CHUNK_CHARS for c in chunks)
    second = chunks[1].split("\n")
    assert second[1] == intro and second[2].startswith("- ")
    # a non-list piece starting a new chunk gets no repeated introduction
    assert _pack("P:", ["a" * 600, "b" * 600]) == ["P:\n" + "a" * 600, "P:\n" + "b" * 600]


from src.ingestion.structured_html import _label_semester_period  # noqa: E402


@pytest.mark.parametrize("text, expected", [
    ("Summer semester 2027 (Apr 1st 2027 - Sep 31st 2027)",
     "Summer semester 2027 (semester runs Apr 1st 2027 - Sep 31st 2027; this is not an application deadline)"),
    ("winter semester 2027/28 (Oct 1st 2027 - Mar 31th 2028) – Application deadlines:",
     "winter semester 2027/28 (semester runs Oct 1st 2027 - Mar 31th 2028; this is not an application deadline) – Application deadlines:"),
    ("Wintersemester 2027/28 (01.10.2027 – 31.03.2028)",
     "Wintersemester 2027/28 (semester runs 01.10.2027 – 31.03.2028; this is not an application deadline)"),
    # not a semester period: unchanged
    ("Non-EU applicants: May 4th 2027 - May 31st 2027", "Non-EU applicants: May 4th 2027 - May 31st 2027"),
    ("summer semester 2027 (ETM)", "summer semester 2027 (ETM)"),
])
def test_semester_period_in_brackets_is_labelled(text, expected):
    # 2026-11-23 the semester's end was given as the application deadline
    assert _label_semester_period(text) == expected

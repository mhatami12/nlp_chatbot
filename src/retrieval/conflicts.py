"""Official pages that give different dates for the same thing.

2026-11-23: the English-taught master's page says EU applicants apply for the winter semester
"May 1st - Jul 15th", the current application dates page says "May 4th 2027 - Sep 15th 2027"
for admission-free courses "also the courses taught in English". The answer depended on which
page ranked higher. When this happens the answer keeps what it says, but adds a note with BOTH
pages and asks the user to verify the dates there.

Code decides when to check (the answer states a date and at least two different pages in the
context contain dates) and writes the note and the links; the model only answers one narrow
yes/no question about two excerpts, so it cannot invent a link or a date.
"""
import logging
import re
from typing import Callable

from src.api.schemas import SourceHit
from src.prompts.prompts import ChatPrompt
from src.retrieval.multipart import best_source_url, citable_url

logger = logging.getLogger(__name__)

_MONTH = (r"jan(?:uary|uar)?|feb(?:ruary|ruar)?|mar(?:ch)?|märz|apr(?:il)?|may|mai|june?|juni|july?|juli|"
          r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|okt(?:ober)?|nov(?:ember)?|dec(?:ember)?|dez(?:ember)?")
_ORDINAL = r"\d{1,2}(?:st|nd|rd|th)?\.?"
_DATE = re.compile(
    rf"\b(?:(?:{_MONTH})\.?\s+{_ORDINAL}|{_ORDINAL}\s+(?:of\s+)?(?:{_MONTH})\b|\d{{1,2}}\.\d{{1,2}}\.(?:\d{{2,4}})?)",
    re.IGNORECASE,
)
# a period "May 4th 2027 - May 31st 2027" / "May 1st - Jul 15th"; only a page with one can
# conflict - a single date such as a semester start ("starts Oct. 1st", the FAQ) was taken for a
# conflicting deadline by the model (2026-11-23)
_YEAR = r"(?:,?\s+\d{4})?"
_RANGE = re.compile(rf"({_DATE.pattern}){_YEAR}\s*[-–]\s*({_DATE.pattern}){_YEAR}", re.IGNORECASE)
# when the semester itself runs (labelled at ingestion, src/ingestion/structured_html.py): no deadline
_SEMESTER_RUNS = re.compile(r"\(semester runs [^)]*\)", re.IGNORECASE)
MAX_EXCERPT_CHARS = 1500
MAX_PAGES_COMPARED = 2  # pages compared with the one the answer came from

CONFLICT_SYSTEM = """You compare two excerpts from official web pages of the University of Trier.
Decide whether they give DIFFERENT dates for the SAME thing the question asks about: the same kind
of date (for example the application deadline), the same semester and the same group of people.
Pages about a different semester, a different group (for example non-EU instead of EU applicants),
a different kind of date (for example the semester start instead of the application deadline) or
pages that simply give more detail are NOT a conflict.
Reply with a JSON object only: {"conflict": true} or {"conflict": false}"""

CONFLICT_NOTE = ("Please note: the university's web pages give different dates for this. "
                 "Please verify the current dates on both official pages:")


def has_date(text: str) -> bool:
    return bool(_DATE.search(text or ""))


def has_period(text: str) -> bool:
    """Whether the text gives a date range other than the semester's own period."""
    return bool(_RANGE.search(_SEMESTER_RUNS.sub(" ", text or "")))


def _dated_pages(hits: list[SourceHit]) -> dict[str, str]:
    """{citable url: its text in the context} for the pages that give a period, in rank order."""
    pages: dict[str, list[str]] = {}
    for hit in hits:
        url = citable_url(hit)
        if url.startswith("http") and has_period(hit.text):
            pages.setdefault(url, []).append(hit.text)
    return {url: "\n".join(texts)[:MAX_EXCERPT_CHARS] for url, texts in pages.items()}


def _is_conflict(question: str, first: str, second: str, chat: Callable[[ChatPrompt], str]) -> bool:
    user = f"Question: {question}\n\nPage A:\n{first}\n\nPage B:\n{second}"
    reply = chat(ChatPrompt(system=CONFLICT_SYSTEM, user=user))
    match = re.search(r'"conflict"\s*:\s*(true|false)', reply or "", re.IGNORECASE)
    return bool(match) and match.group(1).lower() == "true"


def conflicting_pages(question: str, answer: str, hits: list[SourceHit],
                      chat: Callable[[ChatPrompt], str]) -> list[str]:
    """[page the answer came from, page that gives other dates], or [] when there is no conflict."""
    if not has_date(answer):
        return []
    pages = _dated_pages(hits)
    if len(pages) < 2:
        return []
    answer_url = best_source_url(answer, hits)
    if answer_url not in pages:
        answer_url = next(iter(pages))
    others = [url for url in pages if url != answer_url][:MAX_PAGES_COMPARED]
    for other in others:
        if _is_conflict(question, pages[answer_url], pages[other], chat):
            logger.info("Conflicting dates between %s and %s; asking the user to verify", answer_url, other)
            return [answer_url, other]
    return []


PRECEDENCE_NOTE = ("Please note: the university's web pages give different dates for this. The page specific "
                   "to the NLP master's takes precedence over the general information page. Please verify the "
                   "current dates on both official pages:")


def general_pages() -> set[str]:
    """data_sources.yaml pages with scope: general (information for all programmes, e.g. the
    current application dates page); a programme-specific page takes precedence over them."""
    from src.config import settings
    from src.ingestion.web_loader import load_source_urls

    return {s.url for s in load_source_urls(settings.data_sources_file) if s.scope == "general"}


def with_conflict_note(answer: str, urls: list[str], general: set[str] | None = None) -> str:
    """The answer followed by the note and both links (one per line, like the default contact).
    A general page against a programme-specific one: the specific page first, and the note says
    it takes precedence."""
    if len(urls) < 2:
        return answer
    general = general_pages() if general is None else general
    specific = [u for u in urls if u not in general]
    generic = [u for u in urls if u in general]
    if specific and generic:
        links = "\n".join([f"- Specific to the NLP master's: {u}" for u in specific] +
                          [f"- General information for all programmes: {u}" for u in generic])
        return f"{answer}\n\n{PRECEDENCE_NOTE}\n{links}"
    links = "\n".join(f"- {url}" for url in urls)
    return f"{answer}\n\n{CONFLICT_NOTE}\n{links}"

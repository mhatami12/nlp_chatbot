"""Fallback to the NLP Study Advisor when the chat keeps getting answers without a result or a link.

Every answer gets an outcome, which the UI keeps with the message and sends back with the next
question (AskRequest.answer_outcomes, oldest first, the whole chat):

- "answered": an answer with at least one link (a cited page, or a URL in the text), or a GPA
  calculator result (a result that has no page to link)
- "none":     no result (the not-covered reply), an answer that says "The available sources do not
              ..." (even with links), or an answer without any link
- "fallback": the Study Advisor response below

When the current answer is "none" and, counted since the last fallback, it is the 2nd "none" in a
row or the 5th "none" in all, the answer becomes the fallback: the not-covered reply is replaced by
the Study Advisor response, any other answer keeps its text and gets the Study Advisor added below.
The counts start again after a fallback.
"""
import logging
import re

from src.config import settings

logger = logging.getLogger(__name__)

ANSWERED, NONE, FALLBACK = "answered", "none", "fallback"
_URL = re.compile(r"https?://\S+")
# an answer that says the sources lack something ("The available sources do not mention ...") counts
# as without a result, even with links
_SOURCES_DO_NOT = re.compile(r"\bthe available sources (?:do not|don't|don’t)\b", re.IGNORECASE)


def advisor_contact_line() -> str:
    return f"Please contact the NLP Study Advisor: {settings.advisor_email}"


def fallback_response() -> str:
    return ("I'm sorry, I could not find an answer with a source for your questions. "
            f"For help, please contact the NLP Study Advisor: {settings.advisor_email}")


def answer_outcome(answer: str, links: list[str], nothing_covered: bool, calculator: bool = False) -> str:
    if calculator:
        return ANSWERED
    if nothing_covered or _SOURCES_DO_NOT.search(answer or ""):
        return NONE
    return ANSWERED if any(links) or _URL.search(answer or "") else NONE


def fallback_reason(previous: list[str], current: str) -> str:
    """Why the current answer becomes the fallback ("" if it does not)."""
    if current != NONE:
        return ""
    since = list(previous)
    if FALLBACK in since:
        since = since[len(since) - since[::-1].index(FALLBACK):]
    streak = 1
    for outcome in reversed(since):
        if outcome != NONE:
            break
        streak += 1
    total = since.count(NONE) + 1
    if streak >= settings.fallback_after_consecutive:
        return f"{streak} answers in a row without a result or link"
    if total >= settings.fallback_after_total:
        return f"{total} answers in this chat without a result or link"
    return ""


def with_fallback(answer: str, nothing_covered: bool) -> str:
    if nothing_covered or not (answer or "").strip():
        return fallback_response()
    return f"{answer.rstrip()}\n\n{advisor_contact_line()}"

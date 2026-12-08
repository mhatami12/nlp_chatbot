"""Cleaning of the user's question."""
import html
import re

from bs4 import BeautifulSoup

URL_PATTERN = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
TRAILING_URL_PUNCTUATION = ".,;:!?)]}"
# letters/digits of any language (umlauts etc.), whitespace and plain sentence punctuation
DISALLOWED_CHARS = re.compile(r"[^\w\s.,;:?!'\"()\-/%+@&]|_", re.UNICODE)


# slashes and "out of" signs other than "/" (fraction slash, division slash, fullwidth solidus,
# division sign), so a grade such as "9.98⁄10" keeps its scale instead of becoming "9.98 10"
_SLASH_LIKE = str.maketrans({"\u2044": "/", "\u2215": "/", "\uff0f": "/", "\u00f7": "/"})


def _clean_segment(text: str) -> str:
    text = html.unescape(text).translate(_SLASH_LIKE)
    text = BeautifulSoup(text, "html.parser").get_text(" ")
    text = DISALLOWED_CHARS.sub(" ", text)
    return text.replace("\r\n", "\n").replace("\r", "\n")


def sanitize_query(text: str) -> str:

    parts = []
    position = 0
    for match in URL_PATTERN.finditer(text):
        url = match.group(0).rstrip(TRAILING_URL_PUNCTUATION)
        parts.append(_clean_segment(text[position:match.start()]))
        parts.append(f" {url} ")
        position = match.start() + len(url)
    parts.append(_clean_segment(text[position:]))
    return _normalize_whitespace("".join(parts))


def _normalize_whitespace(text: str) -> str:
    """Spaces, tabs and other whitespace -> one space; the line breaks the user typed
    (Shift+Enter in the chat box) are kept, at most one empty line in a row."""
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# a letter of any language (not a digit, not "_")
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
_WORD = re.compile(r"[^\W\d_]{2,}", re.UNICODE)
# at least half of the visible characters must be letters; a real question - even with module
# codes, numbers or a link - is mostly letters, while "^^^^.--^-----" is left as ".-- -----"
MIN_LETTER_SHARE = 0.5
# a long message that is mostly one word over and over ("hello hello hello ...")
MIN_REPEAT_CHECK_WORDS = 20
MIN_DISTINCT_WORD_SHARE = 0.2

NOT_A_QUESTION = "Please write your question in words."


# a grade with its scale - "9.98/10", "(3,75/4,00)", "9.98 out of 10", "GPA: 3.5/4" - is the reply the
# GPA calculator asks for, although it is mostly digits (2026-12-01: it was rejected as "not words")
GRADE_INPUT = re.compile(r"\d+(?:[.,]\d+)?\s*(?:/|out of|of)\s*\d+(?:[.,]\d+)?", re.IGNORECASE)


def meaningless_reason(text: str) -> str | None:

    visible = re.sub(r"\s", "", text)
    if not visible:
        return NOT_A_QUESTION
    if not GRADE_INPUT.search(text):    # a grade needs no words; everything else does
        if not _WORD.search(text):
            return NOT_A_QUESTION
        if len(_LETTER.findall(visible)) / len(visible) < MIN_LETTER_SHARE:
            return NOT_A_QUESTION
    words = [w.lower() for w in _WORD.findall(text)]
    if len(words) >= MIN_REPEAT_CHECK_WORDS and len(set(words)) / len(words) < MIN_DISTINCT_WORD_SHARE:
        return "Your message repeats the same words. Please write your question."
    return None

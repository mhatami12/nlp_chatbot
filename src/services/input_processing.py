"""Cleaning of the user's question."""
import html
import re

from bs4 import BeautifulSoup

URL_PATTERN = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
TRAILING_URL_PUNCTUATION = ".,;:!?)]}"
# letters/digits of any language (umlauts etc.), whitespace and plain sentence punctuation
DISALLOWED_CHARS = re.compile(r"[^\w\s.,;:?!'\"()\-/%+@&]|_", re.UNICODE)


def _clean_segment(text: str) -> str:
    text = html.unescape(text)
    text = BeautifulSoup(text, "html.parser").get_text(" ")
    text = DISALLOWED_CHARS.sub(" ", text)
    return re.sub(r"\s+", " ", text)


def sanitize_query(text: str) -> str:
    """The question without HTML tags, control characters, symbols and special characters.
    URLs are kept as plain text; they are never fetched."""
    parts = []
    position = 0
    for match in URL_PATTERN.finditer(text):
        url = match.group(0).rstrip(TRAILING_URL_PUNCTUATION)
        parts.append(_clean_segment(text[position:match.start()]))
        parts.append(f" {url} ")
        position = match.start() + len(url)
    parts.append(_clean_segment(text[position:]))
    return re.sub(r"\s+", " ", "".join(parts)).strip()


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


def meaningless_reason(text: str) -> str | None:
    """Why the (sanitized) question cannot be answered, or None if it can. Checked before
    any retrieval or model call, so such a request never reaches ChromaDB or vLLM."""
    visible = re.sub(r"\s", "", text)
    if not visible or not _WORD.search(text):
        return NOT_A_QUESTION
    if len(_LETTER.findall(visible)) / len(visible) < MIN_LETTER_SHARE:
        return NOT_A_QUESTION
    words = [w.lower() for w in _WORD.findall(text)]
    if len(words) >= MIN_REPEAT_CHECK_WORDS and len(set(words)) / len(words) < MIN_DISTINCT_WORD_SHARE:
        return "Your message repeats the same words. Please write your question."
    return None

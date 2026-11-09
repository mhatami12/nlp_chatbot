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

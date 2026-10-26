import re

from app.schemas import PrimarySource, SourceHit

AMOUNT_QUESTION_PATTERN = re.compile(r"\b(how much|fee|fees|cost|costs|price|pricing|tuition|payment)\b", re.IGNORECASE)
AMOUNT_VALUE_PATTERN = re.compile(
    r"(?:[$€£]\s*\d+(?:[.,]\d+)?)|(?:\b\d+(?:[.,]\d+)?\s*(?:€|eur|euros?|usd|dollars?|gbp|pounds?)\b)",
    re.IGNORECASE,
)
MISSING_INFO_PATTERN = re.compile(
    r"\b(?:not specified|not provided|does not specify|do not specify|does not provide|do not provide|not mentioned|is unavailable|cannot determine)\b",
    re.IGNORECASE,
)


def _question_requests_amount(question: str) -> bool:
    return bool(AMOUNT_QUESTION_PATTERN.search(question))


def _context_contains_amount(hits: list[SourceHit]) -> bool:
    for hit in hits:
        normalized_text = re.sub(r"\s+", " ", hit.text)
        if AMOUNT_VALUE_PATTERN.search(normalized_text):
            return True
    return False


def _answer_acknowledges_missing_information(answer: str) -> bool:
    return bool(MISSING_INFO_PATTERN.search(answer))


def _extract_amount_mentions(hits: list[SourceHit]) -> list[str]:
    mentions: list[str] = []
    for hit in hits:
        normalized_text = re.sub(r"\s+", " ", hit.text)
        for match in AMOUNT_VALUE_PATTERN.findall(normalized_text):
            cleaned = match.strip()
            if cleaned and cleaned not in mentions:
                mentions.append(cleaned)
    return mentions


def _make_answer_more_robust(question: str, hits: list[SourceHit], answer: str) -> str:
    if not _question_requests_amount(question):
        return answer

    context_has_amount = _context_contains_amount(hits)

    if context_has_amount and _answer_acknowledges_missing_information(answer):
        amount_mentions = _extract_amount_mentions(hits)
        if len(amount_mentions) == 1:
            return f"The available sources indicate an evaluation fee of {amount_mentions[0]}."
        if len(amount_mentions) > 1:
            joined_amounts = ", ".join(amount_mentions)
            return f"The available sources mention multiple amounts: {joined_amounts}. Please verify the exact fee on the linked source page."

    if context_has_amount:
        return answer

    if _answer_acknowledges_missing_information(answer):
        return answer

    if any("fee" in hit.text.lower() for hit in hits):
        return "The available sources mention that a fee applies, but they do not specify the amount."

    return "The available sources do not specify the amount."


def _is_web_url(url: str | None) -> bool:
    if not url:
        return False
    return bool(re.match(r"^https?://", url.strip(), re.IGNORECASE))


def _score_primary_source_candidate(source, categories_used: list[str], question: str) -> tuple[int, int, int, float]:
    text = source.text or ""
    source_url = source.url or source.source or ""
    category_match = 1 if (source.category in categories_used or source.category == "email_faq") else 0
    amount_question = _question_requests_amount(question)
    amount_match = 1 if amount_question and (AMOUNT_VALUE_PATTERN.search(text) or "fee" in source_url.lower()) else 0
    text_amount_match = 1 if amount_question and AMOUNT_VALUE_PATTERN.search(text) else 0

    return (
        text_amount_match,
        amount_match,
        category_match,
        -float(source.distance),
    )


def _select_primary_source(result, question: str) -> PrimarySource | None:
    best_source = None
    best_score = None
    seen_urls: set[str] = set()

    for source in result.sources:
        candidate_url = source.url if _is_web_url(source.url) else (source.source if _is_web_url(source.source) else None)
        if not candidate_url or candidate_url in seen_urls:
            continue
        seen_urls.add(candidate_url)
        score = _score_primary_source_candidate(source, result.categories_used, question)
        if best_score is None or score > best_score:
            best_score = score
            best_source = source

    if best_source is None:
        return None

    source_url = best_source.url if _is_web_url(best_source.url) else best_source.source
    title = best_source.source if _is_web_url(best_source.source) else source_url
    return PrimarySource(
        title=title,
        url=source_url,
        category=best_source.category,
    )

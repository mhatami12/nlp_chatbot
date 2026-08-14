import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from app.schemas import SourceHit

if TYPE_CHECKING:
    import chromadb
from app.services.generation import generate_answer

logger = logging.getLogger(__name__)

AMOUNT_QUESTION_PATTERN = re.compile(r"\b(how much|fee|fees|cost|costs|price|pricing|tuition|payment)\b", re.IGNORECASE)
AMOUNT_VALUE_PATTERN = re.compile(
    r"(?:[$€£]\s*\d+(?:[.,]\d+)?)|(?:\b\d+(?:[.,]\d+)?\s*(?:€|eur|euros?|usd|dollars?|gbp|pounds?)\b)",
    re.IGNORECASE,
)
MISSING_INFO_PATTERN = re.compile(
    r"\b(?:not specified|not provided|does not specify|do not specify|does not provide|do not provide|not mentioned|is unavailable|cannot determine)\b",
    re.IGNORECASE,
)

# Question keywords mapped to categories
QUESTION_CATEGORY_KEYWORDS = {
    "admission": r"(apply|application|enroll|enrolment|admission|admit|accepted?|required?|prerequisite)",
    "programs": r"(program|study|master|bachelor|degree|course|curriculum)",
    "requirements": r"(requirement|prerequisite|english|language|proficiency|qualify|qualification)",
    "tuition": r"(tuition|fee|cost|price|payment|financial|scholarship|grant)",
    "campus_life": r"(campus|accommodation|housing|student|dormitor|life|activity)",
    "research": r"(research|project|thesis|dissertation|publication)",
    "contact": r"(contact|phone|email|address|office|help|support|faq|question)",
}


class EmptyCollectionError(Exception):
    """Raised when a query is attempted before any documents have been ingested."""


@dataclass
class AnswerResult:
    answer: str
    prompt: str
    sources: list[SourceHit]
    categories_used: list[str] = None

    def __post_init__(self):
        if self.categories_used is None:
            self.categories_used = []


def _detect_question_categories(question: str) -> list[str]:
    """Detects relevant categories from the question text.
    
    Returns a list of categories in order of relevance.
    """
    question_lower = question.lower()
    detected_categories = []
    
    for category, pattern in QUESTION_CATEGORY_KEYWORDS.items():
        if re.search(pattern, question_lower):
            detected_categories.append(category)
    
    if detected_categories:
        logger.info("Detected question categories: %s", detected_categories)
    else:
        logger.info("No specific categories detected; will use general search")
    
    return detected_categories


def retrieve(
    collection: "chromadb.Collection",
    question: str,
    k: int,
    use_category_filter: bool = True,
) -> tuple[list[SourceHit], list[str]]:
    """Embeds the question and returns the k most similar chunks.
    
    If use_category_filter is True, prioritizes results from categories
    detected in the question, improving retrieval relevance.
    
    Returns: tuple of (hits, categories_used)
    """
    logger.info("Querying collection %r for top %d hit(s)", collection.name, k)
    
    categories_used = []
    
    # Try category-aware retrieval if enabled
    if use_category_filter:
        detected_categories = _detect_question_categories(question)
        categories_used = detected_categories
        
        if detected_categories:
            # First try to retrieve from detected categories
            try:
                # Build where filter for categories
                where_conditions = [{"category": {"$eq": cat}} for cat in detected_categories]
                
                # Execute query with category filter
                results = collection.query(
                    query_texts=[question],
                    n_results=k * 2,  # Get more to account for filtering
                    where={"$or": where_conditions} if len(where_conditions) > 1 else where_conditions[0],
                )
                
                # Convert to SourceHit objects
                if results and results["documents"][0]:
                    hits = [
                        SourceHit(
                            text=doc,
                            source=meta["source"],
                            distance=dist,
                            category=meta.get("category", "general"),
                            url=meta.get("url", ""),
                        )
                        for doc, meta, dist in zip(
                            results["documents"][0],
                            results["metadatas"][0],
                            results["distances"][0],
                        )
                    ][:k]  # Take top k after filtering
                    
                    logger.info(
                        "Retrieved %d hit(s) from categories %s",
                        len(hits),
                        detected_categories,
                    )
                    return hits, categories_used
            except Exception as exc:
                logger.warning(
                    "Category-aware query failed (falling back to general): %s",
                    exc,
                )
    
    # Fallback to general semantic search
    results = collection.query(query_texts=[question], n_results=k)
    hits = [
        SourceHit(
            text=doc,
            source=meta["source"],
            distance=dist,
            category=meta.get("category", "general"),
            url=meta.get("url", ""),
        )
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )
    ]
    logger.info("Retrieved %d hit(s) using general search", len(hits))
    return hits, categories_used


def build_prompt(question: str, hits: list[SourceHit]) -> str:
    logger.info("Building prompt from %d hit(s)", len(hits))
    context = "\n".join(f"- {hit.text}" for hit in hits)
    return (
        "Answer the user's question using ONLY the context below.\n"
        "Respond with complete, coherent sentences and include all relevant requirements from the context.\n"
        "If the context does not contain the exact answer, say that explicitly and do not guess.\n"
        "If the user asks for an amount, fee, or price and the context does not include a numeric value, say that the available sources do not specify the amount.\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\nAnswer:"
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


def answer_question(
    collection: "chromadb.Collection",
    question: str,
    k: int,
    use_category_filter: bool = True,
) -> AnswerResult:
    """Orchestrates a full retrieval pass: validate -> retrieve -> build prompt.
    
    Uses category-aware retrieval when enabled for better relevance.
    """
    logger.info("Answering question: %r", question)
    if collection.count() == 0:
        logger.error("Collection is empty, cannot answer question")
        raise EmptyCollectionError("Collection is empty and automatic ingestion did not populate it.")

    hits, categories_used = retrieve(collection, question, k, use_category_filter)
    prompt = build_prompt(question, hits)
    answer = generate_answer(prompt)
    answer = _make_answer_more_robust(question, hits, answer)
    logger.info("Answer pipeline complete")
    return AnswerResult(
        answer=answer,
        prompt=prompt,
        sources=hits,
        categories_used=categories_used,
    )

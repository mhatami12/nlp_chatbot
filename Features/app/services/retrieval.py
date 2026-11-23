import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from app.schemas import SourceHit

if TYPE_CHECKING:
    import chromadb
from app.services.generation import generate_answer
from app.services.information_extraction import (
    AMOUNT_VALUE_PATTERN,
    _answer_acknowledges_missing_information,
    _make_answer_more_robust,
    _question_requests_amount,
)

logger = logging.getLogger(__name__)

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


def _rank_and_select_hits(candidates: list[SourceHit], question: str, k: int) -> list[SourceHit]:
    """Selects top k hits, prioritizing amount evidence for fee questions and source diversity."""
    if not candidates:
        return []

    if _question_requests_amount(question):
        def rank_key(hit: SourceHit):
            has_amount = bool(AMOUNT_VALUE_PATTERN.search(hit.text))
            is_tuition = (hit.category == "tuition")
            return (1 if has_amount else 0, 1 if is_tuition else 0, -hit.distance)
        candidates = sorted(candidates, key=rank_key, reverse=True)

    seen_urls: set[str] = set()
    selected: list[SourceHit] = []
    for hit in candidates:
        key = hit.url or hit.source
        if key not in seen_urls:
            selected.append(hit)
            seen_urls.add(key)
            if len(selected) == k:
                break

    if len(selected) < k:
        for hit in candidates:
            if hit not in selected:
                selected.append(hit)
                if len(selected) == k:
                    break

    return selected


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
        if _question_requests_amount(question) and "tuition" in detected_categories:
            detected_categories = ["tuition"] + [c for c in detected_categories if c != "tuition"]
        categories_used = detected_categories
        
        if detected_categories:
            # First try to retrieve from detected categories (plus email_faq for verified Q&A)
            try:
                # Build where filter for categories
                where_categories = list(dict.fromkeys(detected_categories + ["email_faq"]))
                where_conditions = [{"category": {"$eq": cat}} for cat in where_categories]
                
                # Execute query with category filter
                candidate_k = max(k * 4, 12)
                results = collection.query(
                    query_texts=[question],
                    n_results=candidate_k,
                    where={"$or": where_conditions} if len(where_conditions) > 1 else where_conditions[0],
                )
                
                # Convert to SourceHit objects
                if results and results["documents"][0]:
                    candidates = [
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
                    hits = _rank_and_select_hits(candidates, question, k)
                    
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
    candidate_k = max(k * 4, 12) if _question_requests_amount(question) else k
    results = collection.query(query_texts=[question], n_results=candidate_k)
    candidates = [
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
    hits = _rank_and_select_hits(candidates, question, k) if _question_requests_amount(question) else candidates[:k]
    logger.info("Retrieved %d hit(s) using general search", len(hits))
    return hits, categories_used


def build_prompt(question: str, hits: list[SourceHit], attachment_text: str | None = None) -> str:
    logger.info("Building prompt from %d hit(s)", len(hits))

    # Format hits: for email_faq, extract and emphasize the advisor's Response
    # so student pleasantries and old thread quotes do not exhaust the model token limit
    formatted_hits: list[str] = []
    for hit in hits:
        text = hit.text.strip()
        if "Response:" in text:
            resp_part = text.split("Response:", 1)[1].strip()
            formatted_hits.append(f"Advisor advice: {resp_part}")
        else:
            formatted_hits.append(text)

    # Budget the context to ~1200 characters so the prompt never exceeds the 512 token limit
    trimmed_context: list[str] = []
    total_len = 0
    max_context_chars = 1200
    for h_text in formatted_hits:
        if total_len + len(h_text) <= max_context_chars:
            trimmed_context.append(f"- {h_text}")
            total_len += len(h_text)
        else:
            remaining = max_context_chars - total_len
            if remaining > 150:
                trimmed_context.append(f"- {h_text[:remaining]}...")
            break

    context = "\n".join(trimmed_context) if trimmed_context else "\n".join(f"- {h}" for h in formatted_hits[:2])

    attachment_section = ""
    if attachment_text:
        truncated_attachment = attachment_text[:500]
        attachment_section = (
            "\nThe user also attached a document. Use it as additional context if relevant:\n"
            f"{truncated_attachment}\n"
        )
    return (
        f"Question: {question}\n\n"
        "Instructions: Answer the user's question using ONLY the context below. "
        "Respond with complete, coherent sentences and include all relevant requirements from the context. "
        "If the context contains relevant links or URLs, include those links in your answer. "
        "If the context does not contain the exact answer, say that explicitly and do not guess. "
        "If the user asks for an amount, fee, or price and the context does not include a numeric value, say that the available sources do not specify the amount.\n\n"
        f"Context:\n{context}\n"
        f"{attachment_section}\n"
        f"Question: {question}\nAnswer:"
    )


def find_relevant_source_from_yaml(question: str, categories: list[str] | None = None) -> tuple[str, str] | None:
    """Finds the most relevant URL and label from data_sources.yaml for a given question and categories.
    Returns (url, label) or None.
    """
    from app.config import settings
    from app.services.web_loader import load_source_urls

    sources = load_source_urls(settings.data_sources_file)
    if not sources:
        return None

    q_lower = question.lower()

    keyword_rules = [
        (r"(fee|tuition|cost|price|payment|eur|euro)", "tuition", "Evaluation fee information"),
        (r"(english|ielts|toefl|language\s*proof|proficiency)", "requirements", "English proficiency proof"),
        (r"(checklist|document|paperwork|translate)", "requirements", "Application checklist"),
        (r"(credit|recognition|transfer|transcript)", "requirements", "Recognition of credits"),
        (r"(exam|pruefung|grading|fail|pass|test|regulation|ordnungen)", "programs", "NLP master's examination regulations"),
        (r"(module|curriculum|syllabus|course|subject)", "programs", "NLP master's module overview"),
        (r"(contact|email|phone|office|stusek|advisor|address|who\s+to\s+contact)", "contact", "Admission FAQ"),
        (r"(apply|application|admission|deadline|intake|portal|enroll|enrolment|late\s+arrival|visa)", "admission", "English-taught master's application"),
    ]

    for pattern, target_cat, preferred_label in keyword_rules:
        if re.search(pattern, q_lower):
            for s in sources:
                if s.label and preferred_label.lower() in s.label.lower():
                    return s.url, s.label
            for s in sources:
                if s.category == target_cat:
                    return s.url, s.label or target_cat

    if categories:
        for cat in categories:
            for s in sources:
                if s.category == cat:
                    return s.url, s.label or cat

    default_source = next((s for s in sources if s.category == "admission"), sources[0])
    return default_source.url, default_source.label or "University of Trier NLP Program"


def _attach_relevant_links(
    answer: str,
    hits: list[SourceHit],
    question: str = "",
    categories: list[str] | None = None,
) -> str:
    """Ensures links from retrieved sources (especially student advisor email responses and official docs)
    are made available in the answer if the model did not already include them.
    If no links are present in the response or hits, falls back to the most relevant link in data_sources.yaml.
    """
    if _answer_acknowledges_missing_information(answer):
        return answer

    present_urls = set(re.findall(r"https?://[^\s)\]>\"\'\,]+", answer))
    email_links: list[str] = []
    web_links: list[str] = []
    seen = set(present_urls)

    for hit in hits:
        candidate_urls: list[str] = []
        if hit.url and re.match(r"^https?://", hit.url.strip(), re.IGNORECASE):
            candidate_urls.append(hit.url.strip())
        text_urls = re.findall(r"https?://[^\s)\]>\"\'\,]+", hit.text)
        candidate_urls.extend(text_urls)

        is_email = (hit.category == "email_faq" or hit.source.endswith(".xlsx"))
        for raw_u in candidate_urls:
            u = raw_u.rstrip(".,;)>\"'")
            if u and u not in seen:
                seen.add(u)
                if is_email:
                    email_links.append(u)
                else:
                    web_links.append(u)

    link_lines: list[str] = []
    if email_links:
        for u in email_links[:3]:
            link_lines.append(f"- {u}")
    if web_links:
        for u in web_links[:3]:
            link_lines.append(f"- {u}")

    # Fallback to data_sources.yaml if no link is in answer or retrieved hits
    if not link_lines and not present_urls and question:
        fallback = find_relevant_source_from_yaml(question, categories)
        if fallback:
            fb_url, fb_label = fallback
            link_lines.append(f"- {fb_url}")

    if link_lines:
        return f"{answer}\n\nRelevant links:\n" + "\n".join(link_lines)
    return answer


def answer_question(
    collection: "chromadb.Collection",
    question: str,
    k: int,
    use_category_filter: bool = True,
    attachment_text: str | None = None,
) -> AnswerResult:
    """Orchestrates a full retrieval pass: validate -> retrieve -> build prompt.
    
    Uses category-aware retrieval when enabled for better relevance. An optional
    attachment_text is folded into the prompt for this request only; it is never
    persisted to the vector store.
    """
    logger.info("Answering question: %r", question)
    if collection.count() == 0:
        logger.error("Collection is empty, cannot answer question")
        raise EmptyCollectionError("Collection is empty and automatic ingestion did not populate it.")

    hits, categories_used = retrieve(collection, question, k, use_category_filter)
    prompt = build_prompt(question, hits, attachment_text)
    answer = generate_answer(prompt)
    answer = _make_answer_more_robust(question, hits, answer)
    answer = _attach_relevant_links(answer, hits, question=question, categories=categories_used)
    logger.info("Answer pipeline complete")
    return AnswerResult(
        answer=answer,
        prompt=prompt,
        sources=hits,
        categories_used=categories_used,
    )

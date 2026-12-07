"""'Is <item> accepted?' for an item no source names.

"Is Duolingo accepted?" found no chunk at all (2026-11-30): no source mentions Duolingo, and the
reranker does not know it is an English test, so the chatbot declined. More useful: "The available
sources do not include Duolingo among the accepted tests" and the tests that are accepted.

Only for such a question and only when the normal retrieval found nothing, the model names the
kind of item (one of a fixed list, nothing else is used); the list of accepted items of that kind is
then retrieved with a fixed question. The model's label only steers the search - the answer is
written from the retrieved sources and validated like any other.
"""
import logging
import re
from typing import Callable

from src.prompts.prompts import ChatPrompt

logger = logging.getLogger(__name__)

_ACCEPTANCE_QUESTION = re.compile(
    r"\b(?:accept(?:ed|able)?|recogni[sz]ed?|valid|enough|sufficient|ok|okay|allowed|count(?:s|ed)?|qualif(?:y|ies))\b",
    re.IGNORECASE,
)

# kind -> the question that retrieves the list of accepted items of that kind
ITEM_KINDS = {
    "english_test": "Which tests are accepted as proof of English language proficiency?",
    "degree": "Which bachelor's degrees are accepted for admission to the Natural Language Processing master?",
}


def is_acceptance_question(question: str) -> bool:
    return len(question.split()) <= 25 and bool(_ACCEPTANCE_QUESTION.search(question))


def build_kind_prompt(question: str) -> ChatPrompt:
    system = (
        "Classify what kind of item the user asks about. Reply with exactly one label:\n"
        "english_test - an English language test or certificate (e.g. TOEFL, IELTS, Duolingo, PTE)\n"
        "degree - a university degree or field of study (e.g. a Bachelor in history)\n"
        "none - anything else\n"
        "Reply with the label only."
    )
    return ChatPrompt(system=system, user=question)


def list_question(question: str, chat: Callable[[ChatPrompt], str]) -> str:
    """The fixed question that retrieves the accepted items of the asked item's kind, or ""."""
    if not is_acceptance_question(question):
        return ""
    try:
        reply = chat(build_kind_prompt(question)).strip().lower()
    except Exception as exc:  # noqa: BLE001 - without it the question is declined as before
        logger.warning("Item kind classification failed: %s", exc)
        return ""
    kind = next((k for k in ITEM_KINDS if re.search(rf"\b{k}\b", reply)), "")
    logger.info("Acceptance question with no relevant chunk: item kind %r (reply %r)", kind or "none", reply[:40])
    return ITEM_KINDS.get(kind, "")

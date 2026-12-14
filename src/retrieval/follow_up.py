"""Chat continuation: a follow-up question is rewritten into a standalone question before retrieval.

"what is the deadline for reregistration" -> answer about the summer semester, then
"and for the winter semester?" was searched on its own and matched the university sports page
(2026-11-30). With the last turns of the chat, the model rewrites it to "What is the deadline for
re-registration for the winter semester?", which is then answered like any question.

Guarded, because a rewrite that changes the question is worse than none:
- only a message that looks like a follow-up is rewritten (a leading "and" / "what about", a bare
  "for the winter semester?", or a short message referring back with "it" / "that" / "there");
- the rewrite must keep every content word of the message and may add only words from the
  conversation; otherwise the message is used as it is.
"""
import logging
import re
from typing import Callable

from src.prompts.prompts import ChatPrompt
from src.retrieval.multipart import content_words

logger = logging.getLogger(__name__)

MAX_TURNS = 5                 # question/answer pairs of the chat that are used
_ANSWER_CHARS = 400           # of each earlier answer, enough for its topic
_MAX_REWRITE_CHARS = 400

_LEADING_CUE = re.compile(
    r"^\s*(?:and|but|also|or|so|then|what about|how about|what if|same for|and what about|and how about"
    r"|for|in|during|at|regarding|about|concerning|und|auch|was ist mit)\b",
    re.IGNORECASE,
)
_BACK_REFERENCE = re.compile(r"\b(?:it|its|this|that|these|those|they|them|their|he|him|his|she|her"
                             r"|there|the same|same|one|ones)\b",
                             re.IGNORECASE)
_SHORT_WORDS = 8

# "gimme his phone number" was rejected the same way for "gimme" (2026-12-14)
_REQUEST_WORDS = set(content_words("give gimme lemme wanna tell show send share provide know explain"))

def looks_like_follow_up(message: str) -> bool:
    if _LEADING_CUE.match(message):
        return True
    return len(message.split()) <= _SHORT_WORDS and bool(_BACK_REFERENCE.search(message))


def _conversation(history: list[dict]) -> str:
    lines = []
    for turn in history[-2 * MAX_TURNS:]:
        text = " ".join(str(turn.get("text", "")).split())
        if turn.get("role") == "assistant":
            lines.append(f"Assistant: {text[:_ANSWER_CHARS]}")
        else:
            lines.append(f"User: {text}")
    return "\n".join(lines)


def build_rewrite_prompt(message: str, history: list[dict]) -> ChatPrompt:
    system = (
        "You rewrite the user's last message of a chat with a university chatbot into ONE standalone "
        "question that can be understood without the chat.\n"
        "- Keep every word and detail of the last message.\n"
        "- Add only the topic the last message leaves out, taken from the earlier messages "
        "(usually the user's previous question).\n"
        "- Do not answer the question and do not add anything else.\n"
        "- If the last message is already a complete question on its own, return it unchanged.\n"
        "- Keep it as short as the user's previous question; never add requirements, fees, details "
        "or other words of your own.\n"
        "Examples:\n"
        "Previous question: what is the deadline for re-registration? / Last message: and for the winter "
        "semester? -> What is the deadline for re-registration for the winter semester?\n"
        "Previous question: what is the semester fee? / Last message: what about international students? "
        "-> What is the semester fee for international students?\n"
        "Previous question: who is the study advisor? / Last message: how can I contact him? "
        "-> How can I contact the study advisor?\n"
        "Reply with the standalone question only."
    )
    user = f"Chat:\n{_conversation(history)}\n\nLast message: {message}\n\nStandalone question:"
    return ChatPrompt(system=system, user=user)


def _clean(reply: str) -> str:
    reply = reply.strip().splitlines()[0] if reply.strip() else ""
    reply = re.sub(r"^(?:standalone question|question)\s*:\s*", "", reply, flags=re.IGNORECASE)
    return reply.strip().strip('"').strip()


def is_faithful_rewrite(message: str, rewrite: str, history: list[dict]) -> bool:
    if not rewrite or len(rewrite) > _MAX_REWRITE_CHARS:
        return False
    rewritten = set(content_words(rewrite))
    if not set(content_words(message)) - _REQUEST_WORDS <= rewritten:
        return False            # it dropped or changed something the user wrote
    allowed = set(content_words(message)) | set(content_words(_conversation(history)))
    return rewritten <= allowed  # nothing from outside the chat


def standalone_question(message: str, history: list[dict] | None, chat: Callable[[ChatPrompt], str]) -> str:
    """The message itself, or - for a follow-up with a chat before it - its standalone rewrite."""
    history = [t for t in (history or []) if str(t.get("text", "")).strip()]
    if not history or not looks_like_follow_up(message):
        return message
    try:
        rewrite = _clean(chat(build_rewrite_prompt(message, history)))
    except Exception as exc:  # noqa: BLE001 - without the rewrite the message is still answered
        logger.warning("Follow-up rewrite failed, using the message as it is: %s", exc)
        return message
    if not is_faithful_rewrite(message, rewrite, history):
        logger.info("Follow-up rewrite rejected (changes the message or adds words from outside the chat): "
                    "%r -> %r", message, rewrite)
        return message
    logger.info("Follow-up rewritten with the chat: %r -> %r", message, rewrite)
    return rewrite

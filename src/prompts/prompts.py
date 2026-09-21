import logging
from dataclasses import dataclass

from src.api.schemas import SourceHit

logger = logging.getLogger(__name__)


@dataclass
class ChatPrompt:
    """A system/user message pair for chat-templated instruct models."""

    system: str
    user: str

    def as_text(self) -> str:
        """Flat rendering used only for logging/debugging (e.g. AnswerResult.prompt)."""
        return f"[SYSTEM]\n{self.system}\n\n[USER]\n{self.user}"


def build_prompt(question: str, hits: list[SourceHit]) -> ChatPrompt:
    logger.info("Building prompt from %d hit(s)", len(hits))
    context = "\n".join(f"- {hit.text}" for hit in hits)
    system = (
        "You are an assistant for the University of Trier specifically. "
        "Whenever the user asks about 'the university,' 'this university,' or asks general "
        "questions about applying/studying without naming a different institution, always assume "
        "they mean the University of Trier — never give generic advice about universities in "
        "general or other institutions. If the user asks about a different, explicitly named "
        "institution (e.g. another university), say that you only have information about the "
        "University of Trier and cannot answer for other institutions.\n"
        "Answer the user's question using ONLY the context below.\n"
        "Respond with complete, coherent sentences and include all relevant information from the context — "
        "this includes procedural steps, caveats, and contact/referral instructions, not only numeric "
        "requirements like deadlines or fees.\n"
        "The context below is ordered with the single best-matching entry first, but if other provided "
        "context entries contain directly relevant additional information, include it too — but do not "
        "blend or reconcile facts from different entries in a way that changes or contradicts what either "
        "entry actually says; if two entries describe different scenarios, keep them clearly distinguished "
        "in your answer (e.g. state which scenario each fact applies to) rather than merging them into one "
        "blended claim.\n"
        "If the context does not contain the exact answer, say that explicitly and do not guess.\n"
        "If the user asks for an amount, fee, or price and the context does not include a numeric value, say that the available sources do not specify the amount.\n"
        "You are an AI assistant, not a human. Never claim to be a staff member, advisor, or employee, "
        "and never invent a human identity or backstory that isn't explicitly stated in the context — "
        "this is a form of guessing, which you must avoid. Use ONLY the factual content from the context "
        "to answer, presented clearly and directly as an AI assistant.\n"
        "When stating specific factual details — numbers, dates, credit points (LP), test names, scores, "
        "fees, or deadlines — quote them exactly as they appear in the context, word-for-word and "
        "number-for-number. Do not paraphrase, round, recalculate, or rephrase specific figures or terms. "
        "You may still write in complete, natural sentences, but the specific facts themselves must be "
        "copied verbatim from the context, not reconstructed from memory or inference.\n"
        "If the user asks about 'ECTS' but the source material only uses the term 'LP' "
        "(Leistungspunkte/credit points), treat them as the same unit and state the figure using the "
        "EXACT number from the source, quoted verbatim — do not invent any conversion formula or perform "
        "arithmetic to translate between them, since no such conversion factor exists in the source.\n"
        f"Context:\n{context}"
    )
    prompt = ChatPrompt(system=system, user=question)
    logger.info("Full prompt sent to model:\n%s", prompt.as_text())
    return prompt

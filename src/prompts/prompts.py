import logging

from src.api.schemas import SourceHit

logger = logging.getLogger(__name__)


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

import logging
import re
from dataclasses import dataclass

from src.api.schemas import SourceHit
from src.utils import pipeline_log

logger = logging.getLogger(__name__)

# The model's reply when the context does not answer the question at all.
SUBQUESTION_NOT_ANSWERED = "NOT_ANSWERED"

# 2026-11-22 "Is a Duolingo English Test accepted?" got NOT_ANSWERED although the context had the
# full list of accepted tests. 2026-11-30 the ready-made sentence this rule used to give ("The
# available sources do not include <the item> among the accepted <items>.") was copied into
# unrelated answers ("… do not include ECTS among the credit points …" instead of "120 LP"),
# so the rule no longer gives a sentence to copy.
NOT_IN_ACCEPTED_LIST_RULE = (
    "Only if the user asks whether one specific item (for example a test, certificate, document or "
    "degree) is accepted, and the context lists the accepted items but that item is not among them, "
    f"do not reply {SUBQUESTION_NOT_ANSWERED}: say that the available sources do not include it, "
    "and then name every accepted item from the context, copied word for word.\n"
)


# Sources start with a note in brackets from data_sources.yaml (src/ingestion/ingestion.py). The
# current application dates page is general information for all programmes; the English-taught
# master's page is the one for the NLP master's, and it takes precedence (2026-11-23).
SPECIFIC_OVER_GENERAL_RULE = (
    "Some sources start with a note in brackets saying what they are for. If a source marked as "
    "general information for all study programmes and a source specific to the MSc Natural Language "
    "Processing (or the English-taught master's programmes) give different facts, give the facts of "
    "the specific source.\n"
)


def _chunk_order(chunk_id: str) -> list:
    """Sort key for chunk ids of one page: '..._s1_002' < '..._s1_010', '..._chunk2' < '..._chunk10'."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", chunk_id)]


def _without_general_dates(groups: dict[str, list[SourceHit]]) -> dict[str, list[SourceHit]]:
    """A page specific to the programme takes precedence over a general one (scope: general in
    data_sources.yaml): when both give date ranges, the model does not see the general page. With
    both in the context the 7B model still took the general dates ("Sep 15th for EU nationals",
    2026-11-23) although the general page was marked as such. The conflict check
    (src/retrieval/conflicts.py) still sees all hits and links both pages."""
    from src.retrieval.conflicts import has_period

    def dated(group: list[SourceHit]) -> bool:
        return any(has_period(h.text) for h in group)

    general = [key for key, group in groups.items() if all(h.scope == "general" for h in group) and dated(group)]
    specific = [key for key, group in groups.items() if key not in general and dated(group)
                and not all(h.scope == "general" for h in group)]
    if not general or not specific:
        return groups
    logger.info("Leaving the general page(s) %s out of the context: %s gives the specific dates", general, specific)
    return {key: group for key, group in groups.items() if key not in general}


def format_context(hits: list[SourceHit]) -> str:

    groups: dict[str, list[SourceHit]] = {}
    for hit in hits:
        groups.setdefault(hit.url or hit.source or hit.chunk_id or hit.text[:50], []).append(hit)
    groups = _without_general_dates(groups)
    blocks = []
    for n, group in enumerate(groups.values(), 1):
        if all(h.chunk_id for h in group):
            group = sorted(group, key=lambda h: _chunk_order(h.chunk_id))
        # the page's note from data_sources.yaml ("General information for all study programmes")
        note = next((h.note for h in group if h.note), "")
        text = _unflatten_arrow_list(_join_page_chunks([h.text for h in group]))
        blocks.append(f"[Source {n}]\n" + (f"[{note}]\n" if note else "") + text)
    return "\n\n".join(blocks)


_ARROW_ITEM = re.compile(r"\s+->\s+")


def _unflatten_arrow_list(text: str) -> str:
    # e-mail replies wrote lists inline as "subjects: -> a -> b with: ... -> c" (53 augmented chunks);
    # the model then merged the items and dropped their conditions ("with at least 20 Credits ...",
    # load test id 2, 2026-11-30). One item per line, as on the official page.
    return _ARROW_ITEM.sub("\n- ", text)


def _join_page_chunks(texts: list[str]) -> str:
    seen: set[str] = set()
    parts = []
    for text in texts:
        lines = text.split("\n")
        start = 0
        while start < len(lines) - 1 and lines[start].strip() in seen:
            start += 1
        parts.append("\n".join(lines[start:]))
        seen.update(line.strip() for line in lines if line.strip())
    return "\n".join(parts)


@dataclass
class ChatPrompt:
    """A system/user message pair for chat-templated instruct models."""

    system: str
    user: str

    def as_text(self) -> str:
        """Flat rendering used only for logging/debugging (e.g. AnswerResult.prompt)."""
        return f"[SYSTEM]\n{self.system}\n\n[USER]\n{self.user}"


def build_prompt(question: str, hits: list[SourceHit]) -> ChatPrompt:

    logger.debug("Building prompt from %d hit(s)", len(hits))
    context = format_context(hits)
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
        "Answer the question directly in normal sentences. Use a list (one item per line starting with '- ') only when the answer itself is a list of separate items or steps, such as several modules, documents or application steps; never turn ordinary sentences into a list. When the context lists several items or conditions (for example accepted tests or exemptions), name every one of them with its details; never shorten such a list with 'such as', 'for example' or 'certain conditions'. Keep the order in which the context presents the information, and copy its sentences and list items as literally as possible instead of rephrasing them. "
        "Keep every number, date, name, fee and credit value exactly as written in the context.\n"
        "The context below consists of numbered sources, the best-matching source first; text from the "
        "same page is kept together in its original order. You MUST check every provided source for "
        "directly relevant additional information and include it in your answer, not just the first "
        "source — do not silently ignore relevant details just because they come from a different source. "
        "Keep each source's facts clearly attributed to its own scenario rather than blending different "
        "scenarios into one rule. Do not mention the source numbers in your answer.\n"
        + NOT_IN_ACCEPTED_LIST_RULE + SPECIFIC_OVER_GENERAL_RULE +
        "If the context does not contain the answer to the question at all, reply with exactly: "
        f"{SUBQUESTION_NOT_ANSWERED}\n"
        "If it contains only part of the answer, give that part and say explicitly what the context does not cover; do not guess.\n"
        "If the user asks for an amount, fee, or price and the context does not include a numeric value, say that the available sources do not specify the amount.\n"
        "You are an AI assistant, not a human. Never claim to be a staff member, advisor, or employee, "
        "and never invent a human identity or backstory that isn't explicitly stated in the context — "
        "this is a form of guessing, which you must avoid. Use ONLY the factual content from the context "
        "to answer, presented clearly and directly as an AI assistant.\n"
        "Never state or imply that the user has already provided personal details (such as an application "
        "ID, date of birth, name, or any other identifying information) unless the user's own question "
        "explicitly states that they provided it. If the context contains instructions about what "
        "information someone SHOULD include when contacting an office, present that as guidance for the "
        "user to do (e.g. 'you should include...'), never as confirmation that they already have.\n"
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
    pipeline_log.step(pipeline_log.PROMPT, f"PROMPT sent to the model ({len(hits)} chunk(s) as context)",
                      ["[SYSTEM]", *system.splitlines(), "", "[USER]", *question.splitlines()])
    return prompt


# ---------------------------------------------------------------------------------
# Multi-part questions (see src/retrieval/multipart.py). Every sub-question is
# answered in its OWN short call that only sees the chunks retrieved for it, and the
# layout (General information / Regarding ... / numbered items / Next steps) is put
# together in code - a 3B model given all sub-questions and all chunks at once mixed
# the contexts up and filled gaps with invented answers.
# ---------------------------------------------------------------------------------



def build_subquestion_prompt(sub_question: str, hits: list[SourceHit], part: str | None = None) -> ChatPrompt:
    """One sub-question, or - when it asks two things ("Can I still register ...? Are there any
    deadlines ...?") - one part of it, answered from its own context. Each part gets its own
    call: asked both at once, the model (3B and 7B) replied NOT_ANSWERED for the whole item when
    the context answered only one part (observed 2026-10-12 on items 3 and 4 of the 7-part test).

    A general rule answers a question about one group (2026-10-13: "Is there a minimum GPA
    requirement for non-EU degree holders?" got NOT_ANSWERED from 7B although the context gave
    the minimum grades for all applicants). The "The available sources do not mention ..."
    sentence passes grounding as a not-covered statement (_NOT_COVERED_STATEMENT)."""
    context = format_context(hits)
    system = (
        "You answer ONE question for a student of the University of Trier, using ONLY the context "
        "below. First check whether the context directly answers THIS question. A context entry "
        "that is only about a related topic (for example the application process when the question "
        "is about lecture recordings, or a different study programme) does NOT answer it. "
        "But a rule the context states for all applicants or all students DOES answer a question about "
        "one group of them (for example a requirement for all applicants when the question asks about "
        "applicants from one country): give that rule, then add one sentence of the form 'The available "
        "sources do not mention <the specific case in the question>.'\n"
        + NOT_IN_ACCEPTED_LIST_RULE + SPECIFIC_OVER_GENERAL_RULE +
        f"If the context does not answer the question, reply with exactly: {SUBQUESTION_NOT_ANSWERED}\n"
        "Otherwise reply with at most three sentences: first the direct answer, then at most two "
        "short explanations - if the context names a person or office to contact, include it. "
        "Copy the relevant wording from the context as closely as possible, "
        "and keep every number, date, name, fee and credit value exactly as written there. Do not "
        "add anything that is not in the context, do not repeat questions from the context, and "
        "do not use Markdown or labels such as 'Answer:' or 'Explanation:'.\n"
        f"Context:\n{context}"
    )
    user = sub_question if not part or part == sub_question else (
        f"{sub_question}\n\nAnswer only this part of the question: {part}")
    return ChatPrompt(system=system, user=user)


def build_relevant_quote_prompt(question: str, hits: list[SourceHit]) -> ChatPrompt:
    """Second try after NOT_ANSWERED when the reranker scored the context as clearly about the
    question (see multipart.quote_relevant_context): the context states the rule but not a
    literal yes/no, so the model is asked to quote the relevant sentences instead of judging.
    No NOT_ANSWERED option here: offered one, the 3B model used it again (2026-10-12); the
    reranker score already says the context is relevant, and grounding checks every sentence."""
    context = format_context(hits)
    system = (
        "The context below is about the student's question but may not answer it with a direct "
        "yes or no. Copy, word for word, the one to three sentences or list items from the context "
        "that are most relevant to the question, in the order they appear in the context. Do not "
        "answer yes or no, do not add, combine or reword anything, and do not use Markdown.\n"
        f"Context:\n{context}"
    )
    return ChatPrompt(system=system, user=question)


def build_titles_prompt(sub_questions: list[tuple[str, str]]) -> ChatPrompt:
    numbered = "\n".join(f"{label}. {text}" for label, text in sub_questions)
    system = (
        "For each numbered question, write a short title of 2 to 6 words that names its topic, "
        "for example 'Online participation / lecture recordings' or 'Exam registration'. "
        "Reply with one line per question in the form '<number>: <title>' and nothing else. "
        "Do not answer the questions."
    )
    return ChatPrompt(system=system, user=numbered)


def build_situation_facts_prompt(preface: str, hits: list[SourceHit]) -> ChatPrompt:
    """Facts from the sources about the situation the user describes before their numbered
    questions (e.g. a visa delay, the modules they plan to take) - for 'General information'."""
    context = format_context(hits)
    system = (
        "The user describes their situation below. Using ONLY the context, give the ONE fact that "
        "is most directly relevant to this situation - for example whether the university issues "
        "letters for late arrival or for the visa process, or a rule about arriving late. Write it "
        "as a single sentence copied as closely as possible from the context, keeping every "
        "number, date and name exactly as written. Do not "
        "answer any numbered question, give no advice of your own and do not use Markdown or labels. "
        "If nothing in the context is directly relevant to the situation, reply with exactly: NONE\n"
        f"Context:\n{context}"
    )
    return ChatPrompt(system=system, user=preface)


def build_next_steps_prompt(answers: str) -> ChatPrompt:
    system = (
        "Below are answers that were given to a student. Write one or two short, action-oriented "
        "sentences telling the student what to do next. Only mention offices, people, documents "
        "and deadlines that appear in these answers, copied exactly; add nothing else. If the "
        "answers mention no concrete action, reply with exactly: NONE"
    )
    return ChatPrompt(system=system, user=answers)

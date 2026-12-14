import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.retrieval.spelling import correct_typos
from src.utils import pipeline_log

if TYPE_CHECKING:
    import chromadb

logger = logging.getLogger(__name__)


_APPLY_FOR_PROGRAMME = re.compile(
    r"\b(apply(?:ing)?)\s+(?:(?:for|to|into|in)\s+)?(?:the\s+)?"
    r"(?:(?:M\.?\s?Sc\.?|M\.?\s?A\.?|master'?s?)\s+(?:(?:programme|program|degree)\s+)?(?:in\s+|of\s+)?)?"
    r"(?:natural\s+language\s+processing|NLP)"
    r"(?:\s+(?:master'?s?|programme|program|degree|course|studies))*\b",
    re.IGNORECASE,
)


_NLP_ABBREVIATION = re.compile(r"\bNLP\b", re.IGNORECASE)


def with_full_programme_name(query: str) -> str:
    return _NLP_ABBREVIATION.sub("Natural Language Processing", query)


_COORDINATOR = re.compile(r"\b(?:(?:programme|program|study)\s+)?co+-?o?r+d+i+n+at[eo]r\b", re.IGNORECASE)
_PROGRAMME_NAME = re.compile(r"\bNLP\b|natural\s+language\s+processing", re.IGNORECASE)


def with_programme_coordinator(query: str) -> str:
    if not _COORDINATOR.search(query):
        return query
    wording = "programme co-ordinator" if _PROGRAMME_NAME.search(query) else (
        "Natural Language Processing programme co-ordinator")
    return _COORDINATOR.sub(wording, query, count=1)


_GENERIC_PROGRAMME = re.compile(
    r"\b(?:the|this)\s+(?:master'?s\s+)?(degree|programme|program)\b"
    r"|\b(?:the|this)\s+master'?s?(?=\s*(?:[?.!,]|$))",
    re.IGNORECASE,
)
# another programme named in the question: then "the programme" is that one
_OTHER_PROGRAMME = re.compile(
    r"\b(?:anglophone literatures?|applied statistics|business mathematics|human geography|data science|"
    r"economics|english linguistics|environmental sciences?|east asian governance|european and east asian|"
    r"geoinformatics|public policy|mathematics|sustainability management|digital humanities|"
    r"computer science|statistics|linguistics|bachelor)\b",
    re.IGNORECASE,
)


def with_named_programme(query: str) -> str:
    if _PROGRAMME_NAME.search(query) or _OTHER_PROGRAMME.search(query):
        return query

    def name(match: re.Match) -> str:
        return f"the Natural Language Processing master's {(match.group(1) or 'programme').lower()}"

    return _GENERIC_PROGRAMME.sub(name, query, count=1)


_ECTS = re.compile(r"\bECTS\b(?!\s+credit)", re.IGNORECASE)


def with_credit_point_terms(query: str) -> str:
    return _ECTS.sub("ECTS credit points (LP)", query, count=1)


_ADVISOR = re.compile(
    r"\b(?:(?:the|my|an?|your)\s+)?(?:(?:study|academic|programme|program|student|course)\s+)?"
    r"advis(?:or|er|ory)\b",
    re.IGNORECASE,
)
_THESIS = re.compile(r"\bthesis\b", re.IGNORECASE)


def with_study_advisor(query: str) -> str:
    if (not _ADVISOR.search(query) or _THESIS.search(query)
            or _PROGRAMME_NAME.search(query) or _OTHER_PROGRAMME.search(query)):
        return query
    return _ADVISOR.sub("the study advisor of the Natural Language Processing programme", query, count=1)


_LANGUAGE_PROOF = re.compile(
    r"\blanguage\s+(?:certificates?|certifications?|tests?|exams?|proofs?|requirements?|skills?\s+proofs?)\b",
    re.IGNORECASE,
)
_ENGLISH_OR_GERMAN = re.compile(r"\b(?:english|german|deutsch|dsh|testdaf|goethe)\b", re.IGNORECASE)


def with_english_proficiency(query: str) -> str:
    if not _LANGUAGE_PROOF.search(query) or _ENGLISH_OR_GERMAN.search(query):
        return query
    return _LANGUAGE_PROOF.sub("proof of English language proficiency (accepted tests and certificates)",
                               query, count=1)


# "What does the MOI certificate have to contain?" (2026-12-14, request 155332b4): "certificate ...
# must contain" found the medical certificate rule of the examination office, and only the first
# chunk of the English proficiency page (whose second chunk lists TOEFL and the exemptions) reached
# the model. A Medium of Instruction letter is a question about the proof of English. Search only.
_MEDIUM_OF_INSTRUCTION = re.compile(r"\bMOI\b|\b(?:medium|mode)[\s-]+of[\s-]+instruction\b", re.IGNORECASE)
ENGLISH_PROOF_TERMS = "(proof of English language proficiency)"


def with_english_proof_terms(query: str) -> str:
    if not _MEDIUM_OF_INSTRUCTION.search(query) or "proficiency" in query.lower():
        return query
    return f"{query} {ENGLISH_PROOF_TERMS}"


# "who is the head of the faculty" named the head of Faculty III (Senate page, 2026-12-08): the
# dean's office card answers "dean", and "head of the faculty" is the dean
_HEAD_OF_FACULTY = re.compile(r"\b(?:head|chair)\s+of\s+(?:the\s+)?faculty\b|\bfaculty\s+head\b", re.IGNORECASE)


def with_dean(query: str) -> str:
    return _HEAD_OF_FACULTY.sub("dean of the faculty", query, count=1)


# "where can I find the module handbook?" / "where can the programme structure be found online?"
# (2026-12-08): the study plan and the module overview never use these words, so the examination
# regulations (which mention a "module handbook") or an e-mail answer were found instead. Search only.
_STUDY_STRUCTURE = re.compile(
    r"\bmodule\s+(?:handbook|catalogue|catalog|description)s?\b|\bprogram(?:me)?\s+structure\b",
    re.IGNORECASE,
)
_NAMES_STUDY_PLAN = re.compile(r"\bstudy\s+plan\b|\bmodule\s+overview\b", re.IGNORECASE)
STUDY_PLAN_TERMS = "(study plan and module overview of the programme)"


def with_study_plan_terms(query: str) -> str:
    if _NAMES_STUDY_PLAN.search(query):
        return query
    return _STUDY_STRUCTURE.sub(lambda m: f"{m.group(0)} {STUDY_PLAN_TERMS}", query, count=1)


def without_programme_name(query: str) -> str:

    if not _APPLY_FOR_PROGRAMME.search(query):
        return query
    return re.sub(r"\s+([?.!,])", r"\1", _APPLY_FOR_PROGRAMME.sub(r"\1", query)).strip()


_ONLY_HOW_TO_APPLY = re.compile(
    r"\s*(?:how\s+(?:can|do|should|could|would|may)\s+(?:i|we|one)|how\s+to|where\s+(?:can|do)\s+i)\s+apply"
    r"[\s?.!]*",
    re.IGNORECASE,
)

HOW_TO_APPLY = "how to apply"


def as_the_apply_question(query: str) -> str:
    return HOW_TO_APPLY if _ONLY_HOW_TO_APPLY.fullmatch(query) else query


@dataclass
class RewrittenQuery:
    original: str
    # what the model is asked: steps 1-4 and 6
    question: str
    # what is searched: steps 1-6 (the search-only step 5 added)
    retrieval: str
    # step 6 applied ("apply for NLP" -> "apply"): the programme page is added as a link
    programme_name_left_out: bool


def rewrite_query(query: str, collection: "chromadb.Collection") -> RewrittenQuery:
    # typos and "NLP" first, so that e.g. "apply for Natural Langeage Processing" is recognised below
    corrected = with_dean(with_study_advisor(with_named_programme(
        with_full_programme_name(correct_typos(with_programme_coordinator(query), collection)))))
    without_name = without_programme_name(corrected)
    programme_name_left_out = without_name != corrected
    question = as_the_apply_question(without_name)
    retrieval = with_english_proof_terms(
        with_study_plan_terms(with_english_proficiency(with_credit_point_terms(question))))
    pipeline_log.step(pipeline_log.REWRITE, "REWRITE (before the search)", [
        f"before (as asked)        : {query!r}",
        f"after, for the model     : {question!r}" + ("" if question != query else "   (unchanged)"),
        f"after, for the search    : {retrieval!r}" + ("" if retrieval != query else "   (unchanged)"),
    ] + (["programme name after 'apply' left out: the programme page is added as a link"]
         if programme_name_left_out else []))
    return RewrittenQuery(original=query, question=question, retrieval=retrieval,
                          programme_name_left_out=programme_name_left_out)

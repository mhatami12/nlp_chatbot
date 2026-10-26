"""Multi-part questions: the pipeline for a long message with several questions.

    Long user query
      -> 1. decompose_question()       split into sub-questions (+ group headings)
      -> 2. retrieve_contexts()        Q_i -> retrieval -> context_i   (one pass each)
      -> 3. generate_answers()         context_i -> answer_i           (one model call each,
                                       the model only ever sees its own context)
      -> 4. validate_grounding()       every sentence of answer_i is checked against
                                       context_i; unsupported sentences are dropped, and
                                       an empty result becomes NOT_COVERED_TEXT
      -> 5. assemble_answer()          deterministic layout: General information /
                                       Regarding ... / numbered items / Next steps

Why: with ONE retrieval pass and ONE generation for the whole message, most
sub-questions had no relevant context and the model answered them anyway - with
text from unrelated chunks or with invented facts (test question of 2026-10-05,
see scripts/diagnose_multipart_question.py).

run_multipart_pipeline() runs all five stages; retrieval and the model are passed in
as functions, so every stage can be tested without ChromaDB or an LLM.
"""
import logging
import math
import re
from dataclasses import dataclass, field
from typing import Callable

from src.api.schemas import SourceHit
from src.prompts.prompts import (
    SUBQUESTION_NOT_ANSWERED,
    ChatPrompt,
    build_general_info_prompt,
    build_next_steps_prompt,
    build_relevant_quote_prompt,
    build_situation_facts_prompt,
    build_subquestion_prompt,
    build_titles_prompt,
)

logger = logging.getLogger(__name__)

# Fixed wording for a sub-question whose retrieval found nothing. Deterministic on
# purpose: prompt-only steering has been unreliable in this project before
# (see §9.2/§9.3/§9.14.3), so the guard below writes this text itself.
NOT_COVERED_TEXT = (
    "The available sources don't cover this. "
    "Please contact the responsible office or your programme coordinator directly."
)

# The whole question got no grounded answer (every item not covered, or a single question
# with nothing grounded, or no chunk passed the threshold): the reply is this text ONCE,
# instead of the full layout repeating NOT_COVERED_TEXT under every item. The e-mail
# address was given by the project owner (2026-10-12); keep it verbatim.
ADMISSION_OFFICE_EMAIL = "admission@uni-trier.de"
NOTHING_COVERED_TEXT = f"{NOT_COVERED_TEXT}\nAdmission Office: {ADMISSION_OFFICE_EMAIL}"

# "1. Is ..." / "2) For ..." - a number at the start or after whitespace, then an uppercase word.
_NUMBER_MARKER = re.compile(r"(?:^|(?<=\s))(\d{1,2})[.)]\s+(?=[A-Z])")
# A short trailing "heading:" such as "Questions about my study plan:". It starts after
# the last sentence end, ")", "-" or bullet, so a preceding inline list item such as
# "- Elements of Mathematics (Preparation Course)" is not taken into the heading.
_TRAILING_HEADING = re.compile(r"\s*([A-Z][^.?!:)\-\u2013\u2022]{2,80}):\s*$")


@dataclass
class SubQuestion:
    label: str                      # "1", "2", ... as written in the question
    text: str                       # the sub-question itself
    heading: str = ""               # group heading from the question, if any
    hits: list[SourceHit] = field(default_factory=list)   # stage 2: its own context
    raw_answer: str = ""            # stage 3: what the model replied
    answer: str = ""                # stage 4: validated answer (or NOT_COVERED_TEXT)
    dropped: list[str] = field(default_factory=list)      # stage 4: removed sentences
    source_url: str = ""            # stage 5: first link shown under this item's answer
    source_urls: list[str] = field(default_factory=list)  # stage 5: all links shown under it
    part_answers: list[tuple[str, str]] = field(default_factory=list)   # stage 3: (question part, raw reply)

    @property
    def context(self) -> str:
        return "\n".join(hit.text for hit in self.hits)


# --- stage 1: question decomposition ---------------------------------------------------
MIN_SUBQUESTION_WORDS = 3


def decompose_question(text: str) -> tuple[str, list[SubQuestion]]:
    """Returns (preface, sub-questions). Fewer than 2 sub-questions -> not multi-part.

    Numbered items ("1. ...", "2) ...") are used when there are at least two;
    otherwise every sentence ending in "?" is a sub-question. A short "heading:"
    right before an item (e.g. "Questions about my late arrival:") is kept as
    that item's group heading.
    """
    markers = list(_NUMBER_MARKER.finditer(text))
    if len(markers) >= 2:
        preface = " ".join(text[: markers[0].start()].split())
        heading = _heading_at_end(preface)
        if heading:
            preface = preface[: preface.rfind(heading)].strip()
        items = []
        for i, m in enumerate(markers):
            end = markers[i + 1].start() if i + 1 < len(markers) else len(text)
            body = " ".join(text[m.end():end].split())
            next_heading = ""
            if "?" in body:
                tail = body[body.rfind("?") + 1:].strip()
                next_heading = _heading_at_end(tail) if tail else ""
                body = body[: body.rfind("?") + 1]
            items.append(SubQuestion(label=m.group(1), text=body, heading=heading))
            heading = next_heading or heading
        return preface, items
    # no numbering: every sentence ending in "?" is a sub-question ("Really?" is not)
    questions = [" ".join(q.split()) for q in re.findall(r"[^.?!]*\?", text)]
    questions = [q for q in questions if len(q.split()) >= MIN_SUBQUESTION_WORDS]
    return "", [SubQuestion(label=str(i + 1), text=q) for i, q in enumerate(questions)]


split_sub_questions = decompose_question   # old name, used by scripts/diagnose_multipart_question.py


def _heading_at_end(text: str) -> str:
    m = _TRAILING_HEADING.search(text)
    return m.group(1).strip() if m else ""


def is_multipart(sub_questions: list[SubQuestion]) -> bool:
    return len(sub_questions) >= 2


def merge_hits(sub_questions: list[SubQuestion], extra: list[SourceHit] = ()) -> list[SourceHit]:
    """All distinct hits, best (lowest distance) first - used by the answer guards."""
    seen, merged = set(), []
    for hit in sorted([h for sq in sub_questions for h in sq.hits] + list(extra), key=lambda h: h.distance):
        key = (hit.url or hit.source, hit.text)
        if key not in seen:
            seen.add(key)
            merged.append(hit)
    return merged


# --- stage 4: grounding validation (the rules) ------------------------------------------------------------------
# Applied to every generated sentence of a multi-part answer. A sentence is dropped when
#   (a) it states a number, ordinal or month that is not in its context (verbatim rule:
#       "second semester" when the context never says "second"), or
#   (b) fewer than MIN_SUPPORT of its content words occur in its context (the model
#       added content of its own, e.g. "They can assist you in completing the attendance
#       requirements" with no such statement in the context), or
#   (c) it is a question (a pasted FAQ question, not an answer).
# Calibration: on the 7-part test question of 2026-10-05 the invented sentences scored
# 0.00-0.50 (or failed rule a), sentences copied from the context 0.88-1.00. Checked
# against 322 logged single-question answer sentences: what is dropped at 0.5 is mostly
# content the context does not contain ("you are not eligible", "Certainly, I can assist
# you with arranging a meeting", a semester the context never names). Wording words
# such as "additionally" or "sources" are ignored so a correct, re-worded sentence is
# not dropped for them.
MIN_SUPPORT = 0.5
_STOPWORDS = set("""
about above after again against also among another anyone because been before being below
between both cannot could does doing during each either else even every from further have
having here into itself just like make many more most much must need only other over same
shall should some such than that their them then there these they this those through under
until upon very want were what when where which while will with within without would your
yours ours please able usually generally regarding available information note
additionally however therefore indicate indicates source sources context mentioned provided
specific certain following include includes including example possible required requirement
requirements
""".split())
_FACT_TOKEN = re.compile(
    r"\b(\d[\d.,/:-]*|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
    r"january|february|march|april|june|july|august|september|october|november|december)\b",
    re.IGNORECASE,
)
# A sentence that only says what the sources do NOT cover (it states no fact itself).
_NOT_COVERED_STATEMENT = re.compile(
    r"\b(?:sources?|context|information)\b[^.]*?\b(?:not|n't|no)\b[^.]*?"
    r"\b(?:cover|specif|mention|contain|provide|state|include|say)",
    re.IGNORECASE,
)
_WORD = re.compile(r"[A-Za-zÄÖÜäöüß]{4,}")
# sentence end, but not after a title or abbreviation ("contact Prof. Dr. Achim Rettinger")
_NO_SPLIT_AFTER = ("Prof.", "Dr.", "Mr.", "Ms.", "Mrs.", "e.g.", "i.e.", "No.", "Nr.", "St.", "ca.",
                   "vs.", "etc.", "approx.", "cf.", "incl.", "M.Sc.", "B.Sc.", "M.A.", "B.A.", "z.B.")
_SENTENCE_BOUNDARY = re.compile(
    "".join(f"(?<!{re.escape(a)})" for a in _NO_SPLIT_AFTER) + r"(?<=[.!?])\s+(?=[A-Z\"'(])"
)


def _stem(word: str) -> str:
    word = word.lower()
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def content_words(text: str) -> list[str]:
    """Stemmed words of 4+ letters that are not stop/wording words."""
    return [_stem(w) for w in _WORD.findall(text) if w.lower() not in _STOPWORDS]


def word_set(text: str) -> set[str]:
    return {_stem(w) for w in _WORD.findall(text)}


def answer_support(answer: str, text: str, doc_freq: dict[str, int], n_sources: int) -> float:
    """Share of the answer's content words found in `text`, each word weighted by how
    rare it is among the n_sources candidate texts (doc_freq: word -> number of
    candidates containing it). A word every candidate contains ("semester") says little
    about which source the answer came from; a rare one ("Linguistics") says a lot."""
    words = content_words(answer)
    if not words or not n_sources:
        return 0.0
    weight = {w: math.log(1 + n_sources / max(doc_freq.get(w, 0), 1)) for w in words}
    present = word_set(text)
    return sum(weight[w] for w in words if w in present) / sum(weight[w] for w in words)


def document_frequencies(texts: list[str]) -> dict[str, int]:
    freq: dict[str, int] = {}
    for words in (word_set(t) for t in texts):
        for w in words:
            freq[w] = freq.get(w, 0) + 1
    return freq


# a URL in the text, as a markdown link "[text](https://...)" or written out ("Further
# details: https://www.uni-trier.de/index.php?id=18269")
_URL_IN_TEXT = re.compile(r"https?://[^\s)\]>\"']+")


def embedded_url(text: str) -> str:
    """The link a manual-QA entry cites in its own text: the first uni-trier.de URL, else
    the first URL of any site; "" if the text has none. Trailing punctuation is not part
    of the URL ("...id=18269." -> "...id=18269")."""
    urls = [u.rstrip(".,;:") for u in _URL_IN_TEXT.findall(text or "")]
    uni = [u for u in urls if "uni-trier.de" in u]
    return (uni or urls or [""])[0]


def citable_url(hit: SourceHit) -> str:
    """A real URL for a hit: its own url, or for a manual-QA entry (url "manual-qa:<id>")
    a link written in its text; "" if there is none."""
    url = hit.url or hit.source or ""
    if url.startswith("http"):
        return url
    return embedded_url(hit.text)


def _best_source(answer: str, hits: list[SourceHit], freq: dict[str, int]) -> tuple[float, str]:
    """(support, url) of the hit with a citable URL that contains the most of `answer`
    (weighted answer_support rounded to 0.1, rank order breaks ties); (0.0, "") if none."""
    best = None
    for i, hit in enumerate(hits):
        url = citable_url(hit)
        if not url:
            continue
        candidate = (round(answer_support(answer, hit.text, freq, len(hits)), 1), -i, url)
        if best is None or candidate > best:
            best = candidate
    return (best[0], best[2]) if best else (0.0, "")


def best_source_url(answer: str, hits: list[SourceHit]) -> str:
    """URL of the hit the answer most likely came from (weighted answer_support, rank
    order breaks ties); hits without a citable URL are skipped. "" if none."""
    if not answer or not hits:
        return ""
    support, url = _best_source(answer, hits, document_frequencies([h.text for h in hits]))
    return url if support > 0 else ""


# at most this many links under one answer
MAX_SOURCE_LINKS = 3


def answer_sentences(answer: str) -> list[str]:
    """The sentences of an answer, line by line, without list markers."""
    sentences: list[str] = []
    for line in answer.splitlines():
        line = _LIST_MARKER.sub("", line).strip()
        sentences.extend(s.strip() for s in _SENTENCE_BOUNDARY.split(line) if s.strip())
    return sentences


def source_urls(answer: str, hits: list[SourceHit]) -> list[str]:
    """All links an answer is drawn from, at most MAX_SOURCE_LINKS, without repeats.

    The first one is best_source_url(answer) - the page that contains most of the whole
    answer. A further page is added when one sentence of the answer comes from it: that
    sentence's best-matching page is a different one and holds at least MIN_SUPPORT of
    the sentence (weighted). Example: an answer whose deadline sentence comes from the
    application page and whose document sentence comes from the FAQ cites both."""
    first = best_source_url(answer, hits)
    if not first:
        return []
    urls = [first]
    freq = document_frequencies([h.text for h in hits])
    for sentence in answer_sentences(answer):
        if len(urls) == MAX_SOURCE_LINKS:
            break
        support, url = _best_source(sentence, hits, freq)
        if url and url not in urls and support >= MIN_SUPPORT:
            urls.append(url)
    return urls


def support_ratio(sentence: str, support: str) -> float:
    support_words = {_stem(w) for w in _WORD.findall(support)}
    words = [_stem(w) for w in _WORD.findall(sentence) if w.lower() not in _STOPWORDS]
    if not words:
        return 1.0
    return sum(1 for w in words if w in support_words) / len(words)


def unsupported_facts(sentence: str, support: str) -> list[str]:
    low = support.lower()
    facts = (f.rstrip(".,/:-") for f in _FACT_TOKEN.findall(sentence))
    return [f for f in facts if f and f.lower() not in low]


# (d) a sentence that starts with "Yes" / "No" when the context never answers with "Yes" / "No".
# Observed 2026-10-12: "No, it would not be helpful to contact the lecturers directly." and
# "Yes, additional Computer Science electives can be counted ..." - the context only names whom
# to contact / which modules count; the yes/no verdict was the model's own (every word of the
# sentence is in the context's question line, so rule b could not catch it).
_YES_NO_START = re.compile(r"^(Yes|No)\b")


def unsupported_yes_no(sentence: str, support: str) -> bool:
    m = _YES_NO_START.match(sentence)
    return bool(m) and not re.search(rf"\b{m.group(1)}[.,!]", support)


def grounded_text(text: str, support: str, max_sentences: int = 3, dropped: list[str] | None = None) -> str:
    """The sentences of `text` that pass the guard above (at most max_sentences), joined.
    Removed sentences are appended to `dropped` when it is given."""
    kept: list[str] = []
    dropped = dropped if dropped is not None else []
    # labels the model sometimes writes ("Semester: Wi Explanation: The module ...")
    text = re.sub(r"(?<![.!?])\s+(?:Explanation|Reason)\s*:\s*", ". ", " ".join(text.split()))
    text = re.sub(r"\s*\b(?:Explanation|Reason|Direct answer)\s*:\s*", " ", text).strip()
    for sentence in _SENTENCE_BOUNDARY.split(text):
        sentence = re.sub(r"^(?:Q|A|Answer)\s*:\s*", "", sentence).strip()
        if not sentence or sentence.endswith("?") or sentence in kept:
            continue
        facts = unsupported_facts(sentence, support)
        ratio = support_ratio(sentence, support)
        if not facts and _NOT_COVERED_STATEMENT.search(sentence):
            ratio = 1.0     # "the sources do not specify the amount" adds no fact - keep it
        yes_no = unsupported_yes_no(sentence, support)
        if facts or ratio < MIN_SUPPORT or yes_no:
            logger.info("Dropping ungrounded sentence (facts not in context: %s, support %.2f%s): %r",
                        facts, ratio, ", yes/no not in context" if yes_no else "", sentence)
            dropped.append(sentence)
            continue
        kept.append(sentence)
        if len(kept) == max_sentences:
            break
    return " ".join(kept)


_LIST_MARKER = re.compile(r"^\s*(?:[-*\u2022]|\d{1,2}[.)])\s+")


def grounded_lines(text: str, support: str, dropped: list[str] | None = None) -> str:
    """Like grounded_text, but keeps the answer's line structure: every line (with its
    "- " / "1. " marker) keeps only its grounded sentences; emptied lines disappear.

    A list whose lead-in sentence was dropped is dropped as a whole: its items would stand
    alone without saying what they are. Observed 2026-10-12 (Chinese Literature
    eligibility question): the intro of a second list was dropped as ungrounded and one
    item, "- Your motivation for pursuing the Natural Language Processing program", was
    left hanging at the end of the answer."""
    dropped = dropped if dropped is not None else []
    out = []
    lead_in_dropped = False
    for line in text.splitlines():
        if not line.strip():
            if out and out[-1] != "":
                out.append("")
            continue
        marker = m.group(0) if (m := _LIST_MARKER.match(line)) else ""
        if marker and lead_in_dropped:
            logger.info("Dropping list item whose lead-in sentence was dropped: %r", line.strip())
            dropped.append(line[len(marker):].strip())
            continue
        line_dropped: list[str] = []
        kept = grounded_text(line[len(marker):], support, max_sentences=50, dropped=line_dropped)
        dropped.extend(line_dropped)
        if not marker:
            # the line's LAST sentence is the one that introduces a list below it
            lead_in_dropped = bool(line_dropped) and " ".join(line.split()).endswith(line_dropped[-1])
        if kept:
            out.append(marker + kept)
    return "\n".join(out).strip()


# --- assembling the multi-part answer ------------------------------------------------------
GENERAL_INFO_FALLBACK = "Each of your questions is answered separately below, based only on the University of Trier sources."
NEXT_STEPS_FALLBACK = "For anything not covered above, please contact the responsible office or your programme coordinator directly."
_HEADING_PREFIX = re.compile(r"^(?:my\s+)?questions?\s+(?:about|regarding|on|concerning)\s+(?:my\s+)?", re.IGNORECASE)


def regarding_heading(heading: str) -> str:
    """'Questions about my late arrival' -> 'Regarding your late arrival'."""
    rest = _HEADING_PREFIX.sub("", heading).strip()
    if rest != heading.strip():
        return f"Regarding your {rest}"
    return f"Regarding: {heading.strip()}"


def _parse_titles(reply: str, labels: list[str]) -> dict[str, str]:
    titles = {}
    for line in reply.splitlines():
        # "1: Title", "1. Title", and also "1.: Title" / "1. : Title" (3B, 2026-10-12: the
        # title came out as ": Course registration deadlines")
        m = re.match(r"^\s*\**\s*(\d{1,2})\s*[:.)\-–]+\s*(.+?)\s*$", line)
        if m and m.group(1) in labels:
            title = m.group(2).strip().lstrip(":.)-– ").strip("*\"' ").rstrip(".:")
            if 1 <= len(title.split()) <= 8:
                titles[m.group(1)] = title
    return titles


def _fallback_title(text: str) -> str:
    first = re.split(r"(?<=\?)\s", text, maxsplit=1)[0]
    return first if len(first) <= 80 else first[:77].rsplit(" ", 1)[0] + "..."


# --- stage 2: retrieval per sub-question -------------------------------------------------
# Names in a sub-question ("Applied Linguistics", "Machine Learning for NLU", "Elective
# Modules"): runs of capitalized words, joined by lower-case "for/of/and/in". A leading
# question word ("In", "For", "Can", ...) is not part of the name.
_NAME = re.compile(r"\b[A-Z][\w.-]+(?:\s+(?:(?:for|of|and|in|the)\s+)?[A-Z][\w.-]+)+")
_LEADING_QUESTION_WORDS = {"in", "for", "is", "are", "can", "could", "does", "do", "would", "will",
                           "what", "which", "who", "when", "where", "how", "the", "if", "so"}


def name_bigrams(question: str) -> list[str]:
    """Two consecutive capitalized words of every name in the question, e.g.
    'Applied Linguistics', 'Machine Learning', 'Computer Science', 'Elective Modules'."""
    bigrams = []
    for match in _NAME.finditer(question):
        words = match.group(0).split()
        while words and words[0].lower() in _LEADING_QUESTION_WORDS:
            words.pop(0)
        bigrams += [f"{a} {b}" for a, b in zip(words, words[1:]) if a[0].isupper() and b[0].isupper()]
    return bigrams


def focus_hits(question: str, hits: list[SourceHit]) -> list[SourceHit]:
    """If the sub-question names something and some retrieved chunks mention that name,
    only those chunks are kept. Observed 2026-10-06: for "In which semester is Applied
    Linguistics usually offered?" the context also held an FAQ chunk about application
    periods, and the model answered "For English taught programs, the application period
    starts ... in the winter semester. Therefore, Applied Linguistics (P) is usually
    offered in the winter semester." - copied words (so grounded), but the wrong reason
    and even "German" turned into "English". With only the study-plan chunk ("Applied
    Linguistics (P) ... Sem.: Wi") that cannot happen. No chunk with the name -> all kept."""
    names = [n.lower() for n in name_bigrams(question)]
    if not names:
        return hits
    # curated manual-QA entries are written for exactly such questions and often do not
    # repeat the module name (entry 24 answers the Machine Learning for NLU attendance
    # question generally) - they are always kept
    focused = [h for h in hits
               if any(n in h.text.lower() for n in names) or (h.source or "").startswith("manual-qa:")]
    return focused or hits


def retrieve_contexts(
    sub_questions: list[SubQuestion],
    retrieve_fn: Callable[[str, int], list[SourceHit]],
    k: int,
    max_sub_questions: int,
    fallback_hits: list[SourceHit] = (),
) -> None:
    """Q_i -> retrieval -> context_i. Sub-questions beyond max_sub_questions share
    fallback_hits (the whole-question retrieval) instead of getting their own pass."""
    for i, sq in enumerate(sub_questions):
        hits = list(retrieve_fn(sq.text, k)) if i < max_sub_questions else list(fallback_hits)
        sq.hits = focus_hits(sq.text, hits)
        logger.info("[multipart 2/5] Q%s: %d chunk(s)%s - %r", sq.label, len(sq.hits),
                    f" (focused from {len(hits)} on {name_bigrams(sq.text)})" if len(sq.hits) < len(hits) else "",
                    sq.text)
        # which chunks the model will see for this item (to tell a retrieval miss from a
        # model NOT_ANSWERED when an item comes back "not covered")
        for hit in sq.hits:
            logger.info("[multipart 2/5]   Q%s context: %s | score %s | %s", sq.label,
                        hit.chunk_id or hit.url or hit.source, hit.distance, " ".join(hit.text.split())[:150])


# --- stage 3: one answer per sub-question ---------------------------------------------------
def question_parts(text: str) -> list[str]:
    """The separate questions of one numbered item: "Can I still register ... late? Are there any
    registration deadlines ...?" -> two parts. One part (the whole text) when it asks one thing."""
    parts = [" ".join(q.split()) for q in re.findall(r"[^?]*\?", text)]
    parts = [q for q in parts if len(q.split()) >= MIN_SUBQUESTION_WORDS]
    return parts if len(parts) >= 2 else [text]


# A NOT_ANSWERED reply although the reranker scored the context as clearly about the question.
# Observed 2026-10-12: "Would a Bachelor's degree completed in English count as sufficient proof
# of English proficiency?" got exactly the three proof-of-English chunks (rerank 3.63 / 3.06 /
# 2.71); the page states the rule ("A MOI (mode of instruction) letter / paper is not
# sufficient", the exemptions) but no literal yes/no, so the strict per-item prompt gave up.
# Second call: quote the relevant sentences word for word; grounding still checks them. Below
# this score (the unrelated FAQ chunk of the same message scored -7.48) "not covered" stays.
QUOTE_FALLBACK_MIN_SCORE = 2.0


def quote_relevant_context(question: str, hits: list[SourceHit], chat: Callable[[ChatPrompt], str]) -> str:
    """The context sentences relevant to the question, quoted by the model, or "" when no hit
    scores at least QUOTE_FALLBACK_MIN_SCORE or the model finds nothing relevant."""
    relevant = [h for h in hits if (h.distance or 0.0) >= QUOTE_FALLBACK_MIN_SCORE]
    if not relevant:
        return ""
    reply = chat(build_relevant_quote_prompt(question, relevant)).strip()
    logger.info("NOT_ANSWERED, but %d chunk(s) scored >= %.1f - quote fallback reply: %r",
                len(relevant), QUOTE_FALLBACK_MIN_SCORE, reply)
    return "" if SUBQUESTION_NOT_ANSWERED in reply else reply


def generate_answers(sub_questions: list[SubQuestion], chat: Callable[[ChatPrompt], str],
                     attachment_text: str | None = None) -> None:
    """context_i -> answer_i, one model call per question part (see question_parts).
    No context -> no call at all. NOT_ANSWERED with a clearly relevant context -> one more
    call that quotes the relevant sentences (quote_relevant_context). attachment_text: a PDF
    the user attached, shown with every question part (see prompts.with_attachment)."""
    for sq in sub_questions:
        sq.part_answers = []
        if not sq.hits:
            sq.raw_answer = ""
            continue
        for part in question_parts(sq.text):
            reply = chat(build_subquestion_prompt(sq.text, sq.hits, part, attachment_text)).strip()
            if SUBQUESTION_NOT_ANSWERED in reply:
                reply = quote_relevant_context(part, sq.hits, chat)
            sq.part_answers.append((part, reply))
        sq.raw_answer = " ".join(r for _, r in sq.part_answers if r)
        logger.info("[multipart 3/5] Q%s raw answer: %r", sq.label, sq.raw_answer or SUBQUESTION_NOT_ANSWERED)


# --- stage 4: grounding validation -----------------------------------------------------------
NOT_COVERED_PART_TEXT = "The available sources don't cover this part of your question: "


def _dup_tokens(text: str) -> set[str]:
    # words of 4+ letters ("deadlines" ~ "deadline") and numbers ("24:00" -> 24, 00)
    return {t.lower().rstrip("s").rstrip("e") for t in re.findall(r"[A-Za-zÄÖÜäöüß]{4,}|\d+", text)}


def _repeats(sentence: str, earlier: list[str], threshold: float = 0.8) -> bool:
    """True if at least `threshold` of the sentence's words and numbers are already in one earlier sentence."""
    words = _dup_tokens(sentence)
    return bool(words) and any(len(words & _dup_tokens(e)) / len(words) >= threshold for e in earlier)


def validate_grounding(sub_questions: list[SubQuestion]) -> None:
    """Each part's answer is checked sentence by sentence against context_i (grounded_text).
    If some parts are answered and others are not, the answer says which part is not covered."""
    for sq in sub_questions:
        sq.dropped = []
        parts = sq.part_answers or ([(sq.text, sq.raw_answer)] if sq.raw_answer else [])
        answered, missing, kept_sentences = [], [], []
        for part, reply in parts:
            # line by line, so a quoted list keeps its items on their own lines (2026-10-13: the
            # proof-of-English exemptions came out as one line "... is met: - Native speaker ...
            # - Two years ...")
            grounded = grounded_lines(reply, sq.context, dropped=sq.dropped) if reply else ""
            # the parts of one item share a context, so the second answer often repeats the
            # first one in other words (observed: the exam deadlines twice) - keep it once
            lines = []
            for line in grounded.splitlines():
                marker = m.group(0) if (m := _LIST_MARKER.match(line)) else ""
                new = [x for x in _SENTENCE_BOUNDARY.split(line[len(marker):])
                       if x and not _repeats(x, kept_sentences)]
                kept_sentences += new
                if new:
                    lines.append(marker + " ".join(new))
            grounded = "\n".join(lines)
            (answered if grounded else missing).append(grounded or part)
        if answered and missing and len(parts) > 1:
            answered += [f'{NOT_COVERED_PART_TEXT}"{part}"' for part in missing]
        joiner = "\n" if any("\n" in a for a in answered) else " "
        sq.answer = joiner.join(answered) if answered else NOT_COVERED_TEXT
        logger.info("[multipart 4/5] Q%s: %s, %d sentence(s) dropped", sq.label,
                    f"grounded ({len(parts) - len(missing)}/{len(parts) or 1} part(s))" if answered else "NOT COVERED",
                    len(sq.dropped))


# --- stage 5: deterministic final assembly ---------------------------------------------------
MAX_SITUATION_FACTS = 1          # one fact, one link - General information stays short


def situation_facts(preface: str, hits: list[SourceHit], chat: Callable[[ChatPrompt], str]) -> list[tuple[str, str]]:
    """[(fact, source url)] from the sources about the situation in the preface (e.g. "the
    university does not issue late-arrival letters" for a student with a visa delay).
    Every fact goes through the same grounding check as the item answers."""
    if not preface or not hits:
        return []
    reply = chat(build_situation_facts_prompt(preface, hits)).strip()
    if not reply or reply.upper().startswith("NONE"):
        return []
    context = "\n".join(h.text for h in hits)
    facts: list[tuple[str, str]] = []
    for line in reply.splitlines():
        line = re.sub(r"^\s*(?:[-*\u2022]|\d{1,2}[.)])\s*", "", line).strip()
        if not line or line.upper() == "NONE":
            continue
        fact = grounded_text(line, context, max_sentences=1)
        if fact and fact not in (f for f, _ in facts):
            facts.append((fact, best_source_url(fact, hits)))
        if len(facts) == MAX_SITUATION_FACTS:
            break
    logger.info("[multipart 5/5] %d situation fact(s) for General information", len(facts))
    return facts


def assemble_answer(
    preface: str,
    sub_questions: list[SubQuestion],
    chat: Callable[[ChatPrompt], str],
    preface_hits: list[SourceHit] = (),
) -> str:
    """Fixed layout, built in code. The three small generated parts are validated too:
    titles (2-8 words, else the sub-question itself), General information (only what
    the user's own message says) and Next steps (only what the validated answers say).
    If NO item is covered, the reply is NOTHING_COVERED_TEXT alone (said once)."""
    if all(sq.answer == NOT_COVERED_TEXT for sq in sub_questions):
        # nothing answered at all: one message, no layout, no extra model calls
        for sq in sub_questions:
            sq.source_url = ""
            sq.source_urls = []
        logger.info("[multipart 5/5] no item covered - answering NOTHING_COVERED_TEXT once")
        return NOTHING_COVERED_TEXT
    labels = [sq.label for sq in sub_questions]
    titles = _parse_titles(chat(build_titles_prompt([(sq.label, sq.text) for sq in sub_questions])), labels)

    general = ""
    if preface:
        general = grounded_text(chat(build_general_info_prompt(preface)), preface, max_sentences=2)

    covered = "\n".join(sq.answer for sq in sub_questions if sq.answer != NOT_COVERED_TEXT)
    next_steps = ""
    if covered:
        reply = chat(build_next_steps_prompt(covered)).strip()
        if reply.upper() != "NONE":
            next_steps = grounded_text(reply, covered, max_sentences=2)

    general_lines = [general or GENERAL_INFO_FALLBACK]
    for fact, url in situation_facts(preface, list(preface_hits), chat):
        general_lines.append(f"- {fact}" + (f"\nSource: {url}" if url else ""))
    parts = ["General information\n" + "\n".join(general_lines)]
    current_heading = None
    for sq in sub_questions:
        if sq.heading and sq.heading != current_heading:
            current_heading = sq.heading
            parts.append(regarding_heading(sq.heading))
        title = titles.get(sq.label) or _fallback_title(sq.text)
        # each item cites the pages ITS answer came from (not one link for the whole reply)
        sq.source_urls = source_urls(sq.answer, sq.hits) if sq.answer != NOT_COVERED_TEXT else []
        sq.source_url = sq.source_urls[0] if sq.source_urls else ""
        source_lines = "".join(f"\nSource: {url}" for url in sq.source_urls)
        parts.append(f"{sq.label}. {title}\n{sq.answer}{source_lines}")
    parts.append("Next steps\n" + (next_steps or NEXT_STEPS_FALLBACK))
    logger.info("[multipart 5/5] assembled %d item(s), %d not covered", len(sub_questions),
                sum(1 for sq in sub_questions if sq.answer == NOT_COVERED_TEXT))
    return "\n\n".join(parts)


# --- the whole flow -------------------------------------------------------------------------
def answer_multipart(
    preface: str,
    sub_questions: list[SubQuestion],
    chat: Callable[[ChatPrompt], str],
    preface_hits: list[SourceHit] = (),
    attachment_text: str | None = None,
) -> str:
    """Stages 3-5 for sub-questions whose contexts are already retrieved. preface_hits:
    chunks retrieved for the situation described before the questions. attachment_text: a
    PDF the user attached (see generate_answers)."""
    generate_answers(sub_questions, chat, attachment_text)
    validate_grounding(sub_questions)
    return assemble_answer(preface, sub_questions, chat, preface_hits)


def run_multipart_pipeline(
    question: str,
    retrieve_fn: Callable[[str, int], list[SourceHit]],
    chat: Callable[[ChatPrompt], str],
    k: int,
    max_sub_questions: int,
    fallback_hits: list[SourceHit] = (),
) -> tuple[str, list[SubQuestion]] | None:
    """All five stages. Returns None when the message is not multi-part (fewer than two
    sub-questions), so the caller uses the normal single-question path."""
    preface, sub_questions = decompose_question(question)
    if not is_multipart(sub_questions):
        return None
    logger.info("[multipart 1/5] %d sub-question(s): %s", len(sub_questions),
                [f"{sq.label}: {sq.text}" for sq in sub_questions])
    retrieve_contexts(sub_questions, retrieve_fn, k, max_sub_questions, fallback_hits)
    return answer_multipart(preface, sub_questions, chat), sub_questions

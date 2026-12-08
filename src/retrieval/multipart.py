import logging
import math
import re
from dataclasses import dataclass, field
from typing import Callable

from src.api.schemas import SourceHit
from src.retrieval.rewrite import with_study_plan_terms
from src.prompts.prompts import (
    SUBQUESTION_NOT_ANSWERED,
    ChatPrompt,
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
                   "vs.", "etc.", "approx.", "cf.", "incl.", "M.Sc.", "B.Sc.", "M.A.", "B.A.", "z.B.",
                   "phil.", "rer.", "nat.", "habil.", "Dipl.")   # "Dr. phil. Simon Werner"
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

# A sentence that sends the user somewhere: "please visit the website for applicants who completed
# their Bachelor in India" (2026-12-01). The URL is cut from the answer text (links are shown as
# chips), and that page was not a retrieved source, so the user got no link at all.
_POINTS_TO_A_LINK = re.compile(
    r"\b(?:website|web ?page|page|link|visit|check out|take a look|see|consult|checklist|portal|form)\b",
    re.IGNORECASE)
_ANCHOR_CHARS_BEFORE, _ANCHOR_CHARS_AFTER = 120, 60
_MIN_ANCHOR_OVERLAP = 3


def referenced_links(answer: str, hits: list[SourceHit]) -> list[str]:
    """Links written in the sources that an answer sentence points to: the words around the link
    in the source (its anchor) stand in that sentence - at least 3 of them and half of the anchor."""
    anchors: list[tuple[str, set[str]]] = []
    for hit in hits:
        text = hit.text or ""
        for m in _URL_IN_TEXT.finditer(text):
            url = m.group(0).rstrip(".,;:)")
            before = text[max(0, m.start() - _ANCHOR_CHARS_BEFORE):m.start()].split("\n")[-1]
            after = text[m.end():m.end() + _ANCHOR_CHARS_AFTER].split("\n")[0]
            words = set(content_words(before)[-8:] + content_words(after)[:5])
            if url.startswith("http") and words:
                anchors.append((url, words))
    links: list[str] = []
    for sentence in answer_sentences(answer):
        if not _POINTS_TO_A_LINK.search(sentence) or _URL_IN_TEXT.search(sentence):
            continue
        said = set(content_words(sentence))
        best, best_overlap = "", 0
        for url, words in anchors:
            overlap = len(words & said)
            if overlap >= _MIN_ANCHOR_OVERLAP and overlap * 2 >= len(words) and overlap > best_overlap:
                best, best_overlap = url, overlap
        if best and best not in links:
            links.append(best)
    return links


def answer_sentences(answer: str) -> list[str]:
    """The sentences of an answer, line by line, without list markers."""
    sentences: list[str] = []
    for line in answer.splitlines():
        line = _LIST_MARKER.sub("", line).strip()
        sentences.extend(s.strip() for s in _SENTENCE_BOUNDARY.split(line) if s.strip())
    return sentences


def source_urls(answer: str, hits: list[SourceHit]) -> list[str]:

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


_MONTHS = ("january", "february", "march", "april", "june", "july", "august", "september", "october",
           "november", "december")


def _fact_in(fact: str, low_support: str) -> bool:
    fact = fact.lower()
    if fact in low_support:
        return True
    # a month written out in the answer, abbreviated in the source: "July" for "May 1st - Jul 15th"
    # (2026-11-23 the correct application deadline was dropped for it); "Sept" counts too
    if fact in _MONTHS:
        return bool(re.search(rf"\b{fact[:3]}(?:t)?(?:\.|\b)", low_support))
    # an ordinal written out, the source numbering the semester: "third semester" for the study
    # plan's "3. Semester (Wi)" (h18, 2026-11-30). Only next to "semester", not any "3" anywhere.
    if fact in _ORDINALS:
        n = _ORDINALS.index(fact) + 1
        return bool(re.search(rf"(?<!\d){n}(?:\.|st|nd|rd|th)?\s*(?:semester|sem\b)|\bsem(?:ester)?\.?:?\s*{n}(?!\d)",
                              low_support))
    return False


_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth")


def unsupported_facts(sentence: str, support: str) -> list[str]:
    low = support.lower()
    facts = (f.rstrip(".,/:-") for f in _FACT_TOKEN.findall(sentence))
    return [f for f in facts if f and not _fact_in(f, low)]


# (d) a sentence that starts with "Yes" / "No" when the context never answers with "Yes" / "No".
# Observed 2026-10-12: "No, it would not be helpful to contact the lecturers directly." and
# "Yes, additional Computer Science electives can be counted ..." - the context only names whom
# to contact / which modules count; the yes/no verdict was the model's own (every word of the
# sentence is in the context's question line, so rule b could not catch it).
# A verdict whose statement the context itself makes is kept, though: 2026-11-24 "Yes, TOEFL is
# accepted as proof of English language proficiency." was dropped (the page only lists the
# accepted tests) and the answer became "not covered". The rest of the sentence must be stated in
# the context's own text, not in its question lines ("Q: ..."), where the false verdicts above
# took their words from.
_YES_NO_START = re.compile(r"^(Yes|No)\b")
_MIN_YES_CLAIM_WORDS = 3
_QUESTION_LINE = re.compile(r"^\s*Q:")


def _yes_claim_in_one_line(sentence: str, support: str) -> bool:
    # "Yes, <claim>." is kept when every content word of the claim stands together in one line of
    # the context, e.g. "Yes, Natural Language Processing is taught in English." against the heading
    # "English taught Master's courses - Natural Language Processing" (dropped 2026-11-30). Words
    # scattered over the context (the 2026-10-12 cases) still drop it; "No" stays strict, because a
    # denial the context never states is easy to invent.
    # Only statements count: a question line ("Q: ..." of an FAQ, an augmented chunk's question
    # "Can I work part-time while studying?") holds the claim's words without asserting it.
    claim_text = _THIS_UNIVERSITY.sub("", _YES_NO_START.sub("", sentence))
    claim = set(content_words(claim_text))
    if len(claim) < _MIN_YES_CLAIM_WORDS:
        return False
    # content words have 4+ letters, so a test's acronym would not count: "Yes, TOEFL ITP is accepted"
    # passed on the TOEFL line, which never says ITP (2026-11-30). Acronyms must stand there too.
    acronyms = {a.lower() for a in _ACRONYM.findall(claim_text)}
    claim_negated = bool(_NEGATION.search(claim_text))
    return any(claim <= set(content_words(statement))
               and acronyms <= {a.lower() for a in _ACRONYM.findall(statement)}
               for statement in _statements(support, claim_negated))


_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9]{1,4}\b")
# "Yes, IELTS is accepted as proof ... for the University of Trier." - the chatbot is only about
# Trier University, so naming it adds no claim (the source line never repeats it)
_THIS_UNIVERSITY = re.compile(r"\s*\b(?:at|for|of|by|in)\s+(?:the\s+)?(?:University of Trier|Trier University)\b",
                              re.IGNORECASE)


_NEGATION = re.compile(r"\b(?:not|no|never|n't|cannot|except|excluding|excluded|neither|nor)\b|n't\b",
                       re.IGNORECASE)


def _statements(support: str, claim_negated: bool) -> list[str]:
    # every statement line, and every list item read together with its lead-in: "Yes, TOEFL is
    # accepted as proof of English language proficiency." stands in no single line, but in
    # "The following tests are accepted as proof of English proficiency ...:" + "- TOEFL (Code 9208):
    # at least 80 points ..." (2026-11-30). A lead-in with a negation the claim lacks ("The following
    # are not accepted:") does not carry over.
    statements = []
    lead_in, parent = "", ""     # the list's lead-in; the item a nested ("  - ...") list hangs from
    for line in support.splitlines():
        if _QUESTION_LINE.match(line) or line.rstrip().endswith("?"):
            lead_in = parent = ""
            continue
        statements.append(line)
        if not _LIST_MARKER.match(line):
            lead_in, parent = (line if line.rstrip().endswith(":") else ""), ""
            continue
        nested = line[:1].isspace()
        context = f"{lead_in} {parent}" if nested else lead_in
        if context.strip() and (claim_negated or not _NEGATION.search(context)):
            statements.append(f"{context.strip()} {line.strip()}")
        if not nested:
            parent = line.strip() if line.rstrip().endswith(":") else ""
    return statements


# "Yes, it is possible to complete the degree in English." against the programme page's
# "Language of instruction: English" (2026-12-07): the claim says only that the whole programme is
# done in that language, which that line states, but "possible" / "complete" stand in no line.
# Only such claims: any other content word ("thesis", "exams", "courses") or a negation still needs
# the one-line rule above.
_IN_LANGUAGE = re.compile(r"\bin\s+(English|German)\b", re.IGNORECASE)
_WHOLE_PROGRAMME_WORDS = set(content_words(
    "possible possibility complete completing completed study studying studied take taking finish "
    "finishing entire entirely whole fully completely only degree degrees programme programmes program "
    "programs master masters taught teach offered available natural language processing"))


def _language_of_instruction_claim(claim_text: str, support: str) -> bool:
    m = _IN_LANGUAGE.search(claim_text)
    if not m or _NEGATION.search(claim_text):
        return False
    language = m.group(1).lower()
    rest = _IN_LANGUAGE.sub(" ", claim_text)
    if _ACRONYM.findall(rest.replace("NLP", "")) or not set(content_words(rest)) <= _WHOLE_PROGRAMME_WORDS:
        return False
    # about this programme, not another one on the same page ("English taught Master's courses -
    # International Economics ..."): the heading line names it, or the fact box's page title just before
    for line in support.splitlines():
        if re.search(rf"\b{language}[\s-]taught\b", line, re.IGNORECASE) and _NAMES_PROGRAMME.search(line):
            return True
    return any(_NAMES_PROGRAMME.search(support[max(0, f.start() - 600):f.start()])
               for f in re.finditer(rf"language\s+of\s+instruction\s*:?\s*{language}\b", support, re.IGNORECASE))


def unsupported_yes_no(sentence: str, support: str) -> bool:
    m = _YES_NO_START.match(sentence)
    if not m or re.search(rf"\b{m.group(1)}[.,!]", support):
        return False
    if m.group(1) == "Yes" and _language_of_instruction_claim(
            _THIS_UNIVERSITY.sub("", _YES_NO_START.sub("", sentence)), support):
        return False
    return not (m.group(1) == "Yes" and _yes_claim_in_one_line(sentence, support))


# (e) advice ("you should include any relevant coursework ...", "consider taking courses or obtaining
# certifications") needs far more support than a fact: its few context words ("application",
# "computer science") pass MIN_SUPPORT although the context never gives that advice (load test id 2,
# 2026-11-30). Advice the context gives ("you should consult the checklist") is mostly copied
# and scores 0.9-1.0.
ADVICE_MIN_SUPPORT = 0.8
_ADVICE = re.compile(
    r"\b(?:you should|you may want to|you might want to|you could|we recommend|i recommend"
    r"|it is (?:advisable|recommended)|consider (?:taking|obtaining|applying|gaining|improving)"
    r"|make sure|ensure that)\b",
    re.IGNORECASE,
)
# (f) a verdict on the user's own eligibility ("Given your background in Chinese Literature, you are
# not eligible to apply"): the sources list requirements, they never judge one applicant - the
# programme page says the examination board decides on eligibility.
_PERSONAL_VERDICT = re.compile(
    r"\byou (?:are|would be|will be|may be|might be) (?:not |also )?(?:eligible|ineligible|qualified)"
    r"|\byou (?:do not|don't|would not|wouldn't|will not|won't)? ?(?:qualify|meet the (?:admission |entry )?requirements)\b",
    re.IGNORECASE,
)


_CONDITION_BEFORE = re.compile(r"\b(?:if|whether|once|unless|as long as|provided)\b[^,.;]*$", re.IGNORECASE)


def personal_verdict(sentence: str) -> bool:
    # "If you meet the requirements, you can apply" is a condition, not a verdict
    return any(not _CONDITION_BEFORE.search(sentence[:m.start()]) for m in _PERSONAL_VERDICT.finditer(sentence))


_NOT_AMONG = re.compile(r"\bdo(?:es)? not (?:include|list|mention) (?:the |a |an )?(.+?) among the\b", re.IGNORECASE)


def listed_item_line(sentence: str, support: str) -> str:
    """For 'The available sources do not include TOEFL among the accepted tests.' while the context
    lists '- TOEFL (Code 9208): ...' (2026-11-30, "toefl ok?"): that list line - the item IS among
    them. "" otherwise."""
    m = _NOT_AMONG.search(sentence)
    if not m:
        return ""
    item = m.group(1)
    words, acronyms = set(content_words(item)), {a.lower() for a in _ACRONYM.findall(item)}
    if not words and not acronyms:
        return ""
    for line in support.splitlines():
        if _LIST_MARKER.match(line):
            head = re.split(r"[:(]", line, maxsplit=1)[0]      # the item's name, not its details
            if words <= set(content_words(head)) and acronyms <= {a.lower() for a in _ACRONYM.findall(head)}:
                return _LIST_MARKER.sub("", line).strip()
    return ""


def false_not_among(sentence: str, support: str) -> bool:
    return bool(listed_item_line(sentence, support))


def corrected_not_among(sentence: str, support: str) -> str:
    """The false 'not among' sentence turned around, with the source's own list line:
    'TOEFL is listed among the accepted tests: TOEFL (Code 9208): at least 80 points ...'"""
    line = listed_item_line(sentence, support)
    m = _NOT_AMONG.search(sentence)
    if not line or not m:
        return ""
    among = sentence[m.end():].strip().rstrip(".")
    return f"{m.group(1)} is listed among the {among}: {line.rstrip('.')}."


# --- list items for other applicant groups ---------------------------------------------------------
# The ETM checklist has items for some applicants only: "APS Certificate for applicants from China,
# Vietnam and India", "Applicants from Pakistan: ... HEC stamp", "Applicants to Master of Data Science
# and Applied Statistics: Motivation letter". A student from India asking about NLP got all of them
# (2026-12-01).
_FOR_APPLICANTS_FROM = re.compile(r"\bapplicants?\s+from\s+([^:.;(]+)", re.IGNORECASE)
_FOR_APPLICANTS_TO = re.compile(r"\bapplicants?\s+(?:to|for)\s+(?:the\s+)?((?:master|m\.?\s?sc|m\.?\s?a\b)[^:.;(]*)",
                                re.IGNORECASE)
_USER_FROM = re.compile(r"\bfrom\s+([A-Za-z]{3,})", re.IGNORECASE)
_NATIONALITY = re.compile(r"\b(?:i\s+am|i'm|im)\s+(?:an?\s+)?([A-Za-z]{4,})\b", re.IGNORECASE)
_NOT_A_PLACE = {"the", "a", "an", "my", "our", "university", "college", "school", "home", "abroad", "germany",
                "student", "applicant", "international", "here", "there", "bachelor", "master"}
_PROGRAMME_NLP = re.compile(r"natural language processing|\bnlp\b", re.IGNORECASE)


def _place_keys(words: list[str]) -> set[str]:
    # "India" / "Indian", "China" / "Chinese", "Pakistan" / "Pakistani": the first 4 letters
    return {w.lower()[:4] for w in words if w.lower() not in _NOT_A_PLACE}


def _user_places(question: str) -> set[str]:
    return _place_keys(_USER_FROM.findall(question) + _NATIONALITY.findall(question))


def without_other_groups(answer: str, question: str) -> str:
    """List items addressed to applicants from other countries (only when the user said where they
    are from) or to another programme go; one-space nested items get the usual two spaces."""
    places = _user_places(question)
    question_words = set(content_words(question))
    lines = []
    for line in answer.splitlines():
        if _LIST_MARKER.match(line):
            line = re.sub(r"^( +)(?=[-*•] )", lambda m: " " * (len(m.group(1)) + len(m.group(1)) % 2), line)
            frm = _FOR_APPLICANTS_FROM.search(line)
            if frm and places:
                item_places = _place_keys(re.findall(r"\b[A-Z][a-z]{2,}\b", frm.group(1)))
                if item_places and not item_places & places:
                    logger.info("Dropping list item for applicants from elsewhere: %r", line.strip())
                    continue
            to = _FOR_APPLICANTS_TO.search(line)
            if to and not _PROGRAMME_NLP.search(to.group(1)) \
                    and not set(content_words(to.group(1))) - {"master"} <= question_words:
                logger.info("Dropping list item for applicants to another programme: %r", line.strip())
                continue
        lines.append(line)
    return "\n".join(lines)


def _source_lists(text: str) -> list[tuple[str, list[str]]]:
    """(lead-in, item lines) of every list in a source text: a line ending with ':' followed by
    list lines (nested items included, as they are)."""
    lists, lead_in, items = [], "", []
    for line in text.splitlines():
        if _LIST_MARKER.match(line) and lead_in:
            items.append(line.rstrip())
            continue
        if lead_in and items:
            lists.append((lead_in, items))
        lead_in, items = (line.strip() if line.rstrip().endswith(":") and not _LIST_MARKER.match(line) else ""), []
    if lead_in and items:
        lists.append((lead_in, items))
    return lists


def with_accepted_list(answer: str, source_texts: list[str]) -> str:
    """'The available sources do not include Duolingo among the accepted tests.' and nothing else
    (2026-11-30: the model ignored the prompt's "then name every accepted item"): the accepted
    items are added, copied from the source list whose lead-in matches 'accepted tests' best."""
    m = _NOT_AMONG.search(answer)
    if not m or any(_LIST_MARKER.match(line) for line in answer.splitlines()):
        return answer
    # word prefixes: _stem gives "degre" for "degrees" but "degree" for "degree"
    def prefixes(text: str) -> set[str]:
        return {w[:5] for w in content_words(text)}
    wanted = prefixes(answer[m.end():].split(".")[0]) - {"accep"}
    # one list can be split over chunks of a page, each repeating the lead-in (the English page: TOEFL
    # in one chunk, IELTS / UNIcert / CAE in the next) - same lead-in, items merged
    merged: dict[str, list[str]] = {}
    for text in source_texts:
        for lead_in, items in _source_lists(text):
            known = merged.setdefault(lead_in, [])
            known.extend(item for item in items if item not in known)
    best, best_overlap = None, 0
    for lead_in, items in merged.items():
        overlap = len(wanted & prefixes(lead_in))
        if overlap > best_overlap:
            best, best_overlap = (lead_in, items), overlap
    if best is None:
        return answer
    lead_in, items = best
    # the lead-in's last sentence introduces the list ("The following tests are accepted as ...:")
    intro = _SENTENCE_BOUNDARY.split(lead_in)
    intro = " ".join(s for s in intro if _ACCEPT_WORD.search(s) or s is intro[-1])
    return answer.rstrip() + "\n\n" + intro + "\n" + "\n".join(items)


_ACCEPT_WORD = re.compile(r"\baccept", re.IGNORECASE)


def required_support(sentence: str) -> float:
    return ADVICE_MIN_SUPPORT if _ADVICE.search(sentence) else MIN_SUPPORT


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
        correction = corrected_not_among(sentence, support)
        if correction:
            # not added to `dropped`: the sentence is replaced, not removed (grounded_lines reads a
            # dropped last sentence as a dropped list lead-in)
            logger.info("Turning a false 'not among' around, the item is listed: %r -> %r", sentence, correction)
            sentence = correction
        verdict = personal_verdict(sentence)
        if facts or ratio < required_support(sentence) or yes_no or verdict:
            logger.info("Dropping ungrounded sentence (facts not in context: %s, support %.2f%s%s): %r",
                        facts, ratio, ", yes/no not in context" if yes_no else "",
                        ", verdict on the user's eligibility" if verdict else "", sentence)
            dropped.append(sentence)
            continue
        kept.append(sentence)
        if len(kept) == max_sentences:
            break
    return " ".join(kept)


_LIST_MARKER = re.compile(r"^\s*(?:[-*\u2022]|\d{1,2}[.)])\s+")


def _restates_question(sentence: str, support: str, question: str) -> bool:
    # a list lead-in such as "The modules part of the program include:" mostly repeats the
    # question, so its words are not in the context and it fails the support check, and with it
    # the whole (grounded) list below it (2026-11-16: "Which modules are part of the program?"
    # lost all 8 module items). It is kept if it introduces a list (ends with ":"), has no number
    # at all, states no fact or yes/no that the context lacks, and its words come from the
    # context plus the question.
    return (sentence.rstrip().endswith(":")
            and not any(ch.isdigit() for ch in sentence)
            and not unsupported_facts(sentence, support)
            and not unsupported_yes_no(sentence, support)
            and support_ratio(sentence, f"{support}\n{question}") >= MIN_SUPPORT)


def grounded_lines(text: str, support: str, dropped: list[str] | None = None, question: str = "") -> str:

    dropped = dropped if dropped is not None else []
    out = []
    lead_in_dropped = False
    advice_lead_in = False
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
        item = line[len(marker):]
        if marker and advice_lead_in and support_ratio(item, support) < ADVICE_MIN_SUPPORT \
                and not _verified_details(item, support):
            # items of advice ("You should include the following in your application:") are advice
            # too: "- Your Bachelor's degree in Chinese Literature" repeats the user's own details
            # (load test id 2); steps copied from the context ("you should follow these steps:") pass
            logger.info("Dropping advice list item without strong support: %r", line.strip())
            dropped.append(item.strip())
            continue
        if marker and _verified_details(item, support) and len(content_words(_EMAIL_OR_URL.sub("", item))) <= 3:
            # "- Phone: +49 651 201-2265": a short label and details that are all in the context
            out.append(line.rstrip())
            continue
        line_dropped: list[str] = []
        kept = grounded_text(item, support, max_sentences=50, dropped=line_dropped)
        if (not marker and question and line_dropped
                and " ".join(line.split()).endswith(line_dropped[-1])
                and _restates_question(line_dropped[-1], support, question)):
            lead_in = line_dropped.pop()
            logger.info("Keeping list lead-in that restates the question: %r", lead_in)
            kept = f"{kept} {lead_in}".strip()
        dropped.extend(line_dropped)
        if not marker:
            # the line's LAST sentence is the one that introduces a list below it
            lead_in_dropped = bool(line_dropped) and " ".join(line.split()).endswith(line_dropped[-1])
            advice_lead_in = bool(kept) and kept.rstrip().endswith(":") and bool(_ADVICE.search(
                _SENTENCE_BOUNDARY.split(kept)[-1]))
        if kept:
            out.append(marker + kept)
    return "\n".join(_without_empty_lead_ins(out)).strip()


_EMAIL_OR_URL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+|https?://\S+")
_ONLY_URL = re.compile(r"<?https?://\S+?>?[.,;]?")


def _verified_details(item: str, support: str) -> bool:
    # "- Phone: +49 651 201-2265" / "- Email: werners@uni-trier.de" under "you can contact him via the
    # following:" - the label words are not in the context ("Tel.", "E-Mail"), the details are
    # (2026-11-30, chat follow-up "how can I contact him?")
    details = [d.rstrip(".,;)") for d in _EMAIL_OR_URL.findall(item)] + _FACT_TOKEN.findall(item)
    low = support.lower()
    return bool(details) and not unsupported_facts(item, support) and all(
        d.lower() in low for d in _EMAIL_OR_URL.findall(item) for d in [d.rstrip(".,;)")])


def _without_empty_lead_ins(lines: list[str]) -> list[str]:
    # a lead-in ("... the following:") whose list items were all dropped introduces nothing; its
    # last sentence goes, the rest of its line stays
    out = []
    for i, line in enumerate(lines):
        following = next((x for x in lines[i + 1:] if x.strip()), "")
        # a line that is only a link is what the lead-in introduces ("... at the following link:" + URL,
        # 2026-12-08: the module handbook answer lost both and came back empty)
        if line.rstrip().endswith(":") and not _LIST_MARKER.match(line) and not _LIST_MARKER.match(following) \
                and not _ONLY_URL.fullmatch(following.strip()):
            line = " ".join(_SENTENCE_BOUNDARY.split(line)[:-1]).strip()
            if not line:
                continue
        out.append(line)
    return out


# --- assembling the multi-part answer ------------------------------------------------------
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
    names = [n.lower() for n in name_bigrams(question)]
    if not names:
        return hits
    # curated manual-QA entries are written for exactly such questions and often do not
    # repeat the module name (entry 24 answers the Machine Learning for NLU attendance
    # question generally) - they are always kept
    focused = [h for h in hits
               if any(n in h.text.lower() for n in names) or (h.source or "").startswith("manual-qa:")]
    return focused or hits


# "Is it possible to complete the degree in English?" as one item of an email that names the
# programme elsewhere ("your Masters of NLP"): searched alone, "the degree" matched the remote-study
# Q&A, an English-Literature student's entry and the IEEP section, and the item came back "No"
# (2026-12-07). The search for such an item names the programme; the question shown to the model
# and to the user is unchanged. Not "the master's thesis" / "the degree certificate".
PROGRAMME_NAME = "Natural Language Processing"
_NAMES_PROGRAMME = re.compile(r"natural\s+language\s+processing|\bnlp\b", re.IGNORECASE)
_VAGUE_PROGRAMME = re.compile(
    r"\b(?P<det>the|this|your)\s+(?P<noun>degree|programme|program|master(?:'s|’s|s)?)(?![\w'’])"
    # the programme itself ("the degree in English", "the programme?"), not a word describing the next
    # noun ("the programme structure" kept its study-plan answer, "the master's thesis", "the degree certificate")
    r"(?=\s*[?.!,;]|\s*$|\s+(?:in|at|on|for|with|by|to|as|and|or|be|is|are|was|require|requires|take|takes"
    r"|last|lasts|have|has|cost|costs|start|starts|offered|taught|completely|entirely|fully|online|remotely|part-time)\b)",
    re.IGNORECASE)


# "proof of English proficiency for the programme" (load test id 82), "taught through the program"
# (id 58): the item asks about something else, and with the name added the programme page outranked
# the page that answers it. Only the programme asked about itself counts ("complete the degree").
_PREPOSITION_BEFORE = re.compile(
    r"\b(?:for|to|in|into|of|through|within|about|from|at|on|with|during|throughout|after|before)\s*$",
    re.IGNORECASE)


def search_text(sub_question: str, message: str) -> str:
    """The sub-question with the programme named, if it asks about "the degree" / "the programme"
    itself and the whole message names the programme; otherwise the sub-question unchanged."""
    if not _NAMES_PROGRAMME.search(message) or _NAMES_PROGRAMME.search(sub_question):
        return sub_question
    for m in _VAGUE_PROGRAMME.finditer(sub_question):
        if not _PREPOSITION_BEFORE.search(sub_question[:m.start()]):
            return f"{sub_question[:m.start()]}{m['det']} {PROGRAMME_NAME} {m['noun']}{sub_question[m.end():]}"
    return sub_question


def retrieve_contexts(
    sub_questions: list[SubQuestion],
    retrieve_fn: Callable[[str, int], list[SourceHit]],
    k: int,
    max_sub_questions: int,
    fallback_hits: list[SourceHit] = (),
    message: str = "",
) -> None:
    """Q_i -> retrieval -> context_i. Sub-questions beyond max_sub_questions share
    fallback_hits (the whole-question retrieval) instead of getting their own pass.
    message: the whole message, to name the programme in a vague item's search (search_text)."""
    for i, sq in enumerate(sub_questions):
        # the study-plan rewrite (src/retrieval/rewrite.py) is search-only, so it is applied here too:
        # the whole question's search text does not reach the sub-questions
        query = with_study_plan_terms(search_text(sq.text, message))
        if query != sq.text:
            logger.info("[multipart 2/5] Q%s searched as %r", sq.label, query)
        hits = list(retrieve_fn(query, k)) if i < max_sub_questions else list(fallback_hits)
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


# "No. The available sources do not mention the possibility of completing the degree in English."
# (2026-12-07): the "No" rests only on the sources being silent, which is "not covered", not a no.
_ABSENCE_NO = re.compile(
    r"^\s*No\s*[.,!]\s+(?=(?:the\s+)?(?:available\s+|provided\s+|given\s+)?"
    r"(?:sources?|context|information|documents?)\s+(?:do|does)(?:\s+not|n't)\s+"
    r"(?:mention|state|say|specify|cover|contain|provide|include|indicate|address)\b)",
    re.IGNORECASE)


def without_absence_no(reply: str) -> str:
    """A reply that says "No." only because the sources do not mention the thing: the leading
    "No." is removed, and a reply that is nothing but that one absence sentence becomes
    SUBQUESTION_NOT_ANSWERED. Any other reply is returned unchanged."""
    m = _ABSENCE_NO.match(reply)
    if not m:
        return reply
    rest = reply[m.end():].strip()
    logger.info("'No.' resting only on the sources' silence removed: %r", reply[:160])
    return SUBQUESTION_NOT_ANSWERED if len(re.findall(r"[.!?](?:\s|$)", rest)) <= 1 else rest


# "The available sources do not include Natural Language Processing among the specific study
# programmes. However, the accepted tests ... are: ..." (2026-12-08, "what are the english requirements
# for nlp"): the proof-of-English page speaks of "all applicants to ETMs" and never names the
# programme, so the model denied it before answering. Every source of this chatbot is about this
# programme; the opening denial is removed when an answer follows it. Alone, it stays.
_PROGRAMME_NOT_AMONG = re.compile(
    r"^\s*(?:the\s+)?(?:available\s+|provided\s+|given\s+)?(?:sources?|context|information|documents?)\s+"
    r"(?:do|does)(?:\s+not|n't)\s+(?:include|list|mention|name)\s+(?:the\s+)?(?:M\.?\s?Sc\.?\s+)?"
    r"(?:natural\s+language\s+processing|NLP)\b[^.!?\n]*\bamong\b[^.!?\n]*[.!]\s+(?:however,?\s+)?",
    re.IGNORECASE)


def without_programme_not_among(reply: str) -> str:
    m = _PROGRAMME_NOT_AMONG.match(reply)
    rest = reply[m.end():].strip() if m else ""
    if not rest:
        return reply
    logger.info("Opening denial that the programme is among the source's programmes removed: %r", reply[:160])
    return rest[0].upper() + rest[1:]


def generate_answers(sub_questions: list[SubQuestion], chat: Callable[[ChatPrompt], str]) -> None:

    for sq in sub_questions:
        sq.part_answers = []
        if not sq.hits:
            sq.raw_answer = ""
            continue
        for part in question_parts(sq.text):
            reply = without_programme_not_among(without_absence_no(chat(build_subquestion_prompt(sq.text, sq.hits, part)).strip()))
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
            grounded = grounded_lines(reply, sq.context, dropped=sq.dropped, question=part) if reply else ""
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

    if all(sq.answer == NOT_COVERED_TEXT for sq in sub_questions):
        # nothing answered at all: one message, no layout, no extra model calls
        for sq in sub_questions:
            sq.source_url = ""
            sq.source_urls = []
        logger.info("[multipart 5/5] no item covered - answering NOTHING_COVERED_TEXT once")
        return NOTHING_COVERED_TEXT
    labels = [sq.label for sq in sub_questions]
    titles = _parse_titles(chat(build_titles_prompt([(sq.label, sq.text) for sq in sub_questions])), labels)

    covered = "\n".join(sq.answer for sq in sub_questions if sq.answer != NOT_COVERED_TEXT)
    next_steps = ""
    if covered:
        reply = chat(build_next_steps_prompt(covered)).strip()
        if reply.upper() != "NONE":
            next_steps = grounded_text(reply, covered, max_sentences=2)

    parts = []
    facts = situation_facts(preface, list(preface_hits), chat)
    if facts:
        parts.append("General information\n" + "\n".join(
            fact + (f"\nSource: {url}" if url else "") for fact, url in facts))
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
) -> str:
    """Stages 3-5 for sub-questions whose contexts are already retrieved. preface_hits:
    chunks retrieved for the situation described before the questions."""
    generate_answers(sub_questions, chat)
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
    retrieve_contexts(sub_questions, retrieve_fn, k, max_sub_questions, fallback_hits, message=question)
    return answer_multipart(preface, sub_questions, chat), sub_questions

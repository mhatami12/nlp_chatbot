#!/usr/bin/env python3
"""Augments the student-email corpus into single-question Q&A pairs with paraphrases.

Pipeline (the staff answers are never rewritten, only the questions are):

1. Load the workbook (columns Subject, Email, Response) and drop rows without an email or reply.
2. Redact personal data with rules: greetings and signatures, "my name is ...", titled names
   (Dr./Prof./Mr./Ms.), non-university email addresses, phone numbers and long ID numbers.
3. Hold out a test set of whole emails BEFORE augmenting, so no paraphrase of a test question
   ends up in the training data (seeded, reproducible).
4. Decompose: the language model splits every training email into single, generic questions,
   each paired with the sentences of the staff reply that answer it. An answer is kept only if
   it is copied verbatim from the reply (checked here); otherwise the item is dropped.
5. Paraphrase: the model writes several variants of every question (formal email, short chat
   message, typos, German, different vocabulary, other personas).
5b. Chat questions (--chat-variants): the model also writes very short messages the way people
   really type into a chatbot: keywords only, abbreviations (msc, ws, sem, cp), typos, broken
   grammar, synonyms, wrong terms ("registration" for "application"), missing context, German and
   German-English. Code adds --auto-typos extra copies of some of them with realistic slips
   (swapped, dropped, doubled or neighbouring letters, lowercase, no punctuation). Styles "chat_*".
6. Filter: length limits, exact and near-duplicate removal and, with --check-similarity, a bge-m3
   cosine-similarity check against the original question (catches variants that drifted); chat
   questions have at most 12 words and a lower threshold (--min-chat-similarity), since typos and
   keywords sit further from the full question.

Time-sensitive answers: an answer that names a specific date (a day, a month, a year, a semester
with its year) goes out of date, so it is the one exception to "answers are never rewritten". It
is detected by rules (not by the model, whose flag was unreliable). The re-registration periods
(winter semester 15 June - 15 September, summer semester 15 January - 15 March) are the same every
year, so they are not "dated": an answer naming them or about re-registration is kept verbatim and
gets the re-registration page as its link (RE_REGISTRATION_URL). Other dated answers: undated sentences are kept
verbatim; each dated sentence goes to the model alone, which may only delete the date ("in February
2027" -> "in February"). The edit is kept only if no date is left and it adds no word beyond a few
fillers ("the", "semester"); otherwise the sentence is dropped. Then a link where the current dates
are published is appended. The link is picked by the script, never written by the model: a
university URL from the reply itself, else one chosen by the model from data_sources.yaml and the
university URLs of all replies, else the default contact page. The original answer stays in
original_answer.

Language-model calls go to the vLLM server from .env (CHATBOT_LLM_API_BASE/_KEY/_MODEL), the same
server the app uses. Replies are cached in .cache/augment_email_qa/, so an interrupted run resumes
and a re-run with the same input costs nothing.

Outputs (default eval_data/augmented/; the data contains student emails, never commit it):
    train_qa.yaml        decomposed questions + paraphrases, in the {id, category, question, answer}
                         format of scripts/ingest_manual_qa.py, with extra fields (source_email,
                         variant_of, style, time_sensitive, date_link, original_answer, augmented)
    test_emails.yaml     held-out emails with their reference replies (redacted); a dated reply
                         also gets answer_generalized and date_link
    test_questions.csv   the held-out emails as id,query for loadtest/run_questions.py
    report.json          counts of every step

Usage:
    python scripts/augment_email_qa.py --dry-run          # redaction + split + counts, no model calls
    python scripts/augment_email_qa.py --limit 3          # try it on 3 training emails
    python scripts/augment_email_qa.py                    # full run
    python scripts/augment_email_qa.py --variants 8 --check-similarity
"""
import argparse
import csv
import difflib
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEFAULT_INPUT = ROOT / "data" / "mailsAndResponses_2.xlsx"
DATA_SOURCES_FILE = ROOT / "data_sources.yaml"
DEFAULT_OUTPUT_DIR = ROOT / "eval_data" / "augmented"
CACHE_DIR = ROOT / ".cache" / "augment_email_qa"
# part of every cache key; a changed prompt text already changes its own key, so bump this only
# to discard all cached replies
PROMPT_VERSION = "v1"

# the same set as scripts/ingest_manual_qa.py (kept in sync by tests/test_augment_email_qa.py;
# importing it here would pull in ChromaDB and the ingestion pipeline)
VALID_CATEGORIES = {
    "admission", "programs", "requirements", "tuition",
    "campus_life", "research", "contact", "general",
}

STYLES = {
    "formal_email": "a polite, formal email sentence or two",
    "short_chat": "a very short chat message, a few words, no greeting",
    "informal_typos": "an informal message typed quickly on a phone, with one or two typos",
    "german": "natural German, as a German-speaking student would write it",
    "different_vocabulary": "the same question using clearly different words and phrasing",
    "prospective_student": "written by someone who has not applied yet",
    "current_student": "written by a student already enrolled in the programme",
    "international_student": "written by an international student whose first language is not English",
}

MIN_VARIANT_CHARS = 8
MAX_VARIANT_CHARS = 1200
NEAR_DUPLICATE_RATIO = 0.9


# ---------------------------------------------------------------- loading and redaction

def load_rows(path: Path) -> tuple[list[dict], list[str]]:
    """Returns (rows, skipped) where every row has subject, email and response text."""
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows_iter = workbook.active.iter_rows(values_only=True)
        header = [str(v).strip().lower() if v is not None else "" for v in next(rows_iter, ())]
        for name in ("subject", "email", "response"):
            if header.count(name) != 1:
                raise ValueError(f"The first row needs exactly one '{name}' column, found: {header}")
        positions = {name: header.index(name) for name in ("subject", "email", "response")}
        rows, skipped = [], []
        for number, raw in enumerate(rows_iter, start=2):
            values = {
                name: (str(raw[i]).strip() if i < len(raw) and raw[i] is not None else "")
                for name, i in positions.items()
            }
            if not any(values.values()):
                continue
            if not values["email"] or not values["response"]:
                skipped.append(f"row {number}: missing {'email' if not values['email'] else 'response'}")
                continue
            values["row"] = number
            rows.append(values)
        return rows, skipped
    finally:
        workbook.close()


# only the salutation itself ("Dear Dr. X," / "Sehr geehrtes Team,"), never the text after it,
# which may be on the same line
_GREETING = re.compile(
    r"^\s*(dear|hello|hi|hey|good (morning|afternoon|evening)|sehr geehrte\w*|liebe\w*|hallo)\b"
    r"[^\n,:!]{0,60}([,:!]|\n)\s*",
    re.IGNORECASE,
)
_CLOSING = re.compile(
    r"\n[ \t]*((best|kind|warm|warmest)[ \t]+)?(regards|wishes)\b"
    r"|\n[ \t]*(sincerely|yours (sincerely|faithfully|truly)|thanks? (you )?in advance|many thanks|"
    r"thank you( very much)?( for your (time|help|assistance|support|consideration))?)[ \t]*[,.!]?[ \t]*\n"
    r"|\n[ \t]*(mit freundlichen grüßen|viele grüße|beste grüße|liebe grüße)\b",
    re.IGNORECASE,
)
_NAME_INTRO = re.compile(
    r"\b(my name is|mein name ist|ich heiße|ich heisse|this is)\s+"
    r"[A-ZÄÖÜ][\w'’-]+(?:\s+[A-ZÄÖÜ][\w'’-]+){0,3}",
    re.IGNORECASE,
)
_TITLED_NAME = re.compile(r"\b(Dr|Prof|Mr|Ms|Mrs|Herr|Frau)\.?\s+[A-ZÄÖÜ][\w'’-]+(?:\s+[A-ZÄÖÜ][\w'’-]+)?")
_EMAIL = re.compile(r"[\w.+-]+@([\w-]+\.)+[A-Za-z]{2,}")
_PHONE = re.compile(r"(?<!\w)\+?\d[\d ()/-]{7,}\d(?!\w)")
_LONG_NUMBER = re.compile(r"\b\d{6,}\b")


def _replace_email(match: re.Match) -> str:
    address = match.group(0)
    return address if address.lower().endswith("uni-trier.de") else "EMAIL"


def _replace_phone(match: re.Match) -> str:
    # only real phone-like runs: at least 9 digits (dates like 2026/27 or 01.10.2026 stay)
    return "PHONE" if sum(c.isdigit() for c in match.group(0)) >= 9 else match.group(0)


MAX_SIGNATURE_CHARS = 250


def _strip_closing(text: str) -> str:
    # only a closing near the end is a signature; "Thank you ..." mid-email may precede questions
    for match in _CLOSING.finditer(text):
        if len(text) - match.start() <= MAX_SIGNATURE_CHARS:
            return text[:match.start()] + "\n"
    return text


def redact(text: str, *, keep_titled_names: bool = False) -> str:
    """Rule-based redaction. Staff replies keep titled names (public contacts such as the advisor)."""
    text = text.replace("\r\n", "\n").strip() + "\n"
    text = _GREETING.sub("", text, count=1)
    text = _strip_closing(text)
    text = _NAME_INTRO.sub(lambda m: f"{m.group(1)} PERSON", text)
    if not keep_titled_names:
        text = _TITLED_NAME.sub("PERSON", text)
    text = _EMAIL.sub(_replace_email, text)
    text = _PHONE.sub(_replace_phone, text)
    text = _LONG_NUMBER.sub("NUMBER", text)
    return text.strip()


def email_id(subject: str, email: str) -> str:
    return "email-" + hashlib.sha256(f"Subject: {subject}\nEmail: {email}".encode("utf-8")).hexdigest()[:24]


def prepare(rows: list[dict]) -> list[dict]:
    prepared, seen = [], set()
    for row in rows:
        subject = redact(row["subject"]) if row["subject"] else ""
        email = redact(row["email"])
        response = redact(row["response"], keep_titled_names=True)
        entry_id = email_id(subject, email)
        if entry_id in seen:
            continue
        seen.add(entry_id)
        prepared.append({"id": entry_id, "row": row["row"], "subject": subject, "email": email, "response": response})
    return prepared


def split(emails: list[dict], test_size: int, seed: int) -> tuple[list[dict], list[dict]]:
    ordered = sorted(emails, key=lambda e: e["id"])  # independent of the row order in the sheet
    random.Random(seed).shuffle(ordered)
    test_size = max(0, min(test_size, len(ordered)))
    test_ids = {e["id"] for e in ordered[:test_size]}
    return [e for e in emails if e["id"] not in test_ids], [e for e in emails if e["id"] in test_ids]


# ---------------------------------------------------------------- language model

class LLMClient:
    def __init__(self, api_base: str, api_key: str, model: str, timeout: float = 180.0, cache_dir: Path = CACHE_DIR):
        self.api_base, self.api_key, self.model, self.timeout = api_base.rstrip("/"), api_key, model, timeout
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_settings(cls) -> "LLMClient":
        from src.config import settings

        return cls(settings.llm_api_base, settings.llm_api_key, settings.llm_api_model)

    def chat(self, system: str, user: str, *, temperature: float, max_tokens: int = 1500) -> str:
        key = hashlib.sha256(
            json.dumps([PROMPT_VERSION, self.model, system, user, temperature, max_tokens]).encode("utf-8")
        ).hexdigest()
        cached = self.cache_dir / f"{key}.json"
        if cached.exists():
            return json.loads(cached.read_text(encoding="utf-8"))["content"]

        import httpx

        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        for attempt in range(3):
            try:
                response = httpx.post(f"{self.api_base}/chat/completions", headers=headers, json=payload,
                                      timeout=self.timeout)
                response.raise_for_status()
                content = response.json()["choices"][0]["message"].get("content") or ""
                cached.write_text(json.dumps({"content": content}), encoding="utf-8")
                return content
            except Exception:  # noqa: BLE001 - retried, then raised
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        raise AssertionError("unreachable")


def parse_json_object(text: str) -> dict | None:
    """The first JSON object in a model reply (models sometimes wrap it in prose or ``` fences)."""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    while start != -1:
        depth, in_string, escape = 0, False, False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start:index + 1])
                        return value if isinstance(value, dict) else None
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def ask_json(llm: LLMClient, system: str, user: str, *, temperature: float) -> dict | None:
    for attempt in range(2):
        # the second attempt changes the prompt slightly so it is not served from the cache
        reply = llm.chat(system, user if attempt == 0 else user + "\n\nReply with the JSON object only.",
                         temperature=temperature)
        parsed = parse_json_object(reply)
        if parsed is not None:
            return parsed
    return None


# ---------------------------------------------------------------- decomposition

DECOMPOSE_SYSTEM = f"""You prepare training data for the chatbot of the MSc Natural Language Processing
programme at Trier University. You get a student's email and the staff reply.

Split the email into the separate questions that the reply answers. For each question return:
- "question": one short, self-contained question in English, as a student would ask it. Make it
  generic: no names, nationalities, countries, embassies, personal dates or other personal details
  (say "a student" or "I" instead).
- "answer": the sentence(s) of the staff reply that answer this question, COPIED EXACTLY, character
  for character. Never rewrite, shorten inside a sentence, translate or add anything.
- "category": exactly one of {sorted(VALID_CATEGORIES)}.
- "time_sensitive": true if the answer depends on a specific date, semester or year, else false.

Skip questions the reply does not answer. Reply with a JSON object only:
{{"items": [{{"question": "...", "answer": "...", "category": "...", "time_sensitive": false}}]}}"""


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def verbatim_answer(candidate: str, response: str) -> str | None:
    """The candidate if it is copied from the response; else the copied sentences it contains."""
    candidate_norm, response_norm = _normalize(candidate), _normalize(response)
    if not candidate_norm:
        return None
    if candidate_norm in response_norm:
        return candidate_norm
    sentences = [s for s in re.split(r"(?<=[.!?:])\s+|\n+", candidate) if _normalize(s)]
    copied = [_normalize(s) for s in sentences if len(_normalize(s)) >= 15 and _normalize(s) in response_norm]
    return " ".join(copied) if copied else None


# ---------------------------------------------------------------- time-sensitive answers

_MONTHS = (r"jan(uary|uar)?|feb(ruary|ruar)?|m(ar(ch)?|ärz|aerz)|apr(il)?|ma[iy]|jun[ie]?|jul[iy]?|"
           r"aug(ust)?|sep(t(ember)?)?|o[ck]t(ober)?|nov(ember)?|de[cz](ember)?")
_DATE = re.compile(
    r"\b(19|20)\d{2}\b"                                                    # a year: 2026
    r"|\b\d{1,2}\.\s?\d{1,2}\.(\d{2,4})?(?!\d)"                            # 06.10.2026 / 6.10.
    r"|\b\d{1,2}(st|nd|rd|th)?\.?\s+(of\s+)?(" + _MONTHS + r")\b"          # 6 October / 6th of Oct
    r"|\b(" + _MONTHS + r")\.?\s+\d{1,2}(st|nd|rd|th)?\b"                  # October 6
    r"|\b(winter|summer|ws|ss|wise|sose|wintersemester|sommersemester)\b[\s-]*(semester)?[\s-]*"
    r"\d{2}(/\d{2,4})?\b",                                                 # WS 26/27, summer 26
    re.IGNORECASE,
)
_URL = re.compile(r"https?://[^\s)\]>\"']+")

# The only dates worth keeping in an answer: the re-registration periods, the same every year
# (winter semester 15 June - 15 September, summer semester 15 January - 15 March). An answer that
# names them, or is about re-registration, keeps them and links to the official page.
RE_REGISTRATION_URL = "https://www.uni-trier.de/en/studies/during-your-studies/organizing-your-studies/re-registration"
RECURRING_DATES = {(15, 6), (15, 9), (15, 1), (15, 3)}  # (day, month)
_MONTH_NUMBERS = [("jan", 1), ("feb", 2), ("mar", 3), ("mär", 3), ("maer", 3), ("apr", 4), ("mai", 5), ("may", 5),
                  ("jun", 6), ("jul", 7), ("aug", 8), ("sep", 9), ("oct", 10), ("okt", 10), ("nov", 11),
                  ("dec", 12), ("dez", 12)]
_RE_REGISTRATION_TOPIC = re.compile(r"\bre-?(registration|register\w*|enrol\w*)|\brückmeld\w*|\brueckmeld\w*",
                                    re.IGNORECASE)


def _is_recurring_date(date_text: str) -> bool:
    """'15 March' / '15th of June' / 'September 15': a re-registration date without a year."""
    lowered = date_text.lower()
    day = re.search(r"(?<!\d)\d{1,2}(?!\d)", lowered)  # also "15th"
    if not day or re.search(r"\d{4}", lowered):
        return False
    month = next((number for prefix, number in _MONTH_NUMBERS if re.search(rf"\b{prefix}", lowered)), None)
    return (int(day.group(0)), month) in RECURRING_DATES


def mentions_semester_period(text: str) -> bool:
    """Whether the text names a re-registration date or is about re-registration."""
    text = _URL.sub(" ", text)
    return bool(_RE_REGISTRATION_TOPIC.search(text)) or any(
        _is_recurring_date(m.group(0)) for m in _DATE.finditer(text))


def _strip_url_punctuation(url: str) -> str:
    return url.rstrip(".,;:!?")


def find_urls(text: str) -> list[str]:
    return [_strip_url_punctuation(u) for u in _URL.findall(text)]


def has_specific_date(text: str) -> bool:
    """Whether the text names a date that goes out of date; years inside URLs and the recurring
    re-registration dates do not count."""
    return any(not _is_recurring_date(m.group(0)) for m in _DATE.finditer(_URL.sub(" ", text)))


# "the application deadline ... has already passed - it closed in May" (2026-12-08): true when the
# staff replied, out of date for every later reader, and not caught by has_specific_date (no date).
# Such an answer cannot be generalized by deleting a date, so the item is dropped.
_ALREADY_PASSED = re.compile(
    r"\b(?:has|have|had)\s+already\s+(?:passed|closed|ended|expired)\b|\balready\s+(?:passed|over|expired)\b",
    re.IGNORECASE)


def says_already_passed(text: str) -> bool:
    return bool(_ALREADY_PASSED.search(_URL.sub(" ", text)))


def is_university_url(url: str) -> bool:
    host = re.sub(r"^https?://", "", url).split("/")[0].lower()
    return host == "uni-trier.de" or host.endswith(".uni-trier.de")


def load_allowed_links(responses: list[str], data_sources: Path = DATA_SOURCES_FILE) -> tuple[dict, str | None]:
    """({url: label}, default contact url): the only links a generalized answer may point to."""
    links, default = {}, None
    if data_sources.exists():
        sources = (yaml.safe_load(data_sources.read_text(encoding="utf-8")) or {}).get("sources") or []
        for source in sources:
            url = str(source.get("url") or "").strip()
            if url and is_university_url(url):
                links[url] = str(source.get("label") or url)
                if source.get("default_contact") or source.get("category") == "default contact":
                    default = url
    for response in responses:
        for url in find_urls(response):
            if is_university_url(url):
                links.setdefault(url, url)
    links.setdefault(RE_REGISTRATION_URL, "Re-registration periods for the winter and summer semester")
    return links, default


LINK_SYSTEM = """You pick the official web page where a student finds the current dates, deadlines
or schedule for their question. You get the question and a numbered list of pages. Reply with a
JSON object only: {"page": <number>}, or {"page": 0} if no page fits."""

# Only the dated sentences go to the model, one at a time, and it may only delete: rewriting whole
# answers made the 7B model invent facts ("closed a few weeks before the semester") and drop others.
GENERALIZE_SYSTEM = """You remove dates from one sentence of a university office's answer, so that
it stays correct in every semester. Delete only the specific date expressions: days, a month with a
day, years, and semester names with a year ("Winter Semester 2026/27" becomes "the winter semester"),
together with the words that only introduce them ("on", "until", "till"). A month without a day may
stay ("in February 2027" becomes "in February"). Do not change, add or reorder anything else. If
nothing useful is left without the date, return an empty sentence.
Reply with a JSON object only: {"sentence": "..."}"""

# words a date-free sentence may contain beyond the original's ("the winter semester", "each semester")
_GENERALIZE_EXTRA_WORDS = {"the", "a", "an", "each", "every", "semester", "semesters", "winter", "summer",
                           "upcoming", "current", "respective", "next", "following", "in", "for"}
_WORD = re.compile(r"https?://\S+|[\w’'-]+")


def _words(text: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(text)}


def _sentences(line: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]


class Generalizer:
    """Rewrites dated answers into general ones with a link to where the current dates are."""

    def __init__(self, llm: LLMClient, links: dict, default_link: str | None):
        self.llm, self.links, self.default_link = llm, links, default_link

    def choose_link(self, question: str, *texts: str) -> str | None:
        if mentions_semester_period(question) or any(mentions_semester_period(t) for t in texts[:1]):
            return RE_REGISTRATION_URL
        for text in texts:
            for url in find_urls(text):
                if url in self.links:
                    return url
        candidates = list(self.links.items())
        if candidates:
            listing = "\n".join(f"{i}. {label} ({url})" for i, (url, label) in enumerate(candidates, start=1))
            parsed = ask_json(self.llm, LINK_SYSTEM, f"Question:\n{question}\n\nPages:\n{listing}",
                              temperature=0.0) or {}
            try:
                choice = int(parsed.get("page") or 0)
            except (TypeError, ValueError):
                choice = 0
            if 1 <= choice <= len(candidates):
                return candidates[choice - 1][0]
        return self.default_link

    def remove_date(self, sentence: str) -> str | None:
        """The sentence without its date, or None if the model's edit is unusable (then it is dropped).
        Usable means: no date left, no word that was not in the sentence (apart from a few fillers
        such as "the" or "semester") and not longer than the original."""
        parsed = ask_json(self.llm, GENERALIZE_SYSTEM, f"Sentence:\n{sentence}", temperature=0.0) or {}
        edited = _normalize(str(parsed.get("sentence") or ""))
        if not edited or has_specific_date(edited) or len(edited) > len(sentence) + 15:
            return None
        if _words(edited) - _words(sentence) - _GENERALIZE_EXTRA_WORDS:
            return None
        # "15th March would be the deadline." -> "would be the deadline.": the subject is gone
        if (sentence[:1].isupper() or sentence[:1].isdigit()) and edited[:1].islower():
            return None
        return edited

    def rewrite(self, answer: str) -> tuple[str, Counter]:
        """(answer with every undated sentence kept verbatim and dated ones edited or dropped, counts)."""
        counts, lines = Counter(), []
        for line in answer.splitlines():
            kept = []
            for sentence in _sentences(line):
                if not has_specific_date(sentence):
                    kept.append(sentence.strip())
                    continue
                edited = self.remove_date(sentence.strip())
                counts["sentences_edited" if edited else "sentences_dropped"] += 1
                if edited:
                    kept.append(edited)
            if kept or not line.strip():
                lines.append(" ".join(kept))
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
        return text or "The exact dates are announced for each semester.", counts

    def generalize(self, question: str, answer: str, full_response: str = "") -> dict:
        link = self.choose_link(question, answer, full_response)
        text, counts = self.rewrite(answer)
        if link and link in text:
            text += " Please check that page for the current dates."
        elif link:
            text += f"\n\nFor the current dates, please check: {link}"
        return {"answer": text, "date_link": link, "original_answer": answer, "date_sentences": dict(counts)}

    @staticmethod
    def add_period_link(answer: str) -> dict:
        """An undated answer about the semester periods: kept verbatim, plus the re-registration page."""
        if RE_REGISTRATION_URL in answer:
            return {"answer": answer, "date_link": RE_REGISTRATION_URL}
        return {"answer": f"{answer}\n\nThe re-registration periods are listed here: {RE_REGISTRATION_URL}",
                "date_link": RE_REGISTRATION_URL}


def decompose(llm: LLMClient, email: dict, generalizer: Generalizer | None = None) -> tuple[list[dict], int]:
    """Returns (items, rejected) for one email; items carry verbatim answers only, except dated
    answers, which the generalizer rewrites into general ones with a link."""
    user = (f"Subject: {email['subject'] or '(none)'}\n\nStudent email:\n{email['email']}\n\n"
            f"Staff reply:\n{email['response']}")
    parsed = ask_json(llm, DECOMPOSE_SYSTEM, user, temperature=0.0) or {}
    items, rejected = [], 0
    for raw in parsed.get("items") or []:
        if not isinstance(raw, dict):
            rejected += 1
            continue
        question = _normalize(str(raw.get("question") or ""))
        answer = verbatim_answer(str(raw.get("answer") or ""), email["response"])
        if len(question) < MIN_VARIANT_CHARS or not answer or says_already_passed(answer):
            rejected += 1
            continue
        category = str(raw.get("category") or "").strip().lower()
        item = {
            "question": redact(question),
            "answer": answer,
            "category": category if category in VALID_CATEGORIES else "general",
            # by rule: the model's own time_sensitive flag proved unreliable
            "time_sensitive": has_specific_date(answer),
        }
        if item["time_sensitive"] and generalizer is not None:
            item.update(generalizer.generalize(item["question"], answer, email["response"]))
        elif generalizer is not None and mentions_semester_period(answer):
            item.update(Generalizer.add_period_link(answer))
        items.append(item)
    return items, rejected


# ---------------------------------------------------------------- paraphrasing

PARAPHRASE_SYSTEM = """You write paraphrases of a student's question to a university programme office.
Every paraphrase must ask for exactly the same information: do not add, drop or answer anything, do
not add new sub-questions, and do not include real names. Reply with a JSON object only:
{"variants": [{"style": "<style name>", "text": "..."}]}"""


def paraphrase(llm: LLMClient, question: str, styles: list[str], temperature: float) -> list[dict]:
    style_lines = "\n".join(f"- {name}: {STYLES[name]}" for name in styles)
    user = f"Question:\n{question}\n\nWrite one paraphrase in each of these styles:\n{style_lines}"
    parsed = ask_json(llm, PARAPHRASE_SYSTEM, user, temperature=temperature) or {}
    variants = []
    for raw in parsed.get("variants") or []:
        if isinstance(raw, dict) and isinstance(raw.get("text"), str):
            style = str(raw.get("style") or "").strip()
            variants.append({"style": style if style in STYLES else "other", "text": redact(raw["text"])})
    return variants


def filter_variants(original: str, variants: list[dict]) -> tuple[list[dict], Counter]:
    """Length limits plus exact and near-duplicate removal (against the original and each other)."""
    kept, reasons = [], Counter()
    seen = [_normalize(original).lower()]
    for variant in variants:
        text = _normalize(variant["text"])
        lowered = text.lower()
        if not MIN_VARIANT_CHARS <= len(text) <= MAX_VARIANT_CHARS:
            reasons["length"] += 1
        elif lowered in seen:
            reasons["duplicate"] += 1
        elif any(difflib.SequenceMatcher(None, lowered, s).ratio() >= NEAR_DUPLICATE_RATIO for s in seen):
            reasons["near_duplicate"] += 1
        else:
            seen.append(lowered)
            kept.append({**variant, "text": text})
    return kept, reasons


# ---------------------------------------------------------------- chat-style questions
# How people really type into a chat box: a few words, lowercase, typos, abbreviations, wrong
# terms. The formal paraphrases above are full sentences; these are a separate set ("chat_" styles).

CHAT_STYLES = {
    "keywords": "2 to 4 keywords only, no sentence (like 'nlp deadline winter')",
    "abbreviations": "very short, with common chat abbreviations only: msc, nlp, ws/ss, sem, uni, cp, ects, docs, "
                     "info, u, pls, thx",
    "typos": "very short, all lowercase, no punctuation, typed fast with 2 or 3 spelling mistakes",
    "grammar": "very short with broken grammar, as a non-native speaker types it",
    "synonyms": "very short, the key terms replaced by everyday words or synonyms",
    "wrong_terms": "very short, using a loosely related or slightly wrong term the way a confused student does "
                   "(for example 'registration' for 'application' or 'exam office' for 'admission office'), but "
                   "clearly meaning the same thing",
    "missing_context": "very short and underspecified, leaving out details, but keeping at least one key term",
    "german_chat": "very short German chat message, informal, lowercase",
    "denglish": "very short message mixing German and English words",
}
MAX_CHAT_WORDS = 12
MIN_CHAT_CHARS = 3
MAX_CHAT_CHARS = 120

CHAT_SYSTEM = """You write the short messages students really type into a university chatbot. They
write a few words, rarely full sentences, often lowercase, without greetings, and with spelling
mistakes, abbreviations and imprecise words. Every message must still be about the same thing as the
given question and must not answer it, add new questions or contain real names. Keep at least one key
word of the question recognisable, and never invent abbreviations for names of modules, offices or
programmes (do not write "rcs" for "Research Case Study"). Each message has at most 12 words; most
have 2 to 6.
Reply with a JSON object only: {"variants": [{"style": "<style name>", "text": "..."}]}"""


# "style": "...", "text": "..." pairs, read from a reply whose JSON is broken: the 7B model wrote
# e.g. {"style": "abbreviations", "text": "rcs ws ss u?", {"style": ...} and the whole reply was lost
_STYLE_TEXT_PAIR = re.compile(r'"style"\s*:\s*"([^"]*)"\s*,\s*"text"\s*:\s*"([^"]*)"')


def chat_paraphrase(llm: LLMClient, question: str, styles: list[str], temperature: float) -> list[dict]:
    style_lines = "\n".join(f"- {name}: {CHAT_STYLES[name]}" for name in styles)
    user = f"Question:\n{question}\n\nWrite one message in each of these styles:\n{style_lines}"
    reply = llm.chat(CHAT_SYSTEM, user, temperature=temperature)
    parsed = parse_json_object(reply)
    raw_variants = (parsed or {}).get("variants") if parsed else None
    if not raw_variants:
        raw_variants = [{"style": style, "text": text} for style, text in _STYLE_TEXT_PAIR.findall(reply)]
    variants = []
    for raw in raw_variants or []:
        if isinstance(raw, dict) and isinstance(raw.get("text"), str):
            style = str(raw.get("style") or "").strip()
            variants.append({"style": f"chat_{style}" if style in CHAT_STYLES else "chat_other",
                             "text": redact(raw["text"])})
    return variants


def filter_chat_variants(variants: list[dict], seen: list[str], near_duplicates: bool = True) -> tuple[list[dict], Counter]:
    """Short (at most MAX_CHAT_WORDS words) and not a duplicate of anything in `seen` (which grows).
    near_duplicates=False for the typo copies: a copy with two slips is close to its source by design."""
    kept, reasons = [], Counter()
    for variant in variants:
        text = _normalize(variant["text"])
        lowered = text.lower()
        if not MIN_CHAT_CHARS <= len(text) <= MAX_CHAT_CHARS or len(text.split()) > MAX_CHAT_WORDS:
            reasons["chat_length"] += 1
        elif lowered in seen:
            reasons["chat_duplicate"] += 1
        elif near_duplicates and any(difflib.SequenceMatcher(None, lowered, s).ratio() >= NEAR_DUPLICATE_RATIO
                                     for s in seen):
            reasons["chat_near_duplicate"] += 1
        else:
            seen.append(lowered)
            kept.append({**variant, "text": text})
    return kept, reasons


# neighbouring keys on a QWERTY/QWERTZ keyboard, for realistic slips
_NEIGHBOURS = {
    "a": "sqw", "b": "vn", "c": "xv", "d": "sfe", "e": "wrd", "f": "dgr", "g": "fht", "h": "gjz", "i": "uok",
    "j": "hku", "k": "jli", "l": "ko", "m": "n", "n": "bm", "o": "ipl", "p": "o", "q": "wa", "r": "etf",
    "s": "adw", "t": "rgz", "u": "zij", "v": "cb", "w": "qes", "x": "yc", "y": "xt", "z": "tu",
}


def add_typos(text: str, rng: random.Random, n_typos: int = 2) -> str:
    """Lowercase, punctuation mostly gone, and n_typos slips (swapped, dropped, doubled or
    neighbouring letter) in words of 4+ letters. Deterministic for a given rng."""
    words = re.sub(r"[.,!;:\"']", "", text.lower()).split()
    if rng.random() < 0.5:
        words = [w.rstrip("?") for w in words]
    candidates = [i for i, w in enumerate(words) if len(w) >= 4 and w.isalpha()]
    for i in rng.sample(candidates, min(n_typos, len(candidates))):
        w = words[i]
        pos = rng.randrange(1, len(w) - 1)
        kind = rng.choice(["swap", "drop", "double", "neighbour"])
        if kind == "swap":
            w = w[:pos] + w[pos + 1] + w[pos] + w[pos + 2:]
        elif kind == "drop":
            w = w[:pos] + w[pos + 1:]
        elif kind == "double":
            w = w[:pos] + w[pos] + w[pos:]
        elif w[pos] in _NEIGHBOURS:
            w = w[:pos] + rng.choice(_NEIGHBOURS[w[pos]]) + w[pos + 1:]
        words[i] = w
    return " ".join(words)


class SimilarityChecker:
    """bge-m3 cosine similarity (multilingual, so German variants are compared fairly)."""

    def __init__(self, min_similarity: float):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer("BAAI/bge-m3", device="cpu")
        self.min_similarity = min_similarity

    def keep(self, original: str, variants: list[dict], min_similarity: float | None = None) -> tuple[list[dict], int]:
        if not variants:
            return [], 0
        threshold = self.min_similarity if min_similarity is None else min_similarity
        vectors = self.model.encode([original] + [v["text"] for v in variants], normalize_embeddings=True)
        scores = vectors[1:] @ vectors[0]
        kept = [{**v, "similarity": round(float(s), 3)} for v, s in zip(variants, scores) if s >= threshold]
        return kept, len(variants) - len(kept)


# ---------------------------------------------------------------- pipeline

def chat_entries(llm: LLMClient, question: str, base_id: str, common: dict, seen: list[str],
                 n_chat: int, n_auto_typos: int, temperature: float, seed: int) -> tuple[list[dict], Counter]:
    """Short chat-style questions (model) plus extra typo copies of some of them (code)."""
    stats, entries = Counter(), []
    rng = random.Random(f"{seed}-{base_id}-chat")
    # keywords, typos and abbreviations for every question; the rest picked per question
    first = ["keywords", "typos", "abbreviations"]
    rest = [s for s in CHAT_STYLES if s not in first]
    rng.shuffle(rest)
    styles = (first + rest)[:max(0, n_chat)]
    chat = []
    if styles:
        chat, reasons = filter_chat_variants(chat_paraphrase(llm, question, styles, temperature), seen)
        stats.update({f"variants_dropped_{k}": v for k, v in reasons.items()})
    sources = [c["text"] for c in chat if not c["style"].startswith(("chat_german", "chat_denglish"))]
    rng.shuffle(sources)
    typo_copies = [{"style": "chat_auto_typos", "text": add_typos(text, rng)} for text in sources[:max(0, n_auto_typos)]]
    typo_copies, reasons = filter_chat_variants(typo_copies, seen, near_duplicates=False)
    stats.update({f"variants_dropped_{k}": v for k, v in reasons.items()})
    for i, variant in enumerate(chat + typo_copies):
        entries.append({"id": f"{base_id}-c{i}", "question": variant["text"], "variant_of": base_id,
                        "style": variant["style"], **common})
    stats["chat_variants"] += len(entries)
    return entries, stats


def augment_email(llm: LLMClient, email: dict, n_variants: int, temperature: float,
                  seed: int, generalizer: Generalizer | None = None, n_chat: int = 0,
                  n_auto_typos: int = 0) -> tuple[list[dict], Counter]:
    stats = Counter()
    items, rejected = decompose(llm, email, generalizer)
    stats["questions_rejected_not_verbatim"] += rejected
    if not items:
        stats["emails_without_items"] += 1
    for item in items:
        if "original_answer" in item:
            stats["answers_generalized"] += 1
            stats["answers_generalized_without_link"] += item["date_link"] is None
            stats.update({f"dated_{k}": v for k, v in item["date_sentences"].items()})
        elif "date_link" in item:
            stats["answers_with_re_registration_link"] += 1
    styles_all = list(STYLES)
    entries = []
    for q_index, item in enumerate(items):
        base_id = f"{email['id']}-q{q_index}"
        common = {"category": item["category"], "answer": item["answer"], "source_email": email["id"],
                  "time_sensitive": item["time_sensitive"], "augmented": True}
        if "date_link" in item:
            common["date_link"] = item["date_link"]
        if "original_answer" in item:
            common["original_answer"] = item["original_answer"]
        entries.append({"id": base_id, "question": item["question"], "variant_of": None, "style": "decomposed",
                        **common})
        # every question gets German and different vocabulary, the rest are picked per question
        rng = random.Random(f"{seed}-{base_id}")
        extra = [s for s in styles_all if s not in ("german", "different_vocabulary")]
        rng.shuffle(extra)
        styles = (["german", "different_vocabulary"] + extra)[:max(0, n_variants)]
        variants = []
        if styles:
            variants, reasons = filter_variants(item["question"],
                                                paraphrase(llm, item["question"], styles, temperature))
            stats.update({f"variants_dropped_{k}": v for k, v in reasons.items()})
        for v_index, variant in enumerate(variants):
            entries.append({"id": f"{base_id}-v{v_index}", "question": variant["text"], "variant_of": base_id,
                            "style": variant["style"], **common})
        if n_chat or n_auto_typos:
            seen = [_normalize(item["question"]).lower()] + [_normalize(v["text"]).lower() for v in variants]
            chat, chat_stats = chat_entries(llm, item["question"], base_id, common, seen, n_chat, n_auto_typos,
                                            temperature, seed)
            entries.extend(chat)
            stats.update(chat_stats)
    stats["questions"] += len(items)
    return entries, stats


def write_outputs(output_dir: Path, train_entries: list[dict], test: list[dict], report: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    key_order = ["id", "category", "question", "answer", "style", "variant_of", "source_email",
                 "time_sensitive", "date_link", "original_answer", "augmented", "similarity"]
    ordered = [{k: e[k] for k in key_order if k in e} for e in train_entries]
    with (output_dir / "train_qa.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(ordered, f, allow_unicode=True, sort_keys=False, width=100)
    test_key_order = ["id", "subject", "email", "answer", "answer_generalized", "date_link"]
    with (output_dir / "test_emails.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump([{k: e[k] for k in test_key_order if k in e}
                        for e in ({**t, "answer": t["response"]} for t in test)],
                       f, allow_unicode=True, sort_keys=False, width=100)
    with (output_dir / "test_questions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "query"])
        for e in test:
            writer.writerow([e["id"], f"{e['subject']}\n\n{e['email']}" if e["subject"] else e["email"]])
    (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--test-size", type=int, default=15, help="emails held out before augmenting")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--variants", type=int, default=6, help=f"paraphrases per question (max {len(STYLES)})")
    parser.add_argument("--temperature", type=float, default=0.8, help="for paraphrasing; decomposition uses 0")
    parser.add_argument("--workers", type=int, default=4, help="emails processed at the same time")
    parser.add_argument("--limit", type=int, default=None, help="only augment the first N training emails")
    parser.add_argument("--check-similarity", action="store_true", help="drop variants far from the original (bge-m3)")
    parser.add_argument("--min-similarity", type=float, default=0.75)
    parser.add_argument("--chat-variants", type=int, default=6,
                        help=f"short chat-style questions per question (max {len(CHAT_STYLES)}; 0 = none)")
    parser.add_argument("--auto-typos", type=int, default=2,
                        help="extra copies of chat questions with typos made by code (0 = none)")
    parser.add_argument("--min-chat-similarity", type=float, default=0.5,
                        help="with --check-similarity, for chat questions (typos and keywords sit further away)")
    parser.add_argument("--dry-run", action="store_true", help="redact, split and count only; no model calls")
    args = parser.parse_args()

    rows, skipped = load_rows(args.input)
    emails = prepare(rows)
    train, test = split(emails, args.test_size, args.seed)
    print(f"{len(rows)} usable rows ({len(skipped)} skipped), {len(emails)} unique emails")
    for reason in skipped:
        print(f"  skipped {reason}")
    print(f"Held out {len(test)} emails for testing, {len(train)} for augmentation")

    if args.dry_run:
        for e in train[:2]:
            print(f"\n--- redacted example ({e['id']}) ---\n{e['email'][:600]}")
        print("\nDry run: no model calls, nothing written.")
        return

    if args.limit is not None:
        train = train[:args.limit]
    llm = LLMClient.from_settings()
    print(f"Model: {llm.model} at {llm.api_base}; {len(train)} emails, {args.variants} paraphrases, "
          f"{args.chat_variants} chat questions and {args.auto_typos} typo copies per question")
    links, default_link = load_allowed_links([e["response"] for e in emails])
    generalizer = Generalizer(llm, links, default_link)
    print(f"{len(links)} allowed links for dated answers (default: {default_link})")

    stats, train_entries, done = Counter(), [], 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        # the test replies get a generalized reference too, to compare against the wanted behaviour
        test_futures = [pool.submit(generalizer.generalize, e["subject"] or e["email"][:300], e["response"])
                        if has_specific_date(e["response"]) else None for e in test]
        futures = [pool.submit(augment_email, llm, e, args.variants, args.temperature, args.seed, generalizer,
                               args.chat_variants, args.auto_typos)
                   for e in train]
        for email, future in zip(train, futures):
            try:
                entries, email_stats = future.result()
            except Exception as exc:  # noqa: BLE001 - one failing email should not lose the others
                stats["emails_failed"] += 1
                print(f"  FAILED {email['id']} (row {email['row']}): {type(exc).__name__}: {exc}")
                continue
            done += 1
            stats.update(email_stats)
            train_entries.extend(entries)
            print(f"[{done}/{len(train)}] row {email['row']}: {email_stats['questions']} questions, "
                  f"{len(entries)} entries")
        for email, future in zip(test, test_futures):
            if future is None:
                if mentions_semester_period(email["response"]):
                    result = Generalizer.add_period_link(email["response"])
                    email.update(answer_generalized=result["answer"], date_link=result["date_link"])
                    stats["test_answers_with_re_registration_link"] += 1
                continue
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001
                print(f"  could not generalize test reply {email['id']}: {type(exc).__name__}: {exc}")
                continue
            email.update(answer_generalized=result["answer"], date_link=result["date_link"])
            stats["test_answers_generalized"] += 1

    if args.check_similarity:
        print("Checking paraphrase similarity with bge-m3 ...")
        checker = SimilarityChecker(args.min_similarity)
        originals = {e["id"]: e["question"] for e in train_entries if e["variant_of"] is None}
        kept_entries = [e for e in train_entries if e["variant_of"] is None]
        by_original: dict[str, list[dict]] = {}
        for e in train_entries:
            if e["variant_of"] is not None:
                by_original.setdefault(e["variant_of"], []).append(e)
        for original_id, variants in by_original.items():
            formal = [{**v, "text": v["question"]} for v in variants if not v["style"].startswith("chat_")]
            chat = [{**v, "text": v["question"]} for v in variants if v["style"].startswith("chat_")]
            kept, dropped = checker.keep(originals[original_id], formal)
            kept_chat, dropped_chat = checker.keep(originals[original_id], chat, args.min_chat_similarity)
            stats["variants_dropped_low_similarity"] += dropped
            stats["chat_variants_dropped_low_similarity"] += dropped_chat
            kept_entries.extend({k: v for k, v in e.items() if k != "text"} for e in kept + kept_chat)
        order = {e["id"]: i for i, e in enumerate(train_entries)}
        train_entries = sorted(kept_entries, key=lambda e: order[e["id"]])

    variants_kept = sum(1 for e in train_entries if e["variant_of"] is not None)
    report = {
        "input": str(args.input), "seed": args.seed, "prompt_version": PROMPT_VERSION, "model": llm.model,
        "rows_usable": len(rows), "rows_skipped": skipped, "emails": len(emails),
        "emails_test": len(test), "emails_augmented": len(train),
        "train_entries": len(train_entries), "variants_kept": variants_kept,
        "chat_variants_kept": sum(1 for e in train_entries if e["style"].startswith("chat_")),
        "time_sensitive_entries": sum(1 for e in train_entries if e["time_sensitive"]),
        "categories": dict(Counter(e["category"] for e in train_entries if e["variant_of"] is None)),
        "styles": dict(Counter(e["style"] for e in train_entries)),
        **dict(stats),
    }
    write_outputs(args.output_dir, train_entries, test, report)
    print(f"\n{stats['questions']} questions from {done} emails, {variants_kept} paraphrases kept, "
          f"{len(train_entries)} training entries")
    print(f"Saved to {args.output_dir}/ (train_qa.yaml, test_emails.yaml, test_questions.csv, report.json)")
    print(f"{stats['answers_generalized']} dated answers generalized with a link: "
          f"{stats['dated_sentences_edited']} dated sentences edited, {stats['dated_sentences_dropped']} dropped, "
          f"{stats['answers_generalized_without_link']} answers without a link; compare answer with original_answer.")
    print(f"{stats['answers_with_re_registration_link']} undated answers about re-registration got the "
          f"re-registration link.")
    print("Review train_qa.yaml before ingesting it.")


if __name__ == "__main__":
    main()

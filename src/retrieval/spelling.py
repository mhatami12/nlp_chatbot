import logging
import re
from functools import lru_cache
from typing import TYPE_CHECKING

from spellchecker import SpellChecker

from src.retrieval.corpus_frequency import get_vocabulary

if TYPE_CHECKING:
    import chromadb

logger = logging.getLogger(__name__)

# Typos in a question ("Natural Langeage Processing") are corrected to a word of the
# knowledge base before retrieval: a misspelled word matches no chunk in the keyword search,
# moves the embedding, and stops rules such as ask._APPLY_FOR_PROGRAMME from recognising the
# question. Only words that are neither in the knowledge base nor in an English dictionary
# are touched ("near", "dogs" stay as they are), and only when a word of the knowledge base is
# one or two edits away (an edit: one letter deleted, inserted, replaced, or two neighbouring
# letters swapped).

# shorter words are left alone: too many real words are one edit away from each other
MIN_WORD_LENGTH = 4
# from this length on, a word may be two edits away from its correction
TWO_EDITS_FROM_LENGTH = 8
# a correction must occur in at least this many chunks, so a rare token (a name, a
# broken word from a PDF) is never used as one
MIN_CHUNKS_FOR_CORRECTION = 2
# the two-edit search is the slow part; a very long message only gets it for its first words
MAX_TWO_EDIT_LOOKUPS = 10

# a word on its own, not part of a URL, an e-mail address, a contraction ("couldn't") or a
# hyphenated / non-ASCII word
_WORD = re.compile(r"(?<![\w./@'’-])[A-Za-z]+(?![\w@'’-]|\.\w)")
# British spellings that the (American) word list only has in their American form
_BRITISH_TO_AMERICAN = (("isation", "ization"), ("ise", "ize"), ("ising", "izing"), ("ised", "ized"),
                        ("our", "or"), ("tre", "ter"), ("lled", "led"), ("lling", "ling"))
_LETTERS = "abcdefghijklmnopqrstuvwxyz"


@lru_cache(maxsize=1)
def _english_words() -> frozenset[str]:
    # the English word list of pyspellchecker (about 160,000 words), loaded once
    return frozenset(SpellChecker(language="en").word_frequency.dictionary)


def _one_edit(word: str) -> set[str]:
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = {a + b[1:] for a, b in splits if b}
    swaps = {a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1}
    replaces = {a + c + b[1:] for a, b in splits if b for c in _LETTERS}
    inserts = {a + c + b for a, b in splits for c in _LETTERS}
    return deletes | swaps | replaces | inserts


def _is_known(word: str, vocabulary: dict[str, float]) -> bool:
    english = _english_words()
    if word in vocabulary or word in english:
        return True
    # a plural of a known word ("chatbots", "learnings")
    if word.endswith("s") and (word[:-1] in vocabulary or word[:-1] in english):
        return True
    return any(word.endswith(gb) and word[: -len(gb)] + us in english for gb, us in _BRITISH_TO_AMERICAN)


def _best(candidates: set[str], vocabulary: dict[str, float], min_ratio: float) -> str | None:
    known = [w for w in candidates if vocabulary.get(w, 0.0) >= min_ratio]
    # the most frequent word of the knowledge base wins; ties are broken alphabetically
    return min(known, key=lambda w: (-vocabulary[w], w)) if known else None


def _with_case_of(original: str, word: str) -> str:
    if original.isupper():
        return word.upper()
    if original[0].isupper():
        return word.capitalize()
    return word


def correct_typos(text: str, collection: "chromadb.Collection") -> str:
    try:
        vocabulary, chunk_count = get_vocabulary(collection)
    except Exception:  # noqa: BLE001 - a failed lookup must never stop a question from being answered
        logger.warning("Typo correction skipped: the knowledge-base vocabulary could not be read", exc_info=True)
        return text
    if not vocabulary or not chunk_count:
        return text
    min_ratio = MIN_CHUNKS_FOR_CORRECTION / chunk_count
    corrections: dict[str, str | None] = {}
    two_edit_lookups = 0

    def fix(match: re.Match) -> str:
        nonlocal two_edit_lookups
        original = match.group(0)
        word = original.lower()
        # acronyms and names written with capitals inside ("CGPA", "StudIP") are left alone
        if len(word) < MIN_WORD_LENGTH or any(ch.isupper() for ch in original[1:]):
            return original
        if _is_known(word, vocabulary):
            return original
        if word not in corrections:
            one_edit = _one_edit(word)
            correction = _best(one_edit, vocabulary, min_ratio)
            if (correction is None and len(word) >= TWO_EDITS_FROM_LENGTH
                    and two_edit_lookups < MAX_TWO_EDIT_LOOKUPS):
                two_edit_lookups += 1
                correction = _best({w2 for w1 in one_edit for w2 in _one_edit(w1)}, vocabulary, min_ratio)
            corrections[word] = correction
        correction = corrections[word]
        return _with_case_of(original, correction) if correction else original

    corrected = _WORD.sub(fix, text)
    if corrected != text:
        logger.info("Typos corrected for retrieval: %r -> %r", text[:200], corrected[:200])
    return corrected

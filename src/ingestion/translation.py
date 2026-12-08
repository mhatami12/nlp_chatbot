"""English companions for German chunks.

Half of the collection is German (738 of 1432 chunks on 2026-11-26: the subject regulations, the
study advisory and dean's office pages, ...), while users ask in English. "who is the contact person
for nlp?" never retrieved the German study advisory page ("Studienberatung ... Dr. Simon Werner").
Every German chunk therefore gets an English translation stored next to it as its own chunk (same
url and category, id "<chunk id>_en"). The original stays, so German questions still find it.

A translation is kept only if it adds no number, e-mail address or URL that the original does not
contain and its length is plausible; otherwise the chunk simply has no companion. Translations are
cached on disk (.cache/translations), so re-ingesting a page costs no model call.
"""
import hashlib
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.config import settings

logger = logging.getLogger(__name__)

COMPANION_SUFFIX = "_en"
COMPANION_PREFIX = "[English translation of a German source]\n"
CACHE_DIR = settings.cache_dir / "translations"
PROMPT_VERSION = "v1"

_GERMAN = set("der die das und ist nicht mit für auf sie wir ein eine zu von dem den des im sich auch werden "
              "wird bei oder kann sind als nach aus wie über zur zum bitte ihre ihr".split())
_ENGLISH = set("the and is not with for on they we a an to of in are be this that can or as from at your you "
               "will by".split())
_WORD = re.compile(r"[a-zäöüß]+")

TRANSLATE_SYSTEM = (
    "Translate the text from a German web page or document of Trier University into English. Keep every "
    "name, number, date, time, room, e-mail address, phone number and URL exactly as written, and keep the "
    "line breaks and list structure. Do not add, explain, shorten or summarise anything. Reply with the "
    "translation only."
)

# what a translation may never invent
_NUMBER = re.compile(r"\d+")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL = re.compile(r"https?://[^\s)\]>\"']+")


def is_german(text: str) -> bool:
    words = _WORD.findall((text or "").lower())
    german = sum(w in _GERMAN for w in words)
    english = sum(w in _ENGLISH for w in words)
    return german >= 3 and german > 1.5 * english


def is_faithful(original: str, translation: str) -> bool:
    """No number, e-mail or URL that the original lacks, and a plausible length."""
    if not translation.strip():
        return False
    if not 0.5 <= len(translation) / max(len(original), 1) <= 2.0:
        return False
    for pattern in (_NUMBER, _EMAIL, _URL):
        if set(pattern.findall(translation)) - set(pattern.findall(original)):
            return False
    return True


def _post_chat(text: str) -> str:
    import httpx

    headers = {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
    response = httpx.post(
        f"{settings.llm_api_base.rstrip('/')}/chat/completions",
        headers=headers,
        json={"model": settings.llm_api_model, "temperature": 0, "max_tokens": 1500,
              "messages": [{"role": "system", "content": TRANSLATE_SYSTEM}, {"role": "user", "content": text}]},
        timeout=settings.generation_timeout_s,
    )
    response.raise_for_status()
    return (response.json()["choices"][0]["message"].get("content") or "").strip()


def translate(text: str, chat=_post_chat, cache_dir: Path = CACHE_DIR) -> str | None:
    """The checked English translation of a German text, or None (not German, model error,
    or a translation that is not faithful)."""
    if not is_german(text):
        return None
    key = hashlib.sha256(json.dumps([PROMPT_VERSION, settings.llm_api_model, text]).encode("utf-8")).hexdigest()
    cached = cache_dir / f"{key}.json"
    if cached.exists():
        translation = json.loads(cached.read_text(encoding="utf-8"))["translation"]
    else:
        try:
            translation = chat(text)
        except Exception as exc:  # noqa: BLE001 - no companion is the safe outcome
            logger.warning("Translation failed (%s: %s); the chunk keeps no English companion",
                           type(exc).__name__, exc)
            return None
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached.write_text(json.dumps({"translation": translation}), encoding="utf-8")
    if not is_faithful(text, translation):
        logger.info("Translation rejected (adds numbers/e-mails/URLs or implausible length): %r", text[:80])
        return None
    return translation


def english_companions(ids: list[str], texts: list[str], metadatas: list[dict], chat=_post_chat,
                       workers: int = 4) -> tuple[list[str], list[str], list[dict]]:
    """(ids, texts, metadatas) of English companions for the German chunks among the given ones."""
    candidates = [i for i, (cid, text) in enumerate(zip(ids, texts))
                  if not cid.endswith(COMPANION_SUFFIX) and is_german(text)]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        translations = list(pool.map(lambda i: translate(texts[i], chat), candidates))
    out_ids, out_texts, out_metadatas = [], [], []
    for i, translation in zip(candidates, translations):
        if translation is None:
            continue
        out_ids.append(f"{ids[i]}{COMPANION_SUFFIX}")
        out_texts.append(COMPANION_PREFIX + translation)
        out_metadatas.append({**metadatas[i], "language": "en", "translated_from": ids[i],
                              "dedupe_key": ids[i], "synthesized": True})
    logger.info("English companions: %d of %d German chunk(s) translated", len(out_ids), len(candidates))
    return out_ids, out_texts, out_metadatas

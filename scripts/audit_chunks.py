#!/usr/bin/env python3
"""Read-only audit of every chunk in the shared ChromaDB collection.

Looks for the kinds of damage we found before in the PDFs and web pages:
chunks that start in the middle of a word or sentence, text cut off at the end,
one word per line, words split by a line-break hyphen, broken characters,
leftover "Row: key=value" text, tiny fragments and exact duplicates.

The checks are heuristics: a flagged chunk is a chunk to LOOK AT, not proof of an
error (a table row legitimately ends without a full stop). Nothing is written to
ChromaDB.

Usage (project root):
    python scripts/audit_chunks.py                          # whole collection
    python scripts/audit_chunks.py --url-contains studiengang
    python scripts/audit_chunks.py --flag mid_word_start --flag hyphen_break
    python scripts/audit_chunks.py --show-all               # also list unflagged chunks

Output: a summary in the terminal and the full report in
logs/chunk_audit_<date>.md (every flagged chunk with its start and end).
"""
import argparse
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ------------------------------------------------------------------------- the checks
# severity: "high" = almost always real damage, "check" = often fine, look at it
FLAGS = {
    "mid_word_start": ("high", "starts inside a word (e.g. 'e Understanding', 'ule Free Elective')"),
    "lowercase_start": ("check", "first word starts with a lowercase letter"),
    "cut_off_end": ("check", "ends without . ! ? : ) or a closing quote (may be cut off)"),
    "cut_at_size_limit": ("high", "about 1000 chars long and no sentence end: probably cut by the size limit"),
    "word_per_line": ("high", "many very short lines: words or phrases split onto separate lines"),
    "hyphen_break": ("high", "word split by a line-break hyphen ('Lehrveran- staltungen')"),
    "broken_chars": ("high", "broken characters (Ã, â€, \\ufffd ...)"),
    "row_key_value": ("high", "old 'Row: key=value' PDF table text"),
    "tiny": ("check", "fewer than 8 words"),
    "duplicate": ("check", "exact same text as another chunk"),
}

_SENTENCE_END = re.compile(r"""[.!?:;)\]"'”“»…]$|https?://\S+$""")
_LIST_ITEM = re.compile(r"^\s*(?:[-*•]|\d{1,2}[.)])\s+\S")


def _is_list_item_or_heading(line: str) -> bool:
    """A last line that is a list item or a short capitalised heading / table line ends a chunk legitimately."""
    return (bool(_LIST_ITEM.match(line)) or "|" in line or " – " in line   # "<title> – <section>" line
            or (line[:1].isupper() and len(line.split()) <= 8))
_HYPHEN_BREAK = re.compile(r"\b[A-Za-zÄÖÜäöüß]{2,}-\s*\n?\s+(?!und\b|oder\b|bzw\b|and\b|or\b)[a-zäöüß]{2,}")
_BROKEN = re.compile(r"Ã.|â€|�|ï¿½|Â\s")
_ROW_KV = re.compile(r"\bRow:\s*[^\n]*=")
# "Title – Section:" prefix written by the structured chunkers; the real text starts after it
_STRUCTURED_PREFIX = re.compile(r"^[^\n]{1,200}?:\s*\n?")
_COMMON_LOWER_STARTS = {
    "e.g.", "i.e.", "z.b.", "and", "or", "but", "if", "in", "on", "at", "for", "to", "the", "a", "an",
    "und", "oder", "aber", "die", "der", "das", "ein", "eine", "im", "am", "zum", "zur", "bei", "mit",
    "von", "auf", "für", "nach", "sowie", "bzw.", "ggf.", "inkl.", "ca.", "http", "https", "www",
}


def body_text(text: str, metadata: dict) -> str:
    """The text without the structured "<title> – <section>:" prefix, if the chunk has one."""
    if metadata.get("structure_strategy") and metadata.get("document_type") == "web_page":
        m = _STRUCTURED_PREFIX.match(text)
        if m:
            return text[m.end():]
    return text


def first_word(text: str) -> str:
    m = re.search(r"\S+", text)
    return m.group(0) if m else ""


def check_chunk(text: str, metadata: dict, previous_end: str = "") -> list[str]:
    flags = []
    stripped = text.strip()
    body = body_text(stripped, metadata).strip()
    word = first_word(body)
    if word and word[0].islower() and word.lower().strip(",.;:") not in _COMMON_LOWER_STARTS:
        # a lowercase start that continues the previous chunk's last word = cut inside a word
        prev_word = previous_end.split()[-1] if previous_end.split() else ""
        if prev_word and (prev_word.lower().endswith(word.lower().rstrip(",.;:")) or len(word) <= 3):
            flags.append("mid_word_start")
        else:
            flags.append("lowercase_start")
    last_line = stripped.splitlines()[-1].strip() if stripped else ""
    if stripped and not _SENTENCE_END.search(stripped) and not _is_list_item_or_heading(last_line):
        flags.append("cut_at_size_limit" if len(stripped) >= 950 else "cut_off_end")
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if len(lines) >= 6:
        # "Label: value" field lines ("LP: 10", "Sem.: 1") are structured, not split words
        short = sum(1 for ln in lines if len(ln.split()) <= 2 and ":" not in ln)
        if short / len(lines) >= 0.5:
            flags.append("word_per_line")
    if _HYPHEN_BREAK.search(stripped):
        flags.append("hyphen_break")
    if _BROKEN.search(stripped):
        flags.append("broken_chars")
    if _ROW_KV.search(stripped):
        flags.append("row_key_value")
    if len(body.split()) < 8:
        flags.append("tiny")
    return flags


# ------------------------------------------------------------------------- loading
def load_all(collection, page_size: int = 500):
    ids, docs, metas = [], [], []
    offset = 0
    while True:
        res = collection.get(include=["documents", "metadatas"], limit=page_size, offset=offset)
        if not res["ids"]:
            break
        ids += res["ids"]
        docs += res["documents"]
        metas += [m or {} for m in res["metadatas"]]
        offset += len(res["ids"])
        if len(res["ids"]) < page_size:
            break
    return ids, docs, metas


def _chunk_order(chunk_id: str):
    """Sort key so chunks of one document come in their stored order (..._chunk2 < ..._chunk10)."""
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", chunk_id)]


def audit(ids, docs, metas):
    by_url = defaultdict(list)
    for cid, doc, md in zip(ids, docs, metas):
        by_url[md.get("url") or md.get("source") or "?"].append((cid, doc or "", md))
    text_count = Counter((doc or "").strip() for doc in docs)
    results = []
    for url, chunks in by_url.items():
        chunks.sort(key=lambda c: _chunk_order(c[0]))
        previous_end = ""
        for cid, doc, md in chunks:
            flags = check_chunk(doc, md, previous_end)
            if text_count[doc.strip()] > 1 and doc.strip():
                flags.append("duplicate")
            results.append({"id": cid, "url": url, "text": doc, "meta": md, "flags": flags})
            previous_end = doc.strip()[-80:]
    return results


def _one_line(text: str, n: int) -> str:
    return " ".join(text.split())[:n]


def _end(text: str, n: int) -> str:
    flat = " ".join(text.split())
    return flat[-n:] if len(flat) > n else flat


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url-contains", help="only chunks whose url contains this text")
    ap.add_argument("--flag", action="append", choices=sorted(FLAGS), help="only report these flags")
    ap.add_argument("--show-all", action="store_true", help="also list chunks without any flag")
    args = ap.parse_args()

    from src.config import settings
    from src.vectordb.chroma_client import get_collection

    collection = get_collection()
    ids, docs, metas = load_all(collection)
    results = audit(ids, docs, metas)
    if args.url_contains:
        results = [r for r in results if args.url_contains in r["url"]]
    if args.flag:
        for r in results:
            r["flags"] = [f for f in r["flags"] if f in args.flag]

    flagged = [r for r in results if r["flags"]]
    flag_counts = Counter(f for r in flagged for f in r["flags"])
    url_counts = Counter(r["url"] for r in flagged)
    url_totals = Counter(r["url"] for r in results)

    out = [f"# Chunk audit - collection '{settings.collection_name}' - {datetime.now():%Y-%m-%d %H:%M}",
           "", f"{len(results)} chunk(s) checked, {len(flagged)} with at least one flag.", "",
           "| flag | severity | chunks | meaning |", "|---|---|---|---|"]
    for name, (severity, meaning) in FLAGS.items():
        if flag_counts.get(name):
            out.append(f"| {name} | {severity} | {flag_counts[name]} | {meaning} |")
    out += ["", "## Flagged chunks per source", "", "| flagged / total | high | url |", "|---|---|---|"]
    for url, n in url_counts.most_common():
        high = sum(1 for r in flagged if r["url"] == url and any(FLAGS[f][0] == "high" for f in r["flags"]))
        out.append(f"| {n} / {url_totals[url]} | {high} | {url} |")
    out += ["", "## Details (high-severity flags first)", ""]
    ordered = sorted(results if args.show_all else flagged,
                     key=lambda r: (not any(FLAGS[f][0] == "high" for f in r["flags"]), r["url"], _chunk_order(r["id"])))
    for r in ordered:
        md = r["meta"]
        out += [f"### {r['id']}",
                f"- url: {r['url']}",
                f"- flags: {', '.join(r['flags']) or '-'}",
                f"- strategy: {md.get('structure_strategy', md.get('chunk_strategy', '-'))}, "
                f"type: {md.get('document_type', '-')}, chars: {len(r['text'])}",
                f"- START: `{_one_line(r['text'], 160)}`",
                f"- END: `{_end(r['text'], 160)}`", ""]

    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    path = log_dir / f"chunk_audit_{datetime.now():%Y%m%d_%H%M%S}.md"
    path.write_text("\n".join(out), encoding="utf-8")

    print(f"{len(results)} chunk(s) checked, {len(flagged)} flagged\n")
    for name, (severity, meaning) in FLAGS.items():
        if flag_counts.get(name):
            print(f"  {flag_counts[name]:>5}  {name:<18} [{severity}]  {meaning}")
    print("\nsources with the most high-severity flags:")
    high_urls = Counter(r["url"] for r in flagged if any(FLAGS[f][0] == "high" for f in r["flags"]))
    for url, n in high_urls.most_common(15):
        print(f"  {n:>4} / {url_totals[url]:<4} {url}")
    print(f"\nfull report: {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

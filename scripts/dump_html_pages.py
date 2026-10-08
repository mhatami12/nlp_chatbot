"""Download the raw HTML of every web page that is in the production collection, so the
section-aware HTML chunker (src/ingestion/structured_html.py) can be developed and
checked against the real pages offline. Read-only on ChromaDB.

Writes scratch_html/<n>.html plus scratch_html/index.json ({file: url}). scratch_html/
is scratch data - delete it when done (it is not meant for git).

Usage:  python scripts/dump_html_pages.py
"""
import json
import os
import sys
from pathlib import Path

import chromadb
import requests

HOST, PORT, PROD = "<server-ip>", 8000, "chroma_db"
OUT = Path(__file__).resolve().parent.parent / "scratch_html"


def main():
    prod = chromadb.HttpClient(host=HOST, port=PORT).get_collection(PROD)
    urls = set()
    for off in range(0, prod.count(), 500):
        for m in prod.get(include=["metadatas"], limit=500, offset=off)["metadatas"]:
            u = m.get("url", "")
            if u.startswith("http") and not u.lower().endswith(".pdf") and not m.get("synthesized"):
                urls.add(u)
    urls = sorted(urls)
    print(f"{len(urls)} web page url(s) in '{PROD}'")
    OUT.mkdir(exist_ok=True)
    index, failed = {}, []
    for i, url in enumerate(urls):
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
        except requests.RequestException as exc:
            failed.append((url, str(exc)))
            continue
        if "html" not in r.headers.get("content-type", "html").lower():
            failed.append((url, "not html: " + r.headers.get("content-type", "")))
            continue
        name = f"{i:03d}.html"
        (OUT / name).write_bytes(r.content)
        index[name] = url
    (OUT / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False))
    print(f"saved {len(index)} page(s) to {OUT}")
    for url, why in failed:
        print("  FAILED", url, "-", why)


if __name__ == "__main__":
    main()

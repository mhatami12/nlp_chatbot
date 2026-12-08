#!/usr/bin/env python3
"""Adds English companions to the German chunks already in ChromaDB (src/ingestion/translation.py).

New ingestion adds them by itself; this fills in the chunks ingested before. Only chunks without a
companion ("<id>_en") are translated, so re-running it is cheap, and translations are cached.

Usage:
    python scripts/translate_german_chunks.py              # dry run: counts + 3 sample translations
    python scripts/translate_german_chunks.py --sample 10  # dry run with 10 samples
    python scripts/translate_german_chunks.py --apply      # translate all and upsert
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion.translation import COMPANION_SUFFIX, english_companions, is_german
from src.vectordb.chroma_client import get_collection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--sample", type=int, default=3, help="dry run: how many chunks to translate as samples")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    collection = get_collection()
    data = collection.get(include=["documents", "metadatas"])
    existing = set(data["ids"])
    todo = [(cid, text, meta) for cid, text, meta in zip(data["ids"], data["documents"], data["metadatas"])
            if not cid.endswith(COMPANION_SUFFIX) and f"{cid}{COMPANION_SUFFIX}" not in existing and is_german(text)]
    print(f"{len(data['ids'])} chunks, {len(todo)} German chunk(s) without an English companion")
    if not todo:
        return

    batch = todo if args.apply else todo[:args.sample]
    ids, texts, metas = english_companions([t[0] for t in batch], [t[1] for t in batch], [t[2] for t in batch],
                                           workers=args.workers)
    print(f"{len(ids)} of {len(batch)} translated and kept (the rest failed the faithfulness check)")
    if not args.apply:
        for cid, text in zip(ids, texts):
            print("=" * 80, cid, text[:600], sep="\n")
        print("\nDry run - nothing written. Use --apply to translate and upsert all.")
        return

    embeddings = collection._embedding_function(texts)
    for start in range(0, len(ids), 200):
        end = start + 200
        collection.upsert(ids=ids[start:end], embeddings=embeddings[start:end], documents=texts[start:end],
                          metadatas=metas[start:end])
    print(f"Upserted {len(ids)} English companion(s); collection now has {collection.count()} chunks")


if __name__ == "__main__":
    main()

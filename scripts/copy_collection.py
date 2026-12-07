#!/usr/bin/env python3
"""Copies a ChromaDB collection (ids, texts, metadata and the stored embeddings) to a new collection
on the same server, e.g. to work in your own collection without affecting the shared one.

The source is only read. Embeddings are copied as they are (no re-embedding), and the target gets the
same settings as the app's collections (cosine distance, the app's embedding function). A target that
already holds chunks is refused, so nothing is overwritten by accident.

Then point the app at it in .env:   CHATBOT_COLLECTION_NAME=<target>

Usage:
    python scripts/copy_collection.py chroma_db chroma_db_naima          # dry run: counts only
    python scripts/copy_collection.py chroma_db chroma_db_naima --apply
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embeddings.embeddings import get_embedding_function
from src.vectordb.chroma_client import _build_client

BATCH = 300


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source")
    parser.add_argument("target")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if args.source == args.target:
        sys.exit("source and target must differ")

    client = _build_client()
    names = {c if isinstance(c, str) else c.name for c in client.list_collections()}
    if args.source not in names:
        sys.exit(f"collection {args.source!r} not found (have: {sorted(names)})")
    source = client.get_collection(args.source)
    total = source.count()
    print(f"source {args.source!r}: {total} chunks")
    if args.target in names and client.get_collection(args.target).count() > 0:
        sys.exit(f"STOP: target {args.target!r} already has {client.get_collection(args.target).count()} chunks")
    if not args.apply:
        print(f"Dry run - would copy {total} chunks to {args.target!r}. Use --apply.")
        return

    target = client.get_or_create_collection(name=args.target, metadata={"hnsw:space": "cosine"},
                                             embedding_function=get_embedding_function())
    for offset in range(0, total, BATCH):
        batch = source.get(limit=BATCH, offset=offset, include=["documents", "metadatas", "embeddings"])
        target.add(ids=batch["ids"], documents=batch["documents"], metadatas=batch["metadatas"],
                   embeddings=batch["embeddings"])
        print(f"  copied {min(offset + BATCH, total)}/{total}")
    print(f"target {args.target!r}: {target.count()} chunks")
    if target.count() != total:
        sys.exit("WARNING: counts differ")


if __name__ == "__main__":
    main()

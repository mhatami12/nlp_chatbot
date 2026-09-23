#!/usr/bin/env python3
"""Read-only inspection of manual-QA chunks stored in the shared ChromaDB collection.
Prints each chunk's id, full metadata, and the exact text that gets embedded/retrieved.

Connects the same way the rest of the app does (src.vectordb.chroma_client.get_collection),
so it honors CHATBOT_CHROMA_HOST/CHATBOT_CHROMA_PORT/CHATBOT_CHROMA_SSL/CHATBOT_CHROMA_API_KEY
from the environment/.env - against the shared remote instance if CHATBOT_CHROMA_HOST is
set, or the local on-disk store otherwise (see src/vectordb/chroma_client.py).

Makes no writes - c.get() only.

Usage:
    # specific ids
    python scripts/inspect_manual_qa.py --ids 1 2 5 9 23

    # all manual-qa chunks currently in the collection
    python scripts/inspect_manual_qa.py --all
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import settings
from src.vectordb.chroma_client import get_collection


def print_chunk(chunk_id: str, metadata: dict | None, text: str | None) -> None:
    print("=" * 70)
    print("chunk id:", chunk_id)
    if metadata is None:
        print("  NOT PRESENT in collection")
        return
    print("  metadata:", metadata)
    print("  text:")
    print("   ", text)
    print()


def inspect_ids(collection, entry_ids: list[str]) -> None:
    chunk_ids = [f"manual_qa_{entry_id}_chunk0" for entry_id in entry_ids]
    res = collection.get(ids=chunk_ids, include=["documents", "metadatas"])
    found = {cid: i for i, cid in enumerate(res["ids"])}
    for cid in chunk_ids:
        if cid in found:
            i = found[cid]
            print_chunk(cid, res["metadatas"][i], res["documents"][i])
        else:
            print_chunk(cid, None, None)


def inspect_all(collection) -> None:
    res = collection.get(where={"manual_qa": True}, include=["documents", "metadatas"])
    pairs = sorted(zip(res["ids"], res["metadatas"], res["documents"]), key=lambda p: p[0])
    print(f"Found {len(pairs)} manual-qa chunk(s) in the collection.\n")
    for cid, meta, doc in pairs:
        print_chunk(cid, meta, doc)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ids", nargs="+", help="manual-qa entry ids to look up, e.g. --ids 1 2 5 9 23")
    group.add_argument("--all", action="store_true", help="list every manual-qa chunk currently in the collection")
    args = parser.parse_args()

    print(f"Connected via CHATBOT_CHROMA_HOST={settings.chroma_host!r} port={settings.chroma_port} "
          f"(shared remote instance if set, else local on-disk store)\n")

    collection = get_collection()

    if args.all:
        inspect_all(collection)
    else:
        inspect_ids(collection, args.ids)

    return 0


if __name__ == "__main__":
    sys.exit(main())

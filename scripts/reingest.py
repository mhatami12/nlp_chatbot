#!/usr/bin/env python3
"""Delete the ChromaDB knowledge base and rebuild it from configured sources."""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.vectordb.chroma_client import get_collection, get_embedding_function
from src.config import settings
from src.ingestion.ingestion import run_ingestion


def reingest(force: bool = False) -> None:
    db_path = settings.db_dir

    if not force:
        collection = get_collection()
        doc_count = collection.count()
        if doc_count > 0:
            print(
                f"Knowledge base already has {doc_count} chunk(s) in {db_path!r}.\n"
                "Re-run with --force to delete and rebuild it.",
                file=sys.stderr,
            )
            sys.exit(1)

    print(f"Removing existing knowledge base at {db_path!r}...")
    get_collection.cache_clear()
    get_embedding_function.cache_clear()
    shutil.rmtree(db_path, ignore_errors=True)

    collection = get_collection()
    print("Starting ingestion (this may take several minutes while pages are crawled)...")
    result = run_ingestion(collection, settings.data_dir)

    print(
        f"Done: ingested {result.documents} document(s) "
        f"into {result.chunks} chunk(s) in {db_path!r}."
    )
    print("Restart the server if it was running so it picks up the new knowledge base.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete the existing knowledge base and rebuild it.",
    )
    args = parser.parse_args()
    reingest(force=args.force)

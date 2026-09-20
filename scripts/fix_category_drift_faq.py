#!/usr/bin/env python3
"""Targeted metadata patch for the armed category-drift auto-reingest trigger.

The admission FAQ page (https://www.uni-trier.de/en/studies/application-admission/faq)
is declared as category: admission in data_sources.yaml as of commit c5e45d8, but its
26 already-ingested chunks in the shared ChromaDB are still tagged category: contact
from an older crawl. _needs_reingestion_for_category_drift() (src/ingestion/ingestion.py)
compares these on every ensure_ingested() call and, seeing a mismatch, would trigger a
full re-ingestion of the entire collection on the next real /api/ask request.

This script patches only the `category` field on the affected chunks' metadata in
place - no re-embedding, no re-crawling, no delete+reinsert - to resync them with
data_sources.yaml without paying for a full rebuild.

Connects via src.vectordb.chroma_client.get_collection(), the same client/collection
the rest of the app uses (respects CHATBOT_CHROMA_HOST/.env), so it talks to whichever
collection the running environment is actually configured for.

Usage:
    python scripts/fix_category_drift_faq.py            # dry run (default): report only, no writes
    python scripts/fix_category_drift_faq.py --apply     # perform the metadata patch
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import settings
from src.ingestion.ingestion import (
    CHUNK_STRATEGY_VERSION,
    _needs_reingestion_for_category_drift,
)
from src.vectordb.chroma_client import get_collection

FAQ_URL = "https://www.uni-trier.de/en/studies/application-admission/faq"
STALE_CATEGORY = "contact"
CORRECT_CATEGORY = "admission"
EXCERPT_LEN = 120


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Perform the metadata patch. Without this flag, the script only reports what it would do.",
    )
    args = parser.parse_args()

    collection = get_collection()

    total_count = collection.count()
    print(f"Collection total chunk count: {total_count}")

    result = collection.get(where={"url": FAQ_URL}, include=["metadatas", "documents"])
    ids = result.get("ids") or []
    metadatas = result.get("metadatas") or []
    documents = result.get("documents") or []

    matched = [
        (chunk_id, metadata, doc)
        for chunk_id, metadata, doc in zip(ids, metadatas, documents)
        if (metadata or {}).get("category") == STALE_CATEGORY
    ]

    print(
        f"\nFound {len(ids)} total chunk(s) for url={FAQ_URL!r}; "
        f"{len(matched)} tagged category={STALE_CATEGORY!r} (target: {CORRECT_CATEGORY!r})"
    )

    strategy_mismatches = [
        (chunk_id, metadata.get("chunk_strategy"))
        for chunk_id, metadata, _ in matched
        if metadata.get("chunk_strategy") != CHUNK_STRATEGY_VERSION
    ]
    if strategy_mismatches:
        print(
            f"\nWARNING: {len(strategy_mismatches)} matched chunk(s) have a chunk_strategy "
            f"other than the current {CHUNK_STRATEGY_VERSION!r}:"
        )
        for chunk_id, strategy in strategy_mismatches:
            print(f"  {chunk_id}: chunk_strategy={strategy!r}")
    else:
        print(f"chunk_strategy confirmed unchanged ({CHUNK_STRATEGY_VERSION!r}) for all matched chunks.")

    print("\nMatched chunks:")
    for chunk_id, metadata, doc in matched:
        excerpt = (doc or "").strip().replace("\n", " ")
        if len(excerpt) > EXCERPT_LEN:
            excerpt = excerpt[:EXCERPT_LEN] + "..."
        print(f"  id={chunk_id}")
        print(f"    category={metadata.get('category')!r} chunk_strategy={metadata.get('chunk_strategy')!r} synthesized={metadata.get('synthesized')!r}")
        print(f"    text: {excerpt!r}")

    if not matched:
        print("\nNothing to patch.")
        return

    if not args.apply:
        print(
            f"\nDry run only - no writes performed. Re-run with --apply to patch "
            f"{len(matched)} chunk(s): category {STALE_CATEGORY!r} -> {CORRECT_CATEGORY!r}."
        )
        return

    print(f"\nApplying: patching category on {len(matched)} chunk(s)...")
    patch_ids = []
    patch_metadatas = []
    for chunk_id, metadata, _ in matched:
        updated_metadata = dict(metadata or {})
        updated_metadata["category"] = CORRECT_CATEGORY
        patch_ids.append(chunk_id)
        patch_metadatas.append(updated_metadata)

    collection.update(ids=patch_ids, metadatas=patch_metadatas)
    print(f"Patched {len(patch_ids)} chunk(s).")

    post_count = collection.count()
    print(f"\nCollection total chunk count after patch: {post_count}")
    if post_count != total_count:
        print(
            f"WARNING: chunk count changed ({total_count} -> {post_count}); expected no change "
            "since this patch only updates metadata."
        )

    still_drifting = _needs_reingestion_for_category_drift(collection, settings.data_sources_file)
    print(f"\n_needs_reingestion_for_category_drift() now returns: {still_drifting}")
    if still_drifting:
        print("WARNING: drift check still returns True - investigate before relying on this patch.")
    else:
        print("Category drift trigger is disarmed.")


if __name__ == "__main__":
    main()

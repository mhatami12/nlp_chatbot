import argparse
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion.ingestion import CHUNK_STRATEGY_VERSION
from src.vectordb.chroma_client import get_collection
from src.vectordb.write_log import with_timestamps

QA_FILE = Path(__file__).resolve().parent.parent / "eval_data" / "curated_manual_qa.yaml"

VALID_CATEGORIES = {
    "admission", "programs", "requirements", "tuition",
    "campus_life", "research", "contact", "general",
}

EXCERPT_LEN = 120


def load_entries(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a YAML list of entries")
    for i, entry in enumerate(data):
        missing = [k for k in ("id", "category", "question", "answer") if k not in entry]
        if missing:
            raise ValueError(f"Entry at index {i} is missing required field(s): {missing}")
    return data


def build_chunk(entry: dict) -> tuple[str, str, dict]:
    """Returns (chunk_id, chunk_text, metadata) for one QA entry."""
    entry_id = entry["id"]
    chunk_id = f"manual_qa_{entry_id}_chunk0"
    chunk_text = f"Q: {entry['question']}\nA: {entry['answer']}"
    metadata = {
        "source": f"manual-qa:{entry_id}",
        "category": entry["category"],
        "url": f"manual-qa:{entry_id}",
        "chunk_strategy": CHUNK_STRATEGY_VERSION,
        "synthesized": True,
        "manual_qa": True,
    }
    if entry.get("augmented"):
        # all paraphrases of one decomposed question: one slot in the retrieval results
        metadata["dedupe_key"] = f"manual-qa:{entry.get('variant_of') or entry_id}"
        metadata["augmented"] = True
    return chunk_id, chunk_text, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Perform the upsert. Without this flag, the script only reports what it would do.",
    )
    parser.add_argument("--file", type=Path, default=QA_FILE, help=f"Q&A YAML file (default: {QA_FILE})")
    args = parser.parse_args()
    qa_file = args.file

    entries = load_entries(qa_file)
    print(f"Loaded {len(entries)} entr(y/ies) from {qa_file}")

    unknown_categories = sorted({e["category"] for e in entries} - VALID_CATEGORIES)
    if unknown_categories:
        print(f"\nERROR: unrecognized category value(s) in {qa_file.name}: {unknown_categories}")
        print(f"Valid categories are: {sorted(VALID_CATEGORIES)}")
        sys.exit(1)

    chunks = [build_chunk(entry) for entry in entries]
    category_counts = Counter(meta["category"] for _, _, meta in chunks)

    print(f"\nCategory breakdown: {dict(sorted(category_counts.items()))}")
    print(f"chunk_strategy tag: {CHUNK_STRATEGY_VERSION!r} (live from src.ingestion.ingestion)")

    collection = get_collection()
    total_count = collection.count()
    print(f"\nCollection total chunk count (before): {total_count}")

    chunk_ids = [chunk_id for chunk_id, _, _ in chunks]
    existing = collection.get(ids=chunk_ids, include=[])
    existing_ids = set(existing.get("ids") or [])
    new_ids = [cid for cid in chunk_ids if cid not in existing_ids]

    print(
        f"\nOf {len(chunk_ids)} chunk(s): {len(new_ids)} new, "
        f"{len(existing_ids)} already present (will be overwritten in place - idempotent upsert)"
    )

    print("\nChunks that would be written:")
    for chunk_id, text, meta in chunks:
        excerpt = text.replace("\n", " ")
        if len(excerpt) > EXCERPT_LEN:
            excerpt = excerpt[:EXCERPT_LEN] + "..."
        status = "UPDATE" if chunk_id in existing_ids else "NEW"
        print(f"  [{status}] id={chunk_id} category={meta['category']!r}")
        print(f"    text: {excerpt!r}")

    if not args.apply:
        print(
            f"\nDry run only - no writes performed. Re-run with --apply to upsert "
            f"{len(chunks)} chunk(s) ({len(new_ids)} new, {len(existing_ids)} overwritten)."
        )
        return

    print(f"\nApplying: upserting {len(chunks)} chunk(s)...")
    ids = [c[0] for c in chunks]
    texts = [c[1] for c in chunks]
    metadatas = [c[2] for c in chunks]

    embedding_function = collection._embedding_function
    embeddings = embedding_function(texts)

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=with_timestamps(collection, ids, metadatas),
    )
    print(f"Upserted {len(ids)} chunk(s).")

    post_count = collection.count()
    print(f"\nCollection total chunk count (after): {post_count}")
    expected_count = total_count + len(new_ids)
    if post_count != expected_count:
        print(
            f"WARNING: chunk count is {post_count}, expected {expected_count} "
            f"({total_count} + {len(new_ids)} new); investigate."
        )


if __name__ == "__main__":
    main()

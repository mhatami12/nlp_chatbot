"""Add ONE source (a URL declared in data_sources.yaml) to the shared ChromaDB without a
full re-ingestion. Uses exactly the ingestion code path (web_loader parsing +
ingest_documents chunking/metadata), so the chunks are identical to what a full rebuild
would produce. Dry run by default: prints every chunk; --apply upserts them.

A new source does not trigger ensure_ingested()'s rebuild (no stored chunks -> no
category drift), but it is also not crawled until the next full rebuild - hence this.

Usage:
    python scripts/add_source.py <url>
    python scripts/add_source.py <url> --apply
"""
import argparse
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import settings  # noqa: E402
from src.ingestion.ingestion import ingest_documents  # noqa: E402
from src.ingestion.web_loader import CrawlTarget, _fetch_url, _parse_response  # noqa: E402
from src.vectordb.write_log import with_timestamps  # noqa: E402


class _Capture:
    """Stands in for the collection inside ingest_documents(): records the upserts."""

    def __init__(self, embedding_function):
        self._embedding_function = embedding_function
        self._client = type("C", (), {"get_max_batch_size": staticmethod(lambda: 1000)})()
        self.name = "capture"
        self.ids, self.documents, self.metadatas, self.embeddings = [], [], [], []

    def upsert(self, ids, embeddings, documents, metadatas):
        self.ids += ids
        self.documents += documents
        self.metadatas += metadatas
        self.embeddings += [list(map(float, e)) for e in embeddings]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    sources = yaml.safe_load(open(settings.data_sources_file))["sources"]
    declared = {s["url"]: s for s in sources}
    if args.url not in declared:
        sys.exit("add the url to data_sources.yaml first (with its category)")

    response = _fetch_url(args.url)
    if response is None:
        sys.exit("could not fetch the url")
    entry = declared[args.url]
    doc = _parse_response(CrawlTarget(url=args.url, category_hint=entry.get("category"),
                                      scope=entry.get("scope"), note=entry.get("note"),
                                      label=entry.get("label"), contact_name=entry.get("contact_name"),
                                      questions=tuple(entry.get("questions") or ()),
                                      exclude_sections=tuple(entry.get("exclude_sections") or ()),
                                      stop_at=entry.get("stop_at")),
                            response)
    if doc is None:
        sys.exit("no text could be extracted (or its stop_at heading is missing)")

    from src.vectordb.chroma_client import get_collection
    collection = get_collection()
    capture = _Capture(collection._embedding_function)
    ingest_documents(capture, [doc])

    prefix = doc["id"]
    foreign = [i for i, m in zip(capture.ids, capture.metadatas) if m.get("url") != args.url]
    for cid, text, meta in zip(capture.ids, capture.documents, capture.metadatas):
        print("=" * 90, cid, meta, text, sep="\n")
    print(f"\n{len(capture.ids)} chunk(s) for {args.url} (category {doc['category']!r}); "
          f"collection {settings.collection_name!r} has {collection.count()} chunks")
    if foreign:
        sys.exit(f"STOP: chunks for other urls would be written: {foreign}")
    existing = collection.get(where={"url": args.url}, include=[])["ids"]
    if existing:
        print(f"note: {len(existing)} chunk(s) of this url already exist and will be overwritten/kept: {existing[:5]}")
    if not args.apply:
        print("dry run - nothing written (use --apply)")
        return
    collection.upsert(ids=capture.ids, documents=capture.documents,
                      metadatas=with_timestamps(collection, capture.ids, capture.metadatas),
                      embeddings=capture.embeddings)
    print(f"done: collection now has {collection.count()} chunks; prefix {prefix}")


if __name__ == "__main__":
    main()

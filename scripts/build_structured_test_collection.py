"""Build a SEPARATE test collection with structured chunks for the verified PDFs.

- NEVER writes to the production collection (guarded by name).
- Copies every production chunk except the old chunks of the replaced PDFs, WITH their
  stored embeddings (read-only on production, nothing is re-crawled or re-embedded).
- Adds fresh structured chunks (src/ingestion/structured_pdf.py) for the replaced PDFs,
  embedded with the same function as production (bge-m3, normalize_embeddings=True).
- Dry run by default. --apply writes the test collection.

Usage:
    python scripts/build_structured_test_collection.py            # dry run
    python scripts/build_structured_test_collection.py --apply    # build it
    python scripts/build_structured_test_collection.py --apply --recreate
"""

import argparse
import os
import sys
import tempfile
import urllib.request

import numpy as np
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.ingestion.structured_pdf import (  # noqa: E402
    DOCUMENT_TYPES, StructureError, build_structured_chunks, chunk_id, structured_metadata)

PROD = "chroma_db"
HOST, PORT = "<server-ip>", 8000          # same shared server as production


def _download(url):
    path = os.path.join(tempfile.gettempdir(), url.rsplit("/", 1)[-1])
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="chroma_db_structured_test")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--recreate", action="store_true")
    ap.add_argument("--show", action="store_true", help="print every new chunk in full")
    args = ap.parse_args()
    if args.target == PROD:
        sys.exit(f"refusing: target '{args.target}' is the production collection")

    client = chromadb.HttpClient(host=HOST, port=PORT)
    prod = client.get_collection(PROD)
    ef = SentenceTransformerEmbeddingFunction(model_name="BAAI/bge-m3", normalize_embeddings=True)

    # 1. same embedding as production?
    probe = prod.get(limit=1, include=["documents", "embeddings"])
    stored = np.asarray(probe["embeddings"][0], dtype=float)
    fresh = np.asarray(ef([probe["documents"][0]])[0], dtype=float)
    sim = float(stored @ fresh / (np.linalg.norm(stored) * np.linalg.norm(fresh)))
    print(f"embedding check (must be ~1.0): {sim:.5f}")
    if sim < 0.99:
        sys.exit("embedding differs from production - STOP")

    # 2. new structured chunks
    new = []
    for url, doc_type in DOCUMENT_TYPES.items():
        cats = {m.get("category") for m in prod.get(where={"url": url}, include=["metadatas"])["metadatas"]}
        if len(cats) != 1:
            sys.exit(f"{url}: expected one category in production, found {cats}")
        category = cats.pop()
        try:
            chunks = build_structured_chunks(_download(url), doc_type)
        except StructureError as e:
            sys.exit(f"STOP: {e}")
        for i, (text, extra) in enumerate(chunks):
            new.append((chunk_id(url, i), text, structured_metadata(url, category, doc_type, extra)))

    # 3. everything else from production, with stored embeddings
    total = prod.count()
    copy = {"ids": [], "documents": [], "metadatas": [], "embeddings": []}
    skipped = []
    for off in range(0, total, 500):
        b = prod.get(include=["documents", "metadatas", "embeddings"], limit=500, offset=off)
        for cid, doc, m, e in zip(b["ids"], b["documents"], b["metadatas"], b["embeddings"]):
            if m.get("url") in DOCUMENT_TYPES and not m.get("synthesized"):
                skipped.append(cid)
                continue
            copy["ids"].append(cid)
            copy["documents"].append(doc)
            copy["metadatas"].append(m)
            copy["embeddings"].append([float(x) for x in e])
    all_ids = copy["ids"] + [c[0] for c in new]
    if len(all_ids) != len(set(all_ids)):
        sys.exit("duplicate ids - STOP")

    print(f"production '{PROD}': {total} chunks")
    print(f"  copied with stored embeddings: {len(copy['ids'])}")
    print(f"  old chunks of replaced PDFs left out: {len(skipped)}")
    print(f"  new structured chunks: {len(new)}")
    print(f"  -> '{args.target}' will have {len(all_ids)} chunks")
    if args.show:
        for cid, text, m in new:
            print("=" * 80, cid, m, text, sep="\n")

    if not args.apply:
        print("\ndry run - nothing written (use --apply)")
        return

    # 4. write the TEST collection only
    space = (prod.metadata or {}).get("hnsw:space")
    names = [c.name if hasattr(c, "name") else c for c in client.list_collections()]
    if args.target in names:
        if not args.recreate:
            sys.exit(f"'{args.target}' already exists - use --recreate to rebuild it")
        client.delete_collection(args.target)
    test = client.create_collection(args.target, embedding_function=ef,
                                    metadata={"hnsw:space": space} if space else None)
    for s in range(0, len(copy["ids"]), 200):
        test.add(ids=copy["ids"][s:s + 200], documents=copy["documents"][s:s + 200],
                 metadatas=copy["metadatas"][s:s + 200], embeddings=copy["embeddings"][s:s + 200])
    test.add(ids=[c[0] for c in new], documents=[c[1] for c in new], metadatas=[c[2] for c in new])
    print(f"\n'{args.target}': {test.count()} chunks (expected {len(all_ids)}), metric {space}")
    print(f"production still has {prod.count()} chunks")


if __name__ == "__main__":
    main()

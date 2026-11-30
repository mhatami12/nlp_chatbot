"""PRODUCTION: replace the plain chunks of every uni-trier.de web page in the shared
ChromaDB with the section-aware chunks of src/ingestion/structured_html.py.

Run scripts/build_structured_html_test_collection.py and compare first.

- Only plain chunks (synthesized == False) of web pages are touched; PDF chunks,
  synthesized fact chunks and manual-QA chunks stay exactly as they are.
- A page whose new chunks cannot be built safely keeps its old chunks.
- chunk_strategy stays CHUNK_STRATEGY_VERSION, so ensure_ingested() does not rebuild.
- Same embedding function as production (checked against a stored embedding first).
- Dry run by default; --apply writes. --show prints every new chunk.

Usage:
    python scripts/replace_web_page_chunks.py
    python scripts/replace_web_page_chunks.py --apply
    python scripts/replace_web_page_chunks.py --url-contains proof-of-english --show
"""
import argparse
import os
import sys

import chromadb
import numpy as np
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.web_page_chunk_plan import plan, summary  # noqa: E402
from src.ingestion.ingestion import CHUNK_STRATEGY_VERSION  # noqa: E402
from src.vectordb.write_log import delete_chunks, with_timestamps  # noqa: E402

PROD = "chroma_db"
HOST, PORT = "<server-ip>", 8000


def embedding_check(collection, ef):
    probe = collection.get(limit=1, include=["documents", "embeddings"])
    stored = np.asarray(probe["embeddings"][0], dtype=float)
    fresh = np.asarray(ef([probe["documents"][0]])[0], dtype=float)
    sim = float(stored @ fresh / (np.linalg.norm(stored) * np.linalg.norm(fresh)))
    print(f"embedding check (must be ~1.0): {sim:.5f}")
    if sim < 0.99:
        sys.exit("embedding differs from production - STOP")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--url-contains", help="only pages whose url contains this text")
    args = ap.parse_args()

    prod = chromadb.HttpClient(host=HOST, port=PORT).get_collection(PROD)
    ef = SentenceTransformerEmbeddingFunction(model_name="BAAI/bge-m3", normalize_embeddings=True)
    embedding_check(prod, ef)

    plans = plan(prod, args.url_contains)
    print(summary(plans))
    todo = [p for p in plans if not p.skipped]
    if args.show:
        for p in todo:
            for cid, text in zip(p.new_ids, p.texts):
                print("=" * 90, cid, text, sep="\n")
    before = prod.count()
    delta = sum(len(p.new_ids) - len(p.old_ids) for p in todo)
    print(f"\n'{PROD}': {before} -> {before + delta} chunks")
    if not args.apply:
        print("dry run - nothing written (use --apply)")
        return

    for i, p in enumerate(todo, 1):
        embeddings = [[float(x) for x in e] for e in ef(p.texts)]
        metadatas = with_timestamps(prod, p.new_ids, p.metadatas)
        delete_chunks(prod, p.old_ids, reason=f"replace_web_page_chunks: {p.url}")
        prod.add(ids=p.new_ids, documents=p.texts, metadatas=metadatas, embeddings=embeddings)
        print(f"  [{i}/{len(todo)}] {len(p.old_ids)} -> {len(p.new_ids)}  {p.url}")
    print(f"\ndone: {before} -> {prod.count()} chunks (expected {before + delta})")
    print(f"peek chunk_strategy: {prod.peek(1)['metadatas'][0].get('chunk_strategy')} "
          f"(must be {CHUNK_STRATEGY_VERSION})")


if __name__ == "__main__":
    main()

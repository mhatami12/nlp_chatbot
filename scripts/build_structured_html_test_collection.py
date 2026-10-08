"""Build a SEPARATE test collection in which every uni-trier.de web page has the
section-aware chunks of src/ingestion/structured_html.py; everything else is copied
from production with its stored embeddings. NEVER writes to production.

Usage:
    python scripts/build_structured_html_test_collection.py                 # dry run
    python scripts/build_structured_html_test_collection.py --apply [--recreate]
Then compare, e.g.:
    python scripts/compare_retrieval.py run  > /tmp/prod.json
    CHATBOT_COLLECTION_NAME=chroma_db_html_test python scripts/compare_retrieval.py run > /tmp/test.json
    python scripts/compare_retrieval.py diff /tmp/prod.json /tmp/test.json
"""
import argparse
import os
import sys

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.replace_web_page_chunks import HOST, PORT, PROD, embedding_check  # noqa: E402
from scripts.web_page_chunk_plan import plan, summary  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="chroma_db_html_test")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--recreate", action="store_true")
    args = ap.parse_args()
    if args.target == PROD:
        sys.exit(f"refusing: '{args.target}' is the production collection")

    client = chromadb.HttpClient(host=HOST, port=PORT)
    prod = client.get_collection(PROD)
    ef = SentenceTransformerEmbeddingFunction(model_name="BAAI/bge-m3", normalize_embeddings=True)
    embedding_check(prod, ef)

    plans = plan(prod)
    print(summary(plans))
    todo = [p for p in plans if not p.skipped]
    replaced = {cid for p in todo for cid in p.old_ids}
    total = prod.count()
    print(f"\n'{args.target}' will have {total - len(replaced) + sum(len(p.new_ids) for p in todo)} chunks "
          f"(production: {total})")
    if not args.apply:
        print("dry run - nothing written (use --apply)")
        return

    names = [c.name if hasattr(c, "name") else c for c in client.list_collections()]
    if args.target in names:
        if not args.recreate:
            sys.exit(f"'{args.target}' already exists - use --recreate")
        client.delete_collection(args.target)
    space = (prod.metadata or {}).get("hnsw:space")
    test = client.create_collection(args.target, embedding_function=ef,
                                    metadata={"hnsw:space": space} if space else None)
    for off in range(0, total, 300):
        b = prod.get(include=["documents", "metadatas", "embeddings"], limit=300, offset=off)
        keep = [i for i, cid in enumerate(b["ids"]) if cid not in replaced]
        if keep:
            test.add(ids=[b["ids"][i] for i in keep], documents=[b["documents"][i] for i in keep],
                     metadatas=[b["metadatas"][i] for i in keep],
                     embeddings=[[float(x) for x in b["embeddings"][i]] for i in keep])
    for p in todo:
        test.add(ids=p.new_ids, documents=p.texts, metadatas=p.metadatas,
                 embeddings=[[float(x) for x in e] for e in ef(p.texts)])
    print(f"\n'{args.target}': {test.count()} chunks; production still {prod.count()}")


if __name__ == "__main__":
    main()

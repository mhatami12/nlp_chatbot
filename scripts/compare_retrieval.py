"""Compare retrieval between two collections on the same questions. Read-only.

    python scripts/compare_retrieval.py run > /tmp/prod.json
    CHATBOT_COLLECTION_NAME=chroma_db_html_test python scripts/compare_retrieval.py run > /tmp/test.json
    python scripts/compare_retrieval.py diff /tmp/prod.json /tmp/test.json

"run" sends every question of eval_data/qa_test_set.json (plus a few page-specific ones)
through retrieve() - the real hybrid search -> rerank -> threshold pipeline - and prints
JSON. Like diagnose_retrieval.py it never loads the generator model and never writes.
"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

EXTRA_QUESTIONS = [
    "What are the admission requirements for the NLP master?",
    "Is an internship compulsory in the NLP programme?",
    "Who is the contact person for stays abroad in the NLP department?",
    "What are the career prospects after the NLP master?",
    "How do I register for exams?",
    "What is PORTA?",
    "Which English tests are accepted and what scores do I need?",
    "What documents do I need to upload for the application?",
]


def run():
    from llama_index.core import Settings
    from llama_index.core.llms import MockLLM
    Settings.llm = MockLLM()
    from src.config import settings
    from src.embeddings.embeddings import configure_llamaindex_embed_model
    from src.llm.model_provider import _resolve_device
    from src.retrieval.retrieval import retrieve
    from src.vectordb.chroma_client import get_collection

    configure_llamaindex_embed_model(_resolve_device(settings.device))
    collection = get_collection()
    if collection.count() == 0:
        # get_collection() is get_or_create: a missing collection silently becomes an empty one
        sys.exit(f"collection '{settings.collection_name}' is empty - was it built with --apply?")
    qa = json.load(open(Path(__file__).resolve().parent.parent / "eval_data" / "qa_test_set.json"))
    questions = [(f"qa:{x['id']}", x["question"]) for x in qa] + \
                [(f"extra:{i}", q) for i, q in enumerate(EXTRA_QUESTIONS)]
    out = {"collection": settings.collection_name, "results": {}}
    for i, (key, q) in enumerate(questions, 1):
        hits, _ = retrieve(collection, q)
        out["results"][key] = {"question": q[:200], "hits": [
            # SourceHit.distance holds the CrossEncoder rerank score here (higher = better)
            {"url": h.url, "source": h.source, "distance": round(h.distance, 4), "text": h.text[:160]} for h in hits]}
        print(f"{i}/{len(questions)}", file=sys.stderr)
    print(json.dumps(out, ensure_ascii=False, indent=1))


def diff(a_path, b_path):
    a, b = json.load(open(a_path)), json.load(open(b_path))
    A, B = a["results"], b["results"]
    keys = [k for k in A if k in B]

    def stats(R):
        best = [R[k]["hits"][0]["distance"] for k in keys if R[k]["hits"]]
        declined = sum(1 for k in keys if not R[k]["hits"])
        return declined, statistics.mean(best) if best else float("nan")

    for name, R in ((a["collection"], A), (b["collection"], B)):
        d, m = stats(R)
        print(f"{name:28s} declined (no hit): {d:3d} / {len(keys)}   "
              f"mean rerank score of the top hit (higher = better): {m:.4f}")
    changed = [k for k in keys if [h["source"] for h in A[k]["hits"]] != [h["source"] for h in B[k]["hits"]]]
    print(f"\nquestions whose retrieved chunks changed: {len(changed)} / {len(keys)}\n")
    for k in changed:
        print("=" * 100)
        print(k, "|", A[k]["question"][:150])
        for name, R in ((a["collection"], A), (b["collection"], B)):
            print(f"  -- {name}")
            for h in R[k]["hits"] or [{"distance": "-", "url": "(no hit - declined)", "text": ""}]:
                print(f"     {h['distance']}  {h['url'][-70:]}  | {' '.join(h['text'].split())[:90]}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        run()
    elif sys.argv[1:2] == ["diff"] and len(sys.argv) == 4:
        diff(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)

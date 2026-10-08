#!/usr/bin/env python3
"""Read-only diagnostic: what reaches the model for a MULTI-PART question?

Runs the real retrieval pipeline (hybrid search -> CrossEncoder rerank -> category
filter -> distance threshold, i.e. retrieve()) twice:
  1. once for the whole question, exactly as /api/ask does today;
  2. once per sub-question, as if each had been asked on its own.
Then, for every sub-question, it reports one of:
  COVERED        - what the sub-question finds on its own is also among the chunks the
                   whole question passes to the model.
  RETRIEVAL GAP  - the sub-question finds relevant chunks on its own, but none of them
                   reach the model when the whole question is asked (type 1 gap:
                   fixable by query decomposition).
  NOTHING FOUND  - nothing passes the distance threshold even when the sub-question is
                   asked alone (type 2 gap: most likely not in the sources at all).

Like scripts/diagnose_retrieval.py this never calls ensure_ingested() or
answer_question(), never writes to ChromaDB and never loads the generator model
(Settings.llm is stubbed with MockLLM).

Usage:
  python scripts/diagnose_multipart_question.py                 # built-in example question
  python scripts/diagnose_multipart_question.py "1. ... 2. ..."
  python scripts/diagnose_multipart_question.py --file question.txt
  CHATBOT_COLLECTION_NAME=chroma_db_structured_test python scripts/diagnose_multipart_question.py
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llama_index.core import Settings
from llama_index.core.llms import MockLLM

Settings.llm = MockLLM()

from src.config import settings  # noqa: E402
from src.embeddings.embeddings import configure_llamaindex_embed_model  # noqa: E402
from src.llm.model_provider import _resolve_device  # noqa: E402
from src.retrieval.multipart import decompose_question as split_sub_questions  # noqa: E402
from src.retrieval.retrieval import retrieve  # noqa: E402
from src.vectordb.chroma_client import get_collection  # noqa: E402

DEFAULT_QUESTION = (
    "I am an admitted MSc Natural Language Processing student at Trier University for the coming "
    "Winter semester. Due to a delay in my visa process, I will arrive in Trier later than the start "
    "of the semester. I would be grateful for your advice on the following points. My planned Winter "
    "modules are: - Machine Learning for Natural Language Understanding - Research Case Studies - "
    "Elements of Linguistics (Preparation Course) - Elements of Mathematics (Preparation Course) "
    "Questions about my late arrival: 1. Is it possible to follow these modules online or through "
    "lecture recordings until I arrive? 2. For Machine Learning for NLU, the module includes a "
    "practical course and a seminar. Is there an alternative way to complete the attendance or "
    "presentation requirements if I arrive late? 3. Can I still register for and take the exams in "
    "this semester if I arrive late? Are there any registration deadlines I should be aware of? "
    "4. Would it be helpful if I contacted the lecturers of these modules directly? If so, could you "
    "please share their contact details? Questions about my study plan: 5. Does the German language "
    "course (A1.1/A1.2) from the Sprachenzentrum count as a Free Elective (Freier Wahlbereich), and "
    "if so, how many credit points? 6. In which semester is Applied Linguistics usually offered? "
    "7. Can additional Computer Science electives be counted in the 20 CP of Elective Modules?"
)

def _key(hit) -> tuple[str, str]:
    return hit.source, hit.text[:80]


def _snippet(text: str, n: int = 110) -> str:
    one_line = " ".join(text.split())
    return one_line if len(one_line) <= n else one_line[: n - 1] + "…"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", help="the multi-part question (default: built-in example)")
    parser.add_argument("--file", help="read the question from a text file")
    args = parser.parse_args()
    question = Path(args.file).read_text(encoding="utf-8") if args.file else (args.question or DEFAULT_QUESTION)

    print("collection:", settings.collection_name, "| default_k:", settings.default_k,
          "| max_retrieval_distance:", settings.max_retrieval_distance)
    configure_llamaindex_embed_model(_resolve_device(settings.device))
    collection = get_collection()

    preface, subs = split_sub_questions(question)
    if not subs:
        sys.exit("No sub-questions found (no numbering and no '?').")

    # 1. the whole question, as /api/ask sees it
    whole_hits, whole_cats = retrieve(collection, question)
    whole_keys = {_key(h) for h in whole_hits}
    print("\n" + "=" * 100)
    print(f"WHOLE QUESTION -> {len(whole_hits)} chunk(s) reach the model  (categories detected: {whole_cats})")
    print("=" * 100)
    for rank, h in enumerate(whole_hits, 1):
        print(f"  #{rank} score={h.distance:.2f} [{h.category}] {h.source}")
        print(f"      {_snippet(h.text)}")
    if preface:
        print(f"\n(preface, not a sub-question: {_snippet(preface, 160)})")

    # 2. every sub-question on its own
    summary = []
    for sq in subs:
        label, sub = sq.label, sq.text
        # same k as answer_question() now uses per sub-question
        hits, _ = retrieve(collection, sub, settings.multipart_k_per_subquestion)
        overlap = [h for h in hits if _key(h) in whole_keys]
        if not hits:
            verdict = "NOTHING FOUND  (type 2: probably not in the sources)"
        elif overlap:
            verdict = "COVERED"
        else:
            verdict = "RETRIEVAL GAP  (type 1: exists, but not passed to the model)"
        summary.append((label, verdict, sub))

        print("\n" + "-" * 100)
        print(f"SUB-QUESTION {label}: {sub}")
        print(f"  -> {verdict}")
        for rank, h in enumerate(hits[:3], 1):
            mark = "also in whole-question context" if _key(h) in whole_keys else "NOT in whole-question context"
            print(f"  #{rank} score={h.distance:.2f} [{h.category}] {h.source}  ({mark})")
            print(f"      {_snippet(h.text)}")

    # 3. summary
    print("\n" + "=" * 100)
    print("SUMMARY")
    print("=" * 100)
    for label, verdict, sub in summary:
        print(f"  {label:>2}. {verdict:<62} {_snippet(sub, 60)}")
    counts = {v.split()[0]: sum(1 for _, x, _ in summary if x.split()[0] == v.split()[0]) for _, v, _ in summary}
    print("\n ", " | ".join(f"{k}: {n}" for k, n in counts.items()))


if __name__ == "__main__":
    main()

"""Scores an answer file of run_questions.py against expected key facts.

    python loadtest/score_answers.py loadtest/heldout_questions.csv loadtest/answers/heldout_before.csv

The question file has the columns id, query, expect. `expect` is a regular expression one of whose
alternatives must appear in the answer (case-insensitive), or DECLINE for a question the chatbot
should not answer (off topic). A held-out set must never be used for tuning, only for judging.
"""
import argparse
import csv
import re

DECLINED = re.compile(r"available sources don't cover this|could not find|sources do not (?:include|cover|contain|mention)"
                      r"|only have information about the University of Trier", re.IGNORECASE)


def passed(answer: str, expect: str) -> bool:
    if expect == "DECLINE":
        return bool(DECLINED.search(answer))
    return bool(re.search(expect, answer, re.IGNORECASE)) and not answer.startswith("The available sources don't cover")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("questions")
    parser.add_argument("answers", nargs="+", help="one or more answer files, scored side by side")
    args = parser.parse_args()

    with open(args.questions, encoding="utf-8", newline="") as f:
        questions = {r["id"]: r for r in csv.DictReader(f)}
    runs = []
    for path in args.answers:
        with open(path, encoding="utf-8", newline="") as f:
            runs.append({r["id"]: r["answer"] for r in csv.DictReader(f)})

    totals = [0] * len(runs)
    print("id   " + "  ".join(f"run{i + 1}" for i in range(len(runs))) + "  query")
    for qid, q in questions.items():
        marks = []
        for i, run in enumerate(runs):
            ok = passed(run.get(qid, ""), q["expect"])
            totals[i] += ok
            marks.append(" ok " if ok else "FAIL")
        print(f"{qid}  " + "  ".join(marks) + f"  {q['query']}")
    print("\n" + "  ".join(f"run{i + 1} ({p}): {t}/{len(questions)}" for i, (p, t) in enumerate(zip(args.answers, totals))))


if __name__ == "__main__":
    main()

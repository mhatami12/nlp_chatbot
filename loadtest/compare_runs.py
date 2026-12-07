"""Compares two answer files of run_questions.py question by question.

    python loadtest/compare_runs.py loadtest/answers/before.csv loadtest/answers/after.csv
    python loadtest/compare_runs.py before.csv after.csv --output loadtest/answers/comparison.csv --grep re-regist

Prints status and response-time changes and how many answers and cited sources changed, and
writes a side-by-side CSV (id, query, both answers, both sources, both times, what changed).
"""
import argparse
import csv
import re
import statistics
from pathlib import Path


def load(path: Path) -> dict[str, dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return {(row.get("id") or row["query"]): row for row in csv.DictReader(f)}


def _times(rows) -> list[float]:
    return sorted(float(r["seconds"]) for r in rows if str(r["status"]) == "200")


def _summary(times: list[float]) -> str:
    if not times:
        return "no successful answers"
    p90 = times[min(len(times) - 1, int(len(times) * 0.9))]
    return f"average {statistics.mean(times):.2f}s, median {statistics.median(times):.2f}s, 90% under {p90:.2f}s"


def _sources(row: dict) -> set[str]:
    return {s.strip() for s in (row.get("sources") or "").split("|") if s.strip()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--output", type=Path, default=None, help="default: <after>_comparison.csv")
    parser.add_argument("--grep", default=None, help="also list the questions matching this regex")
    args = parser.parse_args()

    before, after = load(args.before), load(args.after)
    common = [key for key in before if key in after]
    print(f"before: {len(before)} answers, after: {len(after)} answers, {len(common)} in both")

    for label, rows in (("before", before.values()), ("after", after.values())):
        failed = sum(1 for r in rows if str(r["status"]) != "200")
        print(f"  {label:6}: {failed} failed; {_summary(_times(rows))}")

    rows, counts = [], {"answer": 0, "sources": 0, "fixed": 0, "broken": 0}
    for key in common:
        b, a = before[key], after[key]
        changes = []
        if b["answer"].strip() != a["answer"].strip():
            changes.append("answer")
        if _sources(b) != _sources(a):
            changes.append("sources")
        ok_before, ok_after = str(b["status"]) == "200", str(a["status"]) == "200"
        if not ok_before and ok_after:
            changes.append("fixed")
        if ok_before and not ok_after:
            changes.append("broken")
        for change in changes:
            counts[change] += 1
        rows.append({
            "id": b.get("id", ""), "query": b["query"], "changed": " ".join(changes),
            "answer_before": b["answer"], "answer_after": a["answer"],
            "sources_before": b.get("sources", ""), "sources_after": a.get("sources", ""),
            "seconds_before": b["seconds"], "seconds_after": a["seconds"],
            "status_before": b["status"], "status_after": a["status"],
        })

    print(f"\nanswers changed: {counts['answer']}, cited sources changed: {counts['sources']}, "
          f"failures fixed: {counts['fixed']}, new failures: {counts['broken']}")

    if args.grep:
        pattern = re.compile(args.grep, re.IGNORECASE)
        matching = [r for r in rows if pattern.search(r["query"]) or pattern.search(r["answer_after"])]
        print(f"\n{len(matching)} questions or answers matching {args.grep!r}:")
        for r in matching:
            print(f"  [{r['id']}] {r['changed'] or 'unchanged':16} {r['query'][:90]}")

    output = args.output or args.after.with_name(f"{args.after.stem}_comparison.csv")
    with open(output, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["id"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSide-by-side: {output}")


if __name__ == "__main__":
    main()

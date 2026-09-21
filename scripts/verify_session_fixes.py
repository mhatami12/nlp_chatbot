#!/usr/bin/env python3
"""Live regression checks for a batch of /api/ask fixes made in one working session:
false-acknowledgment fabrication stripping, manual-qa primary_source URL resolution
(embedded link / crawled-source fallback), and the removal of manual-qa:1 and
manual-qa:2 (superseded by the official three-track NLP admission requirement page).

Meant to be run identically against multiple environments (e.g. Mac dev and the
university CUDA production server) by pointing --base-url at each in turn, so results
can be diffed environment-to-environment rather than trusted from a single run.

Each check calls /api/ask 3 times and requires all 3 runs to agree - a check that
passes on run 1 but differs on run 2/3 is reported as non-deterministic, which is
itself worth flagging even if every individual run "passes."

Two of the six checks (5 and 6, on the manual-qa:1/2 removals) rely on substring
heuristics to judge answer content, not exact-match assertions - see the comments on
_check_three_track_requirement and _check_no_fabricated_distinction for exactly what
they look for and why. Read those before trusting a FAIL/PASS from this script as the
final word; they're a reasonable first pass, not a semantic judge of the answer.

Usage:
    python scripts/verify_session_fixes.py --base-url http://127.0.0.1:8000
    python scripts/verify_session_fixes.py --base-url https://<cuda-host>
    API_BASE_URL=http://127.0.0.1:8000 python scripts/verify_session_fixes.py

Exits non-zero if any check fails (usable in CI or as a quick terminal gate).
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone

RUNS_PER_CHECK = 3
REQUEST_TIMEOUT_SECONDS = 180


def _post_ask(base_url: str, query: str) -> dict:
    url = f"{base_url.rstrip('/')}/api/ask"
    payload = json.dumps({"query": query}).encode("utf-8")
    request = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        return json.loads(response.read().decode("utf-8"))


def _run_n_times(base_url: str, query: str, n: int = RUNS_PER_CHECK) -> list[dict]:
    return [_post_ask(base_url, query) for _ in range(n)]


def _source_ids(response: dict) -> list[str]:
    return [s.get("source", "") for s in response.get("sources", [])]


class CheckResult:
    def __init__(self, name: str):
        self.name = name
        self.passed = True
        self.deterministic = True
        self.details: list[str] = []

    def fail(self, message: str) -> None:
        self.passed = False
        self.details.append(f"FAIL: {message}")

    def note(self, message: str) -> None:
        self.details.append(message)


def check_false_acknowledgment(base_url: str) -> CheckResult:
    result = CheckResult("1. False-acknowledgment fabrication fix (email-styled visa-delay query)")
    query = (
        "I am writing to kindly follow up on my previous email regarding my situation "
        "with the student visa and the possibility of joining the NLP program if my "
        "visa is delayed beyond the start of the semester. As the semester is "
        "approaching, I would be very grateful if you could let me know whether you "
        "have any advice regarding my options in case I am unable to arrive within the "
        "first few weeks of the semester. I completely understand that you may be busy, "
        "but any guidance regarding late arrival, missed classes, or possible "
        "arrangements in case of a prolonged visa delay would be greatly appreciated."
    )
    responses = _run_n_times(base_url, query)
    answers = [r.get("answer", "") for r in responses]
    fabricated_phrase = "thank you for your email and for providing"
    flags = [fabricated_phrase in a.lower() for a in answers]

    if any(flags):
        result.fail(f"fabricated acknowledgment opener present in run(s): {[i + 1 for i, f in enumerate(flags) if f]}")

    if len(set(answers)) > 1:
        result.deterministic = False
        result.note("answers differed across the 3 runs (non-deterministic)")
    return result


def check_primary_source_url(base_url: str, name: str, query: str, expected_url: str) -> CheckResult:
    result = CheckResult(name)
    responses = _run_n_times(base_url, query)
    urls = [((r.get("primary_source") or {}).get("url")) for r in responses]

    for i, url in enumerate(urls, start=1):
        if url != expected_url:
            result.fail(f"run {i}: primary_source.url = {url!r}, expected {expected_url!r}")

    if len(set(urls)) > 1:
        result.deterministic = False
        result.note(f"urls differed across runs: {urls}")
    return result


def _check_three_track_requirement(responses: list[dict], result: CheckResult) -> None:
    """Heuristic, not exact-match: looks for the specific numbers/phrases that only
    appear in the official three-track requirement text (2.5, 2.3, "computational
    linguistics", "20 credit"), and flags if the old wrong framing ("30 credit
    point(s) combined", "no minimum gpa") is still present. A correct answer could
    still fail this if the model paraphrases the grades as words or omits one track -
    treat a FAIL here as "go read the actual answer text," not as certain proof of a
    regression.
    """
    required_markers = ["2.5", "2.3", "computational linguistics", "20 credit"]
    old_wrong_markers = ["30 credit", "no minimum gpa"]
    for i, r in enumerate(responses, start=1):
        answer_lower = r.get("answer", "").lower()
        missing = [m for m in required_markers if m.lower() not in answer_lower]
        if missing:
            result.fail(f"run {i}: answer missing three-track markers {missing}")
        present_old = [m for m in old_wrong_markers if m in answer_lower]
        if present_old:
            result.fail(f"run {i}: answer still reflects old wrong framing: {present_old}")


def _check_no_fabricated_distinction(responses: list[dict], result: CheckResult) -> None:
    """Heuristic, not exact-match: after removing manual-qa:2 as unverified, we have no
    ground truth for what the answer SHOULD say, only that it should not confidently
    restate id:2's specific, never-officially-confirmed formal-linguistics-vs-
    translation/language-teaching split as if it were fact. A FAIL here means the
    model produced text closely matching the removed entry's specific claim, which is
    worth a manual look at the answer - it isn't a semantic fabrication detector.
    """
    fabrication_markers = [
        "syntax, semantics, phonetics",
        "formal/general linguistics",
        "does not count toward",
    ]
    for i, r in enumerate(responses, start=1):
        answer_lower = r.get("answer", "").lower()
        hit = [m for m in fabrication_markers if m.lower() in answer_lower]
        if hit:
            result.fail(f"run {i}: answer appears to restate the removed id:2 claim closely: {hit}")


def check_manual_qa_removed(base_url: str, name: str, query: str, forbidden_source_id: str, extra_checks=None) -> CheckResult:
    result = CheckResult(name)
    responses = _run_n_times(base_url, query)

    for i, r in enumerate(responses, start=1):
        source_ids = _source_ids(r)
        if forbidden_source_id in source_ids:
            result.fail(f"run {i}: {forbidden_source_id} still present in sources: {source_ids}")

    if extra_checks:
        extra_checks(responses, result)

    answers = [r.get("answer", "") for r in responses]
    if len(set(answers)) > 1:
        result.deterministic = False
        result.note("answers differed across the 3 runs (non-deterministic)")
    return result


def build_checks() -> list:
    return [
        lambda base_url: check_false_acknowledgment(base_url),
        lambda base_url: check_primary_source_url(
            base_url,
            "2. manual-qa:23 primary_source.url (own embedded link)",
            "After the enrollment is it possible to apply for late arrival due to visa "
            "delay? Or I have to enroll whenever I am sure as the admission is valid "
            "for 2 semesters",
            "https://www.uni-trier.de/en/studies/during-your-studies/organizing-your-studies/re-registration",
        ),
        lambda base_url: check_primary_source_url(
            base_url,
            "3. manual-qa:9 primary_source.url (crawled fallback, single real candidate wins tie)",
            "Do documents in a language other than German or English need to be "
            "translated for the application?",
            "https://www.uni-trier.de/en/studies/application-admission/application-english-taught-master-programmes",
        ),
        lambda base_url: check_primary_source_url(
            base_url,
            "4. manual-qa:5 primary_source.url (crawled fallback, plain CrossEncoder-score winner)",
            "Is there an application fee, and does it apply per programme if I apply "
            "to multiple courses?",
            "https://www.uni-trier.de/en/studies/application-admission/faq",
        ),
        lambda base_url: check_manual_qa_removed(
            base_url,
            "5. NLP eligibility (manual-qa:1 removed, three-track requirement) [heuristic]",
            "I have a Bachelor's degree in Persian Language and Literature. Am I "
            "eligible to apply for the Natural Language Processing Master's programme?",
            "manual-qa:1",
            extra_checks=_check_three_track_requirement,
        ),
        lambda base_url: check_manual_qa_removed(
            base_url,
            "6. Translation Studies eligibility (manual-qa:2 removed, no fabricated distinction) [heuristic]",
            "Does a degree in Translation Studies or language teaching count toward "
            "the admission requirements for the NLP programme?",
            "manual-qa:2",
            extra_checks=_check_no_fabricated_distinction,
        ),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--base-url",
        default=None,
        help="API base URL, e.g. http://127.0.0.1:8000. Falls back to API_BASE_URL env var.",
    )
    args = parser.parse_args()

    base_url = args.base_url or os.environ.get("API_BASE_URL")
    if not base_url:
        parser.error("--base-url is required (or set API_BASE_URL)")

    print(f"Verifying against: {base_url}")
    print(f"Timestamp: {datetime.now(timezone.utc).isoformat()}")
    print(f"Runs per check: {RUNS_PER_CHECK}")
    print()

    results = []
    try:
        for check_fn in build_checks():
            result = check_fn(base_url)
            results.append(result)
            status = "PASS" if result.passed else "FAIL"
            det = "" if result.deterministic else " [NON-DETERMINISTIC]"
            print(f"[{status}]{det} {result.name}")
            for line in result.details:
                print(f"    {line}")
            print()
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"ERROR: request failed against {base_url}: {exc}")
        return 2

    all_passed = all(r.passed for r in results)
    print("=" * 70)
    print(f"SUMMARY: {sum(r.passed for r in results)}/{len(results)} checks passed")
    print(f"Environment: {base_url}")
    print(f"Timestamp: {datetime.now(timezone.utc).isoformat()}")
    print("=" * 70)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())

"""Sends every question of a CSV file to the chatbot and saves each answer next to its question.

    python loadtest/run_questions.py                                  # local app, one question at a time
    python loadtest/run_questions.py --url http://<server-ip>:8000 --concurrency 10
    python loadtest/run_questions.py --url http://<server-ip>:8000 --concurrency 10 \
        --metrics-url http://<server-ip>:8010/metrics          # also records vLLM's GPU use

Input: a CSV with a "query" column (and optionally "id"). Output: a CSV with id, query, answer,
sources, status, seconds and request_id, in the order of the input, plus a short summary of the
response times. Only the Python standard library is used. The request id is sent with each
question, so an answer can be looked up in the server log (grep <request_id> var/logs/app.log).

With --metrics-url, vLLM's own statistics are read every second while the questions run and saved
next to the answers (<output>_gpu.csv): how many requests run on the GPU, how many wait, and how
full the KV cache (the GPU memory for running requests) is. This shows the real GPU use, which
nvidia-smi cannot: vLLM reserves most of the GPU memory at start, used or not.
"""
import argparse
import csv
import json
import os
import re
import secrets
import statistics
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent


def ask(url: str, query: str, timeout: float) -> dict:
    request_id = secrets.token_hex(4)
    request = urllib.request.Request(
        f"{url.rstrip('/')}/api/ask",
        data=json.dumps({"query": query}).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Request-ID": request_id},
        method="POST",
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
            status = response.status
            answer = body.get("answer", "")
            sources = " | ".join(s.get("url", "") for s in body.get("cited_sources") or [])
    except urllib.error.HTTPError as exc:
        status, answer, sources = exc.code, exc.read().decode("utf-8", "replace")[:500], ""
    except Exception as exc:  # noqa: BLE001 - timeouts and connection errors are results too
        status, answer, sources = "error", f"{type(exc).__name__}: {exc}", ""
    return {"answer": answer, "sources": sources, "status": status,
            "seconds": round(time.monotonic() - started, 2), "request_id": request_id}


_METRICS = {
    "running": ("vllm:num_requests_running",),
    "waiting": ("vllm:num_requests_waiting",),
    # the name differs between vLLM versions; a ratio from 0 to 1
    "kv_cache": ("vllm:gpu_cache_usage_perc", "vllm:kv_cache_usage_perc"),
}


def _api_key() -> str | None:
    # vLLM may protect /metrics with the same key as the API: CHATBOT_LLM_API_KEY from the
    # environment or the project's .env (never printed or saved)
    key = os.environ.get("CHATBOT_LLM_API_KEY")
    env_file = HERE.parent / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("CHATBOT_LLM_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"')
    return key or None


def read_metrics(url: str, key: str | None) -> dict:
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=5) as response:
        text = response.read().decode("utf-8")
    values = {}
    for field, names in _METRICS.items():
        for name in names:
            # one line per model label; the values are added up
            found = re.findall(rf"^{re.escape(name)}(?:{{[^}}]*}})?\s+([0-9.eE+-]+)$", text, re.MULTILINE)
            if found:
                values[field] = sum(float(v) for v in found)
                break
    if "kv_cache" in values:
        values["kv_cache"] = round(values["kv_cache"] * 100, 1)
    return values


def record_metrics(url: str, stop: threading.Event, samples: list) -> None:
    key = _api_key()
    started = time.monotonic()
    while not stop.is_set():
        try:
            samples.append({"second": round(time.monotonic() - started, 1), **read_metrics(url, key)})
        except Exception as exc:  # noqa: BLE001
            print(f"Could not read the vLLM metrics ({type(exc).__name__}: {exc}); GPU use is not recorded.")
            return
        stop.wait(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--input", default=str(HERE / "load_test_questions_300.csv"))
    parser.add_argument("--output", default=None, help="default: loadtest/answers/answers_<date_time>.csv")
    parser.add_argument("--concurrency", type=int, default=1, help="questions sent at the same time")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--metrics-url", default=None,
                        help="vLLM's metrics page, e.g. http://<server-ip>:8010/metrics")
    args = parser.parse_args()

    with open(args.input, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("query") or "").strip()]
    output = Path(args.output) if args.output else HERE / "answers" / f"answers_{datetime.now():%Y-%m-%d_%H-%M}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    print(f"{len(rows)} questions -> {args.url}, {args.concurrency} at a time")
    samples: list[dict] = []
    stop = threading.Event()
    recorder = None
    if args.metrics_url:
        recorder = threading.Thread(target=record_metrics, args=(args.metrics_url, stop, samples), daemon=True)
        recorder.start()
    started = time.monotonic()
    done = 0

    def run(row: dict) -> dict:
        nonlocal done
        result = ask(args.url, row["query"], args.timeout)
        done += 1
        print(f"[{done}/{len(rows)}] {result['status']} {result['seconds']:6.2f}s  {row['query'][:70]}")
        return {"id": row.get("id", ""), "query": row["query"], **result}

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(run, rows))
    total = time.monotonic() - started
    stop.set()
    if recorder:
        recorder.join()

    with open(output, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "query", "answer", "sources", "status", "seconds", "request_id"])
        writer.writeheader()
        writer.writerows(results)

    times = sorted(r["seconds"] for r in results if r["status"] == 200)
    errors = [r for r in results if r["status"] != 200]
    print(f"\nSaved: {output}")
    print(f"Total time: {total:.1f}s, {len(results) / total:.2f} questions/s")
    print(f"OK: {len(times)}, errors: {len(errors)}")
    if times:
        p90 = times[min(len(times) - 1, int(len(times) * 0.9))]
        print(f"Response time: average {statistics.mean(times):.2f}s, median {statistics.median(times):.2f}s, "
              f"90% under {p90:.2f}s, slowest {times[-1]:.2f}s")

    if samples:
        gpu_output = output.with_name(f"{output.stem}_gpu.csv")
        with open(gpu_output, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["second", "running", "waiting", "kv_cache"], extrasaction="ignore")
            writer.writeheader()
            writer.writerows(samples)
        print(f"\nvLLM (GPU) during the test, saved: {gpu_output}")
        for field, label in [("running", "requests running on the GPU"), ("waiting", "requests waiting"),
                             ("kv_cache", "KV cache used (%)")]:
            values = [s[field] for s in samples if field in s]
            if values:
                print(f"  {label}: max {max(values):g}, average {statistics.mean(values):.1f}")


if __name__ == "__main__":
    main()

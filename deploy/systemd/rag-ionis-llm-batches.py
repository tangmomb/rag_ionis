#!/usr/bin/env python3
"""Log each finished Mistral batch of the conversation simulator as one JSON line.

The simulator (/srv/rag_ionis_synthetic) submits two Mistral Batch jobs a day:
the night batch writes the next day's questions (22 h 30, purpose
"synthetic-rag-questions"), the day batch writes the follow-ups (12 h 30,
purpose "synthetic-rag-followups"). This script, run every 15 min by
rag-ionis-llm-batches.timer, reads the recent jobs from the Mistral API
(read only) and prints a line for each job that reached a final state since
the last run, with the tokens summed over the job's output file and an
estimated price. Alloy ships it to Loki for the Grafana row "LLM batches".
The same line is recorded in monitoring.reports (kind "llm_batch"), whose
history outlives Loki's retention.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ENV_FILE = Path("/srv/rag_ionis/.env.production")
RECORD_REPORT = Path("/srv/rag_ionis/deploy/record-report.sh")
STATE_FILE = Path("/var/lib/rag-ionis-monitoring/llm-batches-seen.json")
JOBS_URL = "https://api.mistral.ai/v1/batch/jobs"
FILES_URL = "https://api.mistral.ai/v1/files"
# Standard USD prices per million tokens: input, cached input, output (reasoning tokens are
# output tokens). docs.mistral.ai/models/mistral-large-4-0, November 2026.
PRICES_USD_PER_MILLION = {"mistral-large-4": (0.70, 0.07, 2.10), "mistral-large-latest": (0.70, 0.07, 2.10)}
# docs.mistral.ai/capabilities/batch: "a 50% discount". Assumed to apply to cached input too.
BATCH_DISCOUNT = 0.5
PHASES = {"synthetic-rag-questions": "nuit", "synthetic-rag-followups": "jour"}
FINAL = {"SUCCESS", "FAILED", "TIMEOUT_EXCEEDED", "CANCELLED"}
LOOKBACK_SECONDS = 2 * 86400
PARIS = ZoneInfo("Europe/Paris")


def api_key() -> str:
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        if line.startswith("MISTRAL_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"')
    raise SystemExit("MISTRAL_API_KEY absente de .env.production")


def get(url: str, key: str) -> bytes:
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def usage_of(job: dict, key: str) -> dict:
    """Tokens summed over the job's output file, and their estimated price (None if unknown)."""
    totals = {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
    if not job.get("output_file"):
        return totals | {"cost_usd": None}
    for line in get(f"{FILES_URL}/{job['output_file']}/content", key).decode("utf-8").splitlines():
        usage = ((json.loads(line).get("response") or {}).get("body") or {}).get("usage") or {}
        totals["prompt_tokens"] += usage.get("prompt_tokens") or 0
        totals["completion_tokens"] += usage.get("completion_tokens") or 0
        totals["cached_tokens"] += (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        totals["reasoning_tokens"] += (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    prices = PRICES_USD_PER_MILLION.get(job.get("model") or "")
    cost = None
    if prices:
        uncached = totals["prompt_tokens"] - totals["cached_tokens"]
        cost = BATCH_DISCOUNT * (
            uncached * prices[0] + totals["cached_tokens"] * prices[1] + totals["completion_tokens"] * prices[2]
        ) / 1_000_000
    return totals | {"cost_usd": None if cost is None else round(cost, 6)}


def recent_jobs(key: str) -> list[dict]:
    after = datetime.fromtimestamp(time.time() - LOOKBACK_SECONDS, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    jobs, page = [], 0
    while True:
        request = urllib.request.Request(
            f"{JOBS_URL}?page={page}&page_size=100&created_after={after}",
            headers={"Authorization": f"Bearer {key}", "Accept": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.load(response)
        jobs += body.get("data") or []
        if not body.get("data") or len(jobs) >= (body.get("total") or 0):
            return jobs
        page += 1


def clock_seconds(epoch: int | None) -> int | None:
    """Seconds since midnight, Paris time: Grafana's "clocks" unit shows it as hh:mm:ss."""
    if epoch is None:
        return None
    moment = datetime.fromtimestamp(epoch, PARIS)
    return moment.hour * 3600 + moment.minute * 60 + moment.second


def line_for(job: dict, phase: str, usage: dict) -> dict:
    sent, done = job.get("created_at"), job.get("completed_at")
    return {
        "event": "llm_batch",
        "phase": phase,
        "job_id": job["id"],
        "status": job["status"],
        "model": job.get("model"),
        "requested": job.get("total_requests") or 0,
        "received": job.get("succeeded_requests") or 0,
        "failed": job.get("failed_requests") or 0,
        "sent_at": datetime.fromtimestamp(sent, PARIS).isoformat() if sent else None,
        "received_at": datetime.fromtimestamp(done, PARIS).isoformat() if done else None,
        "sent_clock_s": clock_seconds(sent),
        "received_clock_s": clock_seconds(done),
        "duration_s": done - sent if sent and done else None,
        **usage,
    }


def report_status(line: dict) -> str:
    """monitoring.reports status: ok, anomaly when some requests failed, failed when the job did."""
    if line["status"] != "SUCCESS":
        return "failed"
    return "anomaly" if line["failed"] else "ok"


def record(line: dict) -> None:
    """Store the line in monitoring.reports. Best effort: the Loki line is already written."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8") as metrics:
        json.dump(line, metrics, ensure_ascii=False)
        metrics.flush()
        try:
            result = subprocess.run(
                ["/usr/bin/bash", str(RECORD_REPORT), "llm_batch", report_status(line), metrics.name],
                capture_output=True, text=True, timeout=60, check=False,
            )
            error = result.stderr.strip() if result.returncode else ""
        except (OSError, subprocess.TimeoutExpired) as exc:
            error = f"{type(exc).__name__}: {exc}"
    if error:
        print(f"Batch {line['job_id']} not recorded in monitoring.reports: {error[:300]}", file=sys.stderr)


def main() -> None:
    first_run = not STATE_FILE.exists()
    seen = set() if first_run else set(json.loads(STATE_FILE.read_text(encoding="utf-8")))
    key = api_key()
    jobs = recent_jobs(key)
    for job in sorted(jobs, key=lambda item: item.get("created_at") or 0):
        phase = PHASES.get((job.get("metadata") or {}).get("purpose"))
        if phase is None or job["status"] not in FINAL or job["id"] in seen:
            continue
        seen.add(job["id"])
        # First run: remember past jobs without logging them, since Loki would
        # date them now instead of when they ran.
        if not first_run:
            try:
                usage = usage_of(job, key)
            except Exception as exc:  # the batch is still logged, without its tokens
                usage = {"usage_error": f"{type(exc).__name__}: {exc}"[:200]}
            line = line_for(job, phase, usage)
            print(json.dumps(line, ensure_ascii=False), flush=True)
            record(line)
    recent = {job["id"] for job in jobs}
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(sorted(seen & recent)), encoding="utf-8")


if __name__ == "__main__":
    main()

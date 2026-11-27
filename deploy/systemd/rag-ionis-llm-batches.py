#!/usr/bin/env python3
"""Log each finished Mistral batch of the conversation simulator as one JSON line.

The simulator (/srv/rag_ionis_synthetic) submits two Mistral Batch jobs a day:
the night batch writes the next day's questions (22 h 30, purpose
"synthetic-rag-questions"), the day batch writes the follow-ups (12 h 30,
purpose "synthetic-rag-followups"). This script, run every 15 min by
rag-ionis-llm-batches.timer, reads the recent jobs from the Mistral API
(read only) and prints a line for each job that reached a final state since
the last run. Alloy ships it to Loki for the Grafana row "LLM batches".
"""

from __future__ import annotations

import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ENV_FILE = Path("/srv/rag_ionis/.env.production")
STATE_FILE = Path("/var/lib/rag-ionis-monitoring/llm-batches-seen.json")
JOBS_URL = "https://api.mistral.ai/v1/batch/jobs"
PHASES = {"synthetic-rag-questions": "nuit", "synthetic-rag-followups": "jour"}
FINAL = {"SUCCESS", "FAILED", "TIMEOUT_EXCEEDED", "CANCELLED"}
LOOKBACK_SECONDS = 2 * 86400
PARIS = ZoneInfo("Europe/Paris")


def api_key() -> str:
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        if line.startswith("MISTRAL_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"')
    raise SystemExit("MISTRAL_API_KEY absente de .env.production")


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


def line_for(job: dict, phase: str) -> dict:
    sent, done = job.get("created_at"), job.get("completed_at")
    return {
        "event": "llm_batch",
        "phase": phase,
        "job_id": job["id"],
        "status": job["status"],
        "requested": job.get("total_requests") or 0,
        "received": job.get("succeeded_requests") or 0,
        "failed": job.get("failed_requests") or 0,
        "sent_at": datetime.fromtimestamp(sent, PARIS).isoformat() if sent else None,
        "received_at": datetime.fromtimestamp(done, PARIS).isoformat() if done else None,
        "sent_clock_s": clock_seconds(sent),
        "received_clock_s": clock_seconds(done),
        "duration_s": done - sent if sent and done else None,
    }


def main() -> None:
    first_run = not STATE_FILE.exists()
    seen = set() if first_run else set(json.loads(STATE_FILE.read_text(encoding="utf-8")))
    jobs = recent_jobs(api_key())
    for job in sorted(jobs, key=lambda item: item.get("created_at") or 0):
        phase = PHASES.get((job.get("metadata") or {}).get("purpose"))
        if phase is None or job["status"] not in FINAL or job["id"] in seen:
            continue
        seen.add(job["id"])
        # First run: remember past jobs without logging them, since Loki would
        # date them now instead of when they ran.
        if not first_run:
            print(json.dumps(line_for(job, phase), ensure_ascii=False), flush=True)
    recent = {job["id"] for job in jobs}
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(sorted(seen & recent)), encoding="utf-8")


if __name__ == "__main__":
    main()

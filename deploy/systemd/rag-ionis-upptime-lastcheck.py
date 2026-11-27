#!/usr/bin/env python3
"""Log when Upptime last checked the public sites, as one JSON line.

Upptime runs on a GitHub Actions schedule ("*/5 * * * *") that GitHub, on a
free plan, delays or skips: in practice it runs a few times a day. Its public
summary has no check time, so this script asks the GitHub API for the last
completed run of the Uptime CI workflow (public repository, no token needed:
the timer calls it 6 times an hour, under the 60 unauthenticated calls per
hour). Alloy ships the line to Loki for the Grafana panel "Dernier check
Upptime".
"""

from __future__ import annotations

import json
import time
import urllib.request
from datetime import datetime

RUNS_URL = (
    "https://api.github.com/repos/tangmomb/status/actions/workflows/uptime.yml/runs"
    "?status=completed&per_page=1"
)


def main() -> None:
    line: dict = {"event": "upptime_last_check"}
    try:
        request = urllib.request.Request(
            RUNS_URL,
            headers={"Accept": "application/vnd.github+json", "User-Agent": "rag-ionis-monitoring"},
        )
        with urllib.request.urlopen(request, timeout=20) as response:
            runs = json.load(response)["workflow_runs"]
        if not runs:
            line["error"] = "no completed run"
        else:
            run = runs[0]
            started = datetime.fromisoformat(run["run_started_at"].replace("Z", "+00:00"))
            line.update(
                last_run_at=run["run_started_at"],
                last_run_epoch=int(started.timestamp()),
                age_minutes=round((time.time() - started.timestamp()) / 60),
                conclusion=run["conclusion"],
                run_url=run["html_url"],
            )
    except (OSError, ValueError, KeyError) as exc:
        line["error"] = f"{type(exc).__name__}: {exc}"[:300]
    print(json.dumps(line, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

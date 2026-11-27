#!/usr/bin/env python3
"""Log the Docker health of the RAG containers as one JSON line.

Docker runs the healthchecks itself (docker-compose.prod.yml) but keeps only
the last five results in the container state. This script reads that state
once a minute (rag-ionis-container-health.timer) and prints it to the journal,
so Alloy ships a history to Loki for the Grafana panel and alert.

It runs no check of its own: it only reports what Docker last measured.
"""

from __future__ import annotations

import json
import subprocess

PROJECT = "rag_ionis"
SERVICES = ("postgres", "api", "phoenix")


def container_state(service: str) -> dict:
    ids = subprocess.run(
        [
            "docker", "ps", "--all", "--quiet",
            "--filter", f"label=com.docker.compose.project={PROJECT}",
            "--filter", f"label=com.docker.compose.service={service}",
        ],
        capture_output=True, text=True, check=True, timeout=20,
    ).stdout.split()
    if not ids:
        return {"status": "missing"}
    raw = subprocess.run(
        ["docker", "inspect", "--format", "{{json .State}}", ids[0]],
        capture_output=True, text=True, check=True, timeout=20,
    ).stdout
    state = json.loads(raw)
    health = state.get("Health")
    if not state.get("Running"):
        return {"status": state.get("Status", "stopped")}
    if not health:
        return {"status": "no_healthcheck"}
    result = {"status": health["Status"], "failing_streak": health.get("FailingStreak", 0)}
    last = (health.get("Log") or [None])[-1]
    if last:
        result["exit"] = last.get("ExitCode")
        if last.get("ExitCode"):
            result["output"] = (last.get("Output") or "").strip()[:300]
    return result


def main() -> None:
    line: dict = {"event": "container_health"}
    unhealthy = 0
    for service in SERVICES:
        try:
            state = container_state(service)
        except (subprocess.SubprocessError, ValueError) as exc:
            state = {"status": "unknown", "output": f"{type(exc).__name__}: {exc}"[:300]}
        healthy = state["status"] == "healthy"
        # "starting" lasts a few seconds after a deploy: not counted as a failure.
        if not healthy and state["status"] != "starting":
            unhealthy += 1
        line[service] = state["status"]
        line[f"{service}_ok"] = 1 if healthy else 0
        for key in ("exit", "failing_streak", "output"):
            if key in state:
                line[f"{service}_{key}"] = state[key]
    line["unhealthy"] = unhealthy
    print(json.dumps(line, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

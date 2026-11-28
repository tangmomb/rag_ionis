from __future__ import annotations

import json

from .support.environment import load_project_env
from .update_runs import run_stats_only
from .update_runs import PROJECT_ROOT


def main() -> None:
    load_project_env(PROJECT_ROOT)
    metrics = run_stats_only()
    print(
        "Mise a jour des stats terminee: "
        f"{metrics['videos_updated']} video(s), "
        f"{metrics['stats_snapshots']} snapshot(s), "
        f"{metrics['errors_count']} erreur(s)."
    )
    print(json.dumps(stats_update_event(metrics), separators=(",", ":")))


def stats_update_event(metrics: dict) -> dict:
    """JSONL line read by the Grafana dashboard; the sentence above stays for journalctl."""
    return {
        "event": "stats_update",
        "videos_updated": int(metrics["videos_updated"]),
        "stats_snapshots": int(metrics["stats_snapshots"]),
        "errors": int(metrics["errors_count"]),
    }


if __name__ == "__main__":
    main()

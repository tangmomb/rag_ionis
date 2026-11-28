from __future__ import annotations

import json

from .support.environment import load_project_env
from .update_runs import run_videos_only
from .update_runs import PROJECT_ROOT


def main() -> None:
    load_project_env(PROJECT_ROOT)
    metrics = run_videos_only()
    print(
        "Mise a jour des videos terminee: "
        f"{metrics['new_videos']} nouvelle(s), "
        f"{metrics['pipeline_videos_completed']} pipeline(s) termine(s), "
        f"{metrics['errors_count']} erreur(s)."
    )
    print(json.dumps(videos_update_event(metrics), separators=(",", ":")))


def videos_update_event(metrics: dict) -> dict:
    """JSONL line read by the Grafana dashboard; the sentence above stays for journalctl."""
    return {
        "event": "videos_update",
        "new_videos": int(metrics["new_videos"]),
        "pipelines_completed": int(metrics["pipeline_videos_completed"]),
        "errors": int(metrics["errors_count"]),
    }


if __name__ == "__main__":
    main()

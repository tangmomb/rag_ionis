from __future__ import annotations

from .support.environment import load_project_env
from .support.task_events import failed_event, print_event
from .update_runs import run_videos_only
from .update_runs import PROJECT_ROOT


def main() -> None:
    try:
        load_project_env(PROJECT_ROOT)
        metrics = run_videos_only()
    except BaseException as exc:
        # The run still fails for systemd (e-mail, Healthchecks): only the line is added.
        line = failed_event("videos_update", exc)
        if line:
            print_event(line)
        raise
    print(
        "Mise a jour des videos terminee: "
        f"{metrics['new_videos']} nouvelle(s), "
        f"{metrics['pipeline_videos_completed']} pipeline(s) termine(s), "
        f"{metrics['errors_count']} erreur(s)."
    )
    print_event(videos_update_event(metrics))


def videos_update_event(metrics: dict) -> dict:
    """JSONL line read by the Grafana dashboard; the sentence above stays for journalctl."""
    return {
        "event": "videos_update",
        "status": "ok",
        "new_videos": int(metrics["new_videos"]),
        "pipelines_completed": int(metrics["pipeline_videos_completed"]),
        "errors": int(metrics["errors_count"]),
    }


if __name__ == "__main__":
    main()

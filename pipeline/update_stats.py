from __future__ import annotations

from .support.environment import load_project_env
from .support.task_events import failed_event, print_event
from .update_runs import run_stats_only
from .update_runs import PROJECT_ROOT


def main() -> None:
    try:
        load_project_env(PROJECT_ROOT)
        metrics = run_stats_only()
    except BaseException as exc:
        # The run still fails for systemd (e-mail, Healthchecks): only the line is added.
        line = failed_event("stats_update", exc)
        if line:
            print_event(line)
        raise
    print(
        "Mise a jour des stats terminee: "
        f"{metrics['videos_updated']} video(s), "
        f"{metrics['stats_snapshots']} snapshot(s), "
        f"{metrics['errors_count']} erreur(s)."
    )
    print_event(stats_update_event(metrics))


def stats_update_event(metrics: dict) -> dict:
    """JSONL line read by the Grafana dashboard; the sentence above stays for journalctl."""
    return {
        "event": "stats_update",
        "status": "ok",
        "videos_updated": int(metrics["videos_updated"]),
        "stats_snapshots": int(metrics["stats_snapshots"]),
        "errors": int(metrics["errors_count"]),
    }


if __name__ == "__main__":
    main()

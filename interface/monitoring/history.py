"""Historique public du recall, de la fidélité et des batchs LLM, lu dans monitoring.reports.

Sert les courbes de la FAQ et du dashboard Grafana. Ne renvoie que des agrégats
(dates, scores, statut, commit testé, tokens et prix des batchs) : ni message,
ni question, ni donnée d'utilisateur. Le résultat
est gardé en mémoire quelques minutes, la table ne changeant qu'une fois par jour.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any

from fastapi import APIRouter, Response

router = APIRouter()

CACHE_SECONDS = 300
HISTORY_DAYS = 365
_cache: dict[str, Any] = {"at": 0.0, "value": None}
_lock = threading.Lock()
# Fields of an llm_batch report served to Grafana, one series per phase of the simulator.
LLM_BATCH_PHASES = ("nuit", "jour")
LLM_BATCH_NUMBERS = (
    "requested", "received", "failed", "sent_clock_s", "received_clock_s", "duration_s",
    "prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens", "cost_usd",
)


def _number(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _threshold(name: str, default: float) -> float:
    value = _number(os.getenv(name))
    return value if value is not None and 0 < value <= 1 else default


def history_from_rows(rows: list[tuple[Any, str, str, dict[str, Any]]]) -> dict[str, Any]:
    """Shape (created_at, kind, status, metrics) rows into chart series."""
    recall: list[dict[str, Any]] = []
    faithfulness: list[dict[str, Any]] = []
    traffic_faithfulness: list[dict[str, Any]] = []
    llm_batches: dict[str, list[dict[str, Any]]] = {phase: [] for phase in LLM_BATCH_PHASES}
    for created_at, kind, status, metrics in rows:
        metrics = metrics or {}
        if kind == "llm_batch" and metrics.get("phase") in llm_batches:
            llm_batches[metrics["phase"]].append(
                {
                    # When the batch ended (the report is written up to 15 min later).
                    "at": metrics.get("received_at") or created_at.isoformat(),
                    "status": status,
                    "model": metrics.get("model"),
                    **{name: _number(metrics.get(name)) for name in LLM_BATCH_NUMBERS},
                }
            )
        elif kind in {"recall", "recall_gate"} and status != "failed":
            value = _number(metrics.get("video_recall"))
            if value is not None:
                tag = str(metrics.get("image_tag") or "")
                recall.append(
                    {
                        "at": created_at.isoformat(),
                        "kind": kind,
                        "status": status,
                        "video_recall": value,
                        "chunk_recall": _number(metrics.get("chunk_recall")),
                        "commit": tag[:7] or None,
                    }
                )
        elif kind == "quality" and status != "failed":
            canary = _number(metrics.get("canary_faithfulness"))
            traffic = _number(metrics.get("traffic_faithfulness"))
            report = {
                "at": created_at.isoformat(),
                "day": metrics.get("day"),
                "status": status,
                "traffic_faithfulness": traffic,
                "traffic_judged": metrics.get("traffic_judged"),
                # The judge's own batch (traffic, plus the canary on Saturdays); absent before 2026-11-29.
                "judge_cost_usd": _number(metrics.get("judge_cost_usd")),
            }
            if canary is not None:
                faithfulness.append(
                    {
                        **report,
                        "canary_faithfulness": canary,
                        "canary_relevance": _number(metrics.get("canary_relevance")),
                        "canary_full_dataset": metrics.get("canary_full_dataset") is True,
                        "canary_asked": metrics.get("canary_asked"),
                        "canary_judged": metrics.get("canary_judged"),
                        "canary_video_recall": _number(metrics.get("canary_video_recall")),
                        "canary_chunk_recall": _number(metrics.get("canary_chunk_recall")),
                    }
                )
            if traffic is not None:
                traffic_faithfulness.append(
                    {**report, "traffic_relevance": _number(metrics.get("traffic_relevance"))}
                )
    return {
        "recall": recall,
        "faithfulness": faithfulness,
        "traffic_faithfulness": traffic_faithfulness,
        "canary_comparison": canary_comparison(faithfulness),
        "llm_batches": llm_batches,
        "thresholds": {
            "recall": _threshold("GOLDEN_DATASET_MIN_RECALL", 0.80),
            "faithfulness": _threshold("QUALITY_MIN_FAITHFULNESS", 0.80),
        },
    }


# A weekly canary runs every Saturday; the previous one is at least this old.
PREVIOUS_CANARY_MIN_DAYS = 5
CANARY_METRICS = {
    "recall": (("canary_video_recall", "Recall vidéo"), ("canary_chunk_recall", "Recall chunks")),
    "judge": (("canary_faithfulness", "Fidélité"), ("canary_relevance", "Pertinence")),
}


def canary_comparison(points: list[dict[str, Any]]) -> dict[str, Any]:
    """Latest full weekly canary next to the one of the week before.

    Only full-dataset runs count: a partial canary asks other questions, so its
    scores are not comparable. Each metric becomes one row {metric, current,
    previous}, ready for a grouped bar chart.
    """
    from datetime import datetime, timedelta

    runs = [point for point in points if point.get("canary_full_dataset")]
    current = runs[-1] if runs else None
    previous = None
    if current is not None:
        limit = datetime.fromisoformat(current["at"]) - timedelta(days=PREVIOUS_CANARY_MIN_DAYS)
        earlier = [point for point in runs[:-1] if datetime.fromisoformat(point["at"]) <= limit]
        previous = earlier[-1] if earlier else None
    result: dict[str, Any] = {
        "current_at": current["at"] if current else None,
        "previous_at": previous["at"] if previous else None,
    }
    for group, metrics in CANARY_METRICS.items():
        result[group] = [
            {
                "metric": label,
                "current": current.get(key) if current else None,
                "previous": previous.get(key) if previous else None,
            }
            for key, label in metrics
        ]
    return result


def load_history() -> dict[str, Any]:
    from interface.backend.database import connect_database

    with connect_database() as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT to_regclass('monitoring.reports')")
            if cursor.fetchone()[0] is None:
                return history_from_rows([])
            cursor.execute(
                """
                SELECT created_at, kind, status, metrics
                FROM monitoring.reports
                WHERE kind IN ('recall', 'recall_gate', 'quality', 'llm_batch')
                  AND created_at >= now() - make_interval(days => %s)
                ORDER BY created_at
                """,
                (HISTORY_DAYS,),
            )
            return history_from_rows(cursor.fetchall())


@router.get("/api/monitoring/history")
def monitoring_history(response: Response) -> dict[str, Any]:
    # Public aggregates only: any site (the portfolio) may read them, without
    # credentials. The rest of the API keeps its strict CORS origins.
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Cache-Control"] = f"public, max-age={CACHE_SECONDS}"
    with _lock:
        if _cache["value"] is not None and time.monotonic() - _cache["at"] < CACHE_SECONDS:
            return _cache["value"]
    try:
        value = load_history()
    except Exception as exc:
        print(f"[monitoring] history unavailable: {exc}", file=sys.stderr, flush=True)
        return {**history_from_rows([]), "error": "historique indisponible"}
    with _lock:
        _cache.update(at=time.monotonic(), value=value)
    return value

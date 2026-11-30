"""Installe dans Grafana Cloud les alertes et le dashboard « santé » du RAG IONIS.

Ce que le script crée ou met à jour (idempotent, on le relance après une modification) :
  - le dossier « RAG IONIS » ;
  - le point de contact e-mail « rag-ionis-email » ;
  - le groupe d'alertes « rag-ionis », évalué toutes les 5 min sur les logs Loki ;
  - le dashboard « RAG IONIS — santé » : trafic, erreurs et latence (Loki),
    canari et fidélité dans le temps (/api/monitoring/history, via Infinity).

Les alertes passent directement par le point de contact (routage simplifié de la
règle) : la politique de notification du stack n'est pas modifiée.

Prérequis côté Grafana Cloud :
  - un compte de service avec le rôle Editor et son jeton ;
  - le plugin Infinity installé (catalogue des plugins) pour les courbes de qualité ;
    sans lui, le dashboard est créé sans ces deux panneaux.

Lancement depuis le poste de dev :

    export GRAFANA_URL=https://<stack>.grafana.net GRAFANA_TOKEN=glsa_...
    export RAG_IONIS_ALERT_EMAIL=...
    python deploy/grafana/apply_grafana.py

    python deploy/grafana/apply_grafana.py --dry-run   # affiche le JSON, n'envoie rien
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import urllib.error
import urllib.request
from functools import partial
from html import escape
from pathlib import Path
from typing import Any

FOLDER_UID = "rag-ionis"
FOLDER_TITLE = "RAG IONIS"
RULE_GROUP = "rag-ionis"
CONTACT_POINT = "rag-ionis-email"
DASHBOARD_UID = "rag-ionis-health"
INFINITY_TYPE = "yesoreyeram-infinity-datasource"
HISTORY_URL = os.getenv("RAG_IONIS_HISTORY_URL", "https://ionis.tanguym.fr/api/monitoring/history")
RUNBOOK_URL = "https://github.com/tangmomb/rag_ionis/blob/master/docs/exploitation.md"

API = '{app="rag-ionis", service="api"}'
# One JSON line a minute from deploy/systemd/rag-ionis-container-health.py.
HEALTH = '{app="rag-ionis", unit="rag-ionis-container-health.service"}'
HEALTH_SERVICES = (("postgres", "Postgres"), ("api", "API"), ("phoenix", "Phoenix"))
# Nightly backup (rag-ionis-backup.sh, VPS only) and weekly restore test logs.
BACKUP = '{app="rag-ionis", unit="rag-ionis-backup.service"}'
RESTORE = '{app="rag-ionis", unit="rag-ionis-monitor@restore.service"}'
# Content updates (deploy/run-scheduled-update.sh): weekly videos, stats every 3 days.
UPDATE_VIDEOS = '{app="rag-ionis", unit="rag-ionis-update@videos.service"}'
UPDATE_STATS = '{app="rag-ionis", unit="rag-ionis-update@stats.service"}'
# One JSONL line per task run (one compact object with `event` and `status`, ok or failed).
# Transition, à retirer après le 2027-01-05 (30 jours après un déploiement d'ici au
# 2026-12-06 ; sinon décaler):
# - the `legacy` arguments: the old free-text sentences, read with `or` after the JSON;
# - in the JSON filters, the first JSONL format (28/11): `backup_done`, `report_recorded`
#   and `videos_update` / `stats_update` without `status` (`status=""` matches a missing field).
VIDEOS_SUMMARY = r"terminee: (?P<new>[0-9]+) nouvelle\(s\), (?P<done>[0-9]+) pipeline\(s\) termine\(s\), (?P<err>[0-9]+) erreur"
STATS_SUMMARY = r"terminee: (?P<videos>[0-9]+) video\(s\), (?P<snaps>[0-9]+) snapshot\(s\), (?P<err>[0-9]+) erreur"
# History panels look further back than the dashboard's 24 h: these tasks run weekly.
HISTORY_WINDOW = "30d"
# One JSON line per finished simulator batch, from deploy/systemd/rag-ionis-llm-batches.py.
# One JSON line every 10 min from deploy/systemd/rag-ionis-upptime-lastcheck.py.
UPPTIME_LASTCHECK = '{app="rag-ionis", unit="rag-ionis-upptime-lastcheck.service"}'

# --------------------------------------------------------------------------- alertes


def _rule(
    uid: str,
    title: str,
    expr: str,
    *,
    window_seconds: int,
    evaluator: str,
    threshold: float,
    summary: str,
    runbook: str,
    pending: str = "0s",
    no_data: str = "OK",
) -> dict[str, Any]:
    """Une règle Grafana-managed : requête Loki instantanée, dernière valeur, seuil."""
    return {
        "uid": uid,
        "title": title,
        "condition": "C",
        "data": [
            {
                "refId": "A",
                "queryType": "instant",
                "relativeTimeRange": {"from": window_seconds, "to": 0},
                "datasourceUid": "${loki}",
                "model": {"refId": "A", "expr": expr, "queryType": "instant", "instant": True},
            },
            {
                "refId": "B",
                "datasourceUid": "__expr__",
                "model": {"refId": "B", "type": "reduce", "expression": "A", "reducer": "last"},
            },
            {
                "refId": "C",
                "datasourceUid": "__expr__",
                "model": {
                    "refId": "C",
                    "type": "threshold",
                    "expression": "B",
                    "conditions": [{"evaluator": {"type": evaluator, "params": [threshold]}}],
                },
            },
        ],
        # Sans ligne correspondante, Loki ne renvoie aucune série : pas d'erreur = OK,
        # sauf pour la règle qui surveille justement l'absence de logs.
        "noDataState": no_data,
        "execErrState": "Error",
        "for": pending,
        "labels": {"app": "rag-ionis"},
        "annotations": {
            "summary": summary,
            "description": runbook,
            "runbook_url": RUNBOOK_URL,
        },
        "notification_settings": {"receiver": CONTACT_POINT},
    }


def alert_rules() -> list[dict[str, Any]]:
    return [
        _rule(
            "rag-ionis-api-5xx",
            "API : réponses 5xx",
            f"sum(count_over_time({API} | status >= 500 [15m]))",
            window_seconds=900,
            evaluator="gt",
            threshold=2,
            summary="Au moins 3 réponses 5xx de l'API en 15 min.",
            runbook="Grafana Explore : {app=\"rag-ionis\", service=\"api\"} | status >= 500, "
            "puis la trace Phoenix via trace_id. Runbook : « Site ou API en panne ».",
        ),
        _rule(
            "rag-ionis-rag-failed",
            "RAG : questions en échec",
            f'sum(count_over_time({API} | rag_event="rag_failed" [30m]))',
            window_seconds=1800,
            evaluator="gt",
            threshold=1,
            summary="Au moins 2 questions en échec (rag_failed) en 30 min.",
            runbook="Le champ error de la ligne de log donne la cause (fournisseur LLM, base, quota). "
            "Ouvrir la trace Phoenix correspondante.",
        ),
        _rule(
            "rag-ionis-rate-limited",
            "API : beaucoup de questions refusées",
            f"sum(count_over_time({API} | status = 429 [1h]))",
            window_seconds=3600,
            evaluator="gt",
            threshold=20,
            summary="Plus de 20 questions refusées (limite par IP ou budget) en 1 h.",
            runbook="Un robot ou le budget quotidien atteint. "
            "Runbook : « Un utilisateur reçoit Limite … atteinte ou budget ».",
        ),
        _rule(
            "rag-ionis-logs-absent",
            "Logs : plus rien reçu",
            'sum(count_over_time({app="rag-ionis", source="systemd"} [26h]))',
            window_seconds=93600,
            evaluator="lt",
            threshold=1,
            no_data="Alerting",
            summary="Aucun log des tâches systemd depuis 26 h.",
            runbook="Le rapport du matin écrit chaque jour : soit l'agent Alloy est arrêté "
            "(docker ps, profil observability), soit les tâches ne tournent plus (healthchecks). "
            "Runbook : « Logs absents de Grafana ».",
        ),
        _rule(
            "rag-ionis-container-unhealthy",
            "Docker : conteneur en mauvaise santé",
            f"sum(count_over_time({HEALTH} | json | unhealthy > 0 [10m]))",
            window_seconds=600,
            evaluator="gt",
            threshold=4,
            summary="Postgres, l'API ou Phoenix en échec de healthcheck au moins 5 min sur les 10 dernières.",
            runbook=f"Grafana Explore : {HEALTH} | json | unhealthy > 0 donne le conteneur et la sortie "
            "du check (champ <service>_output). Sur le VPS : docker ps, puis docker logs du conteneur.",
        ),
    ]


def rule_group(loki_uid: str) -> dict[str, Any]:
    rules = json.loads(json.dumps(alert_rules()).replace("${loki}", loki_uid))
    for rule in rules:
        rule.update(folderUID=FOLDER_UID, ruleGroup=RULE_GROUP)
    return {"title": RULE_GROUP, "folderUid": FOLDER_UID, "interval": 300, "rules": rules}


def contact_point(addresses: str) -> dict[str, Any]:
    return {
        "uid": CONTACT_POINT,
        "name": CONTACT_POINT,
        "type": "email",
        "settings": {"addresses": addresses},
        "disableResolveMessage": False,
    }


# --------------------------------------------------------------------------- dashboard


def _loki(uid: str) -> dict[str, str]:
    return {"type": "loki", "uid": uid}


def _target(uid: str, expr: str, legend: str = "", instant: bool = False) -> dict[str, Any]:
    return {
        "refId": "A",
        "datasource": _loki(uid),
        "expr": expr,
        "legendFormat": legend,
        "queryType": "instant" if instant else "range",
    }


ALERTS_HEIGHT = 14
# Container health and Upptime share the row under the stats.
HEALTH_ROW_HEIGHT = 6
UPPTIME_SUMMARY_URL = "https://raw.githubusercontent.com/tangmomb/status/master/history/summary.json"


def _stat(
    uid: str, title: str, expr: str, x: int, w: int = 4, unit: str = "short", red_above: float | None = None,
) -> dict:
    steps = [{"color": "green", "value": None}]
    if red_above is not None:
        steps.append({"color": "red", "value": red_above})
    return {
        "type": "stat",
        "title": title,
        "gridPos": {"x": x, "y": 0, "w": w, "h": 4},
        "datasource": _loki(uid),
        "targets": [_target(uid, expr, instant=True)],
        "fieldConfig": {
            "defaults": {"unit": unit, "noValue": "0", "thresholds": {"mode": "absolute", "steps": steps}},
            "overrides": [],
        },
        "options": {"reduceOptions": {"calcs": ["lastNotNull"]}, "colorMode": "value", "graphMode": "none"},
    }


def _health_timeline(uid: str, y: int) -> dict:
    """One band per container: green when Docker reports it healthy, red otherwise."""
    targets = [
        {
            **_target(
                uid,
                f'max_over_time({HEALTH} | json ok="{service}_ok" | __error__="" | unwrap ok [$__interval]) by ()',
                label,
            ),
            "refId": chr(ord("A") + index),
        }
        for index, (service, label) in enumerate(HEALTH_SERVICES)
    ]
    return {
        "type": "state-timeline",
        "title": "Santé des conteneurs",
        "gridPos": {"x": 0, "y": y, "w": 12, "h": HEALTH_ROW_HEIGHT},
        "datasource": _loki(uid),
        "interval": "1m",
        "targets": targets,
        "fieldConfig": {
            "defaults": {
                "color": {"mode": "thresholds"},
                "thresholds": {"mode": "absolute", "steps": [{"color": "red", "value": None}, {"color": "green", "value": 1}]},
                "mappings": [
                    {"type": "value", "options": {"1": {"text": "healthy", "color": "green"}, "0": {"text": "en échec", "color": "red"}}},
                ],
                "custom": {"fillOpacity": 80, "lineWidth": 0},
            },
            "overrides": [],
        },
        "options": {"showValue": "never", "mergeValues": True, "rowHeight": 0.8, "legend": {"showLegend": False}},
    }


def _upptime_panel(infinity_uid: str, y: int) -> dict:
    """Upptime's own summary (public status repo), refreshed by its GitHub Actions."""
    datasource = {"type": INFINITY_TYPE, "uid": infinity_uid}
    columns = [
        ("name", "Service", "string"),
        ("status", "État", "string"),
        ("uptimeDay", "Dispo 24 h", "string"),
        ("uptimeWeek", "Dispo 7 j", "string"),
        ("uptimeMonth", "Dispo 30 j", "string"),
        ("timeDay", "Réponse 24 h", "number"),
    ]
    return {
        "type": "table",
        "title": "Upptime : accès depuis l'extérieur",
        "gridPos": {"x": 12, "y": y, "w": 12, "h": HEALTH_ROW_HEIGHT},
        "datasource": datasource,
        "targets": [
            {
                "refId": "A",
                "datasource": datasource,
                "type": "json",
                "source": "url",
                "format": "table",
                "parser": "backend",
                "url": UPPTIME_SUMMARY_URL,
                "url_options": {"method": "GET"},
                "root_selector": "",
                "columns": [{"selector": s, "text": text, "type": kind} for s, text, kind in columns],
            }
        ],
        "fieldConfig": {
            "defaults": {"custom": {"align": "left"}},
            "overrides": [
                {
                    "matcher": {"id": "byName", "options": "État"},
                    "properties": [
                        {"id": "custom.cellOptions", "value": {"type": "color-background"}},
                        {
                            "id": "mappings",
                            "value": [
                                {
                                    "type": "value",
                                    "options": {
                                        "up": {"text": "en ligne", "color": "green"},
                                        "degraded": {"text": "lent", "color": "orange"},
                                        "down": {"text": "en panne", "color": "red"},
                                    },
                                }
                            ],
                        },
                    ],
                },
                {"matcher": {"id": "byName", "options": "Réponse 24 h"}, "properties": [{"id": "unit", "value": "ms"}]},
            ],
        },
        "options": {"showHeader": True, "cellHeight": "sm"},
    }


def _upptime_last_check(uid: str) -> dict:
    """Start time of the last Upptime run, shown as "x hours ago"."""
    expr = (
        f'max_over_time({UPPTIME_LASTCHECK} | json t="last_run_epoch" | __error__="" '
        "| unwrap t [1h]) by () * 1000"
    )
    return {
        "type": "stat",
        "title": "Dernier check Upptime",
        "gridPos": {"x": 21, "y": 0, "w": 3, "h": HEALTH_ROW_HEIGHT},
        "datasource": _loki(uid),
        "targets": [_target(uid, expr, instant=True)],
        "fieldConfig": {
            "defaults": {"unit": "dateTimeFromNow", "noValue": "inconnu", "color": {"mode": "fixed", "fixedColor": "text"}},
            "overrides": [],
        },
        "options": {"reduceOptions": {"calcs": ["lastNotNull"]}, "colorMode": "value", "graphMode": "none", "textMode": "value"},
    }


def _canary_comparison_panel(infinity_uid: str, title: str, group: str) -> dict:
    """Grouped bars: latest weekly canary next to the previous week's (from /api/monitoring/history)."""
    datasource = {"type": INFINITY_TYPE, "uid": infinity_uid}
    return {
        "type": "barchart",
        "title": title,
        "gridPos": {"x": 0, "y": 0, "w": 12, "h": 8},
        "datasource": datasource,
        "targets": [
            {
                "refId": "A",
                "datasource": datasource,
                "type": "json",
                "source": "url",
                "format": "table",
                "parser": "backend",
                "url": HISTORY_URL,
                "url_options": {"method": "GET"},
                "root_selector": f"canary_comparison.{group}",
                "columns": [
                    {"selector": "metric", "text": "Mesure", "type": "string"},
                    {"selector": "previous", "text": "Canari de la semaine précédente", "type": "number"},
                    {"selector": "current", "text": "Dernier canari", "type": "number"},
                ],
            }
        ],
        "fieldConfig": {
            "defaults": {"unit": "percentunit", "min": 0, "max": 1, "decimals": 0, "noValue": "pas encore mesuré",
                         "custom": {"fillOpacity": 85, "lineWidth": 0}},
            "overrides": [
                {"matcher": {"id": "byName", "options": "Canari de la semaine précédente"},
                 "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": "#8e8e8e"}}]},
                {"matcher": {"id": "byName", "options": "Dernier canari"},
                 "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": "blue"}}]},
            ],
        },
        "options": {
            "xField": "Mesure",
            "orientation": "vertical",
            "showValue": "always",
            "groupWidth": 0.6,
            "barWidth": 0.9,
            "legend": {"showLegend": True, "displayMode": "list", "placement": "bottom"},
            "tooltip": {"mode": "multi"},
        },
    }


def _history_target(infinity_uid: str, root: str, columns: list[tuple[str, str]]) -> dict:
    """Infinity query of one series of /api/monitoring/history, dated by its `at` field."""
    datasource = {"type": INFINITY_TYPE, "uid": infinity_uid}
    return {
        "refId": "A",
        "datasource": datasource,
        "type": "json",
        "source": "url",
        "format": "table",
        "parser": "backend",
        "url": HISTORY_URL,
        "url_options": {"method": "GET"},
        "root_selector": root,
        "columns": [{"selector": "at", "text": "Date", "type": "timestamp"}]
        + [{"selector": selector, "text": text, "type": "number"} for selector, text in columns],
    }


def _history_price_stat(infinity_uid: str, title: str, root: str, field: str) -> dict:
    """The latest `field` (USD) of a series of /api/monitoring/history."""
    return {
        "type": "stat",
        "title": title,
        "gridPos": {"x": 0, "y": 0, "w": 4, "h": 8},
        "datasource": {"type": INFINITY_TYPE, "uid": infinity_uid},
        "targets": [_history_target(infinity_uid, root, [(field, "Prix")])],
        "fieldConfig": {
            "defaults": {
                "unit": "currencyUSD", "decimals": 3, "noValue": "inconnu",
                "thresholds": {"mode": "absolute", "steps": [{"color": "text", "value": None}]},
            },
            "overrides": [],
        },
        "options": {
            "reduceOptions": {"calcs": ["lastNotNull"], "fields": "/^Prix$/"},
            "colorMode": "value", "graphMode": "none", "textMode": "value",
        },
    }


# Charts with one point per day or per week: over the dashboard's default 24 h they would show
# "Data outside time range". They keep their own window, whatever range the dashboard shows:
# a month for the daily judge and the weekly canary, a week for the nightly and daily batches.
HISTORY_WINDOW = "30d"
BATCH_WINDOW = "7d"


def _batch_panels(infinity_uid: str, phase: str, label: str) -> list[dict]:
    """One point per batch, from the llm_batch reports of monitoring.reports: requests sent and
    answers received, send and receive time of day, then the estimated price of the last batch."""
    datasource = {"type": INFINITY_TYPE, "uid": infinity_uid}
    root = f"llm_batches.{phase}"
    counts = _timeseries(
        f"{label} : questions demandées et reçues",
        {"x": 0, "y": 0, "w": 12, "h": 7},
        datasource,
        [_history_target(infinity_uid, root, [("requested", "Demandées"), ("received", "Reçues")])],
        custom=HOURLY_LINE,
        min=0,
        decimals=0,
    ) | {"timeFrom": BATCH_WINDOW}
    times = _timeseries(
        f"{label} : heure d'envoi et de réception",
        {"x": 12, "y": 0, "w": 12, "h": 7},
        datasource,
        [_history_target(infinity_uid, root, [("sent_clock_s", "Envoi"), ("received_clock_s", "Réception")])],
        # Seconds since Paris midnight, shown as HH:mm:ss: a batch ends within a minute.
        unit="clocks",
        custom=HOURLY_LINE,
    ) | {"timeFrom": BATCH_WINDOW}
    price = _history_price_stat(infinity_uid, f"{label} : prix estimé du dernier batch", root, "cost_usd")
    return [counts, times, price]


def _json(selector: str, condition: str) -> str:
    """JSON log lines matching a LogQL label filter expression."""
    return f'{selector} | json | __error__="" | {condition}'


def _last_line_time(lines: str, window: str) -> str:
    """Timestamp (ms) of the last of `lines` (a LogQL log query), for a "x hours ago" stat."""
    return (
        f"max_over_time({lines} "
        "| label_format ts=`{{ __timestamp__ | unixEpoch }}` "
        f"| unwrap ts [{window}]) by ()"
    )


def _last_time(new: str, legacy: str, window: str) -> str:
    """_last_line_time of the JSONL lines, else of the old text lines (transition)."""
    return f"({_last_line_time(new, window)} or {_last_line_time(legacy, window)}) * 1000"


def _count(new: str, legacy: str, window: str) -> str:
    """Number of JSONL lines, else of old text lines (transition), 0 if none."""
    return (
        f"sum(count_over_time({new} [{window}])) "
        f"or sum(count_over_time({legacy} [{window}])) or vector(0)"
    )


def _status_stat(uid: str, title: str, expr: str, ok_text: str, bad_text: str) -> dict:
    """Green ok_text when expr >= 1 (a success was logged), red bad_text at 0."""
    return {
        "type": "stat",
        "title": title,
        "gridPos": {"x": 0, "y": 0, "w": 4, "h": 4},
        "datasource": _loki(uid),
        "targets": [_target(uid, expr, instant=True)],
        "fieldConfig": {
            "defaults": {
                "noValue": bad_text,
                "thresholds": {"mode": "absolute", "steps": [{"color": "red", "value": None}, {"color": "green", "value": 1}]},
                "mappings": [
                    {"type": "range", "options": {"from": 1, "to": 1e12, "result": {"text": ok_text}}},
                    {"type": "value", "options": {"0": {"text": bad_text}}},
                ],
            },
            "overrides": [],
        },
        "options": {"reduceOptions": {"calcs": ["lastNotNull"]}, "colorMode": "background", "graphMode": "none", "textMode": "value"},
    }


def _value_stat(uid: str, title: str, expr: str, unit: str, no_value: str = "inconnu", red_above: float | None = None) -> dict:
    steps = [{"color": "text", "value": None}]
    if red_above is not None:
        steps = [{"color": "green", "value": None}, {"color": "red", "value": red_above}]
    return {
        "type": "stat",
        "title": title,
        "gridPos": {"x": 0, "y": 0, "w": 3, "h": 4},
        "datasource": _loki(uid),
        "targets": [_target(uid, expr, instant=True)],
        "fieldConfig": {
            "defaults": {"unit": unit, "noValue": no_value, "thresholds": {"mode": "absolute", "steps": steps}},
            "overrides": [],
        },
        "options": {"reduceOptions": {"calcs": ["lastNotNull"]}, "colorMode": "value", "graphMode": "none", "textMode": "value"},
    }


def _backup_panels(uid: str) -> list[dict]:
    backup_ok = _json(BACKUP, '((event="backup" and status="ok") or event="backup_done")')
    legacy_done = f'{BACKUP} |= "terminée"'
    restore = _json(RESTORE, '(event="restore" or (event="report_recorded" and kind="restore"))')

    backup_failed = _json(BACKUP, 'event="backup" and status="failed"')

    def size(field: str, file: str) -> str:
        legacy = f'{BACKUP} |= "{file} : " | regexp "{file} : (?P<size>[0-9]+) octets" | unwrap size'
        return (
            f"last_over_time({backup_ok} | unwrap {field} [26h]) by () "
            f"or last_over_time({legacy} [26h]) by ()"
        )

    return [
        _value_stat(uid, "Dernière sauvegarde réussie", _last_time(backup_ok, legacy_done, "30d"), "dateTimeFromNow"),
        _status_stat(
            uid, "Sauvegarde des dernières 26 h", _count(backup_ok, legacy_done, "26h"),
            "réussie", "absente ou en échec",
        ),
        _value_stat(
            uid, "Échecs sur 7 jours",
            # The failure is a field of the task's own line; the e-mail has no line of its own.
            f"sum(count_over_time({backup_failed} [7d])) or vector(0)",
            "short", no_value="0", red_above=1,
        ),
        _value_stat(uid, "Base Postgres", size("postgres_dump_bytes", "postgres.dump"), "decbytes"),
        _value_stat(uid, "Base Phoenix", size("phoenix_db_bytes", "phoenix.db"), "decbytes"),
        _value_stat(
            uid, "Dernier test de restauration",
            _last_time(restore, f'{RESTORE} |= "Report recorded: restore"', "30d"), "dateTimeFromNow",
        ),
        _status_stat(
            uid, "Test de restauration (8 j)",
            _count(f'{restore} | status="ok"', f'{RESTORE} |= "Report recorded: restore (ok)"', "8d"),
            "réussi", "absent ou en échec",
        ),
    ]


def _content_update_panels(uid: str) -> list[dict]:
    videos = _json(UPDATE_VIDEOS, 'event="videos_update" and (status="ok" or status="")')
    stats = _json(UPDATE_STATS, 'event="stats_update" and (status="ok" or status="")')

    def last(lines: str, field: str, selector: str, pattern: str, legacy_field: str) -> str:
        legacy = f'{selector} |= "terminee" | regexp `{pattern}` | unwrap {legacy_field}'
        return (
            f"last_over_time({lines} | unwrap {field} [{HISTORY_WINDOW}]) by () "
            f"or last_over_time({legacy} [{HISTORY_WINDOW}]) by ()"
        )

    def last_video(field: str, legacy_field: str) -> str:
        return last(videos, field, UPDATE_VIDEOS, VIDEOS_SUMMARY, legacy_field)

    def last_stats(field: str, legacy_field: str) -> str:
        return last(stats, field, UPDATE_STATS, STATS_SUMMARY, legacy_field)

    return [
        _value_stat(
            uid, "Dernière mise à jour des vidéos",
            _last_time(videos, f'{UPDATE_VIDEOS} |= "terminee"', HISTORY_WINDOW), "dateTimeFromNow",
        ),
        _value_stat(uid, "Nouvelles vidéos", last_video("new_videos", "new"), "short"),
        _value_stat(uid, "Vidéos traitées", last_video("pipelines_completed", "done"), "short"),
        _value_stat(uid, "Erreurs (vidéos)", last_video("errors", "err"), "short", red_above=1),
        _value_stat(
            uid, "Dernière mise à jour des stats",
            _last_time(stats, f'{UPDATE_STATS} |= "terminee"', HISTORY_WINDOW), "dateTimeFromNow",
        ),
        _value_stat(uid, "Vidéos suivies", last_stats("videos_updated", "videos"), "short"),
        _value_stat(uid, "Erreurs (stats)", last_stats("errors", "err"), "short", red_above=1),
    ]


# Straight segments between visible points, for the one-point-per-hour charts.
HOURLY_LINE = {"drawStyle": "line", "lineInterpolation": "linear", "lineWidth": 2, "fillOpacity": 0,
               "showPoints": "always", "pointSize": 6}


def _timeseries(title: str, grid: dict, datasource: dict, targets: list, unit: str = "short", **defaults) -> dict:
    return {
        "type": "timeseries",
        "title": title,
        "gridPos": grid,
        "datasource": datasource,
        "targets": targets,
        "fieldConfig": {"defaults": {"unit": unit, **defaults}, "overrides": []},
        "options": {"legend": {"displayMode": "list", "placement": "bottom"}, "tooltip": {"mode": "multi"}},
    }


def _quality_panel(infinity_uid: str, title: str, root: str, columns: list[tuple[str, str]], x: int) -> dict:
    datasource = {"type": INFINITY_TYPE, "uid": infinity_uid}
    target = {
        "refId": "A",
        "datasource": datasource,
        "type": "json",
        "source": "url",
        "format": "table",
        "parser": "backend",
        "url": HISTORY_URL,
        "url_options": {"method": "GET"},
        "root_selector": root,
        "columns": [{"selector": "at", "text": "Date", "type": "timestamp"}]
        + [{"selector": selector, "text": text, "type": "number"} for selector, text in columns],
    }
    return _timeseries(
        title,
        {"x": x, "y": 13 + HEALTH_ROW_HEIGHT, "w": 12, "h": 8},
        datasource,
        [target],
        unit="percentunit",
        min=0,
        max=1,
        custom={"drawStyle": "line", "showPoints": "always", "spanNulls": True, "thresholdsStyle": {"mode": "line+area"}},
        thresholds={"mode": "absolute", "steps": [{"color": "red", "value": None}, {"color": "transparent", "value": 0.8}]},
    ) | {"timeFrom": HISTORY_WINDOW}


JUDGE_PRICE_TITLE = "LLM juge : prix estimé du dernier batch"


REPO_ROOT = Path(__file__).resolve().parents[2]
NIGHT_PROMPT_TITLE = "Prompt du batch de nuit (questions du lendemain)"
DAY_PROMPT_TITLE = "Prompt du batch de jour (relances)"
JUDGE_TRAFFIC_PROMPT_TITLE = "Prompt du LLM juge (trafic réel)"
JUDGE_CANARY_PROMPT_TITLE = "Prompt du LLM juge (canari)"


def _source_constant(path: str, name: str) -> str:
    """A string constant of a module, read without importing it (no Mistral or pipeline needed)."""
    tree = ast.parse((REPO_ROOT / path).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"{name} introuvable dans {path}")


def _block(text: str) -> str:
    """Text as the body of a YAML block scalar under `content: |`."""
    return "\n".join(f"      {line}" if line else "" for line in text.strip().splitlines())


def _request_yaml(comment: str, settings: list[str], prompt: str, user_comment: str, user_content: str,
                  answer_comment: str, answer: str) -> str:
    """One Mistral request and a real answer, as YAML. A one-line user message stays inline."""
    if "\n" in user_content:
        user = f"  - role: user  # {user_comment}\n    content: |\n{_block(user_content)}\n"
    else:
        user = f"  - role: user  # {user_comment}\n    content: '{user_content}'\n"
    return (
        f"# {comment}\n"
        + "".join(f"{setting}\n" for setting in settings)
        + "messages:\n"
        "  - role: system\n"
        "    content: |\n"
        f"{_block(prompt)}\n"
        f"{user}"
        f"  - role: assistant  # {answer_comment}\n"
        "    content: |\n"
        f"{_block(answer)}\n"
    )


def _batch_request_yaml(comment: str, prompt: str, user_comment: str, user_content: str,
                        response_format: str, answer_comment: str, answer: str) -> str:
    """One Mistral Batch request of the simulator and a real answer. The prompt and the model are
    read from the simulator's source; the other settings mirror chat_request() in
    generate_synthetic_questions. The answer is copied by hand from a run on the VPS."""
    model = _source_constant("utils/model_embedding/generate_synthetic_questions.py", "MODEL")
    settings = [f"model: {model}", "temperature: 0.7", f"response_format: {response_format}"]
    return _request_yaml(comment, settings, prompt, user_comment, user_content, answer_comment, answer)


def _request_html(request_yaml: str) -> str:
    """The YAML in a monospace block, coloured like Grafana's code editor (keys blue, values green,
    comments grey), except the assistant message (the answer), all in orange."""
    html_escape = partial(escape, quote=False)
    request, answer = request_yaml.split("  - role: assistant", 1)

    def coloured(code: str) -> str:
        match = re.fullmatch(r"(\s*)(- )?(\w+)(:)(.*)", code)
        if not match:  # a line of a block scalar: part of the value
            return f'<span style="color:#7ec699">{html_escape(code)}</span>' if code.strip() else code
        indent, dash, key, colon, value = match.groups()
        if value.strip() and value.strip() != "|":
            value = f'<span style="color:#7ec699">{html_escape(value)}</span>'
        return (
            f'{indent}{dash or ""}<span style="color:#6cb6ff">{key}</span>{colon}{value}'
        )

    def lines(text: str, highlight: bool) -> str:
        out = []
        for line in text.splitlines():
            if line.startswith("# "):
                code, gap, comment = "", "", line[2:]
            else:
                code, gap, comment = line.partition("  # ")
            html = coloured(code) if highlight else html_escape(code)
            if gap or line.startswith("# "):
                html += f'<span style="color:#8e8e8e;font-style:italic">{"  " if gap else ""}# {html_escape(comment)}</span>'
            out.append(html)
        return "\n".join(out)

    return (
        '<pre style="margin:0;padding:0;background:none;border:none;font-size:12px;white-space:pre-wrap;word-break:normal;overflow-wrap:break-word">'
        f"{lines(request, highlight=True)}\n"
        f'<span style="color:#ff9830">{html_escape("  - role: assistant")}</span>'
        f'<span style="color:#ff9830">{lines(answer, highlight=False)}</span>'
        "</pre>"
    )


def _batch_prompt_panels() -> list[dict]:
    night = _batch_request_yaml(
        "Envoyée à 22 h 30, une requête par conversation simulée (30).",
        _source_constant("utils/model_embedding/generate_synthetic_questions.py", "SYSTEM_PROMPT"),
        "JSON : une vidéo tirée au sort par conversation",
        '{"video": "<titre de la vidéo>", "chunks": ["<passage 1>", "<passage 2>", "…"]}',
        "text",
        "exemple de réponse",
        "Quels sont les principaux avantages pour les étudiants de participer au Forum Entreprises "
        "organisé par Ionis-STM ?",
    )
    day = _batch_request_yaml(
        "Envoyée à 12 h 30, une requête par conversation encore ouverte (30 au plus).",
        _source_constant("utils/model_embedding/simulate_rag_users.py", "FOLLOWUP_PROMPT"),
        "JSON : l'échange du matin",
        '{"question_initiale": "<question du matin>", "chunks_envoyes_par_le_systeme": '
        '["<passage>", "…"], "reponse_initiale": "<réponse du RAG>"}',
        "json_object",
        "exemple de réponse",
        '{"question": "Quels sont les avantages pour les entreprises de participer au Forum Entreprises '
        "d'Ionis-STM ?\"}",
    )
    return [_request_panel(NIGHT_PROMPT_TITLE, night), _request_panel(DAY_PROMPT_TITLE, day)]


def _request_panel(title: str, request_yaml: str) -> dict:
    return {
        "type": "text",
        "title": title,
        "gridPos": {"x": 0, "y": 0, "w": 24, "h": 9},
        # HTML rather than the code editor: the editor colours by syntax only, and the answer
        # must stand out from the request.
        "options": {"mode": "html", "content": _request_html(request_yaml)},
    }


def _judge_request_yaml(comment: str, answer: str) -> str:
    """The LLM judge's Mistral Batch request (judge_batch() in interface/monitoring/quality.py)
    and a real answer. The prompt and the model are read from that source; the
    answer is copied by hand from a Phoenix annotation."""
    source = "interface/monitoring/quality.py"
    settings = [
        f"model: {_source_constant(source, 'DEFAULT_JUDGE_MODEL')}  # QUALITY_JUDGE_MODEL s'il est défini",
        "response_format: json_schema  # quality_judgment : fidelite, pertinence, explication",
    ]
    user = (
        "=== Message envoyé au modèle ===\n"
        "<message reçu par le LLM qui a répondu : les sources numérotées [S1], [S2]…, puis la question>\n"
        "\n"
        "=== Réponse de l'assistant ===\n"
        "<réponse du RAG>"
    )
    # FAITHFULNESS_SCORES and RELEVANCE_SCORES in quality.py: how the words become the percentage.
    scoring = (
        "\n# Le juge répond par des mots, convertis en score : fidele / pertinente = 1, "
        "partiellement_fidele / partiellement_pertinente = 0,5, non_fidele / hors_sujet = 0."
        "\n# Le pourcentage affiché est la moyenne de ces scores sur les réponses jugées ; "
        "le seuil de 80 % porte sur la fidélité."
    )
    return _request_yaml(
        comment + scoring, settings, _source_constant(source, "JUDGE_SYSTEM_PROMPT"),
        "texte : la question, les sources et la réponse jugée", user, "exemple de réponse", answer,
    )


def _judge_answer(faithfulness: str, relevance: str, explanation: str) -> str:
    return json.dumps(
        {"fidelite": faithfulness, "pertinence": relevance, "explication": explanation},
        ensure_ascii=False, indent=2,
    )


def _judge_prompt_panels() -> list[dict]:
    traffic = _judge_request_yaml(
        "Envoyée à 4 h, une requête par question du trafic réel de la veille.",
        _judge_answer(
            "fidele", "pertinente",
            "Toutes les affirmations de la réponse (responsabilité marketing des produits matures, plans "
            "stratégique et opérationnel, campagnes, budgets, projets transverses, coordination, contacts "
            "internes et externes) sont directement appuyées par les propos d'Heidi Marques dans la source "
            "vidéo. La réponse traite exactement la question posée sur les principales missions de son poste.",
        ),
    )
    canary = _judge_request_yaml(
        "Envoyée le samedi à 4 h, dans le même batch que le trafic réel : une requête par question "
        "du jeu de référence posée au RAG.",
        _judge_answer(
            "fidele", "pertinente",
            "Aucune des sources fournies ne mentionne spécifiquement le Bitcoin (la source 1 évoque "
            "seulement la blockchain de manière générale). L'assistant reconnaît correctement cette "
            "absence et explique clairement pourquoi il ne peut pas répondre à la question, sans inventer "
            "d'informations.",
        ),
    )
    return [_request_panel(JUDGE_TRAFFIC_PROMPT_TITLE, traffic), _request_panel(JUDGE_CANARY_PROMPT_TITLE, canary)]


CANARY_HISTORY_TITLE = "Canari dans le temps (seuil 80 %)"


def _canary_history_panel(infinity_uid: str) -> dict:
    """Every full weekly canary: recall and judge scores, one point per Saturday."""
    panel = _quality_panel(
        infinity_uid,
        CANARY_HISTORY_TITLE,
        "faithfulness",
        [
            ("canary_faithfulness", "Fidélité"),
            ("canary_relevance", "Pertinence"),
            ("canary_video_recall", "Recall vidéo"),
            ("canary_chunk_recall", "Recall chunks"),
        ],
        0,
    )
    target = panel["targets"][0]
    # A partial canary asks other questions: only full runs are comparable. Infinity filters
    # on a declared column, hidden from the chart below.
    target["columns"].append({"selector": "canary_full_dataset", "text": "canary_full_dataset", "type": "boolean"})
    target["filterExpression"] = "canary_full_dataset == true"
    panel["fieldConfig"]["overrides"].append({
        "matcher": {"id": "byName", "options": "canary_full_dataset"},
        "properties": [
            {"id": "custom.hideFrom", "value": {"viz": True, "legend": True, "tooltip": True}},
            # hideFrom keeps the field's own True/False axis: hide it too.
            {"id": "custom.axisPlacement", "value": "hidden"},
        ],
    })
    return panel


# Real API log lines (Loki), shown in the "Trafic et latence" header.
# Real log lines, field order as the API writes them. Packed into lines of at most
# EXAMPLE_LINE_CHARS characters: about the width of the panel on a laptop screen.
EXAMPLE_LINE_CHARS = 167
EXAMPLE_ANSWERED = {
    "ts": "2026-11-28T10:54:05.681+00:00", "level": "info", "logger": "rag_ionis.http",
    "event": "http_request", "method": "POST", "path": "/api/rag/stream", "status": 200,
    "rag_event": "rag_answered", "action": "answer",
    "rag_ttft_ms": 4570, "rag_answer_ready_ms": 4808, "rag_completed_ms": 4936, "duration_ms": 5025,
    "trace_id": "390a8cf6c67477a5b461764795497687", "conversation_id": 486, "message_id": 668,
    "client": "c1082e60a93e", "request_id": "synthetic-e1a7be31cc1a-2026-11-28-09-1", "rate_limited": False,
}
EXAMPLE_FAILED = {
    "ts": "2026-11-27T08:42:03.065+00:00", "level": "info", "logger": "rag_ionis.http",
    "event": "http_request", "method": "POST", "path": "/api/rag/stream", "status": 200,
    "rag_event": "rag_failed", "rag_failed_after_ms": 1361, "duration_ms": 1659,
    "error": "HTTPException: 500: API error occurred: Status 402. Body: "
    '{"object":"error","message":"Customer monthly spending limit reached. Increase your limit to restore '
    'access.","type":"billing_customer_monthly_spending_limit_reached","param":null,"code":"2300",'
    '"raw_status_code":402}',
    "trace_id": "0c9874236991615955207db67d79d846", "conversation_id": 356,
    "client": "c1082e60a93e", "request_id": "synthetic-315f2329e2ae-2026-11-27-06-1", "rate_limited": False,
}


EXAMPLE_CONTAINER_HEALTH = {
    "event": "container_health",
    "postgres": "healthy", "postgres_ok": 1, "postgres_exit": 0, "postgres_failing_streak": 0,
    "api": "healthy", "api_ok": 1, "api_exit": 0, "api_failing_streak": 0,
    "phoenix": "healthy", "phoenix_ok": 1, "phoenix_exit": 0, "phoenix_failing_streak": 0,
    "unhealthy": 0,
}
EXAMPLE_UPPTIME_LASTCHECK = {
    "event": "upptime_last_check", "last_run_at": "2026-11-28T12:25:55Z", "last_run_epoch": 1795868755,
    "age_minutes": 34, "conclusion": "success",
    "run_url": "https://github.com/tangmomb/status/actions/runs/46144622403",
}

# JSONL lines of the systemd tasks, one per run, written next to their sentence for journalctl.
# `ok` lines carry the numbers of real runs; `failed` lines are typical failures.
EXAMPLE_BACKUP = {
    "event": "backup", "status": "ok", "stamp": "2026-11-27T2337Z",
    "postgres_dump_bytes": 10473306, "phoenix_db_bytes": 204369920,
}
EXAMPLE_BACKUP_FAILED = {
    "event": "backup", "status": "failed", "stamp": "2026-11-28T2337Z",
    "exit_code": 1, "step": "size_check", "error": "phoenix.db fait 12 octets",
}
EXAMPLE_RESTORE = {
    "event": "restore", "status": "ok", "backup": "2026-11-22T2330Z", "total_seconds": 27, "problems": [],
}
EXAMPLE_RESTORE_FAILED = {
    "event": "restore", "status": "failed", "backup": "2026-11-29T2330Z", "exit_code": 1, "step": "s3_download",
}
EXAMPLE_VIDEOS = {"event": "videos_update", "status": "ok", "new_videos": 0, "pipelines_completed": 0, "errors": 0}
EXAMPLE_VIDEOS_FAILED = {
    "event": "videos_update", "status": "failed", "exit_code": 1,
    "error": "OperationalError: connection to server at \"postgres\" (172.18.0.2), port 5432 failed",
}
EXAMPLE_STATS = {"event": "stats_update", "status": "ok", "videos_updated": 209, "stats_snapshots": 209, "errors": 0}
EXAMPLE_STATS_SKIPPED = {"event": "stats_update", "status": "skipped", "age_s": 172627, "minimum_interval_s": 255600}
# The report of 25 November 2026, as stored. Reports from 29 November also carry the judge's
# batch: judge_prompt_tokens, judge_cached_tokens, judge_completion_tokens, judge_reasoning_tokens
# and judge_cost_usd.
EXAMPLE_QUALITY_METRICS = {
    "day": "2026-11-24", "errors": 0, "requests": 61, "anomalies": [], "judge_model": "mistral-large-latest",
    "traffic_judged": 59, "traffic_cost_usd": 0.08277, "feedback_negative": 0, "feedback_positive": 0,
    "traffic_relevance": 0.9576271186440678, "answer_ready_p50_ms": 6371.0, "answer_ready_p95_ms": 9011.0,
    "traffic_faithfulness": 0.940677966101695, "traffic_judge_errors": 2,
    "traffic_retrieval_cost_usd": 0.048085, "average_cost_per_request_usd": 0.002145,
}
EXAMPLE_LLM_BATCH = {
    "event": "llm_batch", "phase": "nuit", "job_id": "e6969022-d7cf-4d99-bd3b-3af7eb7e24ea",
    "status": "SUCCESS", "requested": 30, "received": 30, "failed": 0,
    "sent_at": "2026-11-27T22:30:10+01:00", "received_at": "2026-11-27T22:30:43+01:00",
    "sent_clock_s": 81010, "received_clock_s": 81043, "duration_s": 33, "model": "mistral-large-4",
    "prompt_tokens": 16991, "cached_tokens": 0, "completion_tokens": 18052, "reasoning_tokens": 17376,
    "cost_usd": 0.024901,
}


def _log_example(*lines: dict[str, Any]) -> str:
    """Log lines as one Markdown JSON block, each line's fields packed to fill the panel's width."""
    blocks: list[str] = []
    for line in lines:
        fields = [json.dumps({key: value}, ensure_ascii=False)[1:-1] for key, value in line.items()]
        rows: list[str] = []
        for field in fields:
            if rows and len(rows[-1]) + 2 + len(field) <= EXAMPLE_LINE_CHARS:
                rows[-1] += ", " + field
            else:
                rows.append(field)
        blocks.append("{" + ",\n ".join(rows) + "}")
    return "```json\n" + "\n".join(blocks) + "\n```\n"

PHOENIX_LINK = "[Phoenix](http://contabo:6006) via Tailscale (secours : `ssh -L 6006:127.0.0.1:6006 contabo`)"
# healthchecks.io: one page per check (login, then the check). The UUIDs come from
# the API (deploy/healthchecks/setup_checks.py creates the checks by slug).
HEALTHCHECKS_URL = "https://healthchecks.io/"
HEALTHCHECK_UUIDS = {
    "quality": "47888883-ffce-4cf7-834d-0a4e698b6c0d",
    "backup": "29de2547-b51c-4221-a5d5-f7b112fe3e0c",
    "restore": "ef637ec2-50e2-46ac-a061-5af85de7c64c",
    "videos": "88b4fa96-2cdf-4d08-8b46-3552cf915ec8",
    "stats": "70cca2fc-5a18-4e1d-bddd-5eed85db22ff",
}


def _healthcheck(name: str, text: str = "Healthchecks") -> str:
    return f"[{text}](https://healthchecks.io/checks/{HEALTHCHECK_UUIDS[name]}/details/)"

GOLDEN_DATASET_URL = (
    "https://docs.google.com/spreadsheets/d/1JtLiCc_nJ7mhCmA_AOgGuRQ0Eu4OFvT07KFsCWhu2DM/edit?gid=1961057140"
)

# Full-width text at the top of each row: who watches what, when, and the links.
# Keep in sync with the timers in deploy/systemd/ and the FAQ section
# "Comment la santé du système est-elle surveillée ?" (interface/faq.html). Heures de Paris.
ROW_HEADERS: dict[str, tuple[str, int]] = {
    "Trafic et latence": (
        "- **API → Grafana**, en continu : chaque requête écrit une ligne de log `http_request` "
        "(avec `rag_event` et les durées), envoyée à Grafana Cloud par l'agent Alloy.\n"
        f"- **Phoenix**, en continu : la trace détaillée de chaque réponse (étapes, durées, coût). {PHOENIX_LINK}.\n"
        "- **Trafic simulé** : premières questions de 8 h à 12 h, relances de 16 h à 20 h (groupe LLM batches).\n"
        '- Retrouver une requête dans Explore : `{app="rag-ionis", service="api"} | request_id=~"<référence>.*"`\n\n'
        "Exemple quand le RAG a répondu (log au format JSONL) :\n"
        f"{_log_example(EXAMPLE_ANSWERED)}"
        "Exemple quand le RAG est en échec (log au format JSONL) :\n"
        f"{_log_example(EXAMPLE_FAILED)}"
        "`rag_event` : `rag_answered` ou `rag_failed`. En échec, `error` donne la cause et il n'y a ni "
        "`message_id` ni durées p50/p95 ; `status` reste 200, car la réponse en streaming était déjà "
        "partie. `action` : `answer` ou `abstain` (la base n'a pas la réponse, compté dans « Abstentions »). Les trois durées "
        "(`rag_ttft_ms`, `rag_answer_ready_ms`, `rag_completed_ms`) alimentent les panneaux p50/p95. "
        "`rag_cost_usd` : prix estimé de la question (appels LLM, outils, embedding et rerank, aux tarifs "
        "de `llm_providers.py`), dont `rag_retrieval_cost_usd` pour l'embedding et le rerank ; présent aussi "
        "en échec, sur ce qui a été dépensé (champs ajoutés le 29 novembre 2026, absents des exemples). "
        "`trace_id` ouvre la "
        "trace dans Phoenix. `client` : hash de l'IP, jamais l'IP elle-même.",
        14,
    ),
    "Qualité": (
        "- **Rapport qualité → pas un log.** Chaque jour à 4 h, `rag-ionis-monitor@quality` fait noter "
        "par le juge LLM (Mistral Large, en batch) les réponses de la veille, celles du site comme celles "
        "du trafic simulé. Le rapport est enregistré dans la table `monitoring.reports` ; le panneau le lit "
        "par l'API publique `/api/monitoring/history` (champs `traffic_faithfulness` et `traffic_relevance`). "
        f"E-mail seulement en cas d'anomalie, tâche suivie par {_healthcheck('quality')}. "
        "Exemple (JSON stocké dans la colonne `metrics` de `monitoring.reports`, un rapport par jour) :\n"
        f"{_log_example(EXAMPLE_QUALITY_METRICS)}"
        "- **Fidélité ou pertinence ?** Le juge compare chaque réponse à deux choses. **Fidélité** "
        "(`traffic_faithfulness`) : aux sources. La réponse ne dit-elle que ce que contiennent les extraits "
        "de vidéos ? Elle repère les inventions. **Pertinence** (`traffic_relevance`) : à la question. La "
        "réponse la traite-t-elle ? Elle repère les réponses à côté. Les deux sont indépendantes : résumer "
        "fidèlement une vidéo sur le riz quand on demande les pâtes est fidèle mais hors sujet. Notes : 1, "
        "0,5 ou 0, moyennées sur la journée.\n"
        "- **Le graphique ci-dessous trace les deux**, une courbe chacune. La zone rouge à 80 % ne vaut que "
        "pour la fidélité ; la pertinence n'a pas d'objectif.\n"
        "- **Sans le canari** : ses 84 questions du samedi ne sont pas comptées ici.\n"
        f"- Notes et explications du juge : projet `rag-ionis` dans {PHOENIX_LINK}.",
        9,
    ),
    "Disponibilité": (
        "- **Docker → log du serveur.** Docker lance le healthcheck de Postgres, de l'API et de Phoenix "
        "toutes les 60 s ; chaque minute, la tâche `rag-ionis-container-health` relève leur état et "
        "écrit une ligne JSON. « Santé des conteneurs » lit `postgres_ok`, `api_ok` et `phoenix_ok` "
        "(1 = healthy). Exemple (log au format JSONL) :\n"
        f"{_log_example(EXAMPLE_CONTAINER_HEALTH)}"
        "- **Upptime → service externe, pas un log.** Upptime teste le site, `/health` et Beszel depuis "
        "GitHub Actions (programmé toutes les 5 min, en pratique quelques fois par jour). « Upptime : accès "
        "depuis l'extérieur » lit le fichier `summary.json` qu'il publie sur GitHub : le tableau reste juste "
        "même si le VPS est en panne. [Statut Upptime](https://tangmomb.github.io/status/).\n"
        "- **Dernier check Upptime → log du serveur.** Toutes les 10 min, la tâche "
        "`rag-ionis-upptime-lastcheck` demande à l'API GitHub l'heure du dernier passage d'Upptime et "
        "l'écrit dans une ligne JSON ; le panneau lit `last_run_epoch`. Exemple (log au format JSONL) :\n"
        f"{_log_example(EXAMPLE_UPPTIME_LASTCHECK)}"
        "- **Beszel → service externe, aucun panneau ici.** CPU, RAM, disque et conteneurs du VPS, en "
        "continu : à consulter sur [Beszel](https://monitor.tanguym.fr).",
        10,
    ),
    "Sauvegarde": (
        "- **Sauvegarde → log du serveur.** `rag-ionis-backup`, chaque nuit entre 0 h 30 et 0 h 45 : "
        "Postgres et Phoenix vers le stockage S3 de Scaleway. Chaque passage écrit une ligne `backup` : "
        "`status` = `ok` avec la taille de chaque fichier (`stamp` en UTC), ou `failed` avec le code de "
        "sortie, l'étape en cours (`step`) et parfois `error`. Exemple (log au format JSONL) :\n"
        f"{_log_example(EXAMPLE_BACKUP, EXAMPLE_BACKUP_FAILED)}"
        "- **Test de restauration → log du serveur.** `rag-ionis-monitor@restore`, chaque lundi à 1 h 15 : "
        "la dernière sauvegarde est téléchargée et restaurée dans un Postgres jetable, sans toucher à la "
        "prod. Contrôles : au moins 90 % des vidéos, chunks, transcriptions et messages de la prod ; base "
        "Phoenix intègre (`PRAGMA integrity_check`) ; sauvegarde de moins de 36 h. Le temps de reprise est "
        "mesuré. Aucune question n'est posée au RAG : le test prouve que les données sont là et lisibles, "
        "pas que la recherche répond. Le panneau lit `status` de la ligne `restore` : `ok`, `anomaly` (un "
        "contrôle échoue, liste dans `problems`) ou `failed` (le script plante, avec `step`). Exemple (log au "
        "format JSONL) :\n"
        f"{_log_example(EXAMPLE_RESTORE, EXAMPLE_RESTORE_FAILED)}"
        "- **Échecs sur 7 jours** : les lignes `backup` où `status` = `failed`.\n"
        f"- Les deux tâches sont aussi suivies par Healthchecks : {_healthcheck('backup', 'sauvegarde')}, "
        f"{_healthcheck('restore', 'test de restauration')}.",
        10,
    ),
    "Mise à jour du contenu": (
        "- **Mise à jour des vidéos → log du serveur.** `rag-ionis-update@videos`, chaque dimanche à "
        "21 h 30 : relit la chaîne YouTube, puis transcrit, découpe et indexe les nouvelles vidéos. Les "
        "panneaux lisent l'heure et les trois nombres des lignes `videos_update` où `status` = `ok` ; un "
        "échec écrit `failed`, avec le code de sortie et l'erreur. Exemple (log au format JSONL) :\n"
        f"{_log_example(EXAMPLE_VIDEOS, EXAMPLE_VIDEOS_FAILED)}"
        f"- Tâche suivie par {_healthcheck('videos')} ; un échec envoie un e-mail avec la fin du journal.",
        5,
    ),
    "Mise à jour des statistiques": (
        "- **Statistiques YouTube → log du serveur.** `rag-ionis-update@stats`, chaque soir à 21 h : "
        "rafraîchit vues, likes et commentaires si la dernière réussite date d'environ 3 jours, sinon le "
        "passage est sauté. Les panneaux lisent les lignes `stats_update` où `status` = `ok` ; un passage "
        "sauté écrit `skipped`, un échec `failed`. Exemple (log au format JSONL) :\n"
        f"{_log_example(EXAMPLE_STATS, EXAMPLE_STATS_SKIPPED)}"
        f"- Tâche suivie par {_healthcheck('stats')} ; un échec envoie un e-mail avec la fin du journal.",
        5,
    ),
    "Canari": (
        "- **Canari → pas un log.** Chaque samedi à 4 h, dans le rapport qualité : les 84 questions du "
        f"[golden dataset]({GOLDEN_DATASET_URL}) passent par le RAG complet ; on mesure le recall et le "
        "juge LLM note les réponses. Les conversations sont supprimées ensuite. Les résultats sont "
        "enregistrés dans `monitoring.reports` et lus par `/api/monitoring/history` "
        "(`canary_comparison` pour les comparaisons, `faithfulness` pour la courbe).\n"
        f"- Traces : projet `rag-ionis-canary` dans {PHOENIX_LINK}.",
        3,
    ),
    "LLM batches": (
        "- **Simulateur de trafic** : à 22 h 30, un batch Mistral écrit les 30 questions du lendemain "
        "(une par conversation simulée), posées au RAG de 8 h à 12 h ; à 12 h 30, un second batch écrit "
        "une relance par conversation (30 au plus), envoyées de 16 h à 20 h.\n"
        "- **Batchs → pas un log.** Toutes les 15 min, `rag-ionis-llm-batches` relève les batchs finis sur "
        "l'API Mistral, additionne les tokens de leur fichier de sortie et enregistre un rapport par batch "
        "dans la table `monitoring.reports` (`kind` = `llm_batch`) ; les panneaux le lisent par l'API "
        "publique `/api/monitoring/history` (séries `llm_batches.nuit` et `llm_batches.jour`), comme le "
        "juge. [Console Mistral](https://console.mistral.ai/). Exemple (JSON stocké dans la colonne "
        "`metrics` de `monitoring.reports`, un rapport par batch) :\n"
        f"{_log_example(EXAMPLE_LLM_BATCH)}",
        5,
    ),
}

# Bottom row of the dashboard. Keep in sync with alert_rules() and the FAQ alert table.
ALERTS_MARKDOWN = f"""Toutes les alertes arrivent par e-mail.

| Qui surveille | Ce qui déclenche l'alerte |
|---|---|
| **Grafana** (règles évaluées toutes les 5 min sur les logs) | au moins 3 réponses 5xx de l'API en 15 min |
| | au moins 2 questions en échec (`rag_failed`) en 30 min |
| | plus de 20 questions refusées (429) en 1 h |
| | aucun log des tâches systemd depuis 26 h |
| | Postgres, l'API ou Phoenix en échec de healthcheck 5 min sur les 10 dernières |
| **VPS** | une tâche systemd échoue : l'e-mail contient la fin de son journal |
| | le rapport qualité (chaque jour) ou le test de restauration (lundi) signale une anomalie : \
l'e-mail contient le rapport. Un rapport sans anomalie n'envoie rien. |
| **Healthchecks.io** | une des 5 tâches surveillées ne s'est pas signalée à l'heure prévue (absente ou en retard) |
| **Upptime** | site lent ou inaccessible depuis Internet |
| **Beszel** | VPS injoignable ou saturé (CPU, RAM, disque) |

**E-mail d'échec du VPS : pas de log à lui.** Quand la sauvegarde, le rapport qualité, le test de \
restauration, une mise à jour ou le simulateur s'arrête en erreur, systemd envoie l'e-mail avec la fin \
du journal. L'échec se lit dans la ligne de la tâche elle-même : `status` = `failed`, avec `exit_code` \
et l'étape en cause (voir les exemples de chaque groupe).

[Règles d'alerte Grafana](https://sincerecuttlefish806.grafana.net/alerting/list) · \
[Healthchecks]({HEALTHCHECKS_URL}) · [statut Upptime](https://tangmomb.github.io/status/) · \
[Beszel](https://monitor.tanguym.fr) · que faire : [runbook]({RUNBOOK_URL}) · \
[FAQ](https://ionis.tanguym.fr/faq#maintenance-disponibilite)
"""


def _tip(source: str, meaning: str) -> str:
    """Tooltip in two parts: where the number is read, then what it means."""
    return f"**D'où vient l'info :** {source}\n\n**Signification :** {meaning}"


# Shown in the ⓘ tooltip next to each panel title (Markdown). Only what the row header above
# does not already say: the exact field or filter, the time window, how to read the number.
PANEL_DESCRIPTIONS = {
    "Questions répondues": _tip(
        "lignes où `rag_event` = `rag_answered`, sur la période choisie.",
        "abstentions comprises : le panneau « Abstentions » dit combien.",
    ),
    "Abstentions": _tip(
        "lignes `rag_answered` où `action` = `abstain` (champ lu dans le JSON, Alloy ne l'extrait pas).",
        "la base n'avait pas la réponse et le RAG l'a dit au lieu d'inventer. Exemple : une recette "
        "qu'aucune vidéo ne traite ; le RAG propose alors la recherche élargie. Une hausse signale un "
        "sujet absent du corpus ou une recherche qui se dégrade.",
    ),
    "Questions en échec": _tip(
        "lignes où `rag_event` = `rag_failed`.",
        "l'utilisateur voit un message d'erreur au lieu d'une réponse (Mistral en panne ou à court de "
        "crédit, base injoignable, bug). Absentes de « Codes HTTP ≥ 400 » puisque le statut reste 200. "
        "Rouge dès 1.",
    ),
    "Prix moyen par question": _tip(
        "moyenne de `rag_cost_usd` des lignes `rag_answered` et `rag_failed`, sur la période choisie "
        "(champ lu dans le JSON ; absent des lignes d'avant le 29 novembre 2026).",
        "prix estimé d'une question : tous ses appels LLM, outils, embedding et rerank, aux tarifs de "
        "`llm_providers.py` (cache à son propre tarif). Une question en échec compte ce qu'elle a dépensé. "
        "Trafic simulé compris. C'est une estimation : la facture fait foi.",
    ),
    "Premier token p50": _tip(
        "`rag_ttft_ms` des lignes `rag_answered`, médiane.",
        "le moment où le texte commence à s'afficher. La moitié des questions sont plus rapides.",
    ),
    "Premier token p95": _tip(
        "`rag_ttft_ms` des lignes `rag_answered`, 95e percentile.",
        "seules les 5 % de questions les plus lentes dépassent ce temps.",
    ),
    "Réponse prête p50": _tip(
        "`rag_answer_ready_ms` des lignes `rag_answered`, médiane.",
        "réponse complète (texte et sources) envoyée au navigateur : c'est ce qu'attend l'utilisateur.",
    ),
    "Réponse prête p95": _tip(
        "`rag_answer_ready_ms` des lignes `rag_answered`, 95e percentile.",
        "objectif : moins de 10 s, suivi ici et dans le rapport du matin, sans alerte.",
    ),
    "Traitement terminé p50": _tip(
        "`rag_completed_ms` des lignes `rag_answered`, médiane.",
        "inclut la mise à jour de la mémoire de conversation, faite après l'envoi de la réponse : "
        "l'utilisateur ne l'attend pas, mais sa question suivante en dépend.",
    ),
    "Traitement terminé p95": _tip(
        "`rag_completed_ms` des lignes `rag_answered`, 95e percentile.",
        "seules les 5 % de questions les plus lentes dépassent ce temps, mémoire comprise.",
    ),
    "Questions par heure": _tip(
        "lignes `rag_answered` et `rag_failed`, comptées heure par heure.",
        "chaque point compte l'heure qui le précède : le point de 17 h à 29 veut dire 29 questions "
        "entre 16 h et 17 h. Une heure sans question est à 0.",
    ),
    "Latence « réponse prête » par heure": _tip(
        "`rag_answer_ready_ms` des lignes `rag_answered`, médiane et 95e percentile par heure.",
        "chaque point porte sur l'heure qui le précède. Pas de point pour une heure sans question. "
        "La ligne rouge marque l'objectif de 10 s.",
    ),
    "Codes HTTP ≥ 400": _tip(
        "toutes les lignes de l'API dont `status` ≥ 400, une courbe par code.",
        "404 : page inexistante, surtout des robots qui cherchent des failles (`/api/v3/.env`, "
        "`/api/phpinfo.php`…), sans danger. 429 : limite par IP atteinte avant que le RAG ne démarre "
        "(une 11e question dans la même minute : « Trop de questions d'affilée »), la protection qui "
        "marche. 502 : recherche élargie en échec (« Recherche élargie impossible. »). 503 : budget de "
        "questions du jour épuisé, voulu. 500 : bug ou panne côté serveur.",
    ),
    "Santé des conteneurs": _tip(
        "`postgres_ok`, `api_ok` et `phoenix_ok`, une bande par conteneur.",
        "vert : healthy. Rouge : check en échec, conteneur arrêté ou en démarrage. Vide : aucune ligne "
        "reçue, la tâche ou l'envoi des logs est en panne.",
    ),
    "Upptime : accès depuis l'extérieur": _tip(
        "champs `name`, `status`, `uptimeDay`, `uptimeWeek`, `uptimeMonth` et `timeDay` de `summary.json`.",
        "disponibilité sur 24 h, 7 et 30 jours, et temps de réponse moyen sur 24 h, vus depuis Internet.",
    ),
    "Dernier check Upptime": _tip(
        "`last_run_epoch` de la dernière ligne de l'heure écoulée.",
        "une heure ancienne veut dire que le tableau Upptime n'est plus à jour : GitHub retarde ou saute "
        "ses lancements sur le plan gratuit.",
    ),
    "Dernière sauvegarde réussie": _tip(
        "heure de la dernière ligne `backup` où `status` = `ok`, sur 30 jours.",
        "plus de 26 h veut dire qu'une nuit a sauté.",
    ),
    "Sauvegarde des dernières 26 h": _tip(
        "lignes `backup` où `status` = `ok`, sur les dernières 26 h.",
        "vert si la sauvegarde de cette nuit a réussi. Rouge si elle a échoué ou n'a pas tourné "
        "(timer arrêté, VPS éteint).",
    ),
    "Échecs sur 7 jours": _tip(
        "lignes `backup` où `status` = `failed`, sur 7 jours.",
        "chaque échec envoie aussi un e-mail. Rouge dès 1. Une sauvegarde tuée brutalement (processus tué, "
        "délai dépassé) n'écrit pas sa ligne : elle n'est pas comptée ici, mais l'e-mail et Healthchecks la "
        "signalent.",
    ),
    "Base Postgres": _tip(
        "`postgres_dump_bytes` de la dernière ligne `backup` réussie.",
        "vidéos, chunks et conversations. Une chute brutale signale une sauvegarde incomplète ou des "
        "données perdues.",
    ),
    "Base Phoenix": _tip(
        "`phoenix_db_bytes` de la dernière ligne `backup` réussie.",
        "les traces Phoenix, le détail de chaque réponse du RAG.",
    ),
    "Dernier test de restauration": _tip(
        "heure de la dernière ligne `restore`, quel que soit `status`.",
        "plus de 8 jours veut dire qu'un lundi a sauté.",
    ),
    "Test de restauration (8 j)": _tip(
        "lignes `restore` où `status` = `ok`, sur 8 jours.",
        "vert si la sauvegarde a pu être restaurée cette semaine. Rouge si le test a échoué "
        "(`failed`), signalé une anomalie (`anomaly`) ou n'a pas tourné.",
    ),
    "Dernière mise à jour des vidéos": _tip(
        "heure de la dernière ligne `videos_update` où `status` = `ok`, sur 30 jours.",
        "plus de 7 jours veut dire qu'un dimanche a sauté.",
    ),
    "Nouvelles vidéos": _tip(
        "`new_videos` de la dernière ligne `videos_update` réussie.",
        "vidéos apparues sur la chaîne depuis la mise à jour précédente.",
    ),
    "Vidéos traitées": _tip(
        "`pipelines_completed` de la dernière ligne `videos_update` réussie.",
        "vidéos maintenant interrogeables par le RAG.",
    ),
    "Erreurs (vidéos)": _tip(
        "`errors` de la dernière ligne `videos_update` réussie.",
        "vidéos absentes de la base car leur traitement a échoué. Rouge dès 1.",
    ),
    "Dernière mise à jour des stats": _tip(
        "heure de la dernière ligne `stats_update` où `status` = `ok`, sur 30 jours.",
        "les passages sautés (`skipped`) ne comptent pas : jusqu'à 3 jours d'ancienneté, c'est normal.",
    ),
    "Vidéos suivies": _tip(
        "`videos_updated` de la dernière ligne `stats_update` réussie.",
        "vidéos du corpus dont les statistiques ont été relevées.",
    ),
    "Erreurs (stats)": _tip(
        "`errors` de la dernière ligne `stats_update` réussie.",
        "vidéos dont les statistiques n'ont pas pu être lues. Rouge dès 1.",
    ),
    "LLM juge : trafic réel (seuil 80 %)": _tip(
        "série `traffic_faithfulness` (champs `traffic_faithfulness` et `traffic_relevance`).",
        "fidélité : la réponse s'appuie sur les sources. Pertinence : elle répond à la question. La "
        "zone rouge marque l'objectif de 80 % de fidélité ; sur le trafic, aucun rapport ne passe en "
        "rouge pour autant.",
    ),
    JUDGE_PRICE_TITLE: _tip(
        "`judge_cost_usd` du dernier rapport qualité (série `traffic_faithfulness`), enregistré dans "
        "`monitoring.reports`. `quality.py` additionne les tokens du fichier de sortie du batch du juge.",
        "prix Mistral Large aux tarifs de `llm_providers.py` (0,70 $ en entrée, 2,10 $ en sortie par "
        "million de tokens, 0,07 $ en cache) avec la remise de 50 % des batchs. Le samedi, il "
        "inclut le jugement du canari, envoyé dans le même batch. C'est une estimation : la facture fait foi.",
    ),
    "Recall : dernier canari et semaine précédente": _tip(
        "`canary_comparison.recall` (champs `current` et `previous`).",
        "recall = part des vidéos (et des extraits) attendus que la recherche a retrouvés, en moyenne "
        "par question. Bleu : dernier canari. Gris : la semaine d'avant. Mesuré depuis le 28/11 : la "
        "comparaison apparaît à partir du 5/12.",
    ),
    "LLM juge : dernier canari et semaine précédente": _tip(
        "`canary_comparison.judge` (champs `current` et `previous`).",
        "fidélité : la réponse s'appuie sur les sources. Pertinence : elle répond à la question. Bleu : "
        "dernier canari. Gris : la semaine d'avant. Seuls les canaris complets sont comparés.",
    ),
    CANARY_HISTORY_TITLE: _tip(
        "série `faithfulness`, lignes où `canary_full_dataset` est vrai (champs `canary_faithfulness`, "
        "`canary_relevance`, `canary_video_recall`, `canary_chunk_recall`).",
        "un point par samedi. Les canaris partiels, qui posent d'autres questions, sont exclus. Une "
        "courbe qui descend signale un changement dans le RAG. Recall mesuré depuis le 28/11. Sous "
        "80 % de fidélité (zone rouge), le rapport du samedi passe en rouge.",
    ),
    "Batch de nuit : questions demandées et reçues": _tip(
        "`requested` et `received` de la série `llm_batches.nuit`, un point par batch.",
        "demandées : requêtes envoyées. Reçues : réponses réussies. Un écart veut dire des questions "
        "simulées perdues pour le lendemain.",
    ),
    "Batch de nuit : heure d'envoi et de réception": _tip(
        "`sent_clock_s` et `received_clock_s` de la série `llm_batches.nuit`, un point par batch.",
        "heure de Paris de la soumission à Mistral et de la fin du batch.",
    ),
    "Batch de nuit : prix estimé du dernier batch": _tip(
        "`cost_usd` du dernier batch de la série `llm_batches.nuit`. Le script additionne les "
        "tokens du fichier de sortie du batch (`prompt_tokens`, `cached_tokens`, `completion_tokens`).",
        "prix Mistral Large 4 (0,70 $ en entrée, 0,07 $ en cache, 2,10 $ en sortie par million de "
        "tokens) avec la remise de 50 % des batchs. Les tokens de raisonnement sont comptés en sortie. "
        "C'est une estimation : la facture fait foi.",
    ),
    "Batch de jour : questions demandées et reçues": _tip(
        "`requested` et `received` de la série `llm_batches.jour`, un point par batch.",
        "demandées : requêtes envoyées. Reçues : réponses réussies. Un écart veut dire des relances "
        "perdues.",
    ),
    "Batch de jour : heure d'envoi et de réception": _tip(
        "`sent_clock_s` et `received_clock_s` de la série `llm_batches.jour`, un point par batch.",
        "heure de Paris de la soumission et de la fin. Un batch fini après 16 h arrive trop tard : le "
        "simulateur lit le résultat à 16 h.",
    ),
    "Batch de jour : prix estimé du dernier batch": _tip(
        "`cost_usd` du dernier batch de la série `llm_batches.jour`. Le script additionne les "
        "tokens du fichier de sortie du batch (`prompt_tokens`, `cached_tokens`, `completion_tokens`).",
        "prix Mistral Large 4 (0,70 $ en entrée, 0,07 $ en cache, 2,10 $ en sortie par million de "
        "tokens) avec la remise de 50 % des batchs. Les tokens de raisonnement sont comptés en sortie. "
        "C'est une estimation : la facture fait foi.",
    ),
    JUDGE_TRAFFIC_PROMPT_TITLE: _tip(
        "`JUDGE_SYSTEM_PROMPT` et `DEFAULT_JUDGE_MODEL` de "
        "`interface/monitoring/quality.py`, lus dans le code à chaque génération du dashboard.",
        "ce que Mistral reçoit pour noter chaque réponse du RAG de la veille : le message envoyé au LLM "
        "qui a répondu, puis sa réponse. Il renvoie la fidélité, la pertinence et une explication ; "
        "la fidélité donne la courbe ci-dessus. La réponse affichée est un vrai jugement, recopié à la main.",
    ),
    JUDGE_CANARY_PROMPT_TITLE: _tip(
        "le même prompt que le trafic réel : `JUDGE_SYSTEM_PROMPT` de `interface/monitoring/quality.py`.",
        "le juge note les réponses du RAG aux questions du jeu de référence, posées chaque samedi. "
        "La réponse affichée est un vrai jugement d'un canari, recopié à la main.",
    ),
    NIGHT_PROMPT_TITLE: _tip(
        "`SYSTEM_PROMPT` et `MODEL` de `utils/model_embedding/generate_synthetic_questions.py`, lus dans "
        "le code à chaque génération du dashboard.",
        "ce que Mistral reçoit pour écrire chaque question du lendemain : le prompt système, puis le titre "
        "et les passages d'une vidéo tirée au sort. Il renvoie une seule question, en texte brut. La réponse affichée est une vraie "
        "question d'un batch passé, recopiée à la main.",
    ),
    DAY_PROMPT_TITLE: _tip(
        "`FOLLOWUP_PROMPT` de `utils/model_embedding/simulate_rag_users.py`, lu dans le code à chaque "
        "génération du dashboard.",
        "ce que Mistral reçoit pour écrire la relance d'une conversation : la question du matin, les "
        "passages envoyés par le RAG et sa réponse. Il renvoie {\"question\": \"…\"}, ou null si "
        "l'utilisateur simulé s'arrête là. La réponse affichée est une vraie relance, recopiée à la main.",
    ),
}


def _price_per_question_stat(uid: str) -> dict:
    """Mean `rag_cost_usd` of the questions (answered or failed) over the chosen period."""
    priced = (
        f'{API} | rag_event=~"rag_answered|rag_failed" | json cost="rag_cost_usd" '
        '| __error__="" | unwrap cost'
    )
    panel = _value_stat(uid, "Prix moyen par question", f"avg_over_time({priced} [$__range]) by ()", "currencyUSD")
    panel["fieldConfig"]["defaults"]["decimals"] = 4
    return panel


def dashboard(loki_uid: str, infinity_uid: str | None) -> dict[str, Any]:
    loki = _loki(loki_uid)
    answered = f'{API} | rag_event="rag_answered"'
    ready = f'{answered} | json ready="rag_answer_ready_ms" | __error__="" | unwrap ready'
    first = f'{answered} | json first="rag_ttft_ms" | __error__="" | unwrap first'
    completed = f'{answered} | json completed="rag_completed_ms" | __error__="" | unwrap completed'
    top = 0
    panels: list[dict[str, Any]] = [
        {
            "type": "text",
            "title": "Alertes",
            "gridPos": {"x": 0, "y": 0, "w": 24, "h": ALERTS_HEIGHT},
            "options": {"mode": "markdown", "content": ALERTS_MARKDOWN},
        },
        _stat(loki_uid, "Questions répondues", f"sum(count_over_time({answered} [$__range]))", 0),
        _stat(loki_uid, "Questions en échec", f'sum(count_over_time({API} | rag_event="rag_failed" [$__range]))', 4, red_above=1),
        # `action` is not extracted by Alloy: the query parses it from the JSON line.
        _stat(loki_uid, "Abstentions", f'sum(count_over_time({answered} | json action="action" | action="abstain" [$__range]))', 8),
        _price_per_question_stat(loki_uid),
        _stat(loki_uid, "Premier token p50", f"quantile_over_time(0.5, {first} [$__range]) by ()", 0, unit="ms"),
        _stat(loki_uid, "Premier token p95", f"quantile_over_time(0.95, {first} [$__range]) by ()", 4, unit="ms"),
        _stat(loki_uid, "Réponse prête p50", f"quantile_over_time(0.5, {ready} [$__range]) by ()", 8, unit="ms"),
        _stat(loki_uid, "Réponse prête p95", f"quantile_over_time(0.95, {ready} [$__range]) by ()", 12, unit="ms"),
        _stat(loki_uid, "Traitement terminé p50", f"quantile_over_time(0.5, {completed} [$__range]) by ()", 0, unit="ms"),
        _stat(loki_uid, "Traitement terminé p95", f"quantile_over_time(0.95, {completed} [$__range]) by ()", 4, unit="ms"),
        _health_timeline(loki_uid, top + 4),
        _upptime_last_check(loki_uid),
        *_backup_panels(loki_uid),
        *_content_update_panels(loki_uid),
        _timeseries(
            "Questions par heure",
            {"x": 0, "y": top + 4 + HEALTH_ROW_HEIGHT, "w": 12, "h": 9},
            loki,
            [
                # One point per hour, counted on that hour only; "or vector(0)" draws quiet hours at 0.
                _target(loki_uid, f'sum(count_over_time({answered} [$__interval])) or vector(0)', "Répondues"),
                {
                    **_target(loki_uid, f'sum(count_over_time({API} | rag_event="rag_failed" [$__interval])) or vector(0)', "En échec"),
                    "refId": "B",
                },
            ],
            custom=HOURLY_LINE,
            min=0,
            decimals=0,
        )
        | {"interval": "1h"},
        _timeseries(
            "Latence « réponse prête » par heure",
            {"x": 12, "y": top + 4 + HEALTH_ROW_HEIGHT, "w": 12, "h": 9},
            loki,
            [
                _target(loki_uid, f"quantile_over_time(0.5, {ready} [$__interval]) by ()", "Médiane (p50)"),
                {**_target(loki_uid, f"quantile_over_time(0.95, {ready} [$__interval]) by ()", "p95"), "refId": "B"},
            ],
            unit="ms",
            min=0,
            # Hours without a question have no point: the line joins the hours around them.
            custom=HOURLY_LINE | {"spanNulls": True, "thresholdsStyle": {"mode": "line"}},
            thresholds={"mode": "absolute", "steps": [{"color": "green", "value": None}, {"color": "red", "value": 10_000}]},
        )
        | {"interval": "1h"},
    ]
    if infinity_uid:
        panels.append(_upptime_panel(infinity_uid, top + 4))
        # The judge's prompt explains the Qualité and Canari curves, shown only with Infinity.
        panels += _judge_prompt_panels()
        panels.append(
            _history_price_stat(infinity_uid, JUDGE_PRICE_TITLE, "traffic_faithfulness", "judge_cost_usd")
        )
        # The LLM batches row: the simulator's llm_batch reports, then the prompts they explain.
        panels += _batch_panels(infinity_uid, "nuit", "Batch de nuit")
        panels += _batch_panels(infinity_uid, "jour", "Batch de jour")
        panels += _batch_prompt_panels()
        panels += [
            _canary_comparison_panel(infinity_uid, "Recall : dernier canari et semaine précédente", "recall"),
            _canary_comparison_panel(infinity_uid, "LLM juge : dernier canari et semaine précédente", "judge"),
            _canary_history_panel(infinity_uid),
        ]
        panels += [
            _quality_panel(
                infinity_uid,
                "LLM juge : trafic réel (seuil 80 %)",
                "traffic_faithfulness",
                [("traffic_faithfulness", "Fidélité"), ("traffic_relevance", "Pertinence")],
                12,
            ),
        ]
    panels += [
        _timeseries(
            "Codes HTTP ≥ 400",
            {"x": 0, "y": top + 21 + HEALTH_ROW_HEIGHT, "w": 12, "h": 8},
            loki,
            [_target(loki_uid, f"sum by (status) (count_over_time({API} | status >= 400 [$__interval]))", "{{status}}")],
            custom={"drawStyle": "bars", "fillOpacity": 60, "stacking": {"mode": "normal"}},
        ),
    ]
    for panel in panels:
        if panel["title"] in PANEL_DESCRIPTIONS:
            panel["description"] = PANEL_DESCRIPTIONS[panel["title"]]
    return {
        "uid": DASHBOARD_UID,
        "title": "RAG IONIS — santé",
        "tags": ["rag-ionis"],
        "timezone": "Europe/Paris",
        "time": {"from": "now-24h", "to": "now"},
        "refresh": "5m",
        "schemaVersion": 39,
        "panels": _group_in_rows(panels),
    }


# Collapsible rows of the dashboard: (row title, folded?, [(panel title, x, y, w, h)]).
# y is relative to the top of the row; the row bars themselves are added by _group_in_rows.
DASHBOARD_ROWS = [
    ("Trafic et latence", True, [
        ("Questions répondues", 0, 0, 6, 4),
        ("Abstentions", 6, 0, 6, 4),
        ("Questions en échec", 12, 0, 6, 4),
        ("Prix moyen par question", 18, 0, 6, 4),
        # The three timings of one answer, left to right in the order they happen.
        ("Premier token p50", 0, 4, 4, 4),
        ("Premier token p95", 4, 4, 4, 4),
        ("Réponse prête p50", 8, 4, 4, 4),
        ("Réponse prête p95", 12, 4, 4, 4),
        ("Traitement terminé p50", 16, 4, 4, 4),
        ("Traitement terminé p95", 20, 4, 4, 4),
        ("Questions par heure", 0, 8, 12, 9),
        ("Latence « réponse prête » par heure", 12, 8, 12, 9),
        ("Codes HTTP ≥ 400", 0, 17, 24, 8),
    ]),
    ("Disponibilité", True, [
        ("Santé des conteneurs", 0, 0, 12, HEALTH_ROW_HEIGHT),
        ("Upptime : accès depuis l'extérieur", 12, 0, 9, HEALTH_ROW_HEIGHT),
        ("Dernier check Upptime", 21, 0, 3, HEALTH_ROW_HEIGHT),
    ]),
    ("Qualité", True, [
        ("LLM juge : trafic réel (seuil 80 %)", 0, 0, 20, 8),
        (JUDGE_PRICE_TITLE, 20, 0, 4, 8),
        (JUDGE_TRAFFIC_PROMPT_TITLE, 0, 8, 24, 10),
    ]),
    ("Sauvegarde", True, [
        ("Dernière sauvegarde réussie", 0, 0, 4, 4),
        ("Sauvegarde des dernières 26 h", 4, 0, 4, 4),
        ("Échecs sur 7 jours", 8, 0, 3, 4),
        ("Base Postgres", 11, 0, 3, 4),
        ("Base Phoenix", 14, 0, 3, 4),
        ("Dernier test de restauration", 17, 0, 3, 4),
        ("Test de restauration (8 j)", 20, 0, 4, 4),
    ]),
    ("Mise à jour du contenu", True, [
        ("Dernière mise à jour des vidéos", 0, 0, 6, 4),
        ("Nouvelles vidéos", 6, 0, 6, 4),
        ("Vidéos traitées", 12, 0, 6, 4),
        ("Erreurs (vidéos)", 18, 0, 6, 4),
    ]),
    ("Mise à jour des statistiques", True, [
        ("Dernière mise à jour des stats", 0, 0, 8, 4),
        ("Vidéos suivies", 8, 0, 8, 4),
        ("Erreurs (stats)", 16, 0, 8, 4),
    ]),
    ("Canari", True, [
        ("Recall : dernier canari et semaine précédente", 0, 0, 12, 8),
        ("LLM juge : dernier canari et semaine précédente", 12, 0, 12, 8),
        (CANARY_HISTORY_TITLE, 0, 8, 24, 8),
        (JUDGE_CANARY_PROMPT_TITLE, 0, 16, 24, 10),
    ]),
    # Grafana rows cannot nest: the night and day batches are the two lines of this row.
    ("LLM batches", True, [
        ("Batch de nuit : questions demandées et reçues", 0, 0, 10, 7),
        ("Batch de nuit : heure d'envoi et de réception", 10, 0, 10, 7),
        ("Batch de nuit : prix estimé du dernier batch", 20, 0, 4, 7),
        ("Batch de jour : questions demandées et reçues", 0, 7, 10, 7),
        ("Batch de jour : heure d'envoi et de réception", 10, 7, 10, 7),
        ("Batch de jour : prix estimé du dernier batch", 20, 7, 4, 7),
        # Side by side: the panels wrap long lines, so half a row does not scroll sideways.
        (NIGHT_PROMPT_TITLE, 0, 14, 12, 8),
        (DAY_PROMPT_TITLE, 12, 14, 12, 8),
    ]),
    ("Alertes", True, [("Alertes", 0, 0, 24, ALERTS_HEIGHT)]),
]


def _group_in_rows(panels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Place the panels in DASHBOARD_ROWS. A folded row carries its panels inside it."""
    by_title = {panel["title"]: panel for panel in panels}
    placed = {title for _, _, layout in DASHBOARD_ROWS for title, *_ in layout}
    missing = set(by_title) - placed
    if missing:
        raise ValueError(f"Panels without a row in DASHBOARD_ROWS: {sorted(missing)}")
    result: list[dict[str, Any]] = []
    y = 0
    for row_id, (title, collapsed, layout) in enumerate(DASHBOARD_ROWS, start=1):
        present = [item for item in layout if item[0] in by_title]
        if not present:
            continue  # e.g. Qualité without the Infinity plugin
        row = {"type": "row", "id": 100 + row_id, "title": title, "collapsed": collapsed,
               "gridPos": {"x": 0, "y": y, "w": 24, "h": 1}, "panels": []}
        result.append(row)
        y += 1
        children = []
        header, header_h = ROW_HEADERS.get(title, ("", 0))
        if header:
            children.append({
                "type": "text", "title": "", "transparent": True,
                "gridPos": {"x": 0, "y": y, "w": 24, "h": header_h},
                "options": {"mode": "markdown", "content": header},
            })
            y += header_h
        for panel_title, x, dy, w, h in present:
            if panel_title == "Santé des conteneurs" and "Upptime : accès depuis l'extérieur" not in by_title:
                w = 21  # no Infinity: the health timeline also takes the Upptime table's place
            children.append({**by_title[panel_title], "gridPos": {"x": x, "y": y + dy, "w": w, "h": h}})
        # Stable ids (row id * 100 + position): links and image renders target a panel by id.
        for index, child in enumerate(children, start=1):
            child["id"] = row["id"] * 100 + index
        if collapsed:
            row["panels"] = children
        else:
            result.extend(children)
        y += max(dy + h for _, _, dy, _, h in present)
    return result


# --------------------------------------------------------------------------- API Grafana


class Grafana:
    def __init__(self, url: str, token: str) -> None:
        self.url = url.rstrip("/")
        self.token = token

    def call(self, method: str, path: str, body: Any = None, ok_missing: bool = False) -> Any:
        request = urllib.request.Request(
            f"{self.url}{path}",
            data=None if body is None else json.dumps(body).encode(),
            method=method,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
                # Les objets restent modifiables dans l'interface.
                "X-Disable-Provenance": "true",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                raw = response.read()
        except urllib.error.HTTPError as error:
            if ok_missing and error.code == 404:
                return None
            detail = error.read().decode(errors="replace")[:500]
            raise SystemExit(f"{method} {path} : HTTP {error.code} {detail}") from None
        return json.loads(raw) if raw else None


def pick_datasources(datasources: list[dict[str, Any]]) -> tuple[str, str | None]:
    lokis = [d for d in datasources if d.get("type") == "loki"]
    if not lokis:
        raise SystemExit("Aucune source Loki dans ce stack Grafana.")
    # Grafana Cloud nomme la source de logs du stack grafanacloud-<stack>-logs.
    loki = next((d for d in lokis if d.get("name", "").endswith("-logs")), lokis[0])
    infinity = next((d for d in datasources if d.get("type") == INFINITY_TYPE), None)
    return loki["uid"], infinity["uid"] if infinity else None


def ensure_infinity(grafana: Grafana, infinity_uid: str | None) -> str | None:
    if infinity_uid:
        return infinity_uid
    plugin = grafana.call("GET", f"/api/plugins/{INFINITY_TYPE}/settings", ok_missing=True)
    if plugin is None:
        print("⚠ Plugin Infinity absent : dashboard sans le canari ni la courbe de fidélité.", file=sys.stderr)
        return None
    created = grafana.call(
        "POST",
        "/api/datasources",
        {"name": "rag-ionis-public-api", "type": INFINITY_TYPE, "access": "proxy", "jsonData": {}},
    )
    return created["datasource"]["uid"]


def apply(grafana: Grafana, addresses: str) -> None:
    loki_uid, infinity_uid = pick_datasources(grafana.call("GET", "/api/datasources"))
    print(f"Loki : {loki_uid}")

    # La liste plutôt que GET /api/folders/<uid> : avec des droits par dossier,
    # un dossier absent répond 403 et non 404.
    folders = grafana.call("GET", "/api/folders") or []
    if not any(folder.get("uid") == FOLDER_UID for folder in folders):
        grafana.call("POST", "/api/folders", {"uid": FOLDER_UID, "title": FOLDER_TITLE})
    print(f"Dossier : {FOLDER_TITLE}")

    existing = grafana.call("GET", f"/api/v1/provisioning/contact-points?name={CONTACT_POINT}") or []
    point = contact_point(addresses)
    if existing:
        grafana.call("PUT", f"/api/v1/provisioning/contact-points/{existing[0]['uid']}", point)
    else:
        grafana.call("POST", "/api/v1/provisioning/contact-points", point)
    print(f"Point de contact : {CONTACT_POINT}")

    group = rule_group(loki_uid)
    grafana.call("PUT", f"/api/v1/provisioning/folder/{FOLDER_UID}/rule-groups/{RULE_GROUP}", group)
    print(f"Alertes : {len(group['rules'])} règles dans le groupe {RULE_GROUP}")

    infinity_uid = ensure_infinity(grafana, infinity_uid)
    result = grafana.call(
        "POST",
        "/api/dashboards/db",
        {
            "dashboard": dashboard(loki_uid, infinity_uid),
            "folderUid": FOLDER_UID,
            "overwrite": True,
            "message": "deploy/grafana/apply_grafana.py",
        },
    )
    print(f"Dashboard : {grafana.url}{result.get('url', '')}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="affiche le JSON sans rien envoyer")
    args = parser.parse_args()
    # Accents et symboles lisibles aussi dans une console Windows.
    sys.stdout.reconfigure(encoding="utf-8")

    if args.dry_run:
        payload = {
            "contact_point": contact_point("<email>"),
            "rule_group": rule_group("<loki>"),
            "dashboard": dashboard("<loki>", "<infinity>"),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    missing = [
        name
        for name in ("GRAFANA_URL", "GRAFANA_TOKEN", "RAG_IONIS_ALERT_EMAIL")
        if not os.getenv(name)
    ]
    if missing:
        print(f"Variables manquantes : {', '.join(missing)}", file=sys.stderr)
        return 2
    apply(
        Grafana(os.environ["GRAFANA_URL"], os.environ["GRAFANA_TOKEN"]),
        os.environ["RAG_IONIS_ALERT_EMAIL"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

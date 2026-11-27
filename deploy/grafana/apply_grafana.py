"""Installe dans Grafana Cloud les alertes et le dashboard « santé » du RAG IONIS.

Ce que le script crée ou met à jour (idempotent, on le relance après une modification) :
  - le dossier « RAG IONIS » ;
  - le point de contact e-mail « rag-ionis-email » ;
  - le groupe d'alertes « rag-ionis », évalué toutes les 5 min sur les logs Loki ;
  - le dashboard « RAG IONIS — santé » : trafic, erreurs et latence (Loki),
    recall et fidélité dans le temps (/api/monitoring/history, via Infinity).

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
import json
import os
import sys
import urllib.error
import urllib.request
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
BACKUP_FAILURE = '{app="rag-ionis", unit="rag-ionis-notify-failure@rag-ionis-backup.service.service"}'
RESTORE = '{app="rag-ionis", unit="rag-ionis-monitor@restore.service"}'
# Content updates (deploy/run-scheduled-update.sh): weekly videos, stats every 3 days.
UPDATE_VIDEOS = '{app="rag-ionis", unit="rag-ionis-update@videos.service"}'
UPDATE_STATS = '{app="rag-ionis", unit="rag-ionis-update@stats.service"}'
VIDEOS_SUMMARY = r"terminee: (?P<new>[0-9]+) nouvelle\(s\), (?P<done>[0-9]+) pipeline\(s\) termine\(s\), (?P<err>[0-9]+) erreur"
STATS_SUMMARY = r"terminee: (?P<videos>[0-9]+) video\(s\), (?P<snaps>[0-9]+) snapshot\(s\), (?P<err>[0-9]+) erreur"
# History panels look further back than the dashboard's 24 h: these tasks run weekly.
HISTORY_WINDOW = "30d"
# One JSON line per finished simulator batch, from deploy/systemd/rag-ionis-llm-batches.py.
LLM_BATCHES = '{app="rag-ionis", unit="rag-ionis-llm-batches.service"}'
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
            "rag-ionis-answer-ready-p95",
            "RAG : latence p95 > 10 s",
            "quantile_over_time(0.95, "
            f'{API} | rag_event="rag_answered" | json ready="rag_answer_ready_ms" '
            '| __error__="" | unwrap ready [3h]) by ()',
            window_seconds=10800,
            evaluator="gt",
            threshold=10_000,
            pending="30m",
            summary="Latence « réponse prête » p95 au-dessus de 10 s sur 3 h (SLO).",
            runbook="Comparer les étapes dans Phoenix (retrieval, rerank, LLM) ; "
            "un fournisseur lent se voit sur le span LLM. Beszel pour le CPU/temps volé.",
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


# The Infos panel spans the full width above every other panel.
INFOS_HEIGHT = 9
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
        "gridPos": {"x": x, "y": INFOS_HEIGHT, "w": w, "h": 4},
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


def _batch_panels(uid: str, phase: str, label: str) -> list[dict]:
    """Per day: requests sent and answers received, then send and receive time of day."""

    def daily(field: str, aggregate: str) -> str:
        return (
            f'{aggregate}({LLM_BATCHES} | json | phase="{phase}" | unwrap {field} '
            "| __error__=\"\" [$__interval]) by ()"
        )

    def target(expr: str, legend: str, ref: str) -> dict:
        return {**_target(uid, expr, legend), "refId": ref}

    counts = _timeseries(
        f"{label} : questions demandées et reçues",
        {"x": 0, "y": 0, "w": 12, "h": 7},
        _loki(uid),
        [
            target(daily("requested", "sum_over_time"), "Demandées", "A"),
            target(daily("received", "sum_over_time"), "Reçues", "B"),
        ],
        custom=HOURLY_LINE,
        min=0,
        decimals=0,
    ) | {"interval": "1d"}
    times = _timeseries(
        f"{label} : heure d'envoi et de réception",
        {"x": 12, "y": 0, "w": 12, "h": 7},
        _loki(uid),
        [
            target(daily("sent_clock_s", "min_over_time"), "Envoi", "A"),
            target(daily("received_clock_s", "max_over_time"), "Réception", "B"),
        ],
        unit="clocks",
        custom=HOURLY_LINE,
    ) | {"interval": "1d"}
    return [counts, times]


def _last_line_time(selector: str, match: str, window: str) -> str:
    """Timestamp (ms) of the last log line containing `match`, for a "x hours ago" stat."""
    return (
        f'max_over_time({selector} |= "{match}" '
        "| label_format ts=`{{ __timestamp__ | unixEpoch }}` "
        f"| unwrap ts [{window}]) by () * 1000"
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
    def size(file: str) -> str:
        return (
            f'last_over_time({BACKUP} |= "{file} : " | regexp "{file} : (?P<size>[0-9]+) octets" '
            "| unwrap size [26h]) by ()"
        )

    return [
        _value_stat(uid, "Dernière sauvegarde réussie", _last_line_time(BACKUP, "terminée", "30d"), "dateTimeFromNow"),
        _status_stat(
            uid, "Sauvegarde des dernières 26 h",
            f'sum(count_over_time({BACKUP} |= "terminée" [26h])) or vector(0)',
            "réussie", "absente ou en échec",
        ),
        _value_stat(
            uid, "Échecs sur 7 jours",
            f'sum(count_over_time({BACKUP_FAILURE} |= "Email alert sent" [7d])) or vector(0)',
            "short", no_value="0", red_above=1,
        ),
        _value_stat(uid, "Base Postgres", size("postgres.dump"), "decbytes"),
        _value_stat(uid, "Base Phoenix", size("phoenix.db"), "decbytes"),
        _value_stat(uid, "Dernier test de restauration", _last_line_time(RESTORE, "Report recorded: restore", "30d"), "dateTimeFromNow"),
        _status_stat(
            uid, "Test de restauration (8 j)",
            f'sum(count_over_time({RESTORE} |= "Report recorded: restore (ok)" [8d])) or vector(0)',
            "réussi", "absent ou en échec",
        ),
        {
            "type": "logs",
            "title": "Historique des sauvegardes et des tests",
            "gridPos": {"x": 0, "y": 0, "w": 24, "h": 7},
            "datasource": _loki(uid),
            "targets": [
                _target(
                    uid,
                    '{app="rag-ionis", unit=~"rag-ionis-backup.service|rag-ionis-monitor@restore.service'
                    '|rag-ionis-notify-failure@rag-ionis-backup.service.service"} '
                    '|~ "Sauvegarde .* terminée|Report recorded: restore|Email alert sent"',
                )
            ],
            "options": {"showTime": True, "wrapLogMessage": True, "sortOrder": "Descending", "enableLogDetails": False},
            "timeFrom": HISTORY_WINDOW,
        },
    ]


def _content_update_panels(uid: str) -> list[dict]:
    def last(selector: str, pattern: str, field: str) -> str:
        return (
            f'last_over_time({selector} |= "terminee" | regexp `{pattern}` '
            f"| unwrap {field} [{HISTORY_WINDOW}]) by ()"
        )

    return [
        _value_stat(uid, "Dernière mise à jour des vidéos", _last_line_time(UPDATE_VIDEOS, "terminee", HISTORY_WINDOW), "dateTimeFromNow"),
        _value_stat(uid, "Nouvelles vidéos", last(UPDATE_VIDEOS, VIDEOS_SUMMARY, "new"), "short"),
        _value_stat(uid, "Vidéos traitées", last(UPDATE_VIDEOS, VIDEOS_SUMMARY, "done"), "short"),
        _value_stat(uid, "Erreurs (vidéos)", last(UPDATE_VIDEOS, VIDEOS_SUMMARY, "err"), "short", red_above=1),
        _value_stat(uid, "Dernière mise à jour des stats", _last_line_time(UPDATE_STATS, "terminee", HISTORY_WINDOW), "dateTimeFromNow"),
        _value_stat(uid, "Vidéos suivies", last(UPDATE_STATS, STATS_SUMMARY, "videos"), "short"),
        _value_stat(uid, "Erreurs (stats)", last(UPDATE_STATS, STATS_SUMMARY, "err"), "short", red_above=1),
        {
            "type": "logs",
            "title": "Historique des mises à jour du contenu",
            "gridPos": {"x": 0, "y": 0, "w": 24, "h": 7},
            "datasource": _loki(uid),
            "targets": [
                _target(
                    uid,
                    '{app="rag-ionis", unit=~"rag-ionis-update@(videos|stats).service'
                    '|rag-ionis-notify-failure@rag-ionis-update@(videos|stats).service.service"} '
                    '|~ "Mise a jour des .* terminee|update skipped|Email alert sent"',
                )
            ],
            "options": {"showTime": True, "wrapLogMessage": True, "sortOrder": "Descending", "enableLogDetails": False},
            "timeFrom": HISTORY_WINDOW,
        },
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
        {"x": x, "y": INFOS_HEIGHT + 13 + HEALTH_ROW_HEIGHT, "w": 12, "h": 8},
        datasource,
        [target],
        unit="percentunit",
        min=0,
        max=1,
        custom={"drawStyle": "line", "showPoints": "always", "spanNulls": True, "thresholdsStyle": {"mode": "line+area"}},
        thresholds={"mode": "absolute", "steps": [{"color": "red", "value": None}, {"color": "transparent", "value": 0.8}]},
    )


# Keep in sync with the timers in deploy/systemd/ and the FAQ section
# "Comment la santé du système est-elle surveillée ?" (interface/faq.html).
INFOS_MARKDOWN = f"""\
| En continu | Chaque jour (timers systemd) | Chaque semaine et chaque mois | Alertes, toutes par e-mail |
|---|---|---|---|
| **Docker** : santé de Postgres, de l'API et de Phoenix toutes les 60 s, relevée chaque minute dans les logs<br>**Beszel** : CPU, RAM, disque, conteneurs<br>**Upptime** : site, `/health` et Beszel, programmé toutes les 5 min mais en pratique quelques fois par jour<br>**Grafana** : alertes évaluées toutes les 5 min | **0 h 30–0 h 45** : sauvegarde Postgres et Phoenix vers S3<br>**4 h** : rapport qualité (canari complet le samedi)<br>**8 h–12 h** : conversations simulées, premières questions<br>**12 h 30** : lot de relances (Mistral Batch)<br>**16 h–20 h** : relances envoyées<br>**21 h** : statistiques, si nécessaire<br>**22 h 30** : questions simulées du lendemain | **Lundi 1 h 15** : test de restauration<br>**Dimanche 21 h 30** : mise à jour des vidéos<br>**1er et 15 du mois, 2 h** : recall sur le golden dataset | **Grafana** : 3 réponses 5xx en 15 min, 2 `rag_failed` en 30 min, p95 > 10 s sur 3 h, plus de 20 refus 429 en 1 h, aucun log systemd depuis 26 h, un conteneur en échec 5 min sur 10<br>**VPS** : une tâche systemd échoue (avec la fin de son journal)<br>**Healthchecks.io** : une des 6 tâches surveillées absente ou en retard<br>**Upptime** : site lent ou inaccessible<br>**Beszel** : VPS injoignable ou saturé |

Heures de Paris. Détails : [FAQ](https://ionis.tanguym.fr/faq#maintenance-disponibilite) · [runbook]({RUNBOOK_URL}) · \
[statut Upptime](https://tangmomb.github.io/status/) · [Beszel](https://monitor.tanguym.fr) · \
[Healthchecks](https://healthchecks.io/projects/) · [Phoenix](http://contabo:6006) via Tailscale \
(secours : `ssh -L 6006:127.0.0.1:6006 contabo`) · \
retrouver une requête : `{{app="rag-ionis", service="api"}} | request_id=~"<référence>.*"`
"""


# Shown in the ⓘ tooltip next to each panel title: what the panel counts, in plain words.
PANEL_DESCRIPTIONS = {
    "Questions répondues": (
        "Compte les lignes de log de l'API dont le champ JSON rag_event vaut « rag_answered » "
        "sur la période choisie : une ligne par question qui a reçu une réponse."
    ),
    "Questions en échec": (
        "Compte les lignes de log de l'API dont le champ rag_event vaut « rag_failed » : le RAG a "
        "planté en traitant la question. Le champ error de la ligne donne la cause. Rouge dès 1."
    ),
    "Réponses 5xx": (
        "Compte les lignes de log de l'API dont le champ status vaut 500 ou plus : erreur côté "
        "serveur. Rouge dès 1."
    ),
    "Refusées (429)": (
        "Compte les lignes de log de l'API dont le champ status vaut 429 : question refusée par la "
        "limite par IP ou par le budget journalier. Rouge au-delà de 20."
    ),
    "Réponse prête p50": (
        "Sur les lignes « rag_answered », lit le champ rag_answer_ready_ms et garde la médiane : "
        "la moitié des questions ont eu leur réponse prête en moins de ce temps. "
        "Rouge au-delà de 10 s."
    ),
    "Réponse prête p95": (
        "Sur les lignes « rag_answered », lit le champ rag_answer_ready_ms et garde le 95e "
        "percentile : 95 % des questions ont eu leur réponse prête en moins de ce temps. "
        "Rouge au-delà de 10 s."
    ),
    "Santé des conteneurs": (
        "Une bande par conteneur. Chaque minute, la tâche rag-ionis-container-health relève l'état "
        "que Docker a mesuré avec son healthcheck et l'écrit dans une ligne de log JSON (champs "
        "postgres_ok, api_ok, phoenix_ok). Vert : healthy. Rouge : check en échec, conteneur arrêté "
        "ou en démarrage. Vide : aucune ligne reçue."
    ),
    "Upptime : accès depuis l'extérieur": (
        "Ne vient pas des logs : lit le résumé publié par Upptime (history/summary.json du dépôt "
        "public tangmomb/status). Upptime teste le site, /health et Beszel depuis GitHub Actions "
        "toutes les 5 min. Disponibilité sur 24 h, 7 et 30 jours, temps de réponse moyen sur 24 h."
    ),
    "Dernier check Upptime": (
        "Heure du dernier passage d'Upptime, lue toutes les 10 min sur l'API GitHub par la tâche "
        "rag-ionis-upptime-lastcheck du VPS. Upptime est programmé toutes les 5 min, mais sur le "
        "plan gratuit GitHub retarde ou saute ces lancements : en pratique quelques passages par jour."
    ),
    "Recall : dernier canari et semaine précédente": (
        "Canari du samedi (4 h) : les 84 questions du golden dataset passent par le RAG complet. "
        "Recall = part des vidéos (et des extraits) attendus que la recherche a retrouvés, en moyenne "
        "par question. Bleu : dernier canari. Gris : celui de la semaine d'avant. Mesuré depuis le "
        "canari du 28/11 : la comparaison apparaît à partir du 5/12."
    ),
    "LLM juge : dernier canari et semaine précédente": (
        "Notes du juge LLM sur les réponses du canari du samedi. Fidélité : la réponse s'appuie sur "
        "les sources. Pertinence : elle répond à la question. Bleu : dernier canari. Gris : celui de "
        "la semaine d'avant. Seuls les canaris complets (84 questions) sont comparés."
    ),
    "Batch de nuit : questions demandées et reçues": (
        "Un point par jour. Batch Mistral de 22 h 30 qui écrit les questions simulées du lendemain : "
        "requêtes envoyées (demandées) et réponses réussies (reçues). Relevé toutes les 15 min par la "
        "tâche rag-ionis-llm-batches à partir de l'API Mistral."
    ),
    "Batch de nuit : heure d'envoi et de réception": (
        "Un point par jour : heure de soumission du batch de nuit à Mistral et heure à laquelle "
        "Mistral l'a terminé (heure de Paris)."
    ),
    "Batch de jour : questions demandées et reçues": (
        "Un point par jour. Batch Mistral de 12 h 30 qui écrit les relances des conversations "
        "simulées : requêtes envoyées (demandées) et réponses réussies (reçues). Les relances sont "
        "ensuite envoyées au RAG entre 16 h et 20 h."
    ),
    "Batch de jour : heure d'envoi et de réception": (
        "Un point par jour : heure de soumission du batch de jour à Mistral et heure à laquelle "
        "Mistral l'a terminé (heure de Paris). Le simulateur ne lit le résultat qu'à 16 h."
    ),
    "Dernière mise à jour des vidéos": (
        "Heure de la dernière mise à jour des vidéos terminée (chaque dimanche à 21 h 30) : la chaîne "
        "YouTube est relue, puis les nouvelles vidéos sont transcrites et indexées."
    ),
    "Nouvelles vidéos": "Vidéos apparues sur la chaîne YouTube lors de la dernière mise à jour.",
    "Vidéos traitées": (
        "Vidéos dont le traitement complet (transcription, découpage, indexation) s'est terminé lors "
        "de la dernière mise à jour."
    ),
    "Erreurs (vidéos)": "Vidéos en erreur lors de la dernière mise à jour. Rouge dès 1.",
    "Dernière mise à jour des stats": (
        "Heure du dernier rafraîchissement des statistiques YouTube (vues, likes, commentaires). "
        "Le timer passe chaque soir à 21 h et ne relance que si la dernière réussite date d'environ "
        "3 jours (3 jours moins 1 h de marge)."
    ),
    "Vidéos suivies": "Nombre de vidéos du corpus dont les statistiques ont été relevées.",
    "Erreurs (stats)": "Vidéos en erreur lors du dernier rafraîchissement des statistiques. Rouge dès 1.",
    "Historique des mises à jour du contenu": (
        "30 derniers jours : résumé de chaque mise à jour des vidéos et des statistiques, passages "
        "sautés (moins de 3 jours depuis la dernière réussite) et e-mails d'échec."
    ),
    "Dernière sauvegarde réussie": (
        "Heure de la dernière ligne « Sauvegarde … terminée » écrite par la sauvegarde nocturne "
        "(Postgres et Phoenix vers S3 Scaleway, chaque nuit entre 0 h 30 et 0 h 45)."
    ),
    "Sauvegarde des dernières 26 h": (
        "Vert si une sauvegarde s'est terminée dans les dernières 26 h. Rouge si elle a échoué ou "
        "n'a pas tourné (timer arrêté, VPS éteint)."
    ),
    "Échecs sur 7 jours": (
        "Nombre d'e-mails d'échec envoyés pour la sauvegarde sur 7 jours "
        "(rag-ionis-notify-failure). Rouge dès 1."
    ),
    "Base Postgres": "Taille du fichier postgres.dump envoyé lors de la dernière sauvegarde.",
    "Base Phoenix": "Taille du fichier phoenix.db (traces) envoyé lors de la dernière sauvegarde.",
    "Dernier test de restauration": (
        "Heure du dernier test de restauration (chaque lundi à 1 h 15) : la dernière sauvegarde est "
        "téléchargée et restaurée dans une base jetable pour vérifier qu'elle est utilisable."
    ),
    "Test de restauration (8 j)": (
        "Vert si un test de restauration a réussi dans les 8 derniers jours. Rouge s'il a échoué, "
        "signalé une anomalie ou n'a pas tourné."
    ),
    "Historique des sauvegardes et des tests": (
        "Une ligne par sauvegarde terminée, par test de restauration (ok, anomaly ou failed) et par "
        "e-mail d'échec de sauvegarde, les plus récentes en haut. Limité à la durée de conservation "
        "des logs dans Grafana Cloud."
    ),
    "Questions par heure": (
        "Un point par heure : nombre de lignes « rag_answered » (répondues) et « rag_failed » "
        "(en échec) de l'API pendant cette heure. Une heure sans question est à 0."
    ),
    "Latence « réponse prête » par heure": (
        "Un point par heure, calculé sur les questions de cette heure : médiane (p50, la moitié des "
        "réponses sont prêtes plus vite) et p95 (95 % plus vite) du champ rag_answer_ready_ms. "
        "Pas de point pour une heure sans question. La ligne rouge marque l'objectif de 10 s."
    ),
    "Recall du golden dataset (seuil 80 %)": (
        "Ne vient pas des logs : lit l'historique des rapports (/api/monitoring/history). Part des "
        "vidéos et des extraits attendus que la recherche retrouve sur le golden dataset, mesurée "
        "les 1er et 15 du mois et à chaque déploiement qui touche la recherche."
    ),
    "Fidélité des réponses (seuil 80 %)": (
        "Ne vient pas des logs : lit l'historique des rapports (/api/monitoring/history). Note du "
        "juge LLM sur les réponses de la veille (rapport de 4 h) et sur le canari du samedi : les "
        "réponses s'appuient-elles bien sur les sources ?"
    ),
    "Codes HTTP ≥ 400": (
        "Compte les lignes de log de l'API par valeur du champ status, pour tous les codes d'erreur "
        "(400 et plus) : 404, 429, 500…"
    ),
    "Erreurs récentes (API et tâches)": (
        "Lignes brutes de tous les services (API, base, Phoenix, tâches systemd) qui contiennent "
        "traceback, un niveau error ou critical, « échec » ou « failed ». Les plus récentes en haut."
    ),
}


def dashboard(loki_uid: str, infinity_uid: str | None) -> dict[str, Any]:
    loki = _loki(loki_uid)
    answered = f'{API} | rag_event="rag_answered"'
    ready = f'{answered} | json ready="rag_answer_ready_ms" | __error__="" | unwrap ready'
    top = INFOS_HEIGHT
    panels: list[dict[str, Any]] = [
        {
            "type": "text",
            "title": "Infos",
            "gridPos": {"x": 0, "y": 0, "w": 24, "h": INFOS_HEIGHT},
            "options": {"mode": "markdown", "content": INFOS_MARKDOWN},
        },
        _stat(loki_uid, "Questions répondues", f"sum(count_over_time({answered} [$__range]))", 0),
        _stat(loki_uid, "Questions en échec", f'sum(count_over_time({API} | rag_event="rag_failed" [$__range]))', 4, red_above=1),
        _stat(loki_uid, "Réponses 5xx", f"sum(count_over_time({API} | status >= 500 [$__range]))", 8, red_above=1),
        _stat(loki_uid, "Refusées (429)", f"sum(count_over_time({API} | status = 429 [$__range]))", 12, red_above=20),
        _stat(loki_uid, "Réponse prête p50", f"quantile_over_time(0.5, {ready} [$__range]) by ()", 16, unit="ms", red_above=10_000),
        _stat(loki_uid, "Réponse prête p95", f"quantile_over_time(0.95, {ready} [$__range]) by ()", 20, unit="ms", red_above=10_000),
        _health_timeline(loki_uid, top + 4),
        _upptime_last_check(loki_uid),
        *_backup_panels(loki_uid),
        *_content_update_panels(loki_uid),
        *_batch_panels(loki_uid, "nuit", "Batch de nuit"),
        *_batch_panels(loki_uid, "jour", "Batch de jour"),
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
        panels += [
            _canary_comparison_panel(infinity_uid, "Recall : dernier canari et semaine précédente", "recall"),
            _canary_comparison_panel(infinity_uid, "LLM juge : dernier canari et semaine précédente", "judge"),
        ]
        panels += [
            _quality_panel(
                infinity_uid,
                "Recall du golden dataset (seuil 80 %)",
                "recall",
                [("video_recall", "Recall vidéo"), ("chunk_recall", "Recall chunks")],
                0,
            ),
            _quality_panel(
                infinity_uid,
                "Fidélité des réponses (seuil 80 %)",
                "faithfulness",
                [("canary_faithfulness", "Canari"), ("traffic_faithfulness", "Trafic réel")],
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
        {
            "type": "logs",
            "title": "Erreurs récentes (API et tâches)",
            "gridPos": {"x": 12, "y": top + 21 + HEALTH_ROW_HEIGHT, "w": 12, "h": 8},
            "datasource": loki,
            "targets": [
                _target(
                    loki_uid,
                    '{app="rag-ionis"} |~ "(?i)traceback|\\"level\\": ?\\"(error|critical)\\"|échec|failed"',
                )
            ],
            "options": {"showTime": True, "wrapLogMessage": True, "sortOrder": "Descending"},
        },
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
    ("Infos", False, [("Infos", 0, 0, 24, INFOS_HEIGHT)]),
    ("Trafic et latence", False, [
        ("Questions répondues", 0, 0, 4, 4),
        ("Questions en échec", 4, 0, 4, 4),
        ("Réponses 5xx", 8, 0, 4, 4),
        ("Refusées (429)", 12, 0, 4, 4),
        ("Réponse prête p50", 16, 0, 4, 4),
        ("Réponse prête p95", 20, 0, 4, 4),
        ("Questions par heure", 0, 4, 12, 9),
        ("Latence « réponse prête » par heure", 12, 4, 12, 9),
        ("Codes HTTP ≥ 400", 0, 13, 24, 8),
    ]),
    ("Disponibilité", False, [
        ("Santé des conteneurs", 0, 0, 12, HEALTH_ROW_HEIGHT),
        ("Upptime : accès depuis l'extérieur", 12, 0, 9, HEALTH_ROW_HEIGHT),
        ("Dernier check Upptime", 21, 0, 3, HEALTH_ROW_HEIGHT),
        ("Erreurs récentes (API et tâches)", 0, HEALTH_ROW_HEIGHT, 24, 8),
    ]),
    ("Sauvegarde", False, [
        ("Dernière sauvegarde réussie", 0, 0, 4, 4),
        ("Sauvegarde des dernières 26 h", 4, 0, 4, 4),
        ("Échecs sur 7 jours", 8, 0, 3, 4),
        ("Base Postgres", 11, 0, 3, 4),
        ("Base Phoenix", 14, 0, 3, 4),
        ("Dernier test de restauration", 17, 0, 3, 4),
        ("Test de restauration (8 j)", 20, 0, 4, 4),
        ("Historique des sauvegardes et des tests", 0, 4, 24, 7),
    ]),
    ("Mise à jour du contenu", False, [
        ("Dernière mise à jour des vidéos", 0, 0, 4, 4),
        ("Nouvelles vidéos", 4, 0, 3, 4),
        ("Vidéos traitées", 7, 0, 3, 4),
        ("Erreurs (vidéos)", 10, 0, 3, 4),
        ("Dernière mise à jour des stats", 13, 0, 4, 4),
        ("Vidéos suivies", 17, 0, 4, 4),
        ("Erreurs (stats)", 21, 0, 3, 4),
        ("Historique des mises à jour du contenu", 0, 4, 24, 7),
    ]),
    ("Canari", False, [
        ("Recall : dernier canari et semaine précédente", 0, 0, 12, 8),
        ("LLM juge : dernier canari et semaine précédente", 12, 0, 12, 8),
    ]),
    # Grafana rows cannot nest: the night and day batches are the two lines of this row.
    ("LLM batches", False, [
        ("Batch de nuit : questions demandées et reçues", 0, 0, 12, 7),
        ("Batch de nuit : heure d'envoi et de réception", 12, 0, 12, 7),
        ("Batch de jour : questions demandées et reçues", 0, 7, 12, 7),
        ("Batch de jour : heure d'envoi et de réception", 12, 7, 12, 7),
    ]),
    ("Qualité", True, [
        ("Recall du golden dataset (seuil 80 %)", 0, 0, 12, 8),
        ("Fidélité des réponses (seuil 80 %)", 12, 0, 12, 8),
    ]),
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
        for panel_title, x, dy, w, h in present:
            if panel_title == "Santé des conteneurs" and "Upptime : accès depuis l'extérieur" not in by_title:
                w = 21  # no Infinity: the health timeline also takes the Upptime table's place
            children.append({**by_title[panel_title], "gridPos": {"x": x, "y": y + dy, "w": w, "h": h}})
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
        print("⚠ Plugin Infinity absent : dashboard sans les courbes de recall et de fidélité.", file=sys.stderr)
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

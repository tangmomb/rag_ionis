"""Healthchecks (tâches planifiées) et Grafana (alertes, dashboard) restent alignés avec systemd."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
SYSTEMD_DIR = ROOT_DIR / "deploy" / "systemd"
INSTALLER = ROOT_DIR / "deploy" / "install-systemd-timers.sh"


def load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # Les dataclasses relisent leur module dans sys.modules.
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


healthchecks = load(ROOT_DIR / "deploy" / "healthchecks" / "setup_checks.py")
grafana = load(ROOT_DIR / "deploy" / "grafana" / "apply_grafana.py")
email_sender = load(SYSTEMD_DIR / "rag-ionis-email.py")


def slug_of(unit: str) -> str:
    """Même dérivation que rag-ionis-healthcheck.sh."""
    return unit.removesuffix(".service").replace("@", "-")


class HealthchecksTests(unittest.TestCase):
    def test_monitored_timers_have_a_check_on_the_same_schedule(self) -> None:
        checks = {check.unit: check for check in healthchecks.CHECKS}
        # Synthetic jobs are installed separately and report failures via systemd.
        # The health, Upptime and batch snapshots only feed the dashboard: Grafana's
        # "Logs : plus rien reçu" alert notices when they stop.
        display_only = {"rag-ionis-container-health.timer", "rag-ionis-upptime-lastcheck.timer",
                        "rag-ionis-llm-batches.timer"}
        timers = sorted(timer for timer in SYSTEMD_DIR.glob("*.timer")
                        if not timer.name.startswith("rag-ionis-synthetic-") and timer.name not in display_only)
        self.assertTrue(timers)
        for timer in timers:
            text = timer.read_text(encoding="utf-8")
            unit = re.search(r"^Unit=(\S+)$", text, re.M).group(1)
            self.assertIn(unit, checks, f"{timer.name} n'a pas de check healthchecks")
            check = checks[unit]
            self.assertEqual(slug_of(unit), check.slug)
            hour, minute = re.search(r"(\d\d):(\d\d):00", text).groups()
            cron_minute, cron_hour = check.schedule.split()[:2]
            self.assertEqual((int(minute), int(hour)), (int(cron_minute), int(cron_hour)), timer.name)
        # La sauvegarde est installée hors du dépôt mais a aussi son check.
        self.assertIn("rag-ionis-backup.service", checks)

    def test_payload_upserts_on_slug_in_paris_time(self) -> None:
        payload = healthchecks.payload(healthchecks.CHECKS[0])
        self.assertEqual(payload["unique"], ["slug"])
        self.assertEqual(payload["tz"], "Europe/Paris")
        self.assertGreater(payload["grace"], 0)

    def test_jobs_ping_start_success_and_failure(self) -> None:
        for name in ("rag-ionis-monitor@.service", "rag-ionis-update@.service"):
            unit = (SYSTEMD_DIR / name).read_text(encoding="utf-8")
            self.assertIn("ExecStartPre=-/usr/bin/bash /usr/local/bin/rag-ionis-healthcheck.sh %n start", unit)
            self.assertIn("ExecStartPost=-/usr/bin/bash /usr/local/bin/rag-ionis-healthcheck.sh %n success", unit)
        notify = (SYSTEMD_DIR / "rag-ionis-notify-failure.sh").read_text(encoding="utf-8")
        self.assertLess(notify.index("rag-ionis-healthcheck.sh"), notify.index("rag-ionis-email.py"))
        installer = INSTALLER.read_text(encoding="utf-8")
        self.assertIn("rag-ionis-backup.service.d/healthcheck.conf", installer)
        self.assertIn("ExecStartPre=-+/usr/bin/bash /usr/local/bin/rag-ionis-healthcheck.sh %%n start", installer)
        self.assertIn("ExecStartPost=-+/usr/bin/bash /usr/local/bin/rag-ionis-healthcheck.sh %%n success", installer)
        script = (SYSTEMD_DIR / "rag-ionis-healthcheck.sh").read_text(encoding="utf-8")
        # La clé de ping ne doit jamais apparaître sur la ligne de commande (ps).
        self.assertIn("--config -", script)

    @unittest.skipIf(os.name == "nt" or shutil.which("bash") is None, "bash POSIX requis")
    def test_ping_script_never_fails_the_job(self) -> None:
        script = SYSTEMD_DIR / "rag-ionis-healthcheck.sh"
        with tempfile.TemporaryDirectory() as directory:
            env = {**os.environ, "RAG_IONIS_HEALTHCHECKS_ENV_FILE": str(Path(directory) / "absent.env")}
            result = subprocess.run(
                ["bash", str(script), "rag-ionis-monitor@quality.service", "fail"],
                env=env, capture_output=True, text=True, check=False,
            )
        self.assertEqual(result.returncode, 0)
        self.assertIn("rag-ionis-monitor-quality", result.stderr)


class EmailTests(unittest.TestCase):
    def test_starttls_precedes_login_and_preserves_utf8(self) -> None:
        config = email_sender.configparser.ConfigParser(interpolation=None)
        config.read_dict({"smtp": {
            "host": "smtp.example.com", "security": "starttls",
            "username": "alerts@example.com", "password": "test-secret",
            "from": "alerts@example.com", "to": "alerts@example.com",
        }})
        with patch.object(email_sender.smtplib, "SMTP") as connect:
            smtp = connect.return_value.__enter__.return_value
            smtp.send_message.return_value = {}
            email_sender.send(config["smtp"], "Échec", "🔴 Échec de la sauvegarde")

        connect.assert_called_once_with("smtp.example.com", 587, timeout=20)
        self.assertEqual([call[0] for call in smtp.method_calls], ["starttls", "login", "send_message"])
        message = smtp.send_message.call_args.args[0]
        self.assertEqual(message["From"], "alerts@example.com")
        self.assertEqual(message["To"], "alerts@example.com")
        self.assertEqual(message["Subject"], "Échec")
        self.assertEqual(message.get_content(), "🔴 Échec de la sauvegarde\n")


def jsonl_printf(script: Path) -> str:
    """The printf format of the script's JSONL line, without its trailing newline."""
    match = re.search(r"""printf '(\{"event":[^']*)\\n'""", script.read_text(encoding="utf-8"))
    assert match, f"no JSONL printf in {script.name}"
    return match.group(1)


class TaskLogTests(unittest.TestCase):
    """Each scheduled task writes, next to its sentence, one compact JSON line read by Grafana."""

    def assert_line(self, line: str, example: dict) -> None:
        self.assertNotIn("\n", line)
        self.assertNotIn(", ", line)  # compact: no space after the separators
        parsed = json.loads(line)
        self.assertEqual(list(parsed), list(example))
        for key, value in parsed.items():
            self.assertIs(type(value), type(example[key]), key)

    def test_shell_tasks_write_typed_json_next_to_their_sentence(self) -> None:
        cases = (
            (SYSTEMD_DIR / "rag-ionis-backup.sh", "Sauvegarde %s terminée.",
             ("2026-11-27T2337Z", 10473306, 204369920), grafana.EXAMPLE_BACKUP),
            (ROOT_DIR / "deploy" / "record-report.sh", "Report recorded: %s (%s).",
             ("restore", "ok"), grafana.EXAMPLE_RESTORE),
            (ROOT_DIR / "deploy" / "run-scheduled-update.sh", "update skipped: last successful run",
             ("stats", 172627, 255600), grafana.EXAMPLE_STATS_SKIPPED),
        )
        for script, sentence, values, example in cases:
            with self.subTest(script=script.name):
                # The sentence stays: journalctl and the failure e-mails read it.
                self.assertIn(sentence, script.read_text(encoding="utf-8"))
                self.assert_line(jsonl_printf(script) % values, example)
                self.assertEqual(json.loads(jsonl_printf(script) % values), example)

    def test_failure_email_line_escapes_the_unit_name(self) -> None:
        script = (SYSTEMD_DIR / "rag-ionis-notify-failure.sh").read_text(encoding="utf-8")
        self.assertIn("Email alert sent for %s.", script)
        code = re.search(r"/usr/bin/python3 -c '([^']*)' \"\$\{unit\}\"", script).group(1)
        for unit in ("rag-ionis-backup.service", 'odd"unit\\x2d.service'):
            with self.subTest(unit=unit):
                line = subprocess.run(
                    [sys.executable, "-c", code, unit], capture_output=True, text=True, check=True
                ).stdout.rstrip("\n")
                self.assert_line(line, grafana.EXAMPLE_BACKUP_FAILURE)
                self.assertEqual(json.loads(line), {"event": "failure_email", "unit": unit})

    def test_content_updates_write_typed_json(self) -> None:
        sys.path.insert(0, str(ROOT_DIR))
        try:
            from pipeline.update_stats import stats_update_event
            from pipeline.update_videos import videos_update_event
        finally:
            sys.path.remove(str(ROOT_DIR))
        videos = videos_update_event({"new_videos": 0, "pipeline_videos_completed": 0, "errors_count": 0})
        stats = stats_update_event({"videos_updated": 209, "stats_snapshots": 209, "errors_count": 0})
        self.assert_line(json.dumps(videos, separators=(",", ":")), grafana.EXAMPLE_VIDEOS)
        self.assert_line(json.dumps(stats, separators=(",", ":")), grafana.EXAMPLE_STATS)
        self.assertEqual((videos, stats), (grafana.EXAMPLE_VIDEOS, grafana.EXAMPLE_STATS))
        for module in ("update_videos", "update_stats"):
            source = (ROOT_DIR / "pipeline" / f"{module}.py").read_text(encoding="utf-8")
            self.assertIn("terminee: ", source)
            self.assertIn('separators=(",", ":")', source)


class GrafanaTests(unittest.TestCase):
    def test_rules_target_loki_and_the_email_contact_point(self) -> None:
        contact = grafana.contact_point("alerts@example.com")
        self.assertEqual(contact["type"], "email")
        self.assertEqual(contact["settings"], {"addresses": "alerts@example.com"})
        group = grafana.rule_group("loki-uid")
        self.assertEqual(group["interval"], 300)
        uids = [rule["uid"] for rule in group["rules"]]
        self.assertEqual(len(uids), len(set(uids)))
        serialized = json.dumps(group)
        self.assertNotIn("${loki}", serialized)
        for rule in group["rules"]:
            self.assertEqual(rule["data"][0]["datasourceUid"], "loki-uid")
            self.assertEqual(rule["notification_settings"]["receiver"], grafana.CONTACT_POINT)
            self.assertEqual(rule["folderUID"], grafana.FOLDER_UID)

    def test_only_the_absent_logs_rule_alerts_on_no_data(self) -> None:
        no_data = {rule["uid"]: rule["noDataState"] for rule in grafana.alert_rules()}
        self.assertEqual(no_data.pop("rag-ionis-logs-absent"), "Alerting")
        self.assertEqual(set(no_data.values()), {"OK"})

    def test_latency_is_followed_on_the_dashboard_not_by_an_alert(self) -> None:
        uids = {rule["uid"] for rule in grafana.alert_rules()}
        self.assertNotIn("rag-ionis-answer-ready-p95", uids)

    def test_dashboard_skips_infinity_panels_without_the_plugin(self) -> None:
        def flat(dashboard: dict) -> list[dict]:
            # Folded rows carry their panels inside them.
            return [child for panel in dashboard["panels"] for child in [panel, *panel.get("panels", [])]]

        with_infinity = flat(grafana.dashboard("loki-uid", "infinity-uid"))
        without = grafana.dashboard("loki-uid", None)
        self.assertNotIn(grafana.INFINITY_TYPE, json.dumps(without))
        self.assertNotIn("Canari", {panel["title"] for panel in flat(without)})
        roots = {
            (target["url"].rsplit("/", 1)[-1], target["root_selector"])
            for panel in with_infinity
            for target in panel.get("targets", [])
            if "root_selector" in target
        }
        self.assertEqual(roots, {
            # Séries de /api/monitoring/history.
            ("history", "traffic_faithfulness"),
            ("history", "faithfulness"),
            ("history", "canary_comparison.recall"),
            ("history", "canary_comparison.judge"),
            # Résumé public d'Upptime.
            ("summary.json", ""),
        })

    def test_task_panels_read_json_fields_and_still_the_old_text(self) -> None:
        def flat(dashboard: dict) -> list[dict]:
            return [child for panel in dashboard["panels"] for child in [panel, *panel.get("panels", [])]]

        panels = {panel["title"]: panel for panel in flat(grafana.dashboard("loki-uid", None))}
        expected = {
            "Dernière sauvegarde réussie": ('event="backup_done"', '|= "terminée"'),
            "Sauvegarde des dernières 26 h": ('event="backup_done"', '|= "terminée"'),
            "Échecs sur 7 jours": ('event="failure_email"', '|= "Email alert sent"'),
            "Base Postgres": ("unwrap postgres_dump_bytes", "postgres.dump : (?P<size>"),
            "Base Phoenix": ("unwrap phoenix_db_bytes", "phoenix.db : (?P<size>"),
            "Dernier test de restauration": ('event="report_recorded" | kind="restore"', "Report recorded: restore"),
            "Test de restauration (8 j)": ('kind="restore" | status="ok"', "Report recorded: restore (ok)"),
            "Dernière mise à jour des vidéos": ('event="videos_update"', '|= "terminee"'),
            "Nouvelles vidéos": ("unwrap new_videos", "unwrap new "),
            "Vidéos traitées": ("unwrap pipelines_completed", "unwrap done "),
            "Erreurs (vidéos)": ('event="videos_update" | unwrap errors', "unwrap err "),
            "Dernière mise à jour des stats": ('event="stats_update"', '|= "terminee"'),
            "Vidéos suivies": ("unwrap videos_updated", "unwrap videos "),
            "Erreurs (stats)": ('event="stats_update" | unwrap errors', "unwrap err "),
        }
        for title, (new, legacy) in expected.items():
            with self.subTest(title=title):
                expr = panels[title]["targets"][0]["expr"]
                self.assertIn('| json | __error__="" | event=', expr)
                self.assertIn(new, expr)
                # Until the old sentences leave the 30-day windows (LEGACY comment).
                self.assertIn(legacy, expr)
                self.assertIn(" or ", expr)
                # The JSONL query comes first: `or` keeps it when both have a value.
                self.assertLess(expr.index("| json"), expr.index(legacy))

    def test_task_row_headers_show_real_jsonl_lines(self) -> None:
        for title in ("Sauvegarde", "Mise à jour du contenu", "Mise à jour des statistiques"):
            with self.subTest(title=title):
                header, height = grafana.ROW_HEADERS[title]
                self.assertIn("Exemple (log au format JSONL) :", header)
                self.assertNotIn("texte libre", header)
                blocks = re.findall(r"```json\n(.*?)\n```", header, re.S)
                self.assertTrue(blocks)
                for block in blocks:
                    for line in re.findall(r"^\{.*?\}$", block, re.S | re.M):
                        self.assertIn("event", json.loads(line))
                    for row in block.splitlines():
                        self.assertLessEqual(len(row), grafana.EXAMPLE_LINE_CHARS + 2)

    def test_pick_datasources_prefers_the_stack_logs(self) -> None:
        loki, infinity = grafana.pick_datasources(
            [
                {"type": "loki", "uid": "other", "name": "grafanacloud-usage"},
                {"type": "loki", "uid": "logs", "name": "grafanacloud-stack-logs"},
                {"type": grafana.INFINITY_TYPE, "uid": "inf", "name": "infinity"},
            ]
        )
        self.assertEqual((loki, infinity), ("logs", "inf"))


if __name__ == "__main__":
    unittest.main()

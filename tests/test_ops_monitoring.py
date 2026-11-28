"""Healthchecks (tâches planifiées) et Grafana (alertes, dashboard) restent alignés avec systemd."""

from __future__ import annotations

import importlib.util
import io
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


def exit_line_code(script: Path, function: str) -> str:
    """The Python heredoc that the script's EXIT trap `function` runs to write its JSONL line."""
    body = script.read_text(encoding="utf-8").split(f"{function}() {{", 1)[1]
    return body.split("<<'PY' || true\n", 1)[1].split("\nPY\n", 1)[0]


def run_python(code: str, *args: str) -> str:
    return subprocess.run(
        [sys.executable, "-c", code, *args], capture_output=True, text=True, encoding="utf-8", check=True,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    ).stdout.rstrip("\n")


class TaskLogTests(unittest.TestCase):
    """Each scheduled task writes one compact JSON line per run, ok or failed, read by Grafana."""

    def assert_line(self, line: str, example: dict) -> None:
        self.assertNotIn("\n", line)
        parsed = json.loads(line)
        # Compact: no space after the separators.
        self.assertEqual(line, json.dumps(parsed, ensure_ascii=False, separators=(",", ":")))
        self.assertEqual(parsed, example)
        for key, value in parsed.items():
            self.assertIs(type(value), type(example[key]), key)

    def test_backup_writes_its_line_on_exit_whatever_the_result(self) -> None:
        script = SYSTEMD_DIR / "rag-ionis-backup.sh"
        text = script.read_text(encoding="utf-8")
        # The trap is set before any step, and keeps the exit code: systemd still sees the failure.
        self.assertLess(text.index("trap on_exit EXIT"), text.index("cd \"${deploy_dir}\""))
        self.assertIn('  exit "${code}"\n}', text)
        self.assertIn("Sauvegarde %s terminée.", text)  # the sentence stays for journalctl
        for step in ("postgres_dump", "phoenix_copy", "size_check", "retention"):
            self.assertIn(f"step={step}\n", text)
        code = exit_line_code(script, "on_exit")
        self.assert_line(
            run_python(code, "0", "retention", "2026-11-27T2337Z", "", "10473306", "204369920"),
            grafana.EXAMPLE_BACKUP,
        )
        self.assert_line(
            run_python(code, "1", "size_check", "2026-11-28T2337Z", "phoenix.db fait 12 octets", "0", "0"),
            grafana.EXAMPLE_BACKUP_FAILED,
        )

    @unittest.skipUnless(shutil.which("bash"), "bash absent")
    def test_reports_are_emailed_only_on_an_anomaly(self) -> None:
        text = (ROOT_DIR / "deploy" / "run-monitoring.sh").read_text(encoding="utf-8")
        publish = "publish() {" + text.split("publish() {", 1)[1].split("\n}\n", 1)[0] + "\n}\n"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "record-report.sh").write_text("exit 0\n", encoding="utf-8")
            mailer = root / "email.py"
            mailer.write_text(
                "import sys\nopen(sys.argv[0] + '.sent', 'a', encoding='utf-8').write(sys.argv[1] + '\\n')\n",
                encoding="utf-8",
            )
            script = (
                f"set -euo pipefail\nscript_dir='{root.as_posix()}'\nworkdir='{root.as_posix()}'\n"
                f"email_script='{mailer.as_posix()}'\n"
                + publish.replace("/usr/bin/python3", f"'{Path(sys.executable).as_posix()}'")
                .replace("/usr/bin/bash", "bash")
                + "publish quality ok '{}' 'Rapport sans souci'\n"
                + "publish quality anomaly '{}' 'Fidélité basse'\n"
                + "publish restore failed '{}' 'Restauration en échec'\n"
            )
            # The resolved path: on Windows, a bare "bash" can start WSL instead of Git Bash.
            subprocess.run([shutil.which("bash"), "-c", script], check=True, capture_output=True)
            sent = (root / "email.py.sent").read_text(encoding="utf-8").splitlines()

        self.assertEqual(sent, ["[RAG IONIS] Fidélité basse", "[RAG IONIS] Restauration en échec"])

    def test_restore_writes_its_line_on_exit_whatever_the_result(self) -> None:
        script = ROOT_DIR / "deploy" / "run-monitoring.sh"
        text = script.read_text(encoding="utf-8")
        restore = text.split("\n  restore)\n", 1)[1]
        self.assertLess(restore.index("trap restore_on_exit EXIT"), restore.index('exec 9>"${state_dir}/backup.lock"'))
        # A later trap would replace it and lose the line.
        self.assertEqual(restore.count("trap "), 2)  # `trap - EXIT` inside, then the trap itself
        self.assertLess(restore.index("publish restore"), restore.index('restore_result="$('))
        code = exit_line_code(script, "restore_on_exit")
        summary = json.dumps({"status": "ok", "message": "", "metrics": {"total_seconds": 27, "problems": []}})
        self.assert_line(run_python(code, "0", "report", "", "ok", "2026-11-22T2330Z", summary), grafana.EXAMPLE_RESTORE)
        self.assert_line(
            run_python(code, "1", "s3_download", "", "", "2026-11-29T2330Z", ""), grafana.EXAMPLE_RESTORE_FAILED
        )
        anomaly = json.dumps({"metrics": {"total_seconds": 30, "problems": ["vidéos : 1 restaurés pour 209 en prod"]}})
        self.assertEqual(
            json.loads(run_python(code, "0", "report", "", "anomaly", "2026-11-22T2330Z", anomaly)),
            {"event": "restore", "status": "anomaly", "backup": "2026-11-22T2330Z", "total_seconds": 30,
             "problems": ["vidéos : 1 restaurés pour 209 en prod"]},
        )
        # A failure after the report was computed (e-mail not sent) is still a failure.
        self.assertEqual(json.loads(run_python(code, "1", "report", "", "ok", "x", summary))["status"], "failed")
        # The generic report helper no longer writes a JSONL line of its own.
        self.assertNotIn('"event"', (ROOT_DIR / "deploy" / "record-report.sh").read_text(encoding="utf-8"))

    def test_update_wrapper_writes_skipped_and_the_failures_python_cannot(self) -> None:
        text = (ROOT_DIR / "deploy" / "run-scheduled-update.sh").read_text(encoding="utf-8")
        skipped = re.search(r"""printf '(\{"event":"%s","status":"skipped"[^']*)\\n'""", text).group(1)
        self.assert_line(skipped % ("stats_update", 172627, 255600), grafana.EXAMPLE_STATS_SKIPPED)
        failed = re.search(r"""printf '(\{"event":"%s","status":"failed"[^']*)\\n'""", text).group(1)
        self.assertEqual(
            json.loads(failed % ("videos_update", 137, "updater")),
            {"event": "videos_update", "status": "failed", "exit_code": 137, "step": "updater"},
        )
        # Written only when the module wrote no line, from the container output kept by tee.
        self.assertIn('| tee "${output_file}"', text)
        self.assertIn('grep -qs "\\"event\\":\\"${event}\\"" "${output_file:-/dev/null}"', text)
        self.assertLess(text.index("trap on_exit EXIT"), text.index('[[ -f "${env_file}" ]]'))
        self.assertIn("update skipped: last successful run", text)

    @unittest.skipIf(
        os.name == "nt" or shutil.which("bash") is None or shutil.which("python3") is None, "bash POSIX requis"
    )
    def test_shell_traps_keep_the_exit_code(self) -> None:
        backup = (SYSTEMD_DIR / "rag-ionis-backup.sh").read_text(encoding="utf-8")
        head = backup[backup.index("set -euo pipefail"):backup.index("trap on_exit EXIT")] + "trap on_exit EXIT\n"
        result = subprocess.run(["bash", "-c", head + "step=postgres_dump\nfalse\n"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout), {"event": "backup", "status": "failed", "exit_code": 1,
                                                     "step": "postgres_dump"})

    def test_failure_email_writes_no_log_line_of_its_own(self) -> None:
        # The failure is the task's `status` = `failed` field; the e-mail is only its consequence.
        script = (SYSTEMD_DIR / "rag-ionis-notify-failure.sh").read_text(encoding="utf-8")
        self.assertIn("Email alert sent for %s.", script)
        self.assertNotIn("failure_email", script)
        self.assertNotIn("json.dumps", script)

    def test_content_updates_write_ok_or_failed_and_still_fail(self) -> None:
        sys.path.insert(0, str(ROOT_DIR))
        try:
            from pipeline import update_stats, update_videos
            from pipeline.support.task_events import failed_event
        finally:
            sys.path.remove(str(ROOT_DIR))
        cases = (
            (update_videos, "run_videos_only", {"new_videos": 0, "pipeline_videos_completed": 0, "errors_count": 0},
             grafana.EXAMPLE_VIDEOS, "terminee: 0 nouvelle(s)"),
            (update_stats, "run_stats_only", {"videos_updated": 209, "stats_snapshots": 209, "errors_count": 0},
             grafana.EXAMPLE_STATS, "terminee: 209 video(s)"),
        )
        for module, run, metrics, example, sentence in cases:
            with self.subTest(module=module.__name__):
                with patch.object(module, "load_project_env"), patch.object(module, run, return_value=metrics), \
                        patch("sys.stdout", new_callable=io.StringIO) as out:
                    module.main()
                sentence_line, line = out.getvalue().splitlines()
                self.assertIn(sentence, sentence_line)
                self.assert_line(line, example)

                error = RuntimeError('connection to server at "postgres" failed\nretry later')
                with patch.object(module, "load_project_env"), patch.object(module, run, side_effect=error), \
                        patch("sys.stdout", new_callable=io.StringIO) as out:
                    with self.assertRaises(RuntimeError):  # the run still fails for systemd
                        module.main()
                self.assertEqual(json.loads(out.getvalue()), {
                    "event": example["event"], "status": "failed", "exit_code": 1,
                    "error": 'RuntimeError: connection to server at "postgres" failed retry later',
                })
        self.assertEqual(failed_event("videos_update", KeyboardInterrupt())["exit_code"], 130)
        self.assertEqual(failed_event("videos_update", SystemExit(2))["exit_code"], 2)
        self.assertIsNone(failed_event("videos_update", SystemExit(0)))
        self.assertLessEqual(len(failed_event("videos_update", ValueError("x" * 500))["error"]), 200)
        # The header's failed example has the fields of a real failed line.
        self.assertEqual(list(grafana.EXAMPLE_VIDEOS_FAILED), list(failed_event("videos_update", ValueError())))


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
            ("history", "llm_batches.nuit"),
            ("history", "llm_batches.jour"),
            # Résumé public d'Upptime.
            ("summary.json", ""),
        })

    def test_task_panels_read_json_fields_and_still_the_old_text(self) -> None:
        def flat(dashboard: dict) -> list[dict]:
            return [child for panel in dashboard["panels"] for child in [panel, *panel.get("panels", [])]]

        panels = {panel["title"]: panel for panel in flat(grafana.dashboard("loki-uid", None))}
        expected = {
            "Dernière sauvegarde réussie": ('(event="backup" and status="ok") or event="backup_done"', '|= "terminée"'),
            "Sauvegarde des dernières 26 h": ('(event="backup" and status="ok")', '|= "terminée"'),
            "Base Postgres": ("unwrap postgres_dump_bytes", "postgres.dump : (?P<size>"),
            "Base Phoenix": ("unwrap phoenix_db_bytes", "phoenix.db : (?P<size>"),
            "Dernier test de restauration": ('(event="restore" or (event="report_recorded" and kind="restore"))',
                                             "Report recorded: restore"),
            "Test de restauration (8 j)": ('kind="restore")) | status="ok"', "Report recorded: restore (ok)"),
            "Dernière mise à jour des vidéos": ('event="videos_update" and (status="ok" or status="")', '|= "terminee"'),
            "Nouvelles vidéos": ("unwrap new_videos", "unwrap new "),
            "Vidéos traitées": ("unwrap pipelines_completed", "unwrap done "),
            "Erreurs (vidéos)": ('event="videos_update" and (status="ok" or status="") | unwrap errors', "unwrap err "),
            "Dernière mise à jour des stats": ('event="stats_update" and (status="ok" or status="")', '|= "terminee"'),
            "Vidéos suivies": ("unwrap videos_updated", "unwrap videos "),
            "Erreurs (stats)": ('event="stats_update" and (status="ok" or status="") | unwrap errors', "unwrap err "),
        }
        for title, (new, legacy) in expected.items():
            with self.subTest(title=title):
                expr = panels[title]["targets"][0]["expr"]
                self.assertIn('| json | __error__="" | ', expr)
                self.assertIn(new, expr)
                # Until the old sentences leave the 30-day windows (LEGACY comment).
                self.assertIn(legacy, expr)
                self.assertIn(" or ", expr)
                # The JSONL query comes first: `or` keeps it when both have a value.
                self.assertLess(expr.index("| json"), expr.index(legacy))
        # Failures come from the task's own line only, never from an e-mail log.
        failures = panels["Échecs sur 7 jours"]["targets"][0]["expr"]
        self.assertIn('event="backup" and status="failed"', failures)
        self.assertNotIn("failure_email", failures)
        self.assertNotIn("Email alert sent", failures)

    def test_task_row_headers_show_real_jsonl_lines(self) -> None:
        for title in ("Sauvegarde", "Mise à jour du contenu", "Mise à jour des statistiques"):
            with self.subTest(title=title):
                header, height = grafana.ROW_HEADERS[title]
                self.assertIn("Exemple (log au format JSONL) :", header)
                self.assertNotIn("texte libre", header)
                blocks = re.findall(r"```json\n(.*?)\n```", header, re.S)
                self.assertTrue(blocks)
                statuses = set()
                for block in blocks:
                    for line in re.findall(r"^\{.*?\}$", block, re.S | re.M):
                        statuses.add(json.loads(line)["status"])
                    for row in block.splitlines():
                        self.assertLessEqual(len(row), grafana.EXAMPLE_LINE_CHARS + 2)
                # A success and the other outcome: failed, or skipped for the stats.
                self.assertEqual(len(statuses), 2)
                self.assertIn("ok", statuses)

    def test_pick_datasources_prefers_the_stack_logs(self) -> None:
        loki, infinity = grafana.pick_datasources(
            [
                {"type": "loki", "uid": "other", "name": "grafanacloud-usage"},
                {"type": "loki", "uid": "logs", "name": "grafanacloud-stack-logs"},
                {"type": grafana.INFINITY_TYPE, "uid": "inf", "name": "infinity"},
            ]
        )
        self.assertEqual((loki, infinity), ("logs", "inf"))


class LlmBatchLogTests(unittest.TestCase):
    batches = load(SYSTEMD_DIR / "rag-ionis-llm-batches.py")

    def test_tokens_are_summed_over_the_output_file_and_priced_at_the_batch_rate(self) -> None:
        def line(prompt: int, cached: int, completion: int, reasoning: int) -> str:
            return json.dumps({"response": {"body": {"usage": {
                "prompt_tokens": prompt, "completion_tokens": completion,
                "prompt_tokens_details": {"cached_tokens": cached},
                "completion_tokens_details": {"reasoning_tokens": reasoning},
            }}}})

        output = "\n".join([line(600_000, 100_000, 300_000, 250_000), line(400_000, 0, 200_000, 150_000)])
        job = {"output_file": "out", "model": "mistral-large-4"}
        with patch.object(self.batches, "get", return_value=output.encode()) as get:
            usage = self.batches.usage_of(job, "key")

        get.assert_called_once_with(f"{self.batches.FILES_URL}/out/content", "key")
        self.assertEqual(
            {k: usage[k] for k in ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens")},
            {"prompt_tokens": 1_000_000, "cached_tokens": 100_000, "completion_tokens": 500_000,
             "reasoning_tokens": 400_000},
        )
        # Half of: 0.9 M uncached input × 0.70 + 0.1 M cached × 0.07 + 0.5 M output × 2.10.
        self.assertAlmostEqual(usage["cost_usd"], 0.5 * (0.63 + 0.007 + 1.05))

    def test_each_batch_is_also_recorded_in_monitoring_reports(self) -> None:
        line = {"job_id": "job", "status": "SUCCESS", "failed": 0, "cost_usd": 0.02}
        seen: dict = {}

        def run(command, **kwargs):
            seen["command"] = command
            with open(command[-1], encoding="utf-8") as metrics:
                seen["metrics"] = json.load(metrics)
            return subprocess.CompletedProcess(command, 0, "", "")

        with (
            patch.object(self.batches.subprocess, "run", side_effect=run),
            patch.object(self.batches.tempfile, "NamedTemporaryFile", side_effect=self._closed_temp_file),
        ):
            self.batches.record(line)

        self.assertEqual(seen["command"][:4], ["/usr/bin/bash", str(self.batches.RECORD_REPORT), "llm_batch", "ok"])
        self.assertEqual(seen["metrics"], line)
        self.assertEqual(self.batches.report_status({"status": "SUCCESS", "failed": 2}), "anomaly")
        self.assertEqual(self.batches.report_status({"status": "TIMEOUT_EXCEEDED", "failed": 0}), "failed")

    def test_a_recording_failure_does_not_raise(self) -> None:
        failed = subprocess.CompletedProcess([], 1, "", "postgres down")
        with (
            patch.object(self.batches.subprocess, "run", return_value=failed),
            patch.object(self.batches.tempfile, "NamedTemporaryFile", side_effect=self._closed_temp_file),
            patch("sys.stderr", new_callable=io.StringIO) as stderr,
        ):
            self.batches.record({"job_id": "job", "status": "SUCCESS", "failed": 0})

        self.assertIn("postgres down", stderr.getvalue())

    _real_temp_file = staticmethod(tempfile.NamedTemporaryFile)

    @classmethod
    def _closed_temp_file(cls, *args, **kwargs):
        # Windows cannot reopen an open NamedTemporaryFile; the VPS (Linux) can.
        return cls._real_temp_file(*args, delete=False, **kwargs)

    def test_unknown_model_or_missing_output_has_no_price(self) -> None:
        self.assertIsNone(self.batches.usage_of({"output_file": None, "model": "mistral-large-4"}, "key")["cost_usd"])
        with patch.object(self.batches, "get", return_value=b""):
            self.assertIsNone(self.batches.usage_of({"output_file": "out", "model": "other"}, "key")["cost_usd"])


if __name__ == "__main__":
    unittest.main()

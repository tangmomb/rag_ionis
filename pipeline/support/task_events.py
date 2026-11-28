"""One JSONL line per scheduled task run, read by the Grafana dashboard.

The task's sentence stays for journalctl and the failure e-mails; this line carries the
same result as typed fields, with `status` for success and failure alike.
"""

from __future__ import annotations

import json
from typing import Any

ERROR_CHARS = 200


def print_event(line: dict[str, Any]) -> None:
    print(json.dumps(line, ensure_ascii=False, separators=(",", ":")), flush=True)


def exit_code_of(exc: BaseException) -> int:
    """Exit code the process ends with when `exc` escapes main()."""
    if isinstance(exc, SystemExit):
        if exc.code is None:
            return 0
        return exc.code if isinstance(exc.code, int) else 1
    if isinstance(exc, KeyboardInterrupt):
        return 130
    return 1


def failed_event(event: str, exc: BaseException) -> dict[str, Any] | None:
    """The `failed` line for an exception escaping main(), None when it exits with 0."""
    exit_code = exit_code_of(exc)
    if exit_code == 0:
        return None
    error = " ".join(f"{type(exc).__name__}: {exc}".split())
    if len(error) > ERROR_CHARS:
        error = error[: ERROR_CHARS - 1] + "…"
    return {"event": event, "status": "failed", "exit_code": exit_code, "error": error}

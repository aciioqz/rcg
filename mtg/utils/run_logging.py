"""Per-run execution log with ordered steps, artifacts, and tracebacks."""
from __future__ import annotations

import contextvars
import json
import threading
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


_ACTIVE_LOG = contextvars.ContextVar("mtg_active_run_log", default=None)


def _timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class RunLog:
    """Write one human-readable, line-oriented log for a pipeline invocation."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")
        self._lock = threading.Lock()

    def event(self, level, event, **fields):
        details = " ".join(
            f"{key}={json.dumps(value, ensure_ascii=False, default=str)}"
            for key, value in fields.items() if value is not None)
        line = f"{_timestamp()} {level} {event}"
        if details:
            line += " " + details
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    @contextmanager
    def step(self, name, **fields):
        started = time.perf_counter()
        self.event("INFO", "START", step=name, **fields)
        try:
            yield
        except Exception as exc:
            self.event("ERROR", "END", step=name, status="error",
                       duration_ms=round((time.perf_counter() - started) * 1000, 3),
                       error_type=type(exc).__name__, error=str(exc))
            raise
        else:
            self.event("INFO", "END", step=name, status="success",
                       duration_ms=round((time.perf_counter() - started) * 1000, 3))

    def exception(self, exc, **fields):
        self.event("ERROR", "EXCEPTION", error_type=type(exc).__name__,
                   error=str(exc), **fields)
        formatted = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(formatted)
            if formatted and not formatted.endswith("\n"):
                handle.write("\n")


@contextmanager
def activate_run_log(run_log):
    token = _ACTIVE_LOG.set(run_log)
    try:
        yield
    finally:
        _ACTIVE_LOG.reset(token)


@contextmanager
def log_step(name, **fields):
    run_log = _ACTIVE_LOG.get()
    if run_log is None:
        yield
    else:
        with run_log.step(name, **fields):
            yield


def log_artifact(path):
    run_log = _ACTIVE_LOG.get()
    if run_log is not None:
        run_log.event("INFO", "ARTIFACT_WRITTEN", path=str(Path(path).resolve()))

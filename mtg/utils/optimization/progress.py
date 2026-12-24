"""Small, rate-limited console bars without a new pipeline dependency."""
import time
import threading
from contextlib import contextmanager


class Progress:
    """Print real work counts at phase boundaries and at most twice per second."""

    def __init__(self, label, total, unit, *, enabled=True, stage="O5"):
        self.label, self.total, self.unit, self.enabled = label, total, unit, enabled
        self.stage = stage
        self.lock = threading.RLock()
        self.completed, self.detail = 0, ""
        self.started = self.last_print = 0.0

    def __enter__(self):
        if self.enabled:
            self.started = time.monotonic()
            self._print("start")
        return self

    def update(self, count=1, *, detail=""):
        if not self.enabled:
            return
        with self.lock:
            self.completed += count
            self.detail = detail
            if time.monotonic() - self.last_print >= 0.5:
                self._print("running")

    def _print(self, state):
        now = time.monotonic()
        elapsed = now - self.started
        fraction = self.completed / self.total if self.total else 1.0
        filled = int(20 * fraction)
        bar = "#" * filled + "-" * (20 - filled)
        rate = self.completed / elapsed if elapsed > 0 else 0
        eta = "--"
        if rate and self.total is not None and state != "stopped":
            eta = f"{(self.total - self.completed) / rate:.1f}s"
        # Do not round an unfinished batch up to 100.0%.
        percent = self.completed * 1000 // self.total / 10 if self.total else 100
        work = (f"[{bar}] {percent:.1f}% {self.completed}/{self.total}" if self.total is not None else
                f"[searching] {self.completed} (total unknown)")
        try:
            print(f"[Optimization][{self.stage}] {self.label}: {work} {self.unit} | {state} | elapsed={elapsed:.1f}s "
                  f"rate={rate:.1f} {self.unit}/s ETA={eta} {self.detail if state != 'stopped' else ''}", flush=True)
        except OSError:
            pass
        self.last_print = now

    @contextmanager
    def heartbeat(self, *, interval=5.0):
        """Keep the console alive during blocking search; never access solver APIs here."""
        if not self.enabled:
            yield
            return
        stopped = threading.Event()
        def pulse():
            while not stopped.wait(interval):
                with self.lock:
                    self._print("searching")
        worker = threading.Thread(target=pulse, daemon=True)
        worker.start()
        try:
            yield
        finally:
            stopped.set()
            worker.join()

    def __exit__(self, error_type, error, traceback):
        if self.enabled:
            self._print("stopped" if error_type else "done")
        return False


def status(context, message, *, stage="O5"):
    """Include the shared run clock, rather than restarting the timeout for O5."""
    elapsed = time.monotonic() - context.budget.started_at
    try:
        print(f"[Optimization][{stage}] {message} | run_elapsed={elapsed:.1f}s "
              f"run_remaining={context.budget.remaining_seconds():.1f}s", flush=True)
    except OSError:
        pass

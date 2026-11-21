
# This import lets us write newer style type hints (like ``Path | None``) on older Pythons.
from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path


class SessionLog:
    """Appends one JSON line per event to a file (or does nothing if no folder was given).

    Create it once at server start with the folder to write into. Every call to ``write`` adds
    a line. Call ``close`` at shutdown.
    """

    def __init__(self, logs_dir: Path | None, name: str | None = None):
        """Open (create) the log file.

        logs_dir: folder for the log files, e.g. ``data/logs``. ``None`` disables logging
                  entirely (used by tests and by replay).
        name:     file name without the ``.jsonl`` ending. Defaults to ``session_<date>_<time>``.
        """
        self.path: Path | None = None
        self._f = None
        # The lock guards the file: several threads call write(), one at a time please.
        self._lock = threading.Lock()
        if logs_dir is not None:
            # Make sure the folder exists (parents=True creates missing parent folders too).
            logs_dir.mkdir(parents=True, exist_ok=True)
            name = name or datetime.now().strftime("session_%Y%m%d_%H%M%S")
            self.path = logs_dir / f"{name}.jsonl"
            # "a" = append mode, buffering=1 = flush after every line so a crash loses nothing.
            self._f = open(self.path, "a", encoding="utf-8", buffering=1)

    def write(self, kind: str, **fields) -> None:
        """Append one event line.

        kind:     a short word saying what kind of event this is ("frame", "cue", "state", ...).
        **fields: any extra named values; they become keys in the JSON object. (``**fields``
                  means "accept any number of keyword arguments and collect them in a dict".)
        """
        if self._f is None:
            # Logging is disabled; silently ignore.
            return
        # Every record starts with the current time (seconds since 1970) and the kind.
        rec = {"t": round(time.time(), 4), "kind": kind, **fields}
        # separators=(",", ":") removes spaces to keep lines short; default=str turns anything
        # JSON doesn't know (like Path objects) into text instead of crashing.
        line = json.dumps(rec, separators=(",", ":"), default=str)
        # ``with self._lock:`` takes the lock, runs the block, and releases it even on error.
        with self._lock:
            self._f.write(line + "\n")

    def close(self) -> None:
        """Close the file. Safe to call more than once."""
        if self._f:
            self._f.close()
            self._f = None


def read_log(path: Path) -> list[dict]:
    """Read a whole JSONL log back into a list of dicts (one per line). Used by ``slr bench``."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            # Skip blank lines; parse every other line from JSON text back into a dict.
            if line:
                out.append(json.loads(line))
    return out

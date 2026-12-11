"""Timestamped logging to console and to a run log file."""
from __future__ import annotations

import sys
import time
from pathlib import Path

_T0 = time.time()
_LOG_FILE: Path | None = None


def set_log_file(path: Path | None):
    global _LOG_FILE, _T0
    _LOG_FILE = path
    _T0 = time.time()
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")


def log(msg: str):
    line = f"[{time.time() - _T0:8.1f}s] {msg}"
    try:
        print(line, flush=True)
    except UnicodeEncodeError:
        print(line.encode("ascii", "replace").decode(), flush=True)
    if _LOG_FILE:
        with open(_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def elapsed() -> float:
    return time.time() - _T0

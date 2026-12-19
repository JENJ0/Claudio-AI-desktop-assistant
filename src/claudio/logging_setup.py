"""Console logging plus a rotating JSON-lines file in logs/, and logs/crash.log for what a
native crash leaves behind."""

from __future__ import annotations

import ctypes
import faulthandler
import json
import logging
import logging.handlers
import os
import signal
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

_RESERVED = set(vars(logging.makeLogRecord({}))) | {"message", "asctime"}
CRASH_LOG = "crash.log"
_crash_file: TextIO | None = None  # open for the whole run: faulthandler writes into it


def _load_ucrtbase() -> Any:
    lib = ctypes.CDLL("ucrtbase")
    lib.signal.argtypes = [ctypes.c_int, ctypes.c_void_p]
    lib.signal.restype = ctypes.c_void_p
    return lib


def route_abort_to_crt(lib: Any | None = None) -> bool:
    """Make abort() raise the C runtime's own SIGABRT handler, which ends in __fastfail(7)
    and so leaves the Windows dump. Without it, faulthandler's SIGABRT handler writes the
    stack and then the process exits with code 3 and no dump. Call once, BEFORE
    faulthandler.enable, which keeps this handler and chains to it. Returns False, without
    raising, off Windows or when ucrtbase cannot be loaded."""
    if lib is None:
        if sys.platform != "win32":
            return False
        try:
            lib = _load_ucrtbase()
        except OSError as exc:
            logging.getLogger(__name__).warning("ucrtbase non caricabile: %s", exc)
            return False
    try:
        lib.signal(signal.SIGABRT, lib.abort)
    except (AttributeError, ctypes.ArgumentError, OSError) as exc:
        logging.getLogger(__name__).warning("SIGABRT non instradato a ucrtbase: %s", exc)
        return False
    return True


def enable_crash_log(logs: Path) -> None:
    """pythonw has no console: at a native abort or a fatal error, the Python stack of every
    thread goes to logs/crash.log (the exit crashed with 0xC0000409 since 26/11, cause
    unknown). One header line per run tells which run a dump below it belongs to. A file
    that cannot be opened leaves Claudio running, unarmed."""
    global _crash_file
    try:
        file = open(logs / CRASH_LOG, "a", encoding="utf-8")  # noqa: SIM115 - kept open
        # UTC, as claudio.log.jsonl's "ts": the two files are read side by side.
        file.write(f"--- {datetime.now(UTC).isoformat(timespec='seconds')} pid {os.getpid()}\n")
        file.flush()
    except OSError as exc:
        logging.getLogger(__name__).warning("Registro dei crash non apribile: %s", exc)
        return
    route_abort_to_crt()
    faulthandler.enable(file, all_threads=True)
    _crash_file = file


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        # Anything passed via extra={...} ends up as structured fields.
        payload.update({k: v for k, v in vars(record).items() if k not in _RESERVED})
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging(
    logs_dir: Path, level: str = "INFO", file_name: str = "claudio.log.jsonl"
) -> None:
    """`file_name`: the chat window logs to its own file (two processes rotating one file
    fail on Windows)."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(level)
    for handler in list(root.handlers):
        root.removeHandler(handler)

    # pythonw.exe (the start at login) has no console: sys.stderr is None, the file is enough.
    if sys.stderr is not None:
        console = logging.StreamHandler()
        console.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S"
            )
        )
        root.addHandler(console)

    file_handler = logging.handlers.RotatingFileHandler(
        logs_dir / file_name, maxBytes=5_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(JsonFormatter())
    root.addHandler(file_handler)

    # Third-party libraries are chatty at INFO.
    for noisy in ("faster_whisper", "httpx", "httpx2", "huggingface_hub", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

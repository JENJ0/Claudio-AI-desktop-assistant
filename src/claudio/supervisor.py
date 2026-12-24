"""Keep CLAUDIO running: `python -m claudio.supervisor` starts it and starts it again after a
crash. The task at login runs this, not CLAUDIO itself: Task Scheduler's "restart on
failure" fires only when the program cannot be started, never when it ends with an error
(tried on the user's PC on 30/10: a task that exited with code 1, allowed 3 restarts a minute
apart, was not run again in 3 minutes).

What CLAUDIO's exit code means here:
- 0: closed on purpose ("chiuditi", the tray menu, Ctrl+C): the supervisor ends too;
- 2: configuration error: it would fail the same way until the file is fixed;
- 183: another CLAUDIO is already running (single_instance.py);
- anything else is a crash: CLAUDIO starts again after RESTART_DELAYS_S, at most that many
  times within WINDOW_S, so a crash at every start (no microphone) does not loop forever;
  except after a close asked by voice or from the tray (CLOSE_REQUESTED in the log folder,
  left by close_marker): since 26/11 the exit itself may crash (0xC0000409), and the user's
  "chiuditi" brought CLAUDIO back (05/12, 06/12). Both find the log folder from the same
  `--config`, `.env` and environment; a `logs_dir` changed while the supervisor runs splits
  them until it restarts (then a close may be restarted, never a crash missed).

The arguments are passed to CLAUDIO as they are (`--config other.toml`).

A click on his icon runs this too, and most of the times only to call the CLAUDIO that is there:
settings and log are imported where they are used, or each click waits 0.14 s for them."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path

from claudio.single_instance import EXIT_ALREADY_RUNNING, already_there
from claudio.system import SHUTDOWN

log = logging.getLogger("claudio.supervisor")

EXIT_CONFIG_ERROR = 2  # __main__.main() on a ConfigError
FINAL_EXITS = frozenset({0, EXIT_CONFIG_ERROR, EXIT_ALREADY_RUNNING})
TAPE_OPTION = "--nastro"  # recording the microphone and the PC's audio: never on a restart


def _is_tape_option(part: str) -> bool:
    """--nastro or an abbreviation argparse accepts for it (no other option starts with --n)."""
    return len(part) >= 3 and TAPE_OPTION.startswith(part)


RESTART_DELAYS_S = (5.0, 30.0, 60.0)  # before the 1st, 2nd and 3rd restart in WINDOW_S
WINDOW_S = 600.0  # a crash older than this is forgotten: one a day is always restarted
LOG_FILE = "supervisor.log.jsonl"  # its own file: two processes rotating one fail on Windows
WAIT_SLICE_S = 0.5  # how often the wait for CLAUDIO lets a Ctrl+C through
CTRL_C_GRACE_S = 10.0  # after Ctrl+C, CLAUDIO gets this long to close before it is killed
CLOSE_REQUESTED = "close_requested"  # in the log folder: CLAUDIO was asked to close


def close_marker(logs: Path) -> Callable[[str], None]:
    """For SystemControl.subscribe: on "chiuditi" or the tray's close, at once, so that a
    crash anywhere after it still reads as a close the user asked for."""

    def mark(what: str) -> None:
        if what == SHUTDOWN:
            (logs / CLOSE_REQUESTED).touch()

    return mark


def child_command(args: Sequence[str]) -> list[str]:
    """CLAUDIO with the same Python: pythonw.exe at login, so no console window either."""
    return [sys.executable, "-m", "claudio", *args]


def run_child(command: Sequence[str]) -> int:
    process = subprocess.Popen(list(command))
    try:
        while True:  # in slices: on Windows a wait without a timeout ignores Ctrl+C
            try:
                return process.wait(timeout=WAIT_SLICE_S)
            except subprocess.TimeoutExpired:
                continue
    except KeyboardInterrupt:
        # Ctrl+C in a terminal reaches CLAUDIO too: it says goodbye and closes by itself.
        try:
            process.wait(timeout=CTRL_C_GRACE_S)
        except subprocess.TimeoutExpired:
            process.kill()
        # The supervisor itself was asked to stop: whatever CLAUDIO's code (a Ctrl+C before
        # CLAUDIO handles it ends it with STATUS_CONTROL_C_EXIT), never start it again.
        return 0


def supervise(
    command: Sequence[str],
    run: Callable[[Sequence[str]], int] = run_child,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    delays: Sequence[float] = RESTART_DELAYS_S,
    window_s: float = WINDOW_S,
    marker: Path | None = None,
) -> int:
    """Run `command` until it ends with one of FINAL_EXITS, after a close it was asked for
    (`marker`, see close_marker), or crashes too often; returns its last exit code (0 after
    an asked close)."""
    crashes: deque[float] = deque()
    while True:
        trusted = marker is not None
        if marker is not None:
            try:
                marker.unlink(missing_ok=True)  # left by a CLAUDIO started by hand
            except OSError as exc:
                # An old marker would hide a real crash: this run's is not read at all.
                trusted = False
                log.warning("Segno di chiusura non cancellabile, lo ignoro: %s", exc)
        started = clock()
        code = run(command)
        if code in FINAL_EXITS:
            log.info("CLAUDIO chiuso (codice %d): il supervisore si ferma", code)
            return code
        if trusted and marker is not None and marker.exists():
            log.warning(
                "CLAUDIO uscito con il codice %d dopo una chiusura chiesta: non lo riavvio", code
            )
            return 0
        now = clock()
        while crashes and now - crashes[0] > window_s:
            crashes.popleft()
        crashes.append(now)
        if len(crashes) > len(delays):
            log.error(
                "CLAUDIO si è chiuso per errore %d volte in %.0f minuti: non lo riavvio più. "
                "Il motivo è in logs/claudio.log.jsonl",
                len(crashes),
                window_s / 60,
            )
            return code
        if any(_is_tape_option(part) for part in command):
            command = [part for part in command if not _is_tape_option(part)]
            log.warning("Riavvio senza %s: il nastro si accende solo a mano", TAPE_OPTION)
        delay = delays[len(crashes) - 1]
        log.warning(
            "CLAUDIO si è chiuso per errore (codice %d dopo %.0f s): lo riavvio tra %.0f s",
            code,
            now - started,
            delay,
        )
        sleep(delay)
        if trusted and marker is not None and marker.exists():
            # His icon was clicked meanwhile, and the CLAUDIO that started was told to close.
            log.info("Chiusura chiesta mentre aspettavo: non lo riavvio")
            return 0


def logs_dir(config: Path | None) -> Path:
    """The configured log folder; the default one when the configuration does not load
    (CLAUDIO reports that error itself, with exit code 2)."""
    from claudio.config import PROJECT_ROOT, ConfigError, load_settings

    try:
        settings = load_settings(config)
    except ConfigError:
        return PROJECT_ROOT / "logs"
    return settings.resolve(settings.logs_dir)


def main(argv: list[str] | None = None) -> int:
    if already_there():  # a click on his icon: he has been told, and opens the conversation
        return EXIT_ALREADY_RUNNING
    from claudio.logging_setup import setup_logging

    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path)
    config = parser.parse_known_args(args)[0].config
    logs = logs_dir(config)
    setup_logging(logs, file_name=LOG_FILE)
    command = child_command(args)
    log.info("Supervisore: avvio %s", " ".join(command))
    try:
        return supervise(command, marker=logs / CLOSE_REQUESTED)
    except KeyboardInterrupt:  # Ctrl+C while waiting to start CLAUDIO again
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

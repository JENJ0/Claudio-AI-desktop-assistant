"""Who keeps the disk busy while the models load (the slow first start, 23/12/2026)."""

from __future__ import annotations

import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from claudio import disk_watch, logging_setup


def _counts() -> bool:
    try:
        disk_watch.disk()
    except Exception:  # a machine of the CI may have no counters for C:
        return False
    return True


pytestmark = pytest.mark.skipif(
    sys.platform != "win32" or not _counts(), reason="no counters of the disk of C:"
)


def traced(path: Path, monkeypatch: pytest.MonkeyPatch, looks: int) -> str:
    """What the trace has after so many looks: waited for, a busy PC takes its time."""
    done, seen = threading.Event(), []
    look = sys._current_frames

    def counted() -> Any:
        seen.append(1)
        if len(seen) > looks:  # the one before is written
            done.set()
        return look()

    monkeypatch.setattr(logging_setup, "TRACE_EVERY_S", 0.02)
    monkeypatch.setattr(sys, "_current_frames", counted)
    with logging_setup.loading_trace(path):
        assert done.wait(10)
    return path.read_text(encoding="utf-8")


def test_it_names_who_reads_and_how_much(tmp_path) -> None:
    file = tmp_path / "read.bin"
    file.write_bytes(bytes(8 * 2**20))
    watch = disk_watch.DiskWatch()
    watch.look()
    for _ in range(100):  # from the file cache: the process has read it all the same
        file.read_bytes()
    line = watch.look()
    assert re.search(r"disk read \d+ MB \(\d+ of [\d.]+ ms\), written \d+ MB, busy \d+%", line)
    mine = re.search(rf"python\w*\.exe {os.getpid()}: read (\d+) MB", line)
    assert mine is not None and 800 <= int(mine[1]) < 1000
    assert "MsMpEng.exe" in line or "MsMpEng.exe" not in str(disk_watch.processes())


def test_each_look_counts_from_the_one_before(tmp_path) -> None:
    file = tmp_path / "read.bin"
    file.write_bytes(bytes(8 * 2**20))
    watch = disk_watch.DiskWatch()
    watch.look()
    for _ in range(100):
        file.read_bytes()
    watch.look()
    mine = re.search(rf" {os.getpid()}: read (\d+) MB", watch.look())
    assert mine is None or int(mine[1]) < 100


@pytest.mark.parametrize("broken", ["processes", "disk"])
def test_without_the_counters_the_trace_goes_on(tmp_path, monkeypatch, broken: str) -> None:
    def fails() -> None:
        raise RuntimeError("no counters here")

    monkeypatch.setattr(disk_watch, broken, fails)
    written = traced(tmp_path / "loading.txt", monkeypatch, 2)
    assert written.count("--- ") >= 2 and "no counters here" in written


def test_the_trace_has_it_on_the_line_of_the_look(tmp_path, monkeypatch) -> None:
    written = traced(tmp_path / "loading.txt", monkeypatch, 2)
    # The first one too: it counts from the start of the load.
    looks = [x for x in written.splitlines() if x.startswith("--- ")]
    assert looks and all("; disk read " in look for look in looks)


def test_the_time_of_the_first_imports_is_not_the_disk_being_busy(monkeypatch) -> None:
    """The first call imports a library, slow at the first start: 1 s of it was «busy 50%»."""
    clock, idle = [0.0], [0]
    late = [5.0]

    def disk() -> tuple[int, int, int, int, int]:
        clock[0] += late.pop() if late else 0.0
        idle[0] = int(clock[0] * disk_watch.TICKS_S)  # nobody uses it, at any time
        return 0, 0, 0, idle[0], 0

    monkeypatch.setattr(disk_watch, "disk", disk)
    monkeypatch.setattr(disk_watch, "processes", dict)
    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])
    watch = disk_watch.DiskWatch()
    watch.look()
    clock[0] += 1.0
    assert "busy 0%" in watch.look()


def test_a_counter_that_never_answers_does_not_hold_the_start(tmp_path, monkeypatch) -> None:
    stuck = threading.Event()
    monkeypatch.setattr(disk_watch, "disk", lambda: stuck.wait(20))
    monkeypatch.setattr(logging_setup, "TRACE_END_S", 0.1)
    start = time.perf_counter()
    try:
        with logging_setup.loading_trace(tmp_path / "loading.txt"):
            pass
        assert time.perf_counter() - start < 10
    finally:
        stuck.set()


def test_a_name_that_is_not_text_does_not_end_the_trace(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(disk_watch.DiskWatch, "look", lambda _self: "half \ud83d.exe")
    assert traced(tmp_path / "loading.txt", monkeypatch, 2).count("half ") >= 2

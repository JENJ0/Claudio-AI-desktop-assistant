"""Who keeps the disk busy while the models load (the slow first start, 23/12/2026)."""

from __future__ import annotations

import os
import re
import sys
import time

import pytest

from claudio import disk_watch, logging_setup

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows counters")


def test_it_names_who_reads_and_how_much(tmp_path) -> None:
    file = tmp_path / "read.bin"
    file.write_bytes(bytes(8 * 2**20))
    watch = disk_watch.DiskWatch()
    watch.look()
    for _ in range(100):  # from the file cache: the process has read it all the same
        file.read_bytes()
    line = watch.look()
    assert re.search(r"disk read \d+ MB, written \d+ MB, busy \d+%", line)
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
    monkeypatch.setattr(logging_setup, "TRACE_EVERY_S", 0.05)
    trace = tmp_path / "loading.txt"
    with logging_setup.loading_trace(trace):
        time.sleep(0.3)
    written = trace.read_text(encoding="utf-8")
    assert written.count("--- ") >= 2 and "no counters here" in written


def test_the_trace_has_it_on_the_line_of_the_look(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(logging_setup, "TRACE_EVERY_S", 0.05)
    trace = tmp_path / "loading.txt"
    with logging_setup.loading_trace(trace):
        time.sleep(0.4)
    # The first one too: it counts from the start of the load.
    looks = [x for x in trace.read_text(encoding="utf-8").splitlines() if x.startswith("--- ")]
    assert looks and all("; disk read " in look for look in looks)

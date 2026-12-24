"""logs/crash.log: where pythonw (no console) leaves the Python stacks of a native abort."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from claudio.logging_setup import CRASH_LOG, enable_crash_log, route_abort_to_crt


def test_an_abort_leaves_every_threads_stack_in_the_crash_log(tmp_path: Path) -> None:
    """The real thing, in a child process: abort() (how the exit crashed since 26/11) is
    written down with the stack of the thread that called it and of the others. The child does
    not route abort() to the C runtime (the loader is replaced): that route ends in a Windows
    dump in %LOCALAPPDATA%\\CrashDumps that nothing here would delete. The slow test in
    tests/integration/test_abort_dump.py covers the route and deletes its own dump."""
    script = textwrap.dedent(
        f"""
        import os, threading, time
        from pathlib import Path
        import claudio.logging_setup as logging_setup
        from claudio.logging_setup import enable_crash_log

        def no_ucrtbase():
            raise OSError("not routed in this test: it would leave a Windows dump")

        logging_setup._load_ucrtbase = no_ucrtbase
        enable_crash_log(Path({str(tmp_path)!r}))
        threading.Thread(target=time.sleep, args=(60,), name="sleeper", daemon=True).start()
        time.sleep(0.2)
        os.abort()
        """
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, timeout=60)
    assert done.returncode != 0
    text = (tmp_path / CRASH_LOG).read_text(encoding="utf-8", errors="replace")
    assert "pid" in text.splitlines()[0]
    assert "Fatal Python error: Aborted" in text
    assert "Current thread" in text and "Thread 0x" in text  # all threads, not only the caller


def armed(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """The handler is not really armed in these tests: pytest has its own."""
    calls: list[bool] = []
    monkeypatch.setattr("claudio.logging_setup._load_ucrtbase", lambda: FakeCrt([]))
    monkeypatch.setattr("faulthandler.enable", lambda file, all_threads: calls.append(all_threads))
    return calls


def test_every_start_adds_a_header(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each run's line says when a dump below it happened."""
    calls = armed(monkeypatch)
    enable_crash_log(tmp_path)
    enable_crash_log(tmp_path)
    lines = (tmp_path / CRASH_LOG).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and all("pid" in line for line in lines)
    assert calls == [True, True]


def test_a_crash_log_that_cannot_be_opened_does_not_stop_claudio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = armed(monkeypatch)
    not_a_folder = tmp_path / "file"
    not_a_folder.write_text("")
    enable_crash_log(not_a_folder)  # no exception: Claudio starts anyway, unarmed
    assert calls == []


class FakeCrt:
    """Stands in for ucrtbase: records the calls in the order they happen."""

    def __init__(self, order: list[str]) -> None:
        self.order = order

    def abort(self) -> None: ...

    def signal(self, number: int, handler: object) -> None:
        self.order.append("signal")


@pytest.mark.skipif(sys.platform != "win32", reason="the route is set only on Windows")
def test_abort_route_set_before_faulthandler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []
    monkeypatch.setattr("claudio.logging_setup._load_ucrtbase", lambda: FakeCrt(order))
    monkeypatch.setattr("faulthandler.enable", lambda file, all_threads: order.append("enable"))
    enable_crash_log(tmp_path)
    assert order == ["signal", "enable"]


def test_abort_route_is_noop_without_ucrtbase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing() -> object:
        raise OSError("no ucrtbase")

    calls = armed(monkeypatch)
    monkeypatch.setattr("claudio.logging_setup._load_ucrtbase", missing)
    assert route_abort_to_crt() is False
    enable_crash_log(tmp_path)
    assert calls == [True]

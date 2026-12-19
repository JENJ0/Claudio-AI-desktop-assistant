"""A native abort() leaves the Python stack (faulthandler) and the Windows dump (WER)."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from claudio.logging_setup import CRASH_LOG

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(sys.platform != "win32", reason="Windows Error Reporting only"),
]

DUMP_WAIT_S = 30.0


def wait_for_dump(folder: Path, name: str) -> Path | None:
    """WER may write the dump a few seconds after the process is gone."""
    deadline = time.monotonic() + DUMP_WAIT_S
    while time.monotonic() < deadline:
        found = sorted(folder.glob(name))
        if found:
            return found[0]
        time.sleep(0.5)
    return None


def test_abort_leaves_dump_and_python_stack(tmp_path: Path) -> None:
    dumps = Path(os.environ["LOCALAPPDATA"]) / "CrashDumps"
    pid_file = tmp_path / "pid.txt"
    script = textwrap.dedent(
        f"""
        import os
        from pathlib import Path
        from claudio.logging_setup import enable_crash_log

        Path({str(pid_file)!r}).write_text(str(os.getpid()))
        enable_crash_log(Path({str(tmp_path)!r}))
        os.abort()
        """
    )
    # The error mode is inherited: a parent with SEM_NOGPFAULTERRORBOX (VS Code, uv) keeps WER
    # silent, so the child starts with the default one, as Claudio does at login.
    child = subprocess.run(
        [sys.executable, "-c", script],
        creationflags=subprocess.CREATE_DEFAULT_ERROR_MODE,
        timeout=60,
    )
    assert child.returncode & 0xFFFFFFFF == 0xC0000409  # __fastfail, not faulthandler's exit 3
    # A venv's python.exe is a launcher: the interpreter that aborts has a pid of its own.
    pid = int(pid_file.read_text())
    dump = wait_for_dump(dumps, f"*.{pid}.dmp")
    try:
        text = (tmp_path / CRASH_LOG).read_text(encoding="utf-8", errors="replace")
        assert "Fatal Python error: Aborted" in text
        if dump is None:
            pytest.skip(f"WER wrote no dump for pid {pid} in {dumps}: LocalDumps not configured?")
        assert dump.stat().st_size > 0
    finally:
        if dump is not None:
            dump.unlink()  # only the dump this test created (matched by the interpreter's pid)

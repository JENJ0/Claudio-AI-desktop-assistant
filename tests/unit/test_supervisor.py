"""The supervisor behind the start at login: CLAUDIO starts again after a crash, never after
a clean close, and not forever when it crashes at every start."""

from __future__ import annotations

import logging
import subprocess
import sys
import textwrap
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from claudio import supervisor
from claudio.single_instance import EXIT_ALREADY_RUNNING
from claudio.supervisor import child_command, run_child, supervise

ACCESS_VIOLATION = 0xC0000005  # how Windows reports a crash in C code (a CUDA driver...)
# A native abort() while faulthandler is on: its handler dumps the stacks, then the C runtime
# ends the process with _exit(3) (measured, 13/12).
ABORT_UNDER_FAULTHANDLER = 3


class Runs:
    """Plays back exit codes; each run takes `took` seconds of a fake clock."""

    def __init__(self, codes: Sequence[int], took: float = 1.0) -> None:
        self.codes = list(codes)
        self.took = took
        self.now = 0.0
        self.calls = 0
        self.slept: list[float] = []
        self.commands: list[list[str]] = []

    def run(self, command: Sequence[str]) -> int:
        self.commands.append(list(command))
        self.calls += 1
        self.now += self.took
        return self.codes.pop(0)

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds

    def clock(self) -> float:
        return self.now


def go(runs: Runs) -> int:
    return supervise(["claudio"], run=runs.run, sleep=runs.sleep, clock=runs.clock)


@pytest.mark.parametrize("code", [0, 2, EXIT_ALREADY_RUNNING])
def test_a_clean_close_ends_the_supervisor(code: int) -> None:
    """0: "chiuditi" or the tray menu; 2: configuration error; EXIT_ALREADY_RUNNING: another
    CLAUDIO."""
    runs = Runs([code])
    assert go(runs) == code
    assert runs.calls == 1
    assert runs.slept == []


def test_a_restart_after_a_crash_drops_the_tape_option(caplog: pytest.LogCaptureFixture) -> None:
    """--nastro records up to an hour with a voice notice each time: never on its own again."""
    runs = Runs([1, 1, 0])
    with caplog.at_level(logging.WARNING):
        code = supervise(
            ["claudio", "--nastro", "--ui"], run=runs.run, sleep=runs.sleep, clock=runs.clock
        )
    assert code == 0
    assert runs.commands[0] == ["claudio", "--nastro", "--ui"]
    assert runs.commands[1:] == [["claudio", "--ui"], ["claudio", "--ui"]]
    assert len([r for r in caplog.records if "--nastro" in r.getMessage()]) == 1


def test_a_restart_also_drops_an_abbreviated_tape_option() -> None:
    runs = Runs([1, 0])
    supervise(["claudio", "--nast", "--ui"], run=runs.run, sleep=runs.sleep, clock=runs.clock)
    assert runs.commands[1] == ["claudio", "--ui"]


@pytest.mark.parametrize("crash", [1, ACCESS_VIOLATION, ABORT_UNDER_FAULTHANDLER])
def test_a_crash_is_restarted(crash: int, caplog: pytest.LogCaptureFixture) -> None:
    runs = Runs([crash, 0])
    with caplog.at_level(logging.WARNING):
        assert go(runs) == 0
    assert runs.calls == 2
    assert runs.slept == [5.0]
    assert "lo riavvio tra 5 s" in caplog.text


def test_a_crash_at_every_start_gives_up(caplog: pytest.LogCaptureFixture) -> None:
    runs = Runs([1] * 10)
    with caplog.at_level(logging.ERROR):
        assert go(runs) == 1
    assert runs.calls == 4  # the first start and 3 restarts
    assert runs.slept == [5.0, 30.0, 60.0]  # waits longer each time
    assert "non lo riavvio più" in caplog.text


def test_crashes_far_apart_are_always_restarted() -> None:
    """One crash a day for a week: each is the first in its 10 minutes."""
    runs = Runs([1] * 7 + [0], took=86_400)
    assert go(runs) == 0
    assert runs.calls == 8
    assert runs.slept == [5.0] * 7


STACK_BUFFER_OVERRUN = 0xC0000409  # abort() in a native library: how the exit crashed since 26/11


def test_a_crash_after_a_requested_close_is_not_restarted(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """ "Chiuditi", then the exit crashes: the user asked to close, so CLAUDIO stays closed."""
    marker = tmp_path / supervisor.CLOSE_REQUESTED
    runs = Runs([STACK_BUFFER_OVERRUN])

    def asked_to_close(command: Sequence[str]) -> int:
        marker.touch()
        return runs.run(command)

    with caplog.at_level(logging.WARNING):
        code = supervise(
            ["claudio"], run=asked_to_close, sleep=runs.sleep, clock=runs.clock, marker=marker
        )
    assert code == 0
    assert runs.calls == 1
    assert runs.slept == []
    assert "chiusura chiesta" in caplog.text


def test_a_close_asked_to_another_one_while_this_waits_ends_this_too(tmp_path: Path) -> None:
    """After a crash his icon is clicked before the restart: a second supervisor, a second
    CLAUDIO, and "chiuditi" said to that one."""
    marker = tmp_path / supervisor.CLOSE_REQUESTED
    runs = Runs([STACK_BUFFER_OVERRUN, 0])
    code = supervise(
        ["claudio"],
        run=runs.run,
        sleep=lambda seconds: marker.touch(),
        clock=runs.clock,
        marker=marker,
    )
    assert (code, runs.calls) == (0, 1)


def test_a_marker_left_over_is_cleared_before_each_start(tmp_path: Path) -> None:
    """A marker from a CLAUDIO started by hand must not stop the restart of a real crash."""
    marker = tmp_path / supervisor.CLOSE_REQUESTED
    marker.touch()
    runs = Runs([STACK_BUFFER_OVERRUN, 0])
    code = supervise(["claudio"], run=runs.run, sleep=runs.sleep, clock=runs.clock, marker=marker)
    assert code == 0
    assert runs.calls == 2
    assert runs.slept == [5.0]


def test_a_marker_that_cannot_be_cleared_never_stops_a_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An old marker held by another program (an antivirus): the crash is restarted anyway."""
    marker = tmp_path / supervisor.CLOSE_REQUESTED
    marker.touch()

    def locked(self: Path, missing_ok: bool = False) -> None:
        raise PermissionError("in use")

    monkeypatch.setattr(Path, "unlink", locked)
    runs = Runs([STACK_BUFFER_OVERRUN, 0])
    code = supervise(["claudio"], run=runs.run, sleep=runs.sleep, clock=runs.clock, marker=marker)
    assert code == 0
    assert runs.calls == 2


def test_only_a_shutdown_leaves_the_marker(tmp_path: Path) -> None:
    from claudio.system import OFF, SHUTDOWN, SystemControl

    system = SystemControl()
    system.subscribe(supervisor.close_marker(tmp_path))
    system.apply(OFF)
    assert not (tmp_path / supervisor.CLOSE_REQUESTED).exists()
    system.apply(SHUTDOWN)
    assert (tmp_path / supervisor.CLOSE_REQUESTED).exists()


def test_claudio_runs_with_the_same_python_and_arguments() -> None:
    assert child_command(["--config", "x.toml"]) == [
        sys.executable,
        "-m",
        "claudio",
        "--config",
        "x.toml",
    ]


def test_real_processes_crash_then_close(tmp_path: Path) -> None:
    """Two real Python processes: the first exits with 1 (a crash), the second with 0."""
    marker = tmp_path / "runs.txt"
    script = tmp_path / "child.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import pathlib, sys
            marker = pathlib.Path({str(marker)!r})
            runs = int(marker.read_text()) + 1 if marker.exists() else 1
            marker.write_text(str(runs))
            sys.exit(1 if runs == 1 else 0)
            """
        ),
        encoding="utf-8",
    )
    code = supervise([sys.executable, str(script)], run=run_child, delays=(0.0,))
    assert code == 0
    assert marker.read_text() == "2"


class FakeProcess:
    """Popen whose wait() plays back `steps`: an exception to raise or an exit code."""

    def __init__(self, steps: list[object]) -> None:
        self.steps = steps
        self.timeouts: list[float | None] = []
        self.killed = False

    def wait(self, timeout: float | None = None) -> int:
        self.timeouts.append(timeout)
        step = self.steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        assert isinstance(step, int)
        return step

    def kill(self) -> None:
        self.killed = True


def fake_popen(monkeypatch: pytest.MonkeyPatch, process: FakeProcess) -> None:
    monkeypatch.setattr(supervisor.subprocess, "Popen", lambda command: process)


def test_the_wait_lets_ctrl_c_through(monkeypatch: pytest.MonkeyPatch) -> None:
    """On Windows a wait without a timeout ignores Ctrl+C: it waits in slices."""
    slice_over = supervisor.subprocess.TimeoutExpired("claudio", supervisor.WAIT_SLICE_S)
    process = FakeProcess([slice_over, slice_over, 1])
    fake_popen(monkeypatch, process)
    assert run_child(["claudio"]) == 1
    assert process.timeouts == [supervisor.WAIT_SLICE_S] * 3


def test_ctrl_c_stops_the_supervisor_whatever_claudio_says(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Ctrl+C before CLAUDIO handles it ends CLAUDIO with STATUS_CONTROL_C_EXIT: still a
    stop, never a crash to restart."""
    process = FakeProcess([KeyboardInterrupt(), 0xC000013A])
    fake_popen(monkeypatch, process)
    assert run_child(["claudio"]) == 0
    assert process.timeouts[-1] == supervisor.CTRL_C_GRACE_S
    assert not process.killed


def test_ctrl_c_and_claudio_hangs_it_is_killed(monkeypatch: pytest.MonkeyPatch) -> None:
    expired = supervisor.subprocess.TimeoutExpired("claudio", supervisor.CTRL_C_GRACE_S)
    process = FakeProcess([KeyboardInterrupt(), expired])
    fake_popen(monkeypatch, process)
    assert run_child(["claudio"]) == 0
    assert process.killed


@pytest.fixture
def restore_logging() -> Iterator[None]:
    root = logging.getLogger()
    saved, level = list(root.handlers), root.level
    yield
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    for handler in saved:
        root.addHandler(handler)
    root.setLevel(level)


@pytest.fixture(autouse=True)
def nobody_there(monkeypatch: pytest.MonkeyPatch) -> None:
    """The CLAUDIO that runs on this PC must never be called by a test."""
    monkeypatch.setattr(supervisor, "already_there", lambda: False)


def test_the_icon_clicked_while_he_is_there_only_calls_him(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def never(*_: object, **__: object) -> int:
        raise AssertionError("a second supervisor, or a second log")

    monkeypatch.setattr(supervisor, "already_there", lambda: True)
    monkeypatch.setattr(supervisor, "supervise", never)
    monkeypatch.setattr("claudio.logging_setup.setup_logging", never)
    assert supervisor.main([]) == supervisor.EXIT_ALREADY_RUNNING


def test_a_click_on_his_icon_loads_nothing_that_it_does_not_need() -> None:
    """Every click starts a Python: with the settings loaded first, 0.14 s of the 0.58 between
    the click and the conversation were spent on them (the user, 22/12: «non apre subito»)."""
    code = "import sys, claudio.supervisor; print(*sys.modules)"
    loaded = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60
    ).stdout.split()
    assert "claudio.single_instance" in loaded
    assert not {"claudio.config", "claudio.logging_setup", "pydantic"} & set(loaded)


def test_main_passes_the_arguments_and_logs_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restore_logging: None
) -> None:
    config = tmp_path / "c.toml"
    logs = tmp_path / "logs"
    config.write_text(f'logs_dir = "{logs.as_posix()}"\n', encoding="utf-8")
    seen: list[tuple[Sequence[str], Path]] = []
    monkeypatch.setattr(
        supervisor, "supervise", lambda command, marker: seen.append((command, marker)) or 0
    )
    assert supervisor.main(["--config", str(config)]) == 0
    assert seen == [
        (
            [sys.executable, "-m", "claudio", "--config", str(config)],
            logs / supervisor.CLOSE_REQUESTED,  # where CLAUDIO's close_marker writes it
        )
    ]
    assert (logs / supervisor.LOG_FILE).exists()  # not claudio.log.jsonl: CLAUDIO rotates it


def test_main_with_a_broken_configuration_still_runs_claudio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restore_logging: None
) -> None:
    """CLAUDIO itself reports the error (exit code 2), and the supervisor stops on it."""
    config = tmp_path / "broken.toml"
    config.write_text("[stt]\nbeam_size = 0\n", encoding="utf-8")
    monkeypatch.setattr("claudio.config.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(supervisor, "supervise", lambda command, marker: 2)
    assert supervisor.main(["--config", str(config)]) == 2
    assert (tmp_path / "logs" / supervisor.LOG_FILE).exists()


def test_ctrl_c_while_waiting_to_restart_ends_quietly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restore_logging: None
) -> None:
    config = tmp_path / "c.toml"
    config.write_text(f'logs_dir = "{(tmp_path / "logs").as_posix()}"\n', encoding="utf-8")

    def interrupted(command: Sequence[str], marker: Path) -> int:
        raise KeyboardInterrupt  # Ctrl+C during the 5 s before a restart

    monkeypatch.setattr(supervisor, "supervise", interrupted)
    assert supervisor.main(["--config", str(config)]) == 0

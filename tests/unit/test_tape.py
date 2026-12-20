"""The tape: microphone before the canceller and the PC's audio, on disk for the final test."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from claudio.audio import tape as tape_module
from claudio.audio.tape import TapeRecorder

RATE = 16000
BLOCK = 1280  # 80 ms


class Flag:
    def __init__(self, value: bool = False) -> None:
        self.value = value

    def __call__(self) -> bool:
        return self.value


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def loud(value: int = 1000) -> np.ndarray:
    return np.full(BLOCK, value, dtype=np.int16)


def read_back(folder: Path) -> tuple[np.ndarray, dict]:
    data, rate = sf.read(folder / "nastro.wav", dtype="int16")
    assert rate == RATE
    return data, json.loads((folder / "nastro.json").read_text(encoding="utf-8"))


def test_tape_writes_zeros_while_off(tmp_path: Path) -> None:
    off = Flag()
    tape = TapeRecorder(tmp_path, RATE, Flag(), off)
    tape.write(loud(1000), loud(2000))
    off.value = True
    tape.write(loud(1000), loud(2000))
    off.value = False
    tape.write(loud(1000), loud(2000))
    tape.close()
    data, side = read_back(tmp_path)
    assert data.shape == (3 * BLOCK, 2)
    assert (data[:BLOCK, 0] == 1000).all() and (data[:BLOCK, 1] == 2000).all()
    assert not data[BLOCK : 2 * BLOCK].any()  # both channels silent while Claudio is off
    assert (data[2 * BLOCK :, 0] == 1000).all()
    assert side["off"] == [[BLOCK, 2 * BLOCK]]
    assert side["stopped_because"] == "closed"


def test_tape_stops_after_max_seconds(tmp_path: Path) -> None:
    clock = Clock()
    tape = TapeRecorder(tmp_path, RATE, Flag(), Flag(), max_s=10.0, clock=clock)
    tape.write(loud(), loud())  # first block: the count starts here
    clock.now = 9.9
    tape.write(loud(), loud())
    clock.now = 10.0
    tape.write(loud(), loud())  # past the limit: the tape closes itself
    tape.write(loud(), loud())  # and does nothing more
    tape.close()  # close after the maximum keeps the reason
    data, side = read_back(tmp_path)
    assert len(data) == 2 * BLOCK
    assert side["stopped_because"] == "max"


def test_tape_sidecar_has_the_speaking_intervals(tmp_path: Path) -> None:
    speaking = Flag()
    tape = TapeRecorder(tmp_path, RATE, speaking, Flag(), gain_db=lambda: 6.0)
    tape.write(loud(), loud())
    speaking.value = True
    tape.write(loud(), loud())
    tape.write(loud(), loud())
    speaking.value = False
    tape.write(loud(), loud())
    speaking.value = True  # still speaking when the tape closes
    tape.write(loud(), loud())
    tape.close()
    _, side = read_back(tmp_path)
    assert side["speaking"] == [[BLOCK, 3 * BLOCK], [4 * BLOCK, 5 * BLOCK]]
    assert side["off"] == []
    assert side["sample_rate"] == RATE
    assert side["gain_db"] == 6.0
    assert side["dropped"] == 0
    assert "T" in side["started_at"]


def test_tape_write_never_blocks(tmp_path: Path, monkeypatch) -> None:
    release = threading.Event()

    class StuckFile:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def write(self, data) -> None:
            release.wait(5)

        def close(self) -> None:
            pass

    monkeypatch.setattr(tape_module.sf, "SoundFile", StuckFile)
    tape = TapeRecorder(tmp_path, RATE, Flag(), Flag(), queue_blocks=2)
    start = time.perf_counter()
    for _ in range(20):
        tape.write(loud(), loud())
    assert time.perf_counter() - start < 0.5
    assert tape.dropped >= 17  # the writer holds one block, the queue two
    release.set()
    tape.close()
    side = json.loads((tmp_path / "nastro.json").read_text(encoding="utf-8"))
    assert side["dropped"] == tape.dropped


def test_started_at_is_the_first_blocks_time(tmp_path: Path, monkeypatch) -> None:
    """Sample 0 of the WAV is the first block, not the recorder's birth: the logs line up."""
    wall = {"now": "2026-12-20T21:30:00.000+01:00"}

    class FakeNow:
        def astimezone(self) -> FakeNow:
            return self

        def isoformat(self, timespec: str) -> str:
            return wall["now"]

    class FakeDatetime:
        @staticmethod
        def now() -> FakeNow:
            return FakeNow()

    monkeypatch.setattr(tape_module, "datetime", FakeDatetime)
    tape = TapeRecorder(tmp_path, RATE, Flag(), Flag())  # born at 21:30:00
    wall["now"] = "2026-12-20T21:30:07.250+01:00"  # the models load; the first block comes
    tape.write(loud(), loud())
    tape.close()
    _, side = read_back(tmp_path)
    assert side["started_at"] == "2026-12-20T21:30:07.250+01:00"


def test_sidecar_tells_what_claudio_heard(tmp_path: Path) -> None:
    gain = {"db": 6.0}
    tape = TapeRecorder(
        tmp_path,
        RATE,
        Flag(),
        Flag(),
        gain_db=lambda: gain["db"],
        settings={"cancel": True, "raw_microphones": ["C270"], "reference_delay_ms": 44},
        microphone=lambda: "Microfono (Logi C270) (Windows WASAPI)",
        output=lambda: "Speakers (Windows WASAPI)",
    )
    tape.write(loud(), loud())
    gain["db"] = 6.05  # under 0.1 dB: not a change
    tape.write(loud(), loud())
    gain["db"] = 9.0
    tape.write(loud(), loud())
    tape.close()
    _, side = read_back(tmp_path)
    assert side["cancel"] is True
    assert side["raw_microphones"] == ["C270"]
    assert side["reference_delay_ms"] == 44
    assert side["microphone"] == "Microfono (Logi C270) (Windows WASAPI)"
    assert side["output"] == "Speakers (Windows WASAPI)"
    assert side["gain_db"] == 6.0
    assert side["gain_changes"] == [[2 * BLOCK, 9.0]]
    assert side["gaps"] == []


def test_gaps_mark_the_time_missing_from_the_wav(tmp_path: Path) -> None:
    clock = Clock()
    tape = TapeRecorder(tmp_path, RATE, Flag(), Flag(), clock=clock, queue_blocks=50)
    tape.write(loud(), loud())  # t = 0
    clock.now = 0.08
    tape.write(loud(), loud())  # on time
    clock.now = 2.08  # the stream was reopened: 2 s with no block, 1.92 s of it missing
    tape.write(loud(), loud())
    tape.close()
    _, side = read_back(tmp_path)
    assert len(side["gaps"]) == 1
    position, seconds = side["gaps"][0]
    assert position == 2 * BLOCK
    assert seconds == pytest.approx(1.92)


def test_a_lost_block_is_a_gap(tmp_path: Path, monkeypatch) -> None:
    release = threading.Event()

    class StuckFile:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def write(self, data) -> None:
            release.wait(5)

        def flush(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(tape_module.sf, "SoundFile", StuckFile)
    tape = TapeRecorder(tmp_path, RATE, Flag(), Flag(), queue_blocks=1, clock=Clock())
    for _ in range(6):
        tape.write(loud(), loud())
    release.set()
    tape.close()
    side = json.loads((tmp_path / "nastro.json").read_text(encoding="utf-8"))
    assert side["dropped"] >= 3
    assert len(side["gaps"]) == side["dropped"]
    assert all(seconds == pytest.approx(BLOCK / RATE) for _, seconds in side["gaps"])


def test_a_failing_state_is_logged_once(tmp_path: Path, caplog) -> None:
    def broken() -> bool:
        raise RuntimeError("no assistant yet")

    with caplog.at_level(logging.WARNING, logger=tape_module.__name__):
        tape = TapeRecorder(tmp_path, RATE, broken, Flag())
        for _ in range(3):
            tape.write(loud(), loud())
        tape.close()
    lines = [r for r in caplog.records if "no assistant yet" in r.getMessage()]
    assert len(lines) == 1


def test_a_crash_leaves_usable_files(tmp_path: Path) -> None:
    """Every 125 blocks (10 s) the WAV is flushed and nastro.json is written, still open."""
    tape = TapeRecorder(tmp_path, RATE, Flag(), Flag(), queue_blocks=200)
    for _ in range(125):
        tape.write(loud(), loud())
    deadline = time.perf_counter() + 5
    while not (tmp_path / "nastro.json").exists() and time.perf_counter() < deadline:
        time.sleep(0.02)
    side = json.loads((tmp_path / "nastro.json").read_text(encoding="utf-8"))
    assert side["stopped_because"] is None  # the tape is still open
    tape.close()
    _, final = read_back(tmp_path)
    assert final["stopped_because"] == "closed"


def test_a_microphone_change_is_written_down(tmp_path: Path) -> None:
    """On 20/12 the tape began on Windows' muted headset and Claudio moved to the C270 after 7 s:
    the sidecar must say so, or the scorer takes the wrong microphone and gain."""
    names = iter(["Cuffie (Windows WASAPI)", "Cuffie (Windows WASAPI)", "C270 (Windows WASAPI)"])
    tape = TapeRecorder(tmp_path, RATE, Flag(), Flag(), microphone=lambda: next(names))
    for _ in range(3):
        tape.write(loud(), loud())
    tape.close()
    _, side = read_back(tmp_path)
    assert side["microphone"] == "Cuffie (Windows WASAPI)"
    assert side["microphone_changes"] == [[2 * BLOCK, "C270 (Windows WASAPI)"]]

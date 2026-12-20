"""The tape: microphone before the canceller and the PC's audio, on disk for the final test."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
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

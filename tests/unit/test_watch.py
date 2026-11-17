"""MicrophoneWatch: with "auto", the other microphones are kept open only for their level."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterator
from types import SimpleNamespace

import numpy as np
import pytest

from claudio.audio import capture, watch
from tests.unit.test_capture import FakeSd, fake_sd, take  # noqa: F401

WINDOWS_MIC = "Microfono (Wireless Stereo Headset)"
HEADSET = f"{WINDOWS_MIC} (Windows WASAPI)"
HEADSET_MME = "Microfono (Wireless Stereo Head (MME)"  # MME cuts names to 31 characters
WEBCAM = "Microfono (Logi C270 HD WebCam) (Windows WASAPI)"
USB = "Microfono (USB Audio) (Windows WASAPI)"
AIRPODS = "Cuffia auricolare (AirPods di Marco Hands-Free) (Windows WASAPI)"
JABRA = "Auricolare (Jabra HANDS-FREE AG Audio) (Windows WASAPI)"
HEADPHONES = "Microfono (Wireless Stereo Headphones) (Windows WASAPI)"  # same 31 chars as HEADSET
DESCRIPTIONS: dict[int | None, str] = {
    None: HEADSET_MME,
    1: HEADSET,
    3: HEADSET_MME,
    15: WEBCAM,
    20: USB,
    25: AIRPODS,
    26: JABRA,
    30: HEADPHONES,
}


def describe(index: int | None, kind: str) -> str:
    return DESCRIPTIONS[index]


@pytest.fixture
def mics(fake_sd, monkeypatch: pytest.MonkeyPatch):  # noqa: F811
    """Windows' microphone is the headset (1, what pick_device opens); the webcam (15) and a USB
    microphone (20) are the other ones."""

    def install(failures: int = 0, candidates: tuple[int, ...] = (1, 15, 20)) -> FakeSd:
        sd = fake_sd(failures=failures)
        monkeypatch.setattr(capture, "describe_device", describe)
        monkeypatch.setattr(watch, "describe_device", describe)
        monkeypatch.setattr(watch, "candidate_inputs", lambda: list(candidates))
        monkeypatch.setattr(watch, "stream_settings", lambda index: None)
        return sd

    return install


def auto(names: Iterator[str] | None = None) -> capture.AudioCapture:
    """input_device = "auto" with Windows on the headset, or on `names` (one per check)."""
    read = (lambda: next(names, "Webcam")) if names is not None else (lambda: WINDOWS_MIC)
    return capture.AudioCapture(16000, 4, device="auto", windows_default=read)


async def heard(mic: capture.AudioCapture) -> tuple[dict[int, list[float]], list[float]]:
    """At the first frame: every watched microphone's levels, and the one in use's (they go
    when the streams close)."""
    assert mic.watch is not None
    async for _ in mic.frames():
        others = {i: [level for _, level in levels] for i, levels in mic.watch.levels.items()}
        return others, [level for _, level in mic.watch.in_use]
    raise AssertionError("no frame")


def test_a_frame_level_is_its_loudest_32_ms() -> None:
    """As Assistant._loud_end reads it: the loudest VAD window, not the frame's average; the
    last window may be shorter."""
    frame = np.zeros(1280, np.int16)
    frame[512:1024] = 1000
    assert watch.loudest_dbfs(frame) == -30.3
    frame[:] = 0
    frame[1024:] = 2000
    assert watch.loudest_dbfs(frame) == -24.3
    assert watch.loudest_dbfs(np.zeros(1280, np.int16)) == -120.0


def test_every_other_microphone_has_its_own_raw_levels(mics) -> None:
    sd = mics()
    sd.values_of = {15: (1000,), 20: (0, 2000)}
    mic = auto()
    mic.set_gain_db(12.0)  # the frames get it, the levels do not
    others, in_use = asyncio.run(heard(mic))
    assert others == {15: [-30.3], 20: [-120.0, -24.3]}
    assert in_use == [-120.0, -90.3, -84.3]  # the values 0, 1, 2 of the headset, before the gain


def test_the_microphone_in_use_is_named_while_its_stream_is_open(mics) -> None:
    """R1's log line names the microphone it leaves."""
    mics()
    mic = auto()
    assert mic.watch is not None

    async def named() -> str:
        frames = mic.frames()
        await frames.__anext__()
        assert mic.watch is not None
        name = mic.watch.in_use_name
        await frames.aclose()
        return name

    assert asyncio.run(named()) == WINDOWS_MIC
    assert mic.watch.in_use_name == ""


@pytest.mark.parametrize(
    ("failures", "picked", "opened"),
    [(0, 1, [1, 15, 20]), (1, 1, [1, None, 15, 20]), (0, 3, [3, 15, 20])],
    ids=["WASAPI", "PortAudio default", "an MME index"],
)
def test_the_microphone_in_use_is_not_watched(
    mics, monkeypatch: pytest.MonkeyPatch, failures: int, picked: int, opened: list
) -> None:
    """Off the candidates, left out by name: after a failed WASAPI open Claudio is on
    PortAudio's own default (MME, no index), and that microphone's WASAPI twin (1) is not
    another one (Ruling 7); the same for an MME index."""
    sd = mics(failures=failures)
    monkeypatch.setattr(capture, "pick_device", lambda spec, kind, default=None: picked)
    others, _ = asyncio.run(heard(auto()))
    assert sorted(others) == [15, 20]
    assert sd.devices == opened


def test_on_wasapi_the_microphone_in_use_is_left_out_by_its_index(mics) -> None:
    """Another microphone whose first 31 characters match the one in use is still watched."""
    sd = mics(candidates=(1, 30))
    others, _ = asyncio.run(heard(auto()))
    assert sorted(others) == [30]
    assert sd.devices == [1, 30]


@pytest.mark.parametrize(
    ("in_use", "opened"), [(1, [1, 15]), (25, [25, 1, 15])], ids=["another one", "Windows' one"]
)
def test_bluetooth_hands_free_microphones_are_never_watched(
    mics, monkeypatch: pytest.MonkeyPatch, in_use: int, opened: list[int]
) -> None:
    """Holding one open switches the headphones to hands-free (the user: the AirPods). Chosen in
    Windows, it is the microphone in use as usual."""
    sd = mics(candidates=(1, 15, 25, 26))
    monkeypatch.setattr(capture, "pick_device", lambda spec, kind, default=None: in_use)
    asyncio.run(heard(auto()))
    assert sd.devices == opened


def test_a_failing_device_list_does_not_fail_the_microphone_in_use(
    mics, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A debug line and nothing watched; never PortAudio's own default (MME) for the one in use."""
    sd = mics()
    failures = [sd.PortAudioError("Error querying device")]

    def candidates() -> list[int]:
        if failures:
            raise failures.pop()
        return []

    monkeypatch.setattr(watch, "candidate_inputs", candidates)
    with caplog.at_level(logging.DEBUG):
        others, _ = asyncio.run(heard(auto()))
    assert others == {}
    assert sd.devices == [1]
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert [r.levelno for r in caplog.records if r.name == watch.__name__] == [logging.DEBUG]


@pytest.mark.parametrize("cause", ["Windows changed", "no frame for 2 s"])
def test_the_watched_streams_close_before_portaudio_is_terminated(
    mics, monkeypatch: pytest.MonkeyPatch, cause: str
) -> None:
    """Case 4: never left open on a terminated PortAudio, opened again after the re-scan."""
    sd = mics()
    names: Iterator[str] | None = None
    if cause == "Windows changed":
        monkeypatch.setattr(capture, "FOLLOW_S", 0.0)
        names = iter([WINDOWS_MIC, WINDOWS_MIC])  # then "Webcam": the stream reopens
    else:
        sd.silent = 1  # the headset delivers nothing: TimeoutError, then _rescan
    still_open: list[int] = []
    terminate = sd._terminate

    def spy() -> None:
        still_open.append(sd.opened - sd.closed)
        terminate()

    monkeypatch.setattr(sd, "_terminate", spy)
    asyncio.run(take(1 if names is None else 4, auto(names)))
    assert still_open == [0]
    assert sd.devices == [1, 15, 20, 1, 15, 20]


def test_a_watched_microphone_that_never_calls_back_stays_unknown(mics) -> None:
    """Case 2 (a cold endpoint, a stream that does not start): no level at all, never a silent
    one that would read as mute."""
    sd = mics()
    sd.values_of = {15: (), 20: (1000,)}
    others, _ = asyncio.run(heard(auto()))
    assert others == {15: [], 20: [-30.3]}


def test_the_other_microphones_are_told_once_five_seconds_after_the_open(
    mics, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    sd = mics()
    sd.values_of = {15: (), 20: (0, 1000)}
    now = [100.0]
    monkeypatch.setattr(watch, "time", SimpleNamespace(monotonic=lambda: now[0]))
    mic = auto()

    def told() -> list[str]:
        return [r.getMessage() for r in caplog.records if r.name == watch.__name__]

    async def run() -> None:
        n = 0
        async for _ in mic.frames():
            n += 1
            if n == 1:
                assert not told()  # not before 5 s
                now[0] += watch.REPORT_AFTER_S
            if n == 3:
                return

    with caplog.at_level(logging.INFO, logger=watch.__name__):
        asyncio.run(run())
    assert told() == [
        "Altri microfoni ascoltati: 15 Microfono (Logi C270 HD WebCam) nessun livello in 5 s, "
        "20 Microfono (USB Audio) -30 dBFS"
    ]


def test_a_microphone_that_does_not_open_does_not_stop_the_capture(
    mics, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A debug line, and it is tried again at the next open."""
    sd = mics()
    sd.bad_devices = {15}
    monkeypatch.setattr(capture, "FOLLOW_S", 0.0)
    names = iter([WINDOWS_MIC, WINDOWS_MIC])  # then "Webcam": the stream reopens
    with caplog.at_level(logging.DEBUG):
        frames = asyncio.run(take(4, auto(names)))
    assert len(frames) == 4
    assert sd.devices == [1, 15, 20, 1, 15, 20]
    told = [r for r in caplog.records if r.name == watch.__name__ and "15" in r.getMessage()]
    assert [r.levelno for r in told] == [logging.DEBUG, logging.DEBUG]
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.parametrize("device", ["", "C270"])
def test_only_auto_watches_the_other_microphones(mics, device: str) -> None:
    sd = mics()
    mic = capture.AudioCapture(16000, 4, device=device, windows_default=lambda: WINDOWS_MIC)
    asyncio.run(take(1, mic))
    assert mic.watch is None
    assert sd.devices == [1]

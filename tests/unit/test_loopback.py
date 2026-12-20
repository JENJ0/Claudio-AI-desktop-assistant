"""Tests for the live loopback reference: fake capture and clock, no device, no sleeping."""

import numpy as np
import pytest

from claudio.audio import wasapi
from claudio.audio.loopback import LoopbackReference

RATE = 16_000


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class FakeCapture:
    def __init__(self, fail_start: bool = False) -> None:
        self.fail_start = fail_start
        self.fail_read = False
        self.pending: list[np.ndarray] = []
        self.closed = False

    def start(self) -> None:
        if self.fail_start:
            raise OSError("cannot start")

    def read(self) -> np.ndarray:
        if self.fail_read:
            raise OSError("stream stopped")
        out = np.concatenate(self.pending) if self.pending else np.zeros(0, dtype=np.int16)
        self.pending = []
        return out

    def close(self) -> None:
        self.closed = True


class Rig:
    """A LoopbackReference whose thread is never started: tests call `step()` themselves."""

    def __init__(self, names: list[str | None] | None = None) -> None:
        self.clock = FakeClock()
        self.name: str | None = "Speakers"
        self.opened: list[tuple[str, str]] = []
        self.captures: list[FakeCapture] = []
        self.fail_next_opens = 0
        self.endpoint_error: Exception | None = None
        self.ref = LoopbackReference(
            endpoint=self._endpoint,
            open_capture=self._open,
            clock=self.clock,
        )

    def _endpoint(self) -> str | None:
        if self.endpoint_error is not None:
            raise self.endpoint_error
        return self.name

    def _open(self, name: str, mode: str) -> FakeCapture:
        self.opened.append((name, mode))
        capture = FakeCapture(fail_start=self.fail_next_opens > 0)
        self.fail_next_opens = max(0, self.fail_next_opens - 1)
        self.captures.append(capture)
        return capture

    def feed(self, values: np.ndarray) -> None:
        self.captures[-1].pending.append(values.astype(np.int16))


def test_latest_is_none_when_never_opened() -> None:
    rig = Rig()
    assert rig.ref.latest(160) is None
    assert not rig.ref.available


def test_latest_is_the_last_samples() -> None:
    rig = Rig()
    rig.ref.step()
    rig.feed(np.arange(1, 1001))
    rig.ref.step()
    assert rig.ref.available
    assert np.array_equal(rig.ref.latest(100), np.arange(901, 1001, dtype=np.int16))


def test_latest_is_zeros_after_silence() -> None:
    rig = Rig()
    rig.ref.step()
    rig.feed(np.full(RATE // 10, 500))
    rig.ref.step()
    rig.clock.now += 0.5  # nothing plays: loopback sends no packet
    out = rig.ref.latest(RATE // 2)
    assert out is not None
    assert len(out) == RATE // 2
    # 0.5 s of dead time minus the 30 ms tolerance is zeros; the old audio is not at the end
    assert not out[-int(0.4 * RATE) :].any()


def test_latest_zeros_never_exceed_the_buffer() -> None:
    rig = Rig()
    rig.ref.step()
    rig.feed(np.full(RATE, 500))
    rig.ref.step()
    rig.clock.now += 60.0
    out = rig.ref.latest(RATE)
    assert out is not None and not out.any()


def test_latest_pads_with_zeros_when_short() -> None:
    rig = Rig()
    rig.ref.step()
    rig.feed(np.full(50, 7))
    rig.ref.step()
    out = rig.ref.latest(200)
    assert out is not None and len(out) == 200
    assert np.array_equal(out[-50:], np.full(50, 7, dtype=np.int16))
    assert not out[:150].any()


def test_loopback_reopens_after_error() -> None:
    rig = Rig()
    rig.fail_next_opens = 1
    rig.ref.step()
    assert not rig.ref.available
    assert rig.ref.latest(160) is None
    rig.clock.now += 2.0
    rig.ref.step()
    assert rig.ref.available


def test_a_failed_open_is_not_retried_before_two_seconds() -> None:
    rig = Rig()
    rig.fail_next_opens = 1
    rig.ref.step()
    rig.clock.now += 1.0
    rig.ref.step()
    assert len(rig.opened) == 1


def test_loopback_reopens_after_a_read_error() -> None:
    rig = Rig()
    rig.ref.step()
    rig.captures[0].fail_read = True
    rig.ref.step()
    assert not rig.ref.available
    assert rig.captures[0].closed
    rig.clock.now += 2.0
    rig.ref.step()
    assert rig.ref.available
    assert len(rig.opened) == 2


def test_follows_the_output_change() -> None:
    rig = Rig()
    rig.ref.step()
    rig.feed(np.full(1000, 9))
    rig.ref.step()
    rig.name = "Headset"
    rig.clock.now += 2.0
    rig.ref.step()
    assert rig.opened == [("Speakers", "loopback"), ("Headset", "loopback")]
    assert rig.captures[0].closed
    out = rig.ref.latest(100)
    assert out is not None and not out.any()  # old audio is not the new output's


def test_no_endpoint_means_no_open_and_a_retry() -> None:
    rig = Rig()
    rig.name = None
    rig.ref.step()
    assert rig.opened == [] and not rig.ref.available
    rig.name = "Speakers"
    rig.clock.now += 2.0
    rig.ref.step()
    assert rig.ref.available


def test_endpoint_is_checked_every_two_seconds_only() -> None:
    rig = Rig()
    rig.ref.step()
    rig.name = "Headset"
    rig.clock.now += 1.0
    rig.ref.step()
    assert len(rig.opened) == 1


def test_the_empty_name_opens_the_windows_default() -> None:
    rig = Rig()
    rig.name = ""
    rig.ref.step()
    assert rig.opened == [("", "loopback")]


def test_close_stops_and_latest_is_none() -> None:
    rig = Rig()
    rig.ref.step()
    rig.ref.close()
    assert rig.captures[0].closed
    assert rig.ref.latest(160) is None
    assert not rig.ref.available


def test_failure_and_return_are_logged_once(caplog: pytest.LogCaptureFixture) -> None:
    rig = Rig()
    rig.fail_next_opens = 1
    with caplog.at_level("INFO", logger="claudio.audio.loopback"):
        rig.ref.step()
        for _ in range(3):
            rig.clock.now += 2.0
            rig.ref.step()
            rig.captures[-1].fail_start = False
    messages = [r.message for r in caplog.records]
    assert len(messages) == 2  # one at the failure, one at the return
    assert "perso" in messages[0] and "di nuovo" in messages[1]


def test_an_unexpected_error_is_a_failure_and_step_never_raises(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rig = Rig()
    rig.endpoint_error = RuntimeError("boom")
    with caplog.at_level("INFO", logger="claudio.audio.loopback"):
        rig.ref.step()  # must not raise
        assert not rig.ref.available
        for _ in range(3):
            rig.clock.now += 0.5  # under two seconds: no new attempt
            rig.ref.step()
    assert len(rig.opened) == 0
    assert len(caplog.records) == 1
    assert "errore inatteso: RuntimeError('boom')" in caplog.records[0].message


def test_without_open_capture_it_asks_wasapi_with_the_buffer_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str, float | None]] = []

    def fake_open(name: str, mode: str, max_gap_s: float | None = None) -> FakeCapture:
        calls.append((name, mode, max_gap_s))
        return FakeCapture()

    monkeypatch.setattr(wasapi, "open_capture", fake_open)
    ref = LoopbackReference(endpoint=lambda: "Speakers", keep_s=1.5, clock=FakeClock())
    ref.step()
    assert calls == [("Speakers", "loopback", 1.5)]

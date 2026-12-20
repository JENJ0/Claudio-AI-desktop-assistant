"""Tests for the live loopback reference: fake capture and clock, no device, no sleeping."""

import logging
from collections.abc import Callable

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


def test_take_is_none_when_never_opened() -> None:
    rig = Rig()
    assert rig.ref.take(160) is None
    assert not rig.ref.available
    assert rig.ref.opens == 0 and rig.ref.jumps == 0


def test_take_reads_on_from_the_cursor_and_zero_fills_what_is_not_there() -> None:
    rig = Rig()
    rig.ref.step()
    rig.feed(np.arange(1, 1001))
    rig.ref.step()
    assert rig.ref.available and rig.ref.opens == 1
    first = rig.ref.take(100)
    second = rig.ref.take(100)
    assert first is not None and second is not None
    # The first block ends MARGIN_MS (320 samples) behind the head; the second follows it.
    assert np.array_equal(first, np.arange(581, 681, dtype=np.int16))
    assert np.array_equal(second, np.arange(681, 781, dtype=np.int16))


def test_take_pads_with_zeros_when_the_head_is_too_close() -> None:
    rig = Rig()
    rig.ref.step()
    rig.feed(np.full(50, 7))
    rig.ref.step()
    out = rig.ref.take(200)
    assert out is not None and len(out) == 200
    assert not out.any()  # everything asked is before the stream began, or after its head
    rig.feed(np.full(2000, 9))
    rig.ref.step()
    rig.ref.take(1280)  # reaches past the head: the missing part is zeros and the cursor resyncs
    assert rig.ref.jumps == 1


class Sim:
    """Time-stepped run: the loopback thread reads every 10-16 ms, the microphone callback
    takes `block` samples every 80 ms (a few ms of jitter). Sample i of the stream plays at
    i / RATE; a source sample reaches the loopback when the thread next reads."""

    def __init__(self, rig: Rig, source: np.ndarray, block: int = 1280, seed: int = 1) -> None:
        self.rig, self.source, self.block = rig, source, block
        self.rng = np.random.default_rng(seed)
        self.start = rig.clock.now
        self.t = 0.0
        self.fed = 0
        self.next_step = 0.0
        self.taken = 0  # callbacks so far: each one is on the microphone's own 80 ms clock
        self.next_take = 0.08
        self.takes: list[np.ndarray] = []
        self.on_take: Callable[[], None] | None = None  # replaces the plain take

    def run(self, until: float, playing: bool = True) -> None:
        while True:
            at = min(self.next_step, self.next_take)
            if at > until:
                return
            self.t = at
            self.rig.clock.now = self.start + at
            if at == self.next_step:
                self._step(playing)
                self.next_step += self.rng.uniform(0.010, 0.016)
            else:
                if self.on_take is not None:
                    self.on_take()
                else:
                    out = self.rig.ref.take(self.block)
                    if out is not None:
                        self.takes.append(out)
                self.taken += 1
                self.next_take = 0.08 * (self.taken + 1) + self.rng.uniform(-0.003, 0.003)

    def _step(self, playing: bool) -> None:
        now_index = round(self.t * RATE)
        if playing and self.rig.captures:
            self.rig.feed(self.source[self.fed : now_index])
        self.fed = now_index
        self.rig.ref.step()


def test_take_windows_are_contiguous_with_irregular_thread_reads() -> None:
    rig = Rig()
    ramp = (np.arange(100_000) % 30_000 + 1).astype(np.int16)
    sim = Sim(rig, ramp)
    sim.run(1.0)  # warm-up: the first blocks may resync
    warm = len(sim.takes)
    jumps_after_warm_up = rig.ref.jumps
    sim.run(5.0)
    stream = np.concatenate(sim.takes[warm:])
    assert len(sim.takes) - warm >= 45
    # The ramp wraps every 30,000 samples: every step is +1 modulo that. No gap, no repeat.
    assert set(np.diff(stream.astype(np.int64)) % 30_000) == {1}
    assert rig.ref.jumps == jumps_after_warm_up


def test_a_pause_advances_with_the_clock_and_never_doubles_its_zeros() -> None:
    rig = Rig()
    tone = np.full(100_000, 500, dtype=np.int16)
    sim = Sim(rig, tone)
    sim.run(1.0)
    sim.run(1.5, playing=False)  # 0.5 s with no packet
    sim.run(2.5)
    stream = np.concatenate(sim.takes[1:])
    middle = stream[RATE // 2 :]  # skip the warm-up block
    zeros = int(np.count_nonzero(middle == 0))
    # A pause of 0.5 s is 8000 zeros (one step of 16 ms and the margin may move it a little);
    # zeros counted twice would be 16000.
    assert abs(zeros - RATE // 2) <= 800
    assert rig.ref.jumps <= 1
    assert rig.ref.pauses == 1  # one silent stretch, however many steps filled it


def test_a_gap_shorter_than_the_tolerance_adds_no_zeros() -> None:
    rig = Rig()
    rig.ref.step()
    rig.feed(np.full(1000, 5))
    rig.ref.step()
    rig.clock.now += 0.02  # 20 ms without a packet: jitter
    rig.ref.step()
    rig.feed(np.full(1000, 5))
    rig.ref.step()
    out = rig.ref.take(1000)
    assert out is not None and np.all(out == 5)


def test_a_head_that_jumps_is_one_counted_resync() -> None:
    rig = Rig()
    ramp = (np.arange(100_000) % 30_000 + 1).astype(np.int16)
    sim = Sim(rig, ramp)
    sim.run(1.0)
    before = rig.ref.jumps
    rig.feed(np.ones(3200, dtype=np.int16))  # 200 ms arrive at once
    sim.run(1.2)
    sim.run(3.0)
    assert rig.ref.jumps == before + 1


def test_aec3_removes_the_echo_through_the_irregular_reference() -> None:
    from claudio.audio.echo_cancel import EchoCanceller

    rng = np.random.default_rng(7)
    n = 8 * RATE
    reference = (rng.standard_normal(n) * 3000).astype(np.int16)
    shift = 64 * RATE // 1000  # the echo trails the loopback by 64 ms (measured offline)
    echo = np.zeros(n)
    echo[shift:] = reference[: n - shift] * 0.3
    mic = (echo + rng.standard_normal(n) * 3).astype(np.int16)
    rig = Rig()
    sim = Sim(rig, reference, seed=3)
    canceller = EchoCanceller(rig.ref.take, RATE, 1280, 44)
    outs: list[np.ndarray] = []

    def microphone_block() -> None:
        j = len(outs)  # block j is the 80 ms ending at the j-th callback
        outs.append(canceller.process(mic[j * 1280 : (j + 1) * 1280]))

    sim.on_take = microphone_block
    sim.run(7.5)
    cleaned = np.concatenate(outs)
    raw = mic[: len(cleaned)]
    tail = slice(-3 * RATE, None)
    energy_raw = np.mean(raw[tail].astype(np.float64) ** 2)
    energy_out = max(np.mean(cleaned[tail].astype(np.float64) ** 2), 1e-9)
    db = 10 * np.log10(energy_raw / energy_out)
    print(f"aec3 through the irregular reference: {db:.1f} dB, jumps {rig.ref.jumps}")
    assert db >= 35


def test_loopback_reopens_after_error() -> None:
    rig = Rig()
    rig.fail_next_opens = 1
    rig.ref.step()
    assert not rig.ref.available
    assert rig.ref.take(160) is None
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
    out = rig.ref.take(100)
    assert out is not None and not out.any()  # old audio is not the new output's
    assert rig.ref.opens == 2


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


def test_close_stops_and_take_is_none() -> None:
    rig = Rig()
    rig.ref.step()
    rig.ref.close()
    assert rig.captures[0].closed
    assert rig.ref.take(160) is None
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


def test_the_live_capture_adds_no_zeros_of_its_own(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pauses' zeros come from the reference's own clock rule, never twice."""
    calls: list[tuple[str, str, float | None]] = []

    def fake_open(name: str, mode: str, max_gap_s: float | None = None) -> FakeCapture:
        calls.append((name, mode, max_gap_s))
        return FakeCapture()

    monkeypatch.setattr(wasapi, "open_capture", fake_open)
    ref = LoopbackReference(endpoint=lambda: "Speakers", keep_s=1.5, clock=FakeClock())
    ref.step()
    assert calls == [("Speakers", "loopback", 0)]


def test_the_first_open_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    rig = Rig()
    with caplog.at_level(logging.INFO):
        rig.ref.step()
    assert any("loopback su" in r.getMessage() for r in caplog.records)

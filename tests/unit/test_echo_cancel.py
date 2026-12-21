"""Tests for the echo canceller: real AEC3 on synthetic signals, no audio device."""

import logging
from typing import Any

import numpy as np
import pytest

from claudio.audio.echo_cancel import EchoCanceller, cpu_stats

RATE = 16_000
FRAME = 160  # 10 ms
BLOCK = 1280  # 80 ms, Claudio's block


def _echo_pair(seconds: int = 6, delay_ms: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """White-noise reference and a microphone that hears it delayed, scaled and with hiss."""
    rng = np.random.default_rng(7)
    n = seconds * RATE
    reference = (rng.standard_normal(n) * 3000).astype(np.float64)
    shift = delay_ms * RATE // 1000
    echo = np.zeros(n)
    echo[shift:] = reference[: n - shift] * 0.3
    mic = echo + rng.standard_normal(n) * 3
    return mic.astype(np.int16), reference.astype(np.int16)


def _attenuation_db(out: np.ndarray, mic: np.ndarray) -> float:
    tail = slice(-3 * RATE, None)
    energy_out = float(np.mean(out[tail].astype(np.float64) ** 2))
    energy_mic = float(np.mean(mic[tail].astype(np.float64) ** 2))
    return 10 * np.log10(energy_mic / max(energy_out, 1e-9))


def _run(canceller: EchoCanceller, mic: np.ndarray, block: int) -> np.ndarray:
    out = [canceller.process(mic[i : i + block]) for i in range(0, len(mic) - block + 1, block)]
    return np.concatenate(out)


def _reference_player(reference: np.ndarray, block: int) -> Any:
    """A reference function that hands out the blocks of `reference` in order."""
    position = {"i": 0}

    def latest(samples: int) -> np.ndarray:
        start = position["i"]
        position["i"] += samples
        return reference[start : start + samples]

    return latest


def test_aec3_removes_a_pure_echo() -> None:
    mic, reference = _echo_pair()
    canceller = EchoCanceller(_reference_player(reference, FRAME), RATE, FRAME, 40)
    out = _run(canceller, mic, FRAME)
    db = _attenuation_db(out, mic[: len(out)])
    print(f"aec3 attenuation {db:.1f} dB, stats: {canceller.stats()}")
    assert db >= 20


def test_output_has_no_dc() -> None:
    rng = np.random.default_rng(3)
    mic = (rng.standard_normal(4 * RATE) * 300 + 0.0078 * 32768).astype(np.int16)
    canceller = EchoCanceller(lambda n: np.zeros(n, np.int16), RATE, BLOCK, 40)
    out = _run(canceller, mic, BLOCK)[RATE:]  # AEC3 adapts during the first second
    mean = float(np.mean(out.astype(np.float64))) / 32768
    print(f"output mean {mean:.5f} of full scale, input mean 0.0078")
    assert abs(mean) < 0.001
    # Only the DC goes: the noise keeps its level (a silent output would pass the mean alone).
    noise = mic[RATE:].astype(np.float64) - mic[RATE:].mean()
    level_db = 10 * np.log10(np.mean(out.astype(np.float64) ** 2) / np.mean(noise**2))
    assert abs(level_db) < 1.0


def test_canceller_runs_aec3_on_zeros_without_reference(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """No reference is a silent one: AEC3 still takes the RAW microphone's DC away."""
    taps: list[tuple[np.ndarray, np.ndarray]] = []
    canceller = EchoCanceller(lambda n: None, RATE, BLOCK, 40, tap=lambda m, r: taps.append((m, r)))
    rng = np.random.default_rng(3)
    mic = (rng.standard_normal(4 * RATE) * 300 + 0.0078 * 32768).astype(np.int16)
    with caplog.at_level(logging.INFO):
        out = _run(canceller, mic, BLOCK)[RATE:]
    assert abs(float(np.mean(out.astype(np.float64))) / 32768) < 0.001
    assert len([r for r in caplog.records if "ferma" in r.getMessage()]) == 1
    assert len(taps) == len(mic) // BLOCK
    assert not taps[0][1].any() and len(taps[0][1]) == BLOCK


def test_an_output_without_echo_gives_aec3_silence_and_the_tape_the_real_audio(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """In the headset the PC plays but no echo comes back: AEC3 would cut the voice instead."""
    mic, reference = _echo_pair(seconds=2)
    taps: list[np.ndarray] = []
    no_echo = EchoCanceller(
        _reference_player(reference, BLOCK),
        RATE,
        BLOCK,
        40,
        tap=lambda m, r: taps.append(r),
        no_echo=lambda: True,
    )
    with caplog.at_level(logging.INFO):
        out = _run(no_echo, mic, BLOCK)
    silent = EchoCanceller(lambda n: np.zeros(n, np.int16), RATE, BLOCK, 40)
    assert np.array_equal(out, _run(silent, mic, BLOCK))
    assert np.array_equal(np.concatenate(taps), reference[: len(out)])
    assert len([r for r in caplog.records if "senza eco" in r.getMessage()]) == 1


def test_aec3_hears_the_reference_again_when_the_output_changes() -> None:
    mic, reference = _echo_pair()
    headset = {"on": True}
    canceller = EchoCanceller(
        _reference_player(reference, BLOCK), RATE, BLOCK, 40, no_echo=lambda: headset["on"]
    )
    canceller.process(mic[:BLOCK])
    headset["on"] = False
    out = _run(canceller, mic[BLOCK:], BLOCK)
    assert _attenuation_db(out, mic[BLOCK : BLOCK + len(out)]) >= 20


def test_the_block_passes_unchanged_only_on_an_engine_error() -> None:
    def broken() -> Any:
        raise RuntimeError("no engine")

    canceller = EchoCanceller(lambda n: None, RATE, BLOCK, 40, apm_factory=broken)
    mic = (np.random.default_rng(1).standard_normal(BLOCK) * 1000).astype(np.int16)
    assert np.array_equal(canceller.process(mic), mic)


def test_a_run_lasts_while_aec3_hears_the_pc_and_a_break_starts_another() -> None:
    heard: dict[str, np.ndarray | None] = {"pc": None}
    mic = np.zeros(BLOCK, np.int16)
    canceller = EchoCanceller(lambda n: heard["pc"], RATE, BLOCK, 40)
    assert canceller.run is None  # no block yet
    canceller.process(mic)
    assert canceller.run is None  # the loopback is not open
    heard["pc"] = np.zeros(BLOCK, np.int16)
    canceller.process(mic)
    first = canceller.run
    assert first is not None
    canceller.process(mic)
    assert canceller.run == first
    heard["pc"] = None
    canceller.process(mic)
    assert canceller.run is None  # lost: the echo is back in the microphone
    heard["pc"] = np.zeros(BLOCK, np.int16)
    canceller.process(mic)
    assert canceller.run not in (None, first)


@pytest.mark.parametrize("broken", ["reference", "no_echo", "engine"])
def test_no_run_while_the_block_passes_with_its_echo(broken: str) -> None:
    """After a good block an error leaves the echo in: the old run must not survive it."""
    failing = {"on": False}
    silence = np.zeros(BLOCK, np.int16)

    def fail_if(part: str) -> None:
        if failing["on"] and part == broken:
            raise RuntimeError("broken")

    def reference(n: int) -> np.ndarray:
        fail_if("reference")
        return silence

    def no_echo() -> bool:
        fail_if("no_echo")
        return False

    canceller = EchoCanceller(reference, RATE, BLOCK, 40, no_echo=no_echo)
    run_frames = canceller._run_frames

    def engine(*args: Any) -> np.ndarray:
        fail_if("engine")
        return run_frames(*args)

    canceller._run_frames = engine  # type: ignore[method-assign]
    canceller.process(silence)
    first = canceller.run
    assert first is not None
    failing["on"] = True
    canceller.process(silence)
    assert canceller.run is None
    failing["on"] = False
    canceller.process(silence)
    assert canceller.run not in (None, first)


@pytest.mark.parametrize("cause", ["reset", "another stream"])
def test_a_new_aec3_is_another_run(cause: str) -> None:
    """It starts from zero: the echo passes until it adapts, though the PC's audio is there."""
    silence = np.zeros(BLOCK, np.int16)
    opens = {"n": 1}
    canceller = EchoCanceller(
        lambda n: silence, RATE, BLOCK, 40, reference_generation=lambda: opens["n"]
    )
    canceller.process(silence)
    first = canceller.run
    assert first is not None
    if cause == "reset":
        canceller.reset()
    else:
        opens["n"] += 1
    canceller.process(silence)
    assert canceller.run not in (None, first)


def test_no_run_when_off_or_without_echo() -> None:
    silence = np.zeros(BLOCK, np.int16)
    for kwargs in ({"enabled": False}, {"no_echo": lambda: True}):
        canceller = EchoCanceller(lambda n: silence, RATE, BLOCK, 40, **kwargs)
        canceller.process(silence)
        assert canceller.run is None


def test_canceller_logs_the_return_of_the_reference(caplog: pytest.LogCaptureFixture) -> None:
    available = {"on": False}

    def reference(n: int) -> np.ndarray | None:
        return np.zeros(n, np.int16) if available["on"] else None

    canceller = EchoCanceller(reference, RATE, BLOCK, 40)
    mic = np.zeros(BLOCK, np.int16)
    with caplog.at_level(logging.INFO):
        canceller.process(mic)
        available["on"] = True
        canceller.process(mic)
        canceller.process(mic)
    assert len(caplog.records) == 2


def test_canceller_survives_an_engine_error(caplog: pytest.LogCaptureFixture) -> None:
    class Broken:
        def process_reverse_stream(self, frame: Any) -> None:
            raise RuntimeError("boom")

    built: list[Any] = []

    def factory() -> Any:
        from livekit import rtc

        apm = Broken() if not built else rtc.AudioProcessingModule(echo_cancellation=True)
        built.append(apm)
        return apm

    canceller = EchoCanceller(lambda n: np.zeros(n, np.int16), RATE, BLOCK, 40, apm_factory=factory)
    mic = (np.random.default_rng(2).standard_normal(BLOCK) * 1000).astype(np.int16)
    with caplog.at_level(logging.INFO):
        assert np.array_equal(canceller.process(mic), mic)
        assert len(caplog.records) == 1
        canceller.process(mic)
    assert len(built) == 2


def test_reset_builds_a_new_engine_on_the_next_block() -> None:
    built: list[Any] = []

    def factory() -> Any:
        from livekit import rtc

        built.append(rtc.AudioProcessingModule(echo_cancellation=True))
        return built[-1]

    canceller = EchoCanceller(lambda n: np.zeros(n, np.int16), RATE, BLOCK, 40, apm_factory=factory)
    mic = np.zeros(BLOCK, np.int16)
    canceller.process(mic)
    canceller.reset()
    assert len(built) == 1  # reset only raises a signal
    canceller.process(mic)
    assert len(built) == 2


def test_block_must_be_whole_frames() -> None:
    with pytest.raises(ValueError):
        EchoCanceller(lambda n: None, RATE, 1000, 40)


def test_disabled_canceller_only_taps() -> None:
    taps: list[int] = []
    built: list[Any] = []
    canceller = EchoCanceller(
        lambda n: np.ones(n, np.int16),
        RATE,
        BLOCK,
        40,
        enabled=False,
        tap=lambda m, r: taps.append(len(r)),
        apm_factory=lambda: built.append(1),
    )
    mic = (np.random.default_rng(1).standard_normal(BLOCK) * 1000).astype(np.int16)
    assert np.array_equal(canceller.process(mic), mic)
    assert taps == [BLOCK]
    assert not built


def test_a_failing_tap_does_not_stop_the_block(caplog: pytest.LogCaptureFixture) -> None:
    def tap(mic: np.ndarray, reference: np.ndarray) -> None:
        raise OSError("disk full")

    canceller = EchoCanceller(lambda n: None, RATE, BLOCK, 40, enabled=False, tap=tap)
    mic = np.ones(BLOCK, np.int16)
    with caplog.at_level(logging.INFO):
        for _ in range(3):
            assert np.array_equal(canceller.process(mic), mic)
    assert len([r for r in caplog.records if "disk full" in r.getMessage()]) == 1


def test_reference_is_padded_or_cut_to_the_block() -> None:
    seen: list[np.ndarray] = []
    short = np.arange(1, 11, dtype=np.int16)
    long = np.arange(BLOCK + 5, dtype=np.int16)
    sources = iter([short, long])
    canceller = EchoCanceller(
        lambda n: next(sources), RATE, BLOCK, 40, enabled=False, tap=lambda m, r: seen.append(r)
    )
    mic = np.zeros(BLOCK, np.int16)
    canceller.process(mic)
    canceller.process(mic)
    assert len(seen[0]) == BLOCK and not seen[0][:-10].any()
    assert np.array_equal(seen[0][-10:], short)
    assert np.array_equal(seen[1], long[-BLOCK:])


def test_stats_are_bounded_and_none_when_empty() -> None:
    canceller = EchoCanceller(lambda n: None, RATE, BLOCK, 40)
    assert canceller.stats() is None
    mic = np.zeros(BLOCK, np.int16)
    for _ in range(5):
        canceller.process(mic)
    stats = canceller.stats()
    assert stats is not None and stats.p95_ms >= stats.median_ms >= 0


def test_cpu_stats_groups_eight_blocks() -> None:
    stats = cpu_stats([1.0] * 8 + [3.0] * 8)
    assert stats.median_ms == pytest.approx(16.0)
    assert cpu_stats([2.0, 2.0]).median_ms == pytest.approx(4.0)


def test_an_unexpected_error_is_logged_once(caplog: pytest.LogCaptureFixture) -> None:
    def broken(n: int) -> np.ndarray:
        raise RuntimeError("boom")

    canceller = EchoCanceller(broken, RATE, BLOCK, 40)
    mic = (np.random.default_rng(2).standard_normal(BLOCK) * 1000).astype(np.int16)
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            assert np.array_equal(canceller.process(mic), mic)
    assert len([r for r in caplog.records if "imprevisto" in r.getMessage()]) == 1


def _counting_factory(built: list[Any]) -> Any:
    def factory() -> Any:
        from livekit import rtc

        built.append(rtc.AudioProcessingModule(echo_cancellation=True))
        return built[-1]

    return factory


def test_a_new_reference_generation_restarts_aec3() -> None:
    built: list[Any] = []
    generation = {"n": 1}
    canceller = EchoCanceller(
        lambda n: np.zeros(n, np.int16),
        RATE,
        BLOCK,
        40,
        apm_factory=_counting_factory(built),
        reference_generation=lambda: generation["n"],
    )
    mic = np.zeros(BLOCK, np.int16)
    canceller.process(mic)
    canceller.process(mic)
    assert len(built) == 1  # the first value only sets the starting point
    generation["n"] = 2  # the loopback opened again, on another output
    canceller.process(mic)
    canceller.process(mic)
    assert len(built) == 2


def test_prepare_builds_the_first_engine_before_any_block() -> None:
    built: list[Any] = []
    canceller = EchoCanceller(
        lambda n: np.zeros(n, np.int16), RATE, BLOCK, 40, apm_factory=_counting_factory(built)
    )
    canceller.prepare()
    assert len(built) == 1
    canceller.process(np.zeros(BLOCK, np.int16))
    assert len(built) == 1  # the callback only uses it


def test_prepare_does_nothing_when_disabled() -> None:
    built: list[Any] = []
    canceller = EchoCanceller(
        lambda n: None, RATE, BLOCK, 40, enabled=False, apm_factory=_counting_factory(built)
    )
    canceller.prepare()
    assert not built


def test_a_failing_prepare_is_left_to_the_callback(caplog: pytest.LogCaptureFixture) -> None:
    calls = {"n": 0}

    def factory() -> Any:
        calls["n"] += 1
        raise RuntimeError("no engine")

    canceller = EchoCanceller(lambda n: None, RATE, BLOCK, 40, apm_factory=factory)
    canceller.prepare()  # must not raise: Claudio starts anyway
    canceller.process(np.zeros(BLOCK, np.int16))
    assert calls["n"] == 2


def test_close_silences_the_state_lines(caplog: pytest.LogCaptureFixture) -> None:
    canceller = EchoCanceller(lambda n: None, RATE, BLOCK, 40)
    canceller.close()
    with caplog.at_level(logging.INFO):
        canceller.process(np.zeros(BLOCK, np.int16))
    assert not caplog.records

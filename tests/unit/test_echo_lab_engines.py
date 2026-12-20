"""Tests for tools/echo_lab/engines.py: synthetic signals only, no audio device."""

import sys

import numpy as np
import pytest

from claudio.config import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from echo_lab import engines

RATE = 16_000
BLOCK = 160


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


def test_none_returns_the_mic_unchanged() -> None:
    mic, reference = _echo_pair(1)
    out, _ = engines.run(engines.make("none", 0), mic, reference)
    assert out.dtype == np.int16
    assert np.array_equal(out, mic)


def test_run_pads_the_last_block() -> None:
    mic = np.arange(BLOCK * 2 + 37, dtype=np.int16)
    out, stats = engines.run(engines.make("none", 0), mic, np.zeros_like(mic))
    assert len(out) == len(mic)
    assert np.array_equal(out, mic)
    assert stats.median_ms >= 0 and stats.p95_ms >= stats.median_ms


def test_run_rejects_different_lengths() -> None:
    with pytest.raises(ValueError):
        engines.run(
            engines.make("none", 0), np.zeros(BLOCK, np.int16), np.zeros(BLOCK * 2, np.int16)
        )


def test_engine_rejects_wrong_rate() -> None:
    with pytest.raises(ValueError):
        engines.run(
            engines.make("none", 0), np.zeros(BLOCK, np.int16), np.zeros(BLOCK, np.int16), 44_100
        )


def test_cpu_stats_groups_eight_blocks() -> None:
    stats = engines.cpu_stats([1.0] * 8 + [3.0] * 8)
    assert stats.median_ms == pytest.approx(16.0)
    assert engines.cpu_stats([2.0, 2.0]).median_ms == pytest.approx(4.0)


def test_aec3_removes_a_pure_echo() -> None:
    pytest.importorskip("livekit")
    mic, reference = _echo_pair()
    out, stats = engines.run(engines.make("aec3_loopback", 40), mic, reference)
    db = _attenuation_db(out, mic)
    print(f"aec3 attenuation {db:.1f} dB, per 80 ms: {stats}")
    assert db >= 20


def test_webrtc_cancels_a_pure_echo_when_wired_right() -> None:
    # The fallback is wired right, not as good as AEC3 through livekit: on 12 s of this echo
    # (20/12) it went from 26 dB down to 15 dB and ignored the delay hint after the first
    # second, while livekit's rose to 46 dB. Near and far swapped gave -10 dB. 10 dB tells the
    # two wirings apart; how it does on speech, the measurement says.
    pytest.importorskip("pywebrtc_audio")
    mic, reference = _echo_pair()
    out, stats = engines.run(engines.make("webrtc_loopback", 40), mic, reference)
    db = _attenuation_db(out, mic)
    print(f"webrtc attenuation {db:.1f} dB, per 80 ms: {stats}")
    assert db >= 10

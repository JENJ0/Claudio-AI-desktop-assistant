"""Tests for tools/echo_lab/align.py (synthetic signals from a seeded generator)."""

import sys

import numpy as np

from claudio.config import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "tools"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from echo_lab.align import estimate_delay, estimate_drift_ppm

RATE = 16_000


def test_delay_found_on_a_shifted_copy() -> None:
    rng = np.random.default_rng(1)
    reference = rng.standard_normal(RATE * 5)
    mic = np.zeros_like(reference)
    mic[1234:] = 0.3 * reference[:-1234]
    mic += 0.1 * rng.standard_normal(mic.size)
    delay = estimate_delay(reference, mic, RATE)
    assert delay is not None
    assert abs(delay.samples - 1234) <= 1
    assert 0.0 < delay.strength <= 1.0


def test_delay_rejects_weak_correlation() -> None:
    rng = np.random.default_rng(2)
    reference = rng.standard_normal(RATE * 5)
    mic = rng.standard_normal(RATE * 5)
    assert estimate_delay(reference, mic, RATE) is None


def test_silent_tracks_give_no_delay() -> None:
    rng = np.random.default_rng(3)
    noise = rng.standard_normal(RATE)
    assert estimate_delay(np.zeros(RATE), noise, RATE) is None
    assert estimate_delay(noise, np.zeros(RATE), RATE) is None


def test_tracks_of_different_length_use_the_common_part() -> None:
    rng = np.random.default_rng(4)
    reference = rng.standard_normal(RATE * 3)
    mic = np.concatenate([np.zeros(500), reference])[: RATE * 2]
    delay = estimate_delay(reference, mic, RATE)
    assert delay is not None
    assert delay.samples == 500


def test_drift_of_a_resampled_copy() -> None:
    rng = np.random.default_rng(5)
    reference = rng.standard_normal(RATE * 60)
    # mic[n] = reference[n * (1 - eps) - 200]: the delay is 200 + eps * n, so it grows (+100 ppm).
    positions = np.arange(reference.size) * (1 - 100e-6) - 200
    mic = 0.5 * np.interp(positions, np.arange(reference.size), reference, left=0.0)
    mic += 0.05 * rng.standard_normal(mic.size)
    drift = estimate_drift_ppm(reference, mic, RATE)
    assert drift is not None
    assert abs(drift - 100) <= 20


def test_drift_needs_three_valid_windows() -> None:
    rng = np.random.default_rng(6)
    reference = rng.standard_normal(RATE * 20)
    assert estimate_drift_ppm(reference, reference, RATE, window_s=10.0) is None


def test_drift_ignores_windows_locked_on_a_wrong_peak() -> None:
    rng = np.random.default_rng(7)
    size = RATE * 10
    reference = rng.standard_normal(size * 10)
    positions = np.arange(reference.size) * (1 - 100e-6) - 200
    mic = 0.5 * np.interp(positions, np.arange(reference.size), reference, left=0.0)
    mic += 0.05 * rng.standard_normal(mic.size)
    for window in (8, 9):  # two windows at the end hear it 600 samples later
        start = window * size
        mic[start : start + size] = 0.5 * np.roll(reference[start : start + size], 800)
    drift = estimate_drift_ppm(reference, mic, RATE)
    assert drift is not None
    assert abs(drift - 100) <= 25

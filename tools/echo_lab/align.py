"""Delay and clock drift between a reference track and the microphone track."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import correlate
from scipy.stats import theilslopes

# Normalized-correlation peak needed to trust a delay. Two unrelated noises peak at about
# 0.015 over 1 s of lags (10 s windows); a real echo is far higher, but a 100 ppm clock drift
# smears the peak of a 10 s window down to about 0.08. 0.04 sits 2.5x above the noise and 2x
# below the smeared echo.
MIN_STRENGTH = 0.04

_MIN_DRIFT_WINDOWS = 3


@dataclass(frozen=True)
class Delay:
    """How late the microphone is on the reference, in samples, and how sure we are."""

    samples: int
    strength: float


def estimate_delay(
    reference: np.ndarray, mic: np.ndarray, rate: int, max_delay_s: float = 1.0
) -> Delay | None:
    """Find the delay (0..max_delay_s) of ``mic`` behind ``reference``, or None if unreliable.

    Strength is the peak of ``sum(mic[k+i] * ref[i]) / sqrt(E_mic * E_ref)``, where both
    energies are taken over the overlapping part only, so it stays within 0..1.
    """
    length = min(len(reference), len(mic))
    ref = np.asarray(reference[:length], dtype=np.float64)
    mic = np.asarray(mic[:length], dtype=np.float64)
    max_lag = min(int(max_delay_s * rate), length // 2)
    if length == 0 or not ref.any() or not mic.any():
        return None
    # "full" output index (length - 1 + k) holds the correlation at delay k.
    raw = correlate(mic, ref, mode="full", method="fft")[length - 1 : length + max_lag]
    lags = np.arange(max_lag + 1)
    ref_energy = np.concatenate(([0.0], np.cumsum(ref**2)))[length - lags]  # ref[: length-k]
    mic_energy = (
        np.concatenate(([0.0], np.cumsum(mic**2)))[length]
        - np.concatenate(([0.0], np.cumsum(mic**2)))[lags]
    )  # mic[k:]
    denominator = np.sqrt(ref_energy * mic_energy)
    normalized = np.divide(raw, denominator, out=np.zeros_like(raw), where=denominator > 0)
    best = int(np.argmax(normalized))
    strength = float(normalized[best])
    if strength < MIN_STRENGTH:
        return None
    return Delay(samples=best, strength=min(strength, 1.0))


def estimate_drift_ppm(
    reference: np.ndarray, mic: np.ndarray, rate: int, window_s: float = 10.0
) -> float | None:
    """Clock drift in ppm (positive when the delay grows), or None with < 3 valid windows.
    The line is Theil-Sen (the median of the slopes between every two windows), so a few
    windows locked on a wrong peak do not bend it."""
    length = min(len(reference), len(mic))
    size = int(window_s * rate)
    centers: list[float] = []
    delays: list[float] = []
    for start in range(0, length - size + 1, size):
        delay = estimate_delay(reference[start : start + size], mic[start : start + size], rate)
        if delay is not None:
            centers.append(start + size / 2)
            delays.append(float(delay.samples))
    if len(delays) < _MIN_DRIFT_WINDOWS:
        return None
    slope = theilslopes(delays, centers)[0]
    return float(slope * 1e6)

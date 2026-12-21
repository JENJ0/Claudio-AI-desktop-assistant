"""Short confirmation tones, generated at start-up (no audio files)."""

from __future__ import annotations

import numpy as np


def tone(freqs: list[float], duration_s: float, sample_rate: int, volume: float) -> np.ndarray:
    """Sequence of sine tones with short fades, as int16."""
    parts = []
    n = int(sample_rate * duration_s / len(freqs))
    fade = min(int(sample_rate * 0.01), n // 2)
    env = np.ones(n, dtype=np.float32)
    env[:fade] = np.linspace(0, 1, fade)
    env[n - fade :] = np.linspace(1, 0, fade)
    t = np.arange(n, dtype=np.float32) / sample_rate
    for f in freqs:
        parts.append(np.sin(2 * np.pi * f * t) * env)
    audio = np.concatenate(parts) * volume
    return (audio * 32767).astype(np.int16)


WAKE_S = 0.12
# «Accensione» (chosen by the user, 21/12): three voices that rise together.
# from Hz, to Hz, starts at s, lasts s, strength, triangle wave instead of a sine
_RISING = (
    (520.0, 1560.0, 0.0, 0.12, 0.5, False),
    (1040.0, 3120.0, 0.02, 0.10, 0.2, False),
    (260.0, 780.0, 0.0, 0.09, 0.3, True),
)
ATTACK_S, SILENT = 0.006, 0.005


def rising(sample_rate: int, volume: float) -> np.ndarray:
    """The wake sound: as long as the beep it replaces, and its peak is `volume`."""
    n = 2 * int(sample_rate * WAKE_S / 2)
    audio = np.zeros(n)
    for start_hz, end_hz, at, length, strength, triangle in _RISING:
        t = np.arange(n) / sample_rate - at
        ratio = end_hz / start_hz
        # The phase is the sum of the frequencies passed through, not frequency times time.
        phase = 2 * np.pi * start_hz * length / np.log(ratio) * (ratio ** (t / length) - 1)
        wave = np.sin(phase)
        if triangle:
            wave = 2 / np.pi * np.arcsin(wave)
        fall = SILENT ** ((t - ATTACK_S) / (length - ATTACK_S))
        envelope = np.where(t < ATTACK_S, t / ATTACK_S, fall)
        audio += np.where((t >= 0) & (t <= length), wave * envelope * strength, 0)
    return (audio / np.abs(audio).max() * volume * 32767).astype(np.int16)


def make_earcons(sample_rate: int, volume: float) -> dict[str, np.ndarray]:
    return {
        "wake": rising(sample_rate, volume),  # "I'm listening"
        "cancel": tone([440.0, 330.0], 0.18, sample_rate, volume),  # falling: "never mind"
        "error": tone([220.0], 0.25, sample_rate, volume),
        # Soft and short: while off, "I heard my name" (only once Whisper heard it).
        "tick": tone([1760.0], 0.04, sample_rate, volume * 0.4),
    }

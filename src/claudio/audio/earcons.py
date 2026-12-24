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


# from Hz, to Hz, starts at s, lasts s, strength, triangle wave instead of a sine
_Voices = tuple[tuple[float, float, float, float, float, bool], ...]

WAKE_S = 0.12
# «Accensione» (chosen by the user, 21/12): three voices that rise together.
_RISING: _Voices = (
    (520.0, 1560.0, 0.0, 0.12, 0.5, False),
    (1040.0, 3120.0, 0.02, 0.10, 0.2, False),
    (260.0, 780.0, 0.0, 0.09, 0.3, True),
)
CLOSE_S = 0.14
# Its quiet brother (chosen by the user, 22/12): the same three voices, lower, and falling.
_FALLING: _Voices = (
    (1040.0, 520.0, 0.0, 0.14, 0.5, False),
    (2080.0, 1040.0, 0.02, 0.11, 0.15, False),
    (520.0, 260.0, 0.0, 0.14, 0.35, True),
)
CLOSE_VOLUME, CLOSE_FADE_S = 0.7, 0.012  # of the wake sound's; and not to end with a click
ATTACK_S = 0.006


def _sweep(voices: _Voices, n: int, sample_rate: int, silent: float) -> np.ndarray:
    """Voices that slide together and fade to `silent`; the loudest sample is 1."""
    audio = np.zeros(n)
    for start_hz, end_hz, at, length, strength, triangle in voices:
        t = np.arange(n) / sample_rate - at
        ratio = end_hz / start_hz
        # The phase is the sum of the frequencies passed through, not frequency times time.
        phase = 2 * np.pi * start_hz * length / np.log(ratio) * (ratio ** (t / length) - 1)
        wave = np.sin(phase)
        if triangle:
            wave = 2 / np.pi * np.arcsin(wave)
        fall = silent ** ((t - ATTACK_S) / (length - ATTACK_S))
        envelope = np.where(t < ATTACK_S, t / ATTACK_S, fall)
        audio += np.where((t >= 0) & (t <= length), wave * envelope * strength, 0)
    return audio / np.abs(audio).max()


def rising(sample_rate: int, volume: float) -> np.ndarray:
    """The wake sound: as long as the beep it replaces, and its peak is `volume`."""
    audio = _sweep(_RISING, 2 * int(sample_rate * WAKE_S / 2), sample_rate, silent=0.005)
    return (audio * volume * 32767).astype(np.int16)


def falling(sample_rate: int, volume: float) -> np.ndarray:
    audio = _sweep(_FALLING, int(sample_rate * CLOSE_S), sample_rate, silent=0.03)
    fade = int(sample_rate * CLOSE_FADE_S)
    audio[-fade:] *= np.linspace(1, 0, fade)
    return (audio * volume * CLOSE_VOLUME * 32767).astype(np.int16)


def make_earcons(sample_rate: int, volume: float) -> dict[str, np.ndarray]:
    return {
        "wake": rising(sample_rate, volume),  # "I'm listening"
        "cancel": falling(sample_rate, volume),  # "I have stopped listening", "never mind"
        "error": tone([220.0], 0.25, sample_rate, volume),
        # Soft and short: while off, "I heard my name" (only once Whisper heard it).
        "tick": tone([1760.0], 0.04, sample_rate, volume * 0.4),
    }

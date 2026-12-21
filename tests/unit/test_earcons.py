from __future__ import annotations

import numpy as np
import pytest

from claudio.audio.earcons import make_earcons, tone

RATES = (22_050, 24_000, 44_100, 48_000)


def loudest_hz(audio: np.ndarray, rate: int) -> float:
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio)), n=16_384))
    return float(np.fft.rfftfreq(16_384, 1 / rate)[spectrum.argmax()])


@pytest.mark.parametrize("rate", RATES)
def test_wake_sound_is_as_long_as_the_old_beep_and_never_louder(rate: int) -> None:
    """After it Claudio is deaf for a while: longer or louder, he would hear himself."""
    old = tone([880.0, 1320.0], 0.12, rate, 0.25).astype(float)
    new = make_earcons(rate, 0.25)["wake"].astype(float)
    assert len(new) == len(old)
    assert np.abs(new).max() <= np.abs(old).max()
    assert np.sqrt((new**2).mean()) <= np.sqrt((old**2).mean())
    assert np.abs(new).max() > 0.9 * np.abs(old).max()  # but it can be heard


def test_wake_sound_rises() -> None:
    wake = make_earcons(48_000, 0.25)["wake"]
    start, end = wake[:1500], wake[3000:4500]
    assert 480 < loudest_hz(start, 48_000) < 720
    assert 900 < loudest_hz(end, 48_000) < 1400


def test_wake_sound_does_not_click() -> None:
    wake = make_earcons(48_000, 0.25)["wake"].astype(int)
    assert wake.dtype != np.float64
    assert abs(wake[0]) < 50
    assert abs(wake[-1]) < 100

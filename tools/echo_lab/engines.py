"""Echo cancellers to compare offline, behind one interface, with the time spent per block.

`livekit` (AEC3) is one of Claudio's dependencies; it is imported only inside `make`.
"""

import time
from typing import Literal, Protocol

import numpy as np

from claudio.audio.echo_cancel import CpuStats, EchoCanceller, cpu_stats

EngineName = Literal["none", "aec3_loopback", "aec3_played"]

RATE = 16_000
BLOCK = 160  # 10 ms at 16 kHz: the only size the cancellers accept


class Canceller(Protocol):
    def process(self, mic: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """Clean one 10 ms block (160 int16 samples) of the microphone."""
        ...


class _NoCanceller:
    def process(self, mic: np.ndarray, reference: np.ndarray) -> np.ndarray:
        return mic


class _Aec3:
    """WebRTC AEC3 through livekit: the cancellation is Claudio's own `EchoCanceller`."""

    def __init__(self, delay_ms: int) -> None:
        self._reference = np.zeros(BLOCK, dtype=np.int16)
        self._canceller = EchoCanceller(lambda _: self._reference, RATE, BLOCK, delay_ms)

    def process(self, mic: np.ndarray, reference: np.ndarray) -> np.ndarray:
        self._reference = reference
        return self._canceller.process(mic)


def make(name: EngineName, delay_ms: int) -> Canceller:
    """Build a fresh canceller: no adaptation state carries over between tracks."""
    if name == "none":
        return _NoCanceller()
    if name in ("aec3_loopback", "aec3_played"):
        return _Aec3(delay_ms)
    raise ValueError(f"unknown engine: {name!r}")


def run(
    canceller: Canceller, mic: np.ndarray, reference: np.ndarray, rate: int = RATE
) -> tuple[np.ndarray, CpuStats]:
    """Run a whole track block by block; the output is as long as the input (int16)."""
    if rate != RATE:
        raise ValueError(f"engines work at {RATE} Hz, got {rate}")
    if len(mic) != len(reference):
        raise ValueError(f"mic has {len(mic)} samples, reference {len(reference)}")
    length = len(mic)
    padded = -(-length // BLOCK) * BLOCK
    mic_padded = np.zeros(padded, dtype=np.int16)
    reference_padded = np.zeros(padded, dtype=np.int16)
    mic_padded[:length] = mic
    reference_padded[:length] = reference
    out = np.zeros(padded, dtype=np.int16)
    times_ms: list[float] = []
    for start in range(0, padded, BLOCK):
        block = slice(start, start + BLOCK)
        began = time.perf_counter()
        out[block] = canceller.process(mic_padded[block], reference_padded[block])
        times_ms.append((time.perf_counter() - began) * 1000)
    return out[:length], cpu_stats(times_ms)

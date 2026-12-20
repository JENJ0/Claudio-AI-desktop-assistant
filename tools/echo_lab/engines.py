"""Echo cancellers to compare offline, behind one interface, with the time spent per block.

The libraries (`livekit`, `pywebrtc_audio`) live in the `echo-lab` dependency group: they are
imported only inside `make`, so this module imports without them.
"""

import time
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np

EngineName = Literal["none", "aec3_loopback", "aec3_played", "webrtc_loopback"]

RATE = 16_000
BLOCK = 160  # 10 ms at 16 kHz: the only size the cancellers accept
BLOCKS_PER_GROUP = 8  # 80 ms


class Canceller(Protocol):
    def process(self, mic: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """Clean one 10 ms block (160 int16 samples) of the microphone."""
        ...


@dataclass(frozen=True)
class CpuStats:
    """Wall-clock time to process 80 ms of audio, in milliseconds."""

    median_ms: float
    p95_ms: float


class _NoCanceller:
    def process(self, mic: np.ndarray, reference: np.ndarray) -> np.ndarray:
        return mic


class _Aec3:
    """WebRTC AEC3 through livekit: reference first, then the delay, then the microphone."""

    def __init__(self, delay_ms: int) -> None:
        from livekit import rtc

        self._rtc = rtc
        self._delay_ms = delay_ms
        self._apm = rtc.AudioProcessingModule(
            echo_cancellation=True,
            noise_suppression=False,
            high_pass_filter=False,
            auto_gain_control=False,
        )

    def _frame(self, block: np.ndarray) -> Any:
        # bytearray: the module rewrites the frame in place and needs a writable buffer.
        return self._rtc.AudioFrame(bytearray(block.tobytes()), RATE, 1, BLOCK)

    def process(self, mic: np.ndarray, reference: np.ndarray) -> np.ndarray:
        self._apm.process_reverse_stream(self._frame(reference))
        self._apm.set_stream_delay_ms(self._delay_ms)
        frame = self._frame(mic)
        self._apm.process_stream(frame)
        return np.frombuffer(frame.data, dtype=np.int16).copy()


class _WebrtcAudio:
    """Fallback: AEC3 through pywebrtc-audio, 10 ms blocks as well."""

    def __init__(self, delay_ms: int) -> None:
        from pywebrtc_audio import EchoCanceller

        self._canceller = EchoCanceller(sample_rate=RATE, num_channels=1, stream_delay_ms=delay_ms)

    def process(self, mic: np.ndarray, reference: np.ndarray) -> np.ndarray:
        return np.asarray(self._canceller.process(mic, reference), dtype=np.int16)


def make(name: EngineName, delay_ms: int) -> Canceller:
    """Build a fresh canceller: no adaptation state carries over between tracks."""
    if name == "none":
        return _NoCanceller()
    if name in ("aec3_loopback", "aec3_played"):
        return _Aec3(delay_ms)
    if name == "webrtc_loopback":
        return _WebrtcAudio(delay_ms)
    raise ValueError(f"unknown engine: {name!r}")


def cpu_stats(block_times_ms: list[float]) -> CpuStats:
    """Median and 95th percentile of the time per group of 8 blocks (the last may be partial)."""
    groups = [
        sum(block_times_ms[i : i + BLOCKS_PER_GROUP])
        for i in range(0, len(block_times_ms), BLOCKS_PER_GROUP)
    ]
    if not groups:
        return CpuStats(0.0, 0.0)
    return CpuStats(float(np.median(groups)), float(np.percentile(groups, 95)))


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

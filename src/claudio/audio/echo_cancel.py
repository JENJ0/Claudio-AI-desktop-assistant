"""Echo canceller for the microphone callback: removes what the PC is playing (WebRTC AEC3).

It runs inside PortAudio's callback, so `process()` never raises and never waits: on any
failure the block goes through unchanged. AEC3 works on 10 ms frames, in this order: the
reference, then the stream delay, then the microphone.

Thread rules: `process()` runs on the callback thread. `reset()` may come from any other
thread: it only raises a flag, and `process()` builds the new AEC3 on its own thread.
`prepare()` runs on the main thread before the first block. `stats()` and `close()` may be
called from any thread."""

from __future__ import annotations

import itertools
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

FRAME_MS = 10  # the only frame size AEC3 accepts
BLOCKS_PER_GROUP = 8  # 80 ms of 10 ms blocks
KEEP_STATS_SECONDS = 600  # timings kept: 10 minutes, so a day-long run does not grow memory


@dataclass(frozen=True)
class CpuStats:
    """Wall-clock time to process a block, in milliseconds."""

    median_ms: float
    p95_ms: float


def cpu_stats(block_times_ms: list[float]) -> CpuStats:
    """Median and 95th percentile of the time per group of 8 blocks (the last may be partial)."""
    groups = [
        sum(block_times_ms[i : i + BLOCKS_PER_GROUP])
        for i in range(0, len(block_times_ms), BLOCKS_PER_GROUP)
    ]
    if not groups:
        return CpuStats(0.0, 0.0)
    return CpuStats(float(np.median(groups)), float(np.percentile(groups, 95)))


def _default_apm() -> Any:
    from livekit import rtc

    return rtc.AudioProcessingModule(
        echo_cancellation=True,
        noise_suppression=False,
        high_pass_filter=False,
        auto_gain_control=False,
    )


def _fit(reference: np.ndarray, size: int) -> np.ndarray:
    """Zeros in front if too short, the tail if too long."""
    if len(reference) >= size:
        return reference[len(reference) - size :]
    return np.concatenate([np.zeros(size - len(reference), dtype=np.int16), reference])


class EchoCanceller:
    def __init__(
        self,
        reference: Callable[[int], np.ndarray | None],
        sample_rate: int,
        block_size: int,
        delay_ms: int,
        enabled: bool = True,
        tap: Callable[[np.ndarray, np.ndarray], None] | None = None,
        apm_factory: Callable[[], Any] | None = None,
        reference_generation: Callable[[], int] | None = None,
        no_echo: Callable[[], bool] = lambda: False,
    ) -> None:
        self._frame_size = sample_rate * FRAME_MS // 1000
        if block_size % self._frame_size:
            raise ValueError(
                f"block_size {block_size} is not a multiple of the {FRAME_MS} ms frame "
                f"({self._frame_size} samples)"
            )
        self._reference = reference
        self._sample_rate = sample_rate
        self._block_size = block_size
        self._delay_ms = delay_ms
        self._enabled = enabled
        self._tap = tap
        self._apm_factory = apm_factory or _default_apm
        # Changes when the reference is another stream (a new output): AEC3 starts from zero.
        self._reference_generation = reference_generation
        self._seen_generation: int | None = None
        # The output is one no microphone hears (a headset): called at every block, never waits.
        self._no_echo = no_echo
        self._resting = False  # state for the log, as _no_reference
        self._runs = itertools.count(1)
        self._run: int | None = None
        self._apm: Any = None
        self._closed = False
        self._reset_requested = threading.Event()
        self._no_reference = False  # state for the log: one line per change
        self._engine_failed = False
        self._tap_failed = False
        self._unexpected_failed = False
        block_seconds = block_size / sample_rate
        self._times_ms: deque[float] = deque(maxlen=max(1, int(KEEP_STATS_SECONDS / block_seconds)))
        self._times_lock = threading.Lock()

    @property
    def run(self) -> int | None:
        """The number of the unbroken run of blocks one AEC3 has done with the PC's audio: what the
        PC plays is being taken out. None when the last block was not one: off, an error, no
        loopback, an output without echo. The same number twice: never a break in between."""
        return self._run

    def reset(self) -> None:
        """Ask for a new AEC3; it is built on the callback thread, at the next block."""
        self._reset_requested.set()

    def prepare(self) -> None:
        """Import livekit and build the first AEC3 here, on the main thread: the callback must
        not lose 100+ ms on its first block. A failure is left to the callback (it logs it)."""
        if not self._enabled:
            return
        try:
            from livekit import rtc  # noqa: F401  (loads the native library now)

            self._apm = self._apm_factory()
        except Exception as exc:
            log.warning("Cancellazione dell'eco: AEC3 non pronto all'avvio (%s)", exc)
            self._apm = None

    def close(self) -> None:
        """From now on no state line goes to the log: the loopback is closing under us."""
        self._closed = True

    def _say(self, level: int, message: str, *args: object) -> None:
        if not self._closed:
            log.log(level, message, *args)

    def stats(self) -> CpuStats | None:
        with self._times_lock:
            times = list(self._times_ms)
        if not times:
            return None
        return CpuStats(float(np.median(times)), float(np.percentile(times, 95)))

    def process(self, block: np.ndarray) -> np.ndarray:
        began = time.perf_counter()
        try:
            out = self._process(block)
            self._unexpected_failed = False
        except Exception as exc:  # the callback must never raise
            if not self._unexpected_failed:  # one line, not one per block
                self._say(
                    logging.WARNING,
                    "Cancellazione dell'eco: errore imprevisto (%s), il blocco passa com'è",
                    exc,
                )
            self._unexpected_failed = True
            self._run = None
            out = block
        with self._times_lock:
            self._times_ms.append((time.perf_counter() - began) * 1000)
        return out

    def _process(self, block: np.ndarray) -> np.ndarray:
        reference = self._reference(len(block))
        self._note_reference(reference is not None)
        self._call_tap(block, reference)
        if not self._enabled:
            return block
        if self._note_no_echo(self._no_echo()):
            reference = None  # AEC3 would look for an echo that is not there, and cut the voice
        # No reference is a silent one: AEC3 still removes the RAW microphone's DC offset, and
        # the offline redo of a tape (which sees zeros there) matches the live run.
        if reference is None:
            self._run = None
            return self._cancel(block, np.zeros(len(block), dtype=np.int16))
        out = self._cancel(block, _fit(reference, len(block)))
        if self._run is None and not self._engine_failed:
            self._run = next(self._runs)
        return out

    def _note_reference(self, available: bool) -> None:
        if not available and not self._no_reference:
            self._say(logging.WARNING, "Cancellazione dell'eco ferma: niente audio del PC")
        elif available and self._no_reference:
            self._say(logging.INFO, "Cancellazione dell'eco ripresa")
        self._no_reference = not available

    def _note_no_echo(self, resting: bool) -> bool:
        if resting != self._resting:
            self._say(
                logging.INFO,
                "Cancellazione dell'eco a riposo: uscita senza eco"
                if resting
                else "Cancellazione dell'eco al lavoro: uscita con eco",
            )
        self._resting = resting
        return resting

    def _call_tap(self, block: np.ndarray, reference: np.ndarray | None) -> None:
        if self._tap is None:
            return
        shown = np.zeros(len(block), dtype=np.int16) if reference is None else reference
        try:
            self._tap(block, _fit(shown, len(block)))
        except Exception as exc:
            if not self._tap_failed:
                self._say(
                    logging.WARNING, "Cancellazione dell'eco: il nastro ha dato errore (%s)", exc
                )
            self._tap_failed = True

    def _cancel(self, block: np.ndarray, reference: np.ndarray) -> np.ndarray:
        if self._reset_requested.is_set() or self._reference_changed():
            self._reset_requested.clear()
            self._apm = self._run = None
        try:
            if self._apm is None:
                self._apm = self._apm_factory()
            out = self._run_frames(self._apm, block, reference)
        except Exception as exc:
            self._apm = self._run = None  # a new AEC3 at the next block
            if not self._engine_failed:
                self._say(
                    logging.WARNING,
                    "Cancellazione dell'eco: errore di AEC3 (%s), il blocco passa",
                    exc,
                )
            self._engine_failed = True
            return block
        if self._engine_failed:
            self._say(logging.INFO, "Cancellazione dell'eco ripresa dopo l'errore")
            self._engine_failed = False
        return out

    def _reference_changed(self) -> bool:
        """Whether the reference is another stream than at the previous block."""
        if self._reference_generation is None:
            return False
        current = self._reference_generation()
        changed = self._seen_generation is not None and current != self._seen_generation
        self._seen_generation = current
        return changed

    def _run_frames(self, apm: Any, block: np.ndarray, reference: np.ndarray) -> np.ndarray:
        from livekit import rtc

        size = self._frame_size
        out = np.empty(len(block), dtype=np.int16)
        for start in range(0, len(block), size):
            # bytearray: the module rewrites the frame in place and needs a writable buffer.
            ref_frame = rtc.AudioFrame(
                bytearray(reference[start : start + size].tobytes()), self._sample_rate, 1, size
            )
            apm.process_reverse_stream(ref_frame)
            apm.set_stream_delay_ms(self._delay_ms)
            mic_frame = rtc.AudioFrame(
                bytearray(block[start : start + size].tobytes()), self._sample_rate, 1, size
            )
            apm.process_stream(mic_frame)
            out[start : start + size] = np.frombuffer(mic_frame.data, dtype=np.int16)
        return out

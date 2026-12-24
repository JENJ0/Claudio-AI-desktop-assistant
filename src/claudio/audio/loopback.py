"""Live reference for the echo canceller: what the PC is playing, kept in RAM only.

A thread of its own reads the WASAPI loopback of the output Claudio speaks on and builds one
stream in the order the samples arrive. The loopback sends no packet while nothing plays, so
the thread adds zeros for that time: the stream advances with the real clock. `take()` reads
that stream with a cursor, so two calls give consecutive samples (AEC3 needs a continuous
reference). The cursor stays MARGIN_MS behind the head and jumps back to it only when it
drifts more than RESYNC_MS away.

Thread rules: `take()` runs in the microphone callback (PortAudio's thread), the only reader:
it takes a lock held only for a copy: no COM, no `endpoint()`, no waiting. Opening, reopening,
reading and `endpoint()` all stay in this class's own thread. `jumps` and `opens` are plain
counters that other threads may read."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from functools import partial

import numpy as np

from claudio.audio import wasapi
from claudio.audio.wasapi import Capture, StreamMode

log = logging.getLogger(__name__)

RETRY_SECONDS = 2.0  # after a failure, and between two looks at the output's name
READ_SECONDS = 0.01  # how often the thread drains the loopback
DEAD_TIME_TOLERANCE_SECONDS = 0.03  # a gap shorter than this is a packet's jitter
MARGIN_MS = 20  # the cursor reads this far behind the head, so jitter never asks for the future
RESYNC_MS = 30  # farther than this from the target: the cursor jumps to it
CLOSE_JOIN_SECONDS = 3.0


class LoopbackReference:
    def __init__(
        self,
        endpoint: Callable[[], str | None],
        sample_rate: int = 16000,
        keep_s: float = 2.0,
        open_capture: Callable[[str, StreamMode], Capture] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._endpoint = endpoint
        self._rate = sample_rate
        self._keep = int(keep_s * sample_rate)
        self._margin = MARGIN_MS * sample_rate // 1000
        self._resync = RESYNC_MS * sample_rate // 1000
        # max_gap_s=0: the zeros of a pause come only from this class's own clock rule, never
        # also from the packet assembler when the next packet arrives.
        self._open_capture = open_capture or partial(wasapi.open_capture, max_gap_s=0)
        self._clock = clock
        self._lock = threading.Lock()
        self._buffer = np.zeros(0, dtype=np.int16)  # the last keep_s of the stream
        self._base = 0  # stream index of _buffer[0]
        self._cursor: int | None = None  # stream index the next take() starts at; None: unset
        self._last_data = 0.0  # clock time of the last data (or of the opening)
        self._padded = 0  # zeros added for the current pause
        self.jumps = 0  # times the cursor jumped to the target
        self.opens = 0  # successful openings: a change means the stream is another one
        self.pauses = 0  # silent stretches the thread filled with zeros from its own clock
        self._open = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="loopback-reference", daemon=True)
        # The fields below belong to the thread (or to the tests calling step()).
        self._capture: Capture | None = None
        self._name: str | None = None
        self._next_retry = 0.0
        self._next_check = 0.0
        self._failing = False

    @property
    def available(self) -> bool:
        with self._lock:
            return self._open

    def start(self) -> None:
        self._thread.start()

    def take(self, samples: int) -> np.ndarray | None:
        """The next `samples` int16 samples of the stream, right after the previous call's;
        None while the stream is not open. What is missing (the head too close) is zeros."""
        with self._lock:
            if not self._open:
                return None
            head = self._base + len(self._buffer)
            target = head - self._margin
            start = target - samples if self._cursor is None else self._cursor
            end = start + samples
            low, high = max(start, self._base), min(end, head)
            out = np.zeros(samples, dtype=np.int16)
            if high > low:
                out[low - start : high - start] = self._buffer[low - self._base : high - self._base]
            if high < end or abs(end - target) > self._resync:
                self._cursor = target
                self.jumps += 1
            else:
                self._cursor = end
        return out

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=CLOSE_JOIN_SECONDS)
        else:
            self._shutdown()

    def _run(self) -> None:
        try:
            while not self._stop.wait(READ_SECONDS):
                self.step()
        finally:
            self._shutdown()

    def step(self) -> None:
        """One pass of the thread's loop: open if closed, else read and watch the output.
        Never raises: an unexpected error is a failure like any other."""
        now = self._clock()
        try:
            self._step(now)
        except Exception as exc:  # the thread must outlive any surprise
            self._fail(now, f"errore inatteso: {exc!r}")

    def _step(self, now: float) -> None:
        if self._capture is None:
            if now >= self._next_retry:
                self._try_open(now)
            return
        try:
            data = self._capture.read()
        except OSError as exc:
            self._fail(now, f"errore di lettura: {exc}")
            return
        self._feed(data, now)
        if now >= self._next_check:
            self._next_check = now + RETRY_SECONDS
            name = self._endpoint()
            if name is not None and name != self._name:
                log.info(
                    "Audio del PC per la cancellazione dell'eco: uscita cambiata in %r, la riapro",
                    name,
                )
                self._release()
                self._try_open(now, name)

    def _try_open(self, now: float, name: str | None = None) -> None:
        if name is None:
            name = self._endpoint()
        if name is None:
            self._next_retry = now + RETRY_SECONDS
            return
        capture = self._open_capture(name, "loopback")
        try:
            capture.start()
        except OSError as exc:
            capture.close()
            self._fail(now, f"non si apre {name!r}: {exc}")
            return
        self._capture, self._name = capture, name
        self._next_check = now + RETRY_SECONDS
        with self._lock:
            self._buffer = np.zeros(0, dtype=np.int16)
            self._base, self._cursor, self._padded = 0, None, 0
            self._last_data = now
            self._open = True
            self.opens += 1
        if self._failing:
            self._failing = False
            log.info("Audio del PC per la cancellazione dell'eco di nuovo su %r", name)
        else:
            log.info("Audio del PC per la cancellazione dell'eco: loopback su %r", name)

    def _feed(self, data: np.ndarray, now: float) -> None:
        """Adds what the loopback gave, preceded by zeros for the dead time: the time since the
        last data that the new data does not cover, once it is longer than the tolerance."""
        with self._lock:
            dead = now - self._last_data - len(data) / self._rate
            if dead > DEAD_TIME_TOLERANCE_SECONDS:
                missing = round(dead * self._rate) - self._padded
                if missing > 0:
                    if not self._padded:
                        self.pauses += 1
                    self._push(np.zeros(min(missing, self._keep), dtype=np.int16))
                    self._padded += missing
            if len(data):
                self._push(data)
                self._last_data = now
                self._padded = 0

    def _push(self, values: np.ndarray) -> None:
        joined = np.concatenate((self._buffer, values))
        self._buffer = joined[-self._keep :]
        self._base += len(joined) - len(self._buffer)

    def _fail(self, now: float, reason: str) -> None:
        self._release()
        self._next_retry = now + RETRY_SECONDS
        if not self._failing:
            self._failing = True
            log.warning(
                "Audio del PC per la cancellazione dell'eco perso (%s): riprovo ogni %.0f s",
                reason,
                RETRY_SECONDS,
            )

    def _release(self) -> None:
        """Close the capture and drop the audio: it is not the next output's."""
        with self._lock:
            self._open = False
            self._buffer = np.zeros(0, dtype=np.int16)
            self._base, self._cursor = 0, None
        capture, self._capture, self._name = self._capture, None, None
        if capture is not None:
            capture.close()

    def _shutdown(self) -> None:
        self._release()

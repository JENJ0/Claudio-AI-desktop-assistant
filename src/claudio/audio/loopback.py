"""Live reference for the echo canceller: what the PC is playing, kept in RAM only.

A thread of its own reads the WASAPI loopback of the output Claudio speaks on. The loopback
sends no packet while nothing plays, so `latest()` adds zeros for the time since the last
data: the reference is always aligned with "now", never old audio.

Thread rules: `latest()` runs in the microphone callback (PortAudio's thread), so it takes a
lock held only for a copy: no COM, no `endpoint()`, no waiting. Opening, reopening, reading
and `endpoint()` all stay in this class's own thread."""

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
        # The buffer keeps keep_s only: zeros beyond that never change what latest() gives.
        self._open_capture = open_capture or partial(wasapi.open_capture, max_gap_s=keep_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._buffer = np.zeros(0, dtype=np.int16)
        self._last_data = 0.0  # clock time of the last data (or of the opening)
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

    def latest(self, samples: int) -> np.ndarray | None:
        """The last `samples` int16 samples, as of now; None while the stream is not open."""
        now = self._clock()
        with self._lock:
            if not self._open:
                return None
            dead = max(0.0, now - self._last_data - DEAD_TIME_TOLERANCE_SECONDS)
            zeros = min(samples, round(dead * self._rate))
            tail = self._buffer[max(0, len(self._buffer) - (samples - zeros)) :]
        out = np.zeros(samples, dtype=np.int16)
        if len(tail) and zeros < samples:
            out[samples - zeros - len(tail) : samples - zeros] = tail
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
        if len(data):
            self._append(data, now)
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
            self._last_data = now
            self._open = True
        if self._failing:
            self._failing = False
            log.info("Audio del PC per la cancellazione dell'eco di nuovo su %r", name)

    def _append(self, data: np.ndarray, now: float) -> None:
        with self._lock:
            self._buffer = np.concatenate((self._buffer, data))[-self._keep :]
            self._last_data = now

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
        capture, self._capture, self._name = self._capture, None, None
        if capture is not None:
            capture.close()

    def _shutdown(self) -> None:
        self._release()

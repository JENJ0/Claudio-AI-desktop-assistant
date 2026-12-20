"""The tape: records the microphone (before the canceller) and the PC's audio, for the final
echo test. It exists only with `claudio --nastro`; the login task never starts it.

`write()` runs on PortAudio's callback thread: it never waits and never does I/O. It hands the
block to a bounded queue; a writer thread puts it on disk. A full queue loses the block and
counts it. While Claudio is off both channels are zeros (it must not record the user then)."""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

log = logging.getLogger(__name__)

JOIN_TIMEOUT_S = 5.0
POLL_S = 0.1  # how often the writer thread looks at the stop flag


class _Intervals:
    """[start, end] pairs, in tape samples, of the blocks where a condition held."""

    def __init__(self) -> None:
        self.closed: list[list[int]] = []
        self._start: int | None = None

    def update(self, active: bool, position: int) -> None:
        if active and self._start is None:
            self._start = position
        elif not active and self._start is not None:
            self.closed.append([self._start, position])
            self._start = None

    def finish(self, position: int) -> list[list[int]]:
        self.update(False, position)
        return self.closed


class TapeRecorder:
    def __init__(
        self,
        folder: Path,
        sample_rate: int,
        speaking: Callable[[], bool],
        off: Callable[[], bool],
        max_s: float = 3600.0,
        clock: Callable[[], float] = time.perf_counter,
        gain_db: Callable[[], float] = lambda: 0.0,
        queue_blocks: int = 50,
    ) -> None:
        self._folder = folder
        self._sample_rate = sample_rate
        self._speaking = speaking
        self._off = off
        self._max_s = max_s
        self._clock = clock
        self._gain_db = gain_db
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=queue_blocks)
        self._lock = threading.Lock()  # short sections, no I/O
        self._stop = threading.Event()
        self._started_clock: float | None = None
        self._gain: float | None = None
        self._position = 0  # samples queued so far: where the next block lands in the WAV
        self._speaking_spans = _Intervals()
        self._off_spans = _Intervals()
        self._reason = ""
        self.dropped = 0
        self._started_at: str | None = None  # wall time of the WAV's first sample
        folder.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._run, name="tape", daemon=True)
        self._thread.start()

    def write(self, mic: np.ndarray, reference: np.ndarray) -> None:
        with self._lock:
            if self._stop.is_set():
                return
            now = self._clock()
            if self._started_clock is None:
                self._started_clock = now
                # The first block is sample 0: the time the logs line up with.
                self._started_at = datetime.now().astimezone().isoformat(timespec="milliseconds")
                self._gain = self._read_gain()
            elif now - self._started_clock >= self._max_s:
                self._finish("max")
                log.info("Nastro: raggiunto il massimo, registrazione chiusa")
                return
            off = self._read_flag(self._off, default=True)  # unsure: do not record
            block = np.zeros((len(mic), 2), dtype=np.int16)
            if not off:
                block[:, 0] = mic
                block[:, 1] = reference[: len(mic)]
            try:
                self._queue.put_nowait(block)
            except queue.Full:
                self.dropped += 1
                return
            speaking = self._read_flag(self._speaking, default=False)
            self._speaking_spans.update(speaking, self._position)
            self._off_spans.update(off, self._position)
            self._position += len(block)

    def close(self) -> None:
        with self._lock:
            self._finish("closed")
        self._thread.join(JOIN_TIMEOUT_S)

    def _finish(self, reason: str) -> None:
        if not self._stop.is_set():
            self._reason = reason
            self._stop.set()

    def _read_gain(self) -> float | None:
        try:
            return float(self._gain_db())
        except Exception:
            log.exception("Nastro: guadagno non letto")
            return None

    @staticmethod
    def _read_flag(read: Callable[[], bool], default: bool) -> bool:
        try:
            return bool(read())
        except Exception:
            return default

    def _run(self) -> None:
        wav = None
        try:
            wav = sf.SoundFile(
                self._folder / "nastro.wav", "w", self._sample_rate, 2, subtype="PCM_16"
            )
        except Exception:
            log.exception("Nastro: file audio non aperto")
        while not (self._stop.is_set() and self._queue.empty()):
            try:
                block = self._queue.get(timeout=POLL_S)
            except queue.Empty:
                continue
            if wav is None:
                continue
            try:
                wav.write(block)
            except Exception:
                log.exception("Nastro: scrittura fallita, il resto va perso")
                wav = None
        if wav is not None:
            wav.close()
        self._write_sidecar()

    def _write_sidecar(self) -> None:
        with self._lock:
            sidecar = {
                "started_at": self._started_at,
                "sample_rate": self._sample_rate,
                "gain_db": self._gain,
                "speaking": self._speaking_spans.finish(self._position),
                "off": self._off_spans.finish(self._position),
                "stopped_because": self._reason,
                "dropped": self.dropped,
            }
        try:
            (self._folder / "nastro.json").write_text(
                json.dumps(sidecar, indent=2), encoding="utf-8"
            )
        except Exception:
            log.exception("Nastro: nastro.json non scritto")

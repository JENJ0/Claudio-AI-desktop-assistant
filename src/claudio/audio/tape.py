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
from typing import Any

import numpy as np
import soundfile as sf

log = logging.getLogger(__name__)

JOIN_TIMEOUT_S = 5.0
POLL_S = 0.1  # how often the writer thread looks at the stop flag
FLUSH_EVERY_BLOCKS = 125  # 10 s at 80 ms: the WAV and nastro.json survive a crash
GAIN_CHANGE_DB = 0.1  # a smaller move of the gain is not written down
GAP_FACTOR = 1.5  # a pause between two blocks this many times the block's length is a gap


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

    def snapshot(self, position: int) -> list[list[int]]:
        """The intervals so far, the open one cut at `position`; nothing changes."""
        open_one = [] if self._start is None else [[self._start, position]]
        return [*self.closed, *open_one]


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
        settings: dict[str, Any] | None = None,
        microphone: Callable[[], str] = lambda: "",
        output: Callable[[], str] = lambda: "",
    ) -> None:
        self._folder = folder
        self._sample_rate = sample_rate
        self._speaking = speaking
        self._off = off
        self._max_s = max_s
        self._clock = clock
        self._gain_db = gain_db
        self._settings = dict(settings or {})  # cancel, raw_microphones, reference_delay_ms
        self._read_microphone = microphone
        self._read_output = output
        self._microphone = ""
        self._output = ""
        self._gain_changes: list[list[float]] = []  # [sample, dB] at every move of the gain
        # [sample, description] at every other microphone: Claudio may move off Windows' one
        # (a muted headset) seconds after the start, with that microphone's own gain.
        self._microphone_changes: list[list[object]] = []
        self._gaps: list[list[float]] = []  # [sample, seconds] of time missing from the WAV
        self._last_write: float | None = None
        self._failed_states: set[str] = set()
        self._written_blocks = 0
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
            self._note_gap(now, len(mic))
            if self._started_clock is None:
                self._started_clock = now
                # The first block is sample 0: the time the logs line up with.
                self._started_at = datetime.now().astimezone().isoformat(timespec="milliseconds")
                self._gain = self._read_gain()
                self._microphone = self._read_text("microfono", self._read_microphone)
                self._output = self._read_text("uscita", self._read_output)
            elif now - self._started_clock >= self._max_s:
                self._finish("max")
                log.info("Nastro: raggiunto il massimo, registrazione chiusa")
                return
            else:
                self._note_gain()
                self._note_microphone()
            off = self._read_flag("spento", self._off, default=True)  # unsure: do not record
            block = np.zeros((len(mic), 2), dtype=np.int16)
            if not off:
                block[:, 0] = mic
                block[:, 1] = reference[: len(mic)]
            try:
                self._queue.put_nowait(block)
            except queue.Full:
                self.dropped += 1
                self._gaps.append([self._position, len(mic) / self._sample_rate])
                return
            speaking = self._read_flag("Claudio parla", self._speaking, default=False)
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

    def _note_gap(self, now: float, block_len: int) -> None:
        """A pause between two blocks much longer than a block (e.g. the stream reopened) is
        time the WAV does not have: written down, so the WAV lines up with the logs."""
        block_s = block_len / self._sample_rate
        if self._last_write is not None and now - self._last_write > GAP_FACTOR * block_s:
            self._gaps.append([self._position, now - self._last_write - block_s])
        self._last_write = now

    def _note_microphone(self) -> None:
        try:
            name = str(self._read_microphone())
        except Exception:
            return  # the first read already told
        last = self._microphone_changes[-1][1] if self._microphone_changes else self._microphone
        if name and name != last:
            self._microphone_changes.append([self._position, name])

    def _note_gain(self) -> None:
        try:
            db = float(self._gain_db())
        except Exception:
            return  # the first read already told
        last = self._gain_changes[-1][1] if self._gain_changes else self._gain
        if last is not None and abs(db - last) >= GAIN_CHANGE_DB:
            self._gain_changes.append([self._position, db])

    def _read_text(self, name: str, read: Callable[[], str]) -> str:
        try:
            return str(read())
        except Exception as error:
            log.warning("Nastro: non leggo «%s» (%s)", name, error)
            return ""

    def _read_gain(self) -> float | None:
        try:
            return float(self._gain_db())
        except Exception:
            log.exception("Nastro: guadagno non letto")
            return None

    def _read_flag(self, name: str, read: Callable[[], bool], default: bool) -> bool:
        try:
            return bool(read())
        except Exception as error:
            if name not in self._failed_states:  # the first failure of each state, then silence
                self._failed_states.add(name)
                log.warning(
                    "Nastro: non leggo lo stato «%s» (%s: %s): uso il valore di riserva (%s)",
                    name,
                    type(error).__name__,
                    error,
                    default,
                )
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
                self._written_blocks += 1
                if self._written_blocks % FLUSH_EVERY_BLOCKS == 0:
                    wav.flush()
                    self._write_sidecar(final=False)
            except Exception:
                log.exception("Nastro: scrittura fallita, il resto va perso")
                wav = None
        if wav is not None:
            wav.close()
        self._write_sidecar()

    def _write_sidecar(self, final: bool = True) -> None:
        """The final one closes the intervals; a partial one (tape still open, a crash would
        leave it) cuts them where the tape is and says `stopped_because: null`."""
        with self._lock:
            spans = (self._speaking_spans, self._off_spans)
            cut = (
                (lambda s: s.finish(self._position))
                if final
                else (lambda s: s.snapshot(self._position))
            )
            sidecar = {
                "started_at": self._started_at,
                "sample_rate": self._sample_rate,
                **self._settings,
                "microphone": self._microphone,
                "microphone_changes": [list(c) for c in self._microphone_changes],
                "output": self._output,
                "gain_db": self._gain,
                "gain_changes": [list(c) for c in self._gain_changes],
                "gaps": [list(g) for g in self._gaps],
                "speaking": cut(spans[0]),
                "off": cut(spans[1]),
                "stopped_because": self._reason if final else None,
                "dropped": self.dropped,
            }
        try:
            (self._folder / "nastro.json").write_text(
                json.dumps(sidecar, indent=2), encoding="utf-8"
            )
        except Exception:
            log.exception("Nastro: nastro.json non scritto")

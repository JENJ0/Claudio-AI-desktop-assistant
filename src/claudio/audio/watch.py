"""With input_device = "auto": the other microphones, kept open only to read their level."""

from __future__ import annotations

import contextlib
import logging
import time
from collections import deque
from collections.abc import Callable

import numpy as np

from claudio.audio.devices import (
    candidate_inputs,
    describe_device,
    device_name,
    microphone_key,
    stream_settings,
)
from claudio.audio.vad import SileroVad, dbfs

log = logging.getLogger(__name__)

KEEP_S = 15.0  # level history kept per microphone
REPORT_AFTER_S = 5.0  # the line telling what the other microphones heard, after every open
# Never watched (the user): held open, a Bluetooth headset's hands-free microphone switches the
# headphones to hands-free, mono and low quality. Chosen in Windows, it is used as usual.
NOT_WATCHED = ("hands-free",)

Level = tuple[float, float]  # (time.monotonic(), dBFS of the frame's loudest 32 ms, raw)


def loudest_dbfs(frame: np.ndarray) -> float:
    """An int16 frame's loudest 32 ms (a VAD window), as Assistant._loud_end reads it: raw,
    before any gain. Its last window may be shorter."""
    audio = frame.astype(np.float32) / 32768.0
    size = SileroVad.window_size
    windows = np.split(audio, range(size, len(audio), size))
    return dbfs(max((float(np.dot(w, w)) / len(w) for w in windows if len(w)), default=0.0))


class MicrophoneWatch:
    """The levels of the microphone in use and of every other one, for KEEP_S.

    No audio is kept, only one number per frame, also while Claudio is off. A microphone with
    no level yet (a cold endpoint, a stream that did not start) is unknown: never mute."""

    def __init__(self, sample_rate: int, block_size: int) -> None:
        self.sample_rate = sample_rate
        self.block_size = block_size
        self._maxlen = round(KEEP_S * sample_rate / block_size)
        # Written on PortAudio's threads: read them through a copy (tuple(levels)).
        self.in_use: deque[Level] = deque(maxlen=self._maxlen)
        self.levels: dict[int, deque[Level]] = {}  # every other microphone, by device index
        self.names: dict[int, str] = {}
        self.in_use_name = ""  # the microphone in use, while its stream is open
        self._opened_at = 0.0
        self._reported = True  # nothing open, nothing to tell

    def record_in_use(self, frame: np.ndarray) -> None:
        """A frame of the microphone in use, before the gain."""
        self.in_use.append((time.monotonic(), loudest_dbfs(frame)))

    def open(self, stack: contextlib.ExitStack, in_use: int | None, description: str) -> None:
        """Opens every other microphone on `stack`, which closes them with the stream in use.

        `in_use` and `description` are that stream's device and describe_device() text. Off
        the candidates (PortAudio's own default, MME, has no index) its microphone is left out
        by name: its WASAPI twin is no other one. One that does not open is left out until the
        next open."""
        import sounddevice as sd

        stack.callback(self._forget)  # runs last: once every stream here is closed
        self.in_use_name = device_name(description)
        self._opened_at, self._reported = time.monotonic(), False
        try:
            candidates = candidate_inputs()
        except (sd.PortAudioError, ValueError) as exc:  # never a fault of the one in use
            log.debug("Altri microfoni non elencati (%s): riprovo alla prossima apertura", exc)
            return
        in_use = in_use if in_use in candidates else None  # None: left out by name
        for index in candidates:
            try:
                other = describe_device(index, "input")
                if self._skipped(index, other, in_use, description):
                    continue
                levels: deque[Level] = deque(maxlen=self._maxlen)
                stack.enter_context(
                    sd.InputStream(
                        samplerate=self.sample_rate,
                        blocksize=self.block_size,
                        channels=1,
                        dtype="int16",
                        device=index,
                        callback=_recorder(levels),
                        extra_settings=stream_settings(index),
                    )
                )
            except (sd.PortAudioError, ValueError) as exc:
                log.debug(
                    "Microfono %d non ascoltato (%s): riprovo alla prossima apertura", index, exc
                )
                continue
            self.levels[index], self.names[index] = levels, device_name(other)

    @staticmethod
    def _skipped(index: int, other: str, in_use: int | None, description: str) -> bool:
        """The microphone in use (by index; by name when it has none), or one never watched."""
        if any(word in device_name(other).lower() for word in NOT_WATCHED):
            return True
        if in_use is not None:
            return index == in_use
        return microphone_key(other) == microphone_key(description)

    def report_once(self) -> None:
        """One line, REPORT_AFTER_S after the open: the loudest level every other one heard."""
        if self._reported or time.monotonic() - self._opened_at < REPORT_AFTER_S:
            return
        self._reported = True
        heard = ", ".join(f"{i} {self.names[i]} {self._loudest(i)}" for i in self.levels)
        log.info("Altri microfoni ascoltati: %s", heard or "nessuno")

    def _loudest(self, index: int) -> str:
        levels = [level for _, level in tuple(self.levels[index])]
        return f"{max(levels):.0f} dBFS" if levels else f"nessun livello in {REPORT_AFTER_S:.0f} s"

    def _forget(self) -> None:
        """The streams are closed: their levels go with them."""
        self.in_use.clear()
        self.levels, self.names, self.in_use_name = {}, {}, ""
        self._reported = True


def _recorder(levels: deque[Level]) -> Callable[[np.ndarray, int, object, object], None]:
    """A watched stream's callback: one level per frame, nothing else."""

    def callback(indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
        levels.append((time.monotonic(), loudest_dbfs(indata[:, 0])))

    return callback

"""Audio output through one persistent stream (no per-sentence open latency)."""

from __future__ import annotations

import contextlib
import logging
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from claudio.audio.devices import (
    WindowsDefaultOutput,
    describe_device,
    match_endpoint,
    pick_output,
    stream_settings,
)

log = logging.getLogger(__name__)

CHUNK_S = 0.1  # audio is queued in slices this long, so that a sentence can be cut short
# A change of the reply's volume fades sample by sample, a full swing (0 to 1) taking this
# long, instead of jumping at a slice edge (heard as the reply stepping down and up). 80 ms
# sounds like a quick fade, not a click, and the duck to 0.3 (56 ms) or 0.15 (68 ms, the webcam
# with the monitor) is over within the first 100 ms slice after it is asked: the reply goes
# down as soon as it did before.
DUCK_RAMP_S = 0.08
# The capture re-scanning the devices restarts PortAudio (sd._terminate(), sd._initialize()):
# a reopen meanwhile finds it not initialized, so it tries again every step for this long.
REOPEN_WAIT_S = 1.0
REOPEN_STEP_S = 0.05
# Started at the login, CLAUDIO may be there before the PC's audio.
START_WAIT_S = 20.0
START_STEP_S = 0.5


def resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Linear resampling; good enough for speech and beeps."""
    if src_rate == dst_rate or len(audio) == 0:
        return audio
    n = round(len(audio) * dst_rate / src_rate)
    x = np.linspace(0, len(audio) - 1, n)
    return np.interp(x, np.arange(len(audio)), audio.astype(np.float32)).astype(audio.dtype)


class AudioPlayer:
    """`device` is the configured spec (name or index), resolved again at every (re)open.

    With no device configured, every sentence and beep goes to the output Windows is using at
    that moment: `windows_default` names it (Core Audio), and the stream moves when it changes."""

    def __init__(
        self,
        sample_rate: int,
        device: str | int = "",
        windows_default: Callable[[], str | None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.sample_rate = sample_rate
        self.device = device
        follow = device == "" or device is None
        self.windows_default = (windows_default or WindowsDefaultOutput()) if follow else None
        self._lock = threading.Lock()
        self._stream: Any = None
        self._index: int | None = None
        self._default_name: str | None = None
        self._output_name = ""  # describe_device() of the last device opened
        # Volume of what is played, read at every slice (lowered while a voice may be
        # interrupting). Only replies sent with `cancel` are sliced, so beeps keep their level.
        self.gain = 1.0
        self._applied_gain = 1.0  # where the last slice of a reply left it: the fade goes on
        # When the last audio written has left the stream (on `clock`), and the delay the
        # device adds after that: how long CLAUDIO's own sound is still coming out.
        self.clock = clock
        self._ends_at = 0.0
        self._latency_s = 0.0

    def start(self) -> None:
        name = self.windows_default() if self.windows_default else None
        self._default_name = name
        self._open(pick_output(self.device, name))

    def start_when_there(
        self,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """`start`, waiting for an output that is not there yet; after START_WAIT_S its error.
        Only before anything else uses PortAudio: looking for new devices restarts it."""
        began, told = clock(), False
        while True:
            try:
                return self.start()
            except Exception as exc:  # PortAudio may fail in its import: no name for that yet
                if clock() - began >= START_WAIT_S:
                    raise
                if not told:
                    log.warning("Uscita audio non ancora pronta (%s): aspetto", exc)
                    told = True
            sleep(START_STEP_S)
            if sd := sys.modules.get("sounddevice"):  # else the next import starts it
                with contextlib.suppress(sd.PortAudioError):
                    sd._terminate()
                with contextlib.suppress(sd.PortAudioError):
                    sd._initialize()

    def _open(self, index: int | None) -> None:
        import sounddevice as sd

        try:
            stream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                device=index,
                latency="low",
                extra_settings=stream_settings(index),
            )
        except sd.PortAudioError as exc:
            if index is None or self.device not in ("", None):
                raise
            # The default under WASAPI refused to open: PortAudio's own default (MME) still works.
            log.warning("Uscita %s non apribile (%s): uso quella di base", index, exc)
            index = None
            stream = sd.OutputStream(
                samplerate=self.sample_rate, channels=1, dtype="int16", device=None, latency="low"
            )
        stream.start()
        self._stream, self._index = stream, index
        self._latency_s = float(getattr(stream, "latency", 0.0) or 0.0)
        self._output_name = describe_device(index, "output")
        log.info("Uscita audio: %s (latenza %.0f ms)", self._output_name, self._latency_s * 1000)

    @property
    def output_name(self) -> str:
        """The device the sound comes out of, as describe_device() names it ("" before the
        first one is opened). Following Windows, it changes only when the stream moves."""
        return self._output_name

    def _follow_default(self) -> None:
        """Move to Windows' default output if it changed since the last sentence."""
        assert self.windows_default is not None
        name = self.windows_default()
        if not name or name == self._default_name:
            return
        self._default_name = name
        index = match_endpoint(name, "output")
        if index is None:  # plugged in after start-up: PortAudio does not know it yet
            log.warning(
                "Uscita predefinita di Windows cambiata in %s, che non c'era all'avvio: "
                "riavvia CLAUDIO per usarla",
                name,
            )
            return
        if index != self._index or self._stream is None:
            log.info("Uscita predefinita di Windows cambiata: %s", name)
            self.close()
            self._open(index)

    def write(
        self,
        audio: np.ndarray,
        sample_rate: int | None = None,
        cancel: threading.Event | None = None,
    ) -> bool:
        """Blocking: returns when the audio has been queued to the device. With `cancel`,
        it is queued in CHUNK_S slices and stops as soon as the event is set ("basta");
        returns False when it was cut short."""
        import sounddevice as sd

        audio = resample(audio, sample_rate or self.sample_rate, self.sample_rate)
        data = np.ascontiguousarray(audio, dtype=np.int16)
        step = max(1, int(self.sample_rate * CHUNK_S)) if cancel is not None else len(data)
        with self._lock:
            if self.windows_default is not None:
                try:
                    self._follow_default()
                except sd.PortAudioError as exc:  # the devices looked up while PortAudio restarts
                    log.warning("Uscita audio non disponibile (%s): riapro il dispositivo", exc)
                    self._reopen()
            if self._stream is None:
                self.start()
            if cancel is not None and self._ends_at <= self.clock():
                # Nothing is playing (a new reply, or a pause between sentences): there is no
                # sound to jump in, so the volume asked applies at once. A reply never starts
                # lowered because the last one ended lowered or halfway through a fade.
                self._applied_gain = self._target_gain()
            for start in range(0, max(len(data), 1), max(step, 1)):
                if cancel is not None and cancel.is_set():
                    return False
                chunk = data[start : start + step]
                if cancel is not None:
                    chunk = self._apply_gain(chunk)
                # It plays after what is already queued, or now if the stream ran dry.
                self._ends_at = max(self._ends_at, self.clock()) + len(chunk) / self.sample_rate
                self._write(chunk)
        return True

    def _target_gain(self) -> float:
        return min(max(self.gain, 0.0), 1.0)  # never above 1: int16 samples cannot overflow

    def _apply_gain(self, chunk: np.ndarray) -> np.ndarray:
        """A slice of a reply at its volume: from the gain the last slice ended on toward
        `gain`, linearly sample by sample, going on in the next slice if not there yet."""
        target = self._target_gain()
        if self._applied_gain != target and len(chunk):
            moves = np.arange(1, len(chunk) + 1) / (DUCK_RAMP_S * self.sample_rate)
            if target < self._applied_gain:
                gains = np.maximum(self._applied_gain - moves, target)
            else:
                gains = np.minimum(self._applied_gain + moves, target)
            self._applied_gain = float(gains[-1])
            return (chunk * gains).astype(np.int16)
        if target == 1.0:
            return chunk  # full volume: the samples as they came, untouched
        return (chunk * target).astype(np.int16)

    def queued_s(self) -> float:
        """Seconds until the audio already written has come out of the speakers: write()
        returns once it is queued, and the device adds its own delay (HDMI, Bluetooth)."""
        return max(self._ends_at + self._latency_s - self.clock(), 0.0)

    def starts_in_s(self) -> float:
        """Seconds until a sound written now is heard: what is queued, then the device."""
        return max(self._ends_at - self.clock(), 0.0) + self._latency_s

    def _write(self, data: np.ndarray) -> None:
        try:
            self._stream.write(data)
        except Exception as exc:  # device unplugged, or PortAudio restarted: reopen and retry
            log.warning("Uscita audio non disponibile (%s): riapro il dispositivo", exc)
            self._reopen()
            self._stream.write(data)

    def _reopen(self) -> None:
        """Close and open again: at once, then every REOPEN_STEP_S while PortAudio restarts,
        for REOPEN_WAIT_S at most; the last failure is raised."""
        import sounddevice as sd

        self.close()
        steps = round(REOPEN_WAIT_S / REOPEN_STEP_S)
        for step in range(steps + 1):
            try:
                self.start()
                return
            except sd.PortAudioError:
                if step == steps:
                    raise
                time.sleep(REOPEN_STEP_S)

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None

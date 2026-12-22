"""Microphone capture: sounddevice callback thread -> asyncio frames."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

import numpy as np

from claudio.audio.devices import (
    AUTO,
    WindowsDefaultInput,
    describe_device,
    device_name,
    has_name,
    match_endpoint,
    microphone_key,
    pick_device,
    raw_applied,
    stream_settings,
)
from claudio.audio.echo_cancel import EchoCanceller
from claudio.audio.level import soft_limit
from claudio.audio.switching import MicrophoneChooser, Switch
from claudio.audio.watch import MicrophoneWatch

log = logging.getLogger(__name__)

RETRY_S = 1.0
FOLLOW_S = 2.0  # how often the microphone to use is checked ("" or "auto")
STILL_MISSING_EVERY = 30  # retries between two "still missing" warnings (~30 s)
RESCAN_FAILURES_MAX = 30  # re-scans failed in a row (~30 s): only a new process can cure PortAudio


def apply_gain(frame: np.ndarray, gain: float) -> np.ndarray:
    """int16 frame times a linear gain; the peaks it pushes over -3 dBFS bend smoothly
    towards full scale (level.soft_limit) instead of clipping. No gain: the frame as it is."""
    if gain == 1.0:
        return frame.astype(np.int16, copy=True)
    boosted = soft_limit(frame.astype(np.float32) * np.float32(gain / 32768.0))
    return np.round(boosted * 32767.0).astype(np.int16)


class AudioCapture:
    """Yields 16 kHz mono int16 frames; reopens the device if it disappears.

    `device` is the configured spec (name or index): it is resolved again at every reopen,
    because indexes change when a USB/Bluetooth device reconnects."""

    def __init__(
        self,
        sample_rate: int,
        block_size: int,
        device: str | int = "",
        queue_size: int = 64,
        gain_db: float = 0.0,
        windows_default: Callable[[], str | None] | None = None,
        windows_output: Callable[[], str | None] = lambda: None,
        raw_names: Sequence[str] = (),
        canceller: EchoCanceller | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.device = device
        self.queue_size = queue_size
        self.raw_names = raw_names  # microphones opened in RAW mode (decided at every open)
        # Takes the PC's audio out of every frame, before the gain; None: frames pass untouched.
        self.canceller = canceller
        self._last_microphone: str | None = None  # the key of the microphone opened before
        self.microphone = ""  # the description of the microphone opened last; "" before the first
        # Microphones whose RAW open PortAudio refused while a plain open worked: no RAW for them
        # for the rest of the run. Suspect: RAW failed, the plain open that tells is next.
        self._raw_refused: set[str] = set()
        self._raw_suspect: set[str] = set()
        self.gain = 1.0
        self.set_gain_db(gain_db)
        self.overflows = 0
        # Told the name of every microphone the stream opens on (AutoGain.use: each one has
        # its own gain). None: nobody needs it.
        self.on_device: Callable[[str], None] | None = None
        # Told the same, by the whole name (not cut like on_device's): EffectsGuard.check
        # finds the microphone's Windows endpoint by it. None: nobody needs it.
        self.on_device_name: Callable[[str], None] | None = None
        # With no device configured, or "auto": the microphone `windows_default` names (Windows'
        # own, or the one of the output in use: MicrophoneForOutput), followed while running
        # (checked every FOLLOW_S; a change reopens the stream on the new one).
        follows_windows = device in ("", AUTO)
        self.windows_default = (
            (windows_default or WindowsDefaultInput()) if follows_windows else None
        )
        self.windows_output = windows_output  # it may come late, with its microphone listed
        # "auto" only: the other microphones stay open for their level, all the time, and
        # decide when to leave the one in use (R1) and go back to Windows' one (R3).
        self.watch = MicrophoneWatch(sample_rate, block_size) if device == AUTO else None
        self.chooser = MicrophoneChooser(self.watch) if self.watch is not None else None
        # Whether Claudio is free for such a switch, or for the re-scan a change of Windows'
        # microphone may need: run_assistant ties it to the idle state.
        self.may_switch: Callable[[], bool] = lambda: True
        # Whether a re-scan may run now (after a microphone error; with may_switch, after Windows'
        # change): run_assistant ties it to Claudio not speaking (listening never ends with no
        # microphone: idle would never come).
        self.may_rescan: Callable[[], bool] = lambda: True
        # Told the whole name of the microphone such a switch opened, or Windows' one opened
        # after R1's failed (never Windows' own change): the notice. None: nobody needs it.
        self.on_switch: Callable[[str], None] | None = None
        self._rescan_failures = 0  # _initialize failed this many times in a row

    def _windows_default(self) -> str | None:
        return self.windows_default() if self.windows_default is not None else None

    def set_gain_db(self, gain_db: float) -> None:
        """Takes effect from the next frame (the callback reads it every time)."""
        self.gain = 10 ** (gain_db / 20)

    def _frame_callback(
        self, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue[np.ndarray]
    ) -> Callable[[np.ndarray, int, object, object], None]:
        """The stream's callback: runs on PortAudio's thread, the frames reach `queue` on `loop`."""

        def put(frame: np.ndarray) -> None:
            if queue.full():  # consumer is late: drop the oldest frame, never block
                queue.get_nowait()
                self.overflows += 1
            queue.put_nowait(frame)

        def callback(indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
            if status:
                log.debug("Stato audio in ingresso: %s", status)
            frame = indata[:, 0]
            if self.watch is not None:
                self.watch.record_in_use(frame)  # the microphone itself, before the cancellation
            if self.canceller is not None:
                frame = self.canceller.process(frame)  # never raises: a fault passes the block
            frame = apply_gain(frame, self.gain)
            loop.call_soon_threadsafe(put, frame)

        return callback

    def _pick_index(self, opened_on: str | None, portaudio_default: bool) -> int | None:
        """The device to open; None is PortAudio's own default."""
        if portaudio_default:
            return None
        spec = "" if self.device == AUTO else self.device  # "auto" starts from Windows' one
        return pick_device(spec, "input", opened_on)

    def _announce(self, index: int | None) -> str:
        """Tells who needs it which microphone opened; returns its describe_device() text."""
        description = describe_device(index, "input")
        self.microphone = description
        if self.on_device is not None:
            self.on_device(microphone_key(description))  # may change the gain
        if self.on_device_name is not None:
            self.on_device_name(device_name(description))
        log.info(
            "Microfono: %s%s",
            description,
            f", guadagno +{20 * np.log10(self.gain):.0f} dB" if self.gain > 1 else "",
        )
        return description

    def _reset_canceller_on_change(self, description: str) -> None:
        """A different microphone than the one opened before: AEC3 starts from zero."""
        key = microphone_key(description)
        if self.canceller is not None and self._last_microphone not in (None, key):
            self.canceller.reset()
        self._last_microphone = key

    def _opened(self, told: str | None) -> None:
        """After every open: a switch waiting named the old streams; `told`, the microphone a
        move of Claudio's own opened, is told."""
        if self.chooser is not None:
            self.chooser.forget()
        if told is not None and self.on_switch is not None:
            self.on_switch(told)

    def _switch(self, windows: int | None) -> Switch | None:
        """R1 or R3 on this frame, once Claudio is free (logged); None: stay on this one."""
        if self.chooser is None:
            return None
        switch = self.chooser.choose(windows, self.may_switch())
        if switch is not None:
            log.info("%s", switch.reason)
        return switch

    def _listed(self, name: str) -> bool:
        """Whether PortAudio already knows Windows' microphone `name`, and the output in use:
        then no re-scan is needed. A monitor switched on after CLAUDIO brings a webcam that was
        always there, and without a re-scan the replies would stay in the headset."""
        output = self.windows_output()
        return match_endpoint(name, "input") is not None and (
            not output or match_endpoint(output, "output") is not None
        )

    def _windows_changed(self, now: str, told: bool) -> tuple[bool, bool]:
        """Windows' microphone is now `now`: (reopen, rescan). A listed one opens at once; one
        not listed yet (just plugged) needs a re-scan, and that waits for Claudio to be free and
        silent: it closes PortAudio under the player too (19/11 15:52, a reply lost; idle comes
        back while the cancel beep is still written). `told`: logged."""
        rescan = not self._listed(now)
        reopen = not rescan or (self.may_switch() and self.may_rescan())
        if not told:
            log.info("Microfono da usare cambiato: %s", now)
            if not reopen:
                log.info("Nuova scansione dei dispositivi rimandata: Claudio è occupato")
        return reopen, rescan

    async def frames(self) -> AsyncIterator[np.ndarray]:
        import sounddevice as sd

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=self.queue_size)
        callback = self._frame_callback(loop, queue)
        portaudio_default = False  # the WASAPI default failed once: use PortAudio's (MME)
        stale = False  # Windows' change reopened with no re-scan: its index may be an old one
        lost_at: float | None = None  # when the microphone went missing
        retries = 0
        chosen: int | None = None  # the microphone R1 moved to; None: Windows' one
        switch: Switch | None = None  # R1 or R3 found it: told once the new stream is open
        away = False  # the stream open is one R1 chose: an error back to Windows' one is told too
        while True:
            index: int | None = None
            raw_trying: str | None = None  # the microphone being opened in RAW, until it opens
            key: str | None = None
            opened_on = self._windows_default()
            try:
                index = self._pick_index(opened_on, portaudio_default) if chosen is None else chosen
                # Away from Windows' microphone: R3 listens to it to go back.
                windows = None if chosen is None else self._pick_index(opened_on, False)
                description = describe_device(index, "input")
                key = microphone_key(description)
                skip_raw = key in self._raw_refused or key in self._raw_suspect
                raw = has_name(description, self.raw_names) and not skip_raw
                extra = stream_settings(index, raw=raw)
                if raw and extra is not None:
                    raw_trying = key
                # Before the stream opens: no block may reach the old AEC3 after the change.
                self._reset_canceller_on_change(description)
                # The watched microphones close with this block: before any re-scan or reopen.
                with (
                    contextlib.ExitStack() as watched,
                    sd.InputStream(
                        samplerate=self.sample_rate,
                        blocksize=self.block_size,
                        channels=1,
                        dtype="int16",
                        device=index,
                        callback=callback,
                        extra_settings=extra,
                    ),
                ):
                    raw_trying = None
                    if key in self._raw_suspect:  # plain works right after RAW failed: RAW it is
                        self._raw_suspect.discard(key)
                        self._raw_refused.add(key)
                        log.warning("Il microfono si apre solo senza il modo RAW: resta così")
                    description = self._announce(index)
                    if raw_applied(extra):  # RAW exists only under WASAPI, with the field
                        log.info("Microfono in modo RAW, senza gli effetti di Windows")
                    if self.watch is not None:
                        self.watch.open(watched, index, description)
                    back = device_name(description) if away and chosen is None else None
                    self._opened(switch.name if switch is not None else back)
                    switch, away = None, chosen is not None
                    checked = time.monotonic()
                    told: str | None = None  # Windows' change already logged, still waiting
                    rescan = False
                    while True:
                        # No frame for 2 s means the device stopped delivering audio.
                        frame = await asyncio.wait_for(queue.get(), timeout=2.0)
                        if self.watch is not None:
                            self.watch.report_once()
                        if time.monotonic() - checked >= FOLLOW_S:
                            checked = time.monotonic()
                            now = self._windows_default()
                            if now and now != opened_on:
                                reopen, rescan = self._windows_changed(now, now == told)
                                if reopen:
                                    break  # the stream reopens on the new one
                                told = now  # on this stream until Claudio is free
                        switch = self._switch(windows)
                        if switch is not None:
                            break  # the stream reopens on the one chosen
                        if lost_at is not None:  # back only once audio flows again
                            log.info(
                                "Microfono di nuovo disponibile dopo %.0f s",
                                time.monotonic() - lost_at,
                            )
                            lost_at, retries = None, 0
                        yield frame
                # A re-scan can cost the player a sentence: never for a switch (R1, R3), and for
                # Windows' change only to one not listed yet, with Claudio free.
                if switch is not None:
                    chosen = switch.index
                    continue
                chosen, away = None, False  # Windows' choice is the new preference (case 3)
                portaudio_default = False
                stale = not rescan
                if rescan:
                    sd._terminate()
                    sd._initialize()
            except (sd.PortAudioError, TimeoutError, ValueError) as exc:
                if raw_trying is not None and isinstance(exc, sd.PortAudioError):
                    self._raw_suspect.add(raw_trying)  # never deaf for the RAW: next time without
                    log.warning("Il microfono non si apre in modo RAW (%s): lo riapro senza", exc)
                elif key is not None and key in self._raw_suspect:
                    self._raw_suspect.discard(key)  # fails without RAW too: missing, not the RAW
                lost_at = _warn_missing(exc, lost_at, retries)
                retries += 1
                if (
                    self.windows_default is not None
                    and index is not None
                    and chosen is None  # Windows' WASAPI microphone failed, not one R1 chose
                    and not stale  # an old index needs a re-scan, not MME's extra latency
                    and isinstance(exc, sd.PortAudioError)
                    and raw_trying is None  # a refused RAW retries the same one without RAW
                ):
                    portaudio_default = True
                chosen = switch = None  # after an error, Windows' one: the indexes may change
                await asyncio.sleep(RETRY_S)
                if self.may_rescan():
                    # Re-scan devices so a re-plugged USB microphone is found again.
                    self._rescan(sd)
                    stale = False
                elif retries == 1:  # speaking: tried again on the same list; told once per loss
                    log.info("Nuova scansione dei dispositivi rimandata: Claudio sta parlando")

    def _rescan(self, sd: Any) -> None:
        """Read the device list again. A failing re-scan is one more try lost (the open that
        follows fails and warns); after RESCAN_FAILURES_MAX in a row its error ends the capture
        and the supervisor starts a clean process. Only _initialize counts, and it runs even
        when _terminate fails: after a failed _initialize PortAudio is not started, every
        _terminate raises, and only _initialize brings the microphone back."""
        try:
            sd._terminate()
        except sd.PortAudioError:
            log.debug("Nuova scansione dei dispositivi non riuscita", exc_info=True)
        try:
            sd._initialize()
        except sd.PortAudioError as exc:
            log.debug("Nuova scansione dei dispositivi non riuscita", exc_info=True)
            self._rescan_failures += 1
            if self._rescan_failures >= RESCAN_FAILURES_MAX:
                log.warning(
                    "Audio bloccato: %d nuove scansioni fallite di seguito (%s), mi riavvio",
                    self._rescan_failures,
                    exc,
                )
                raise
        else:
            self._rescan_failures = 0


def _warn_missing(exc: Exception, lost_at: float | None, retries: int) -> float:
    """Unplugged, it fails every second: warn once, then every ~30 s, not 3600 lines/h. Returns
    when the microphone went missing."""
    if lost_at is None:
        lost_at = time.monotonic()
        log.warning("Microfono non disponibile (%s): riprovo tra 1 s", exc)
    elif retries % STILL_MISSING_EVERY == 0:
        log.warning(
            "Microfono ancora non disponibile da %.0f s (%s): ricollegalo",
            time.monotonic() - lost_at,
            exc,
        )
    return lost_at

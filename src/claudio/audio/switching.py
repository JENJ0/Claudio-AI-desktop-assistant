"""With input_device = "auto": when the capture leaves the microphone in use, and when it goes
back to Windows' one (the user, 16/11: Windows' order, while its microphone is alive)."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from claudio.audio.devices import DEAD_DBFS
from claudio.audio.watch import MicrophoneWatch

SWITCH_DEAD_S = 2.0  # R1: the one in use mute this long (the user: 2-3 s); R3 looks as far back
VOICE_DBFS = -34.0  # the user's voice on the C270, 5th percentile (T0); the TV reached -36
VOICE_FRAMES = 3  # 240 ms of 80 ms frames over VOICE_DBFS: someone speaking, not a knock
# shortcut: a copy of [vad] long_end_silence_ms (800), not read from it: change both together,
# or pass the setting in when it is tuned again.
VOICE_OVER_S = 0.8  # the phrase is over: long_end_silence_ms in claudio.toml (the user, T3 review)


@dataclass(frozen=True)
class Switch:
    index: int | None  # the microphone to open; None: Windows' one (R3)
    name: str  # its whole name, for the notice
    reason: str  # the log line


class MicrophoneChooser:
    """Decides at every frame whether the capture moves to another microphone.

    R1: the one in use under DEAD_DBFS for all of the last SWITCH_DEAD_S while another heard a
    voice (VOICE_FRAMES over VOICE_DBFS) in that time: the loudest voice is chosen. R3: away from
    Windows' microphone, back to it once it hears a voice, made only VOICE_OVER_S after the
    voice is over there and on the one in use: reopening mid-phrase loses it. A microphone with
    no level in that time is unknown: never chosen, never mute. A switch found while Claudio is
    busy waits until he is free; R1's only while the one in use stays mute."""

    def __init__(self, watch: MicrophoneWatch, clock: Callable[[], float] = time.monotonic) -> None:
        self.watch = watch
        self.clock = clock  # the watch's levels are stamped with time.monotonic()
        self._waiting: Switch | None = None

    def choose(self, windows: int | None, free: bool) -> Switch | None:
        """The switch to make now, if any. `windows`: Windows' microphone while Claudio is on
        another one, None while he is on it."""
        now = self.clock()
        since = now - SWITCH_DEAD_S
        found = self._back(windows, since) or self._away(since)
        if found is not None:
            self._waiting = found
        elif self._spoke_again(since):
            self._waiting = None
        if not free or not self._phrase_over(windows, now - VOICE_OVER_S):
            return None
        switch, self._waiting = self._waiting, None
        return switch

    def forget(self) -> None:
        """The streams reopened: a switch waiting named microphones of the old ones."""
        self._waiting = None

    def _spoke_again(self, since: float) -> bool:
        """R1's switch waits, and the one in use is no longer mute: it is not wanted any more."""
        waiting = self._waiting
        return waiting is not None and waiting.index is not None and not self._mute(since)

    def _phrase_over(self, windows: int | None, after: float) -> bool:
        """R3 waits until neither Windows' microphone nor the one in use heard a voice after
        `after`. Not the others: a noisy room there would put it off for ever."""
        if self._waiting is None or self._waiting.index is not None or windows is None:
            return True
        heard = tuple(self.watch.in_use) + tuple(self.watch.levels.get(windows, ()))
        return all(level <= VOICE_DBFS for at, level in heard if at > after)

    def _back(self, windows: int | None, since: float) -> Switch | None:
        """R3: Windows' microphone heard a voice."""
        if windows is None or windows not in self.watch.levels:
            return None
        if self._voice(windows, since) is None:
            return None
        name = self.watch.names[windows]
        return Switch(None, name, f"Torno al microfono di Windows {name}: di nuovo vivo")

    def _away(self, since: float) -> Switch | None:
        """R1: the one in use is mute and another heard a voice: the loudest."""
        if not self._mute(since):
            return None
        voices = {i: v for i in self.watch.levels if (v := self._voice(i, since)) is not None}
        if not voices:
            return None
        index = max(voices, key=lambda i: voices[i])
        name, left = self.watch.names[index], self.watch.in_use_name
        reason = f"Passo al microfono {name}: {left} muto (voce {voices[index]:.0f} dBFS)"
        return Switch(index, name, reason)

    def _mute(self, since: float) -> bool:
        """The one in use has levels for all the time after `since`, each under DEAD_DBFS."""
        levels = tuple(self.watch.in_use)  # a copy: PortAudio's thread appends to it
        recent = [level for at, level in levels if at > since]
        return bool(recent) and levels[0][0] <= since and max(recent) < DEAD_DBFS

    def _voice(self, index: int, since: float) -> float | None:
        """The loudest level `index` heard after `since`, if VOICE_FRAMES were over VOICE_DBFS."""
        levels = tuple(self.watch.levels[index])
        voice = [level for at, level in levels if at > since and level > VOICE_DBFS]
        return max(voice) if len(voice) >= VOICE_FRAMES else None

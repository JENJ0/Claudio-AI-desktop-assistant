"""What is to be drawn, from what Claudio says and what the screen shows. No windows here."""

from __future__ import annotations

from typing import NamedTuple

from claudio.presence.desktop import View
from claudio.presence.messages import SIZES, Message, Say, Size, StateIs, Word
from claudio.presence.mood import Mood

QUIET = ("rest", "off")  # no bar, and slow: the screen is an OLED
WORDS = {
    "boot": "Mi sto avviando…",
    "listen": "Ti ascolto",
    "think": "Ci penso…",
    "ask": "Confermi?",
}


class Draw(NamedTuple):
    brain: bool
    bar: bool
    fps: int


class Stage:
    def __init__(self, size: str, fps_rest: int, fps_active: int) -> None:
        self.mood = Mood()
        self.state, self.size, self.text = "off", size, ""
        self.word: Word | None = None  # the one being heard, in place of the text
        self.view = View(False, 0)
        self.fps_rest, self.fps_active = fps_rest, fps_active
        self._called_over = 0  # the full-screen window over which the bar was asked for
        self._session_s, self._session_end = 0.0, 0.0

    def take(self, message: Message, now: float) -> None:
        match message:
            case StateIs(state, text, left_s):
                self.mood.set(state, now)
                self.state = state
                self._session_s, self._session_end = left_s, now + left_s
                words = text or WORDS.get(state)
                if words and state not in QUIET:  # at rest the old ones stay while the bar fades
                    self.text, self.word = " ".join(words.split()), None
            case Say(text, in_s):
                self.mood.say(text, in_s, now)
            case Word():
                if self.state in ("speak", *QUIET):  # or it is late: he is already listening
                    self.word = message
            case Size(size, step, again):
                if step:
                    place = SIZES.index(self.size) + step
                    size = SIZES[max(0, min(len(SIZES) - 1, place))]
                self.size = size
                if not again:
                    self._called_over = self.view.fullscreen

    def see(self, view: View) -> None:
        self.view = view
        if view.fullscreen != self._called_over:
            self._called_over = 0

    def plan(self) -> Draw:
        quiet, big = self.state in QUIET, self.size == "big"  # big, somebody is reading
        free = self.view.fullscreen == self._called_over  # both 0: nothing is full screen
        return Draw(
            brain=self.view.visible,
            bar=free and (big or not quiet) and self.size != "hidden",
            fps=self.fps_rest if quiet else self.fps_active,
        )

    def left(self, now: float) -> float:
        """The part of the listening session still to go, 0-1; 0 when nobody said how long."""
        return max(0.0, (self._session_end - now) / self._session_s) if self._session_s else 0.0

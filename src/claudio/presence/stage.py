"""What is to be drawn, from what Claudio says and what the screen shows. No windows here."""

from __future__ import annotations

from typing import NamedTuple

from claudio.presence.desktop import View
from claudio.presence.messages import SIZES, Message, Say, Size, StateIs, Word
from claudio.presence.mood import Mood

QUIET = ("rest", "off")  # slow, and with a small bar or none: the screen is an OLED
HELD_S = 60.0  # how long the normal bar stays at rest, when it is asked for with the keys
NOTHING_SAID = "Di' «Claudio»"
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
        self.state, self.size, self.text = "off", size, NOTHING_SAID
        self.since = 0.0  # when the state began
        self._last = NOTHING_SAID  # the last sentence, whoever said it
        self._held_until = 0.0
        self.word: Word | None = None  # the one being heard, in place of the text
        self.view = View(False, 0)
        self.fps_rest, self.fps_active = fps_rest, fps_active
        self._called_over = 0  # the full-screen window over which the bar was asked for
        self._session_s, self._session_end = 0.0, 0.0

    def take(self, message: Message, now: float) -> None:
        match message:
            case StateIs(state, text, left_s):
                self.mood.set(state, now)
                if state != self.state:
                    self.state, self.since = state, now
                self._session_s, self._session_end = left_s, now + left_s
                if text:
                    self._last = " ".join(text.split())
                if self.quiet:
                    self.text, self.word = self._last, None
                else:
                    self._held_until = 0.0
                    if words := self._last if text else WORDS.get(state):
                        self.text, self.word = words, None
            case Say(text, in_s):
                self.mood.say(text, in_s, now)
            case Word():
                self._last = " ".join(message.text.split())
                if self.state == "speak":  # else it is late: he is already listening, or at rest
                    self.word = message
                elif self.quiet:
                    self.text = self._last
            case Size(size, step, again):
                if step:
                    size = self._step(step, now)
                self.size = size
                if not again:
                    self._called_over = self.view.fullscreen

    def see(self, view: View) -> None:
        self.view = view
        if view.fullscreen != self._called_over:
            self._called_over = 0

    @property
    def quiet(self) -> bool:
        return self.state in QUIET

    def shown(self, now: float) -> str:
        """The size in sight: at rest the bar is small, unless somebody has just asked for more."""
        resting = self.state == "rest" and self.size == "normal" and now >= self._held_until
        return "small" if resting else self.size

    def _step(self, step: int, now: float) -> str:
        """The size one step from the one in sight."""
        place = SIZES.index(self.shown(now)) + step
        size = SIZES[max(0, min(len(SIZES) - 1, place))]
        self._held_until = now + HELD_S if size == "normal" else 0.0
        if size == "small" and self.state == "rest":
            return self.size  # only put away: when he hears his name it is as it was
        return size

    def plan(self, now: float) -> Draw:
        big, game = self.size == "big", self.view.fullscreen  # big, somebody is reading
        free = game == self._called_over  # both 0: nothing is full screen
        at_rest = self.state == "rest" and not game  # small and dark, never over a game
        return Draw(
            brain=self.view.visible,
            bar=free and (big or at_rest or not self.quiet) and self.size != "hidden",
            fps=self.fps_rest if self.quiet else self.fps_active,
        )

    def left(self, now: float) -> float:
        """The part of the listening session still to go, 0-1; 0 when nobody said how long."""
        return max(0.0, (self._session_end - now) / self._session_s) if self._session_s else 0.0

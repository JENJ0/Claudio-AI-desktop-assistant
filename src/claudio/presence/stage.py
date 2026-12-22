"""What is to be drawn, from what Claudio says and what the screen shows. No windows here."""

from __future__ import annotations

from typing import NamedTuple

from claudio.presence.desktop import View
from claudio.presence.messages import SIZES, Message, Say, Size, StateIs, Word
from claudio.presence.mood import Mood

QUIET = ("rest", "off")  # slow, and with a small bar or none: the screen is an OLED
HELD_S = 60.0  # how long the normal bar stays at rest, when it is asked for with the keys
ONES_TO_CHOOSE = ("small", "normal")  # the others are a bar put away, and a conversation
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
        self._chosen = size if size in ONES_TO_CHOOSE else "normal"  # when he is awake
        self.word: Word | None = None  # the one being heard, in place of the text
        self.view = View(False, 0)
        self.fps_rest, self.fps_active = fps_rest, fps_active
        self._called_over = 0  # the full-screen window over which the bar was asked for
        self._session_s, self._session_end = 0.0, 0.0

    def take(self, message: Message, now: float) -> None:
        match message:
            case StateIs(state, text, left_s, asked):
                self.mood.set(state, now)
                changed = state != self.state
                if changed:
                    self.state, self.since = state, now
                if left_s is not None:
                    self._session_s, self._session_end = left_s, now + left_s
                if text:
                    self._last = " ".join(text.split())
                if self.quiet:
                    self.text, self.word = self._last, None
                else:
                    self._held_until = 0.0
                    # The same state, told again: what is written stays, his phrase too.
                    usual = WORDS.get(state) if changed else None
                    if words := self._last if text else asked or usual:
                        self.text, self.word = words, None
            case Say(text, in_s):
                self.mood.say(text, in_s, now)
            case Word():
                self._last = " ".join(message.text.split())
                if self.state == "speak":  # else it is late: he is already listening, or at rest
                    self.word = message
                elif self.quiet:
                    self.text = self._last
            case Size():
                self._resize(message, now)

    def see(self, view: View) -> None:
        self.view = view
        if view.fullscreen != self._called_over:
            self._called_over = 0

    @property
    def quiet(self) -> bool:
        return self.state in QUIET

    def shown(self, now: float) -> str:
        """The size in sight."""
        return self.usual(now) if self.size in ONES_TO_CHOOSE else self.size

    def usual(self, now: float) -> str:
        """The bar without a conversation: at rest it is small, unless somebody has just asked for
        more."""
        if self.state != "rest":
            return self._chosen
        return "normal" if now < self._held_until else "small"

    @property
    def usual_there(self) -> bool:
        """The bar without a conversation would be in sight: at rest small and dark, but never over
        a game; off, never."""
        return not self.quiet or (self.state == "rest" and not self.view.fullscreen)

    def _resize(self, asked: Size, now: float) -> None:
        size = asked.size
        if asked.step:  # from the one in sight
            place = SIZES.index(self.shown(now)) + asked.step
            size = SIZES[max(0, min(len(SIZES) - 1, place))]
        self._held_until = now + HELD_S if size == "normal" and not asked.again else 0.0
        if size in ONES_TO_CHOOSE:
            # The keys at rest only give a look, and a conversation that closes gives back what
            # was under it: when he hears his name the bar is the one chosen.
            chooses = not self.quiet if asked.step else not (asked.again and self.size == "big")
            if chooses:
                self._chosen = size
            size = self._chosen
        self.size = size
        if not asked.again:
            self._called_over = self.view.fullscreen

    def plan(self, now: float) -> Draw:
        free = self.view.fullscreen == self._called_over  # both 0: nothing is full screen
        there = self.size == "big" or self.usual_there  # big, somebody is reading
        return Draw(
            brain=self.view.visible,
            bar=free and there and self.size != "hidden",
            fps=self.fps_rest if self.quiet else self.fps_active,
        )

    def left(self, now: float) -> float:
        """The part of the listening session still to go, 0-1, while he listens, also for a yes;
        0 when nobody said how long."""
        if self.state not in ("listen", "ask") or not self._session_s:
            return 0.0
        return max(0.0, (self._session_end - now) / self._session_s)

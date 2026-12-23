"""When each word of a sentence is heard, in seconds from the start of its audio."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from claudio.tts.written import say_words

Hear = Callable[[Sequence[str], Sequence[float]], None]  # characters, and when each one starts

AHEAD = 3  # words of the next sentence shown before their time
# The guess, measured on the online voice (22/12): seconds a letter, and the pause after a sign.
LETTER_S, SHORTEST_S = 0.075, 0.13
PAUSES = {".": 0.5, "!": 0.5, "?": 0.5, "…": 0.5, ":": 0.4, ";": 0.4, ",": 0.22}


class WordTimes:
    """The voice's thread writes the real times (`hear`), the event loop reads them: a list that
    only grows needs no lock. A word whose time is not known yet is guessed. `words` are the
    written ones; the voice gets `spoken`, where one of them may be said in many."""

    def __init__(self, text: str) -> None:
        self.text, self.words = text, text.split()
        said = say_words(self.words)
        self.spoken = text if said == self.words else " ".join(said)
        self._said = self.spoken.split()
        self._first = [0]  # where each written word begins among the said ones
        for words in said:
            self._first.append(self._first[-1] + len(words.split()))
        self.after: WordTimes | None = None  # the next sentence, once it is being made
        self.quiet_s = 0.0  # before the first word, for a voice that gives no times
        self.ended = False  # no more of its audio will be given to the loudspeaker
        self._given_s = self._begins_at = 0.0  # how much was, and when it is heard from
        self._starts: list[float] = []
        self._in_word = False
        self._total_s = 0.0  # 0: not all made yet

    def hear(self, characters: Sequence[str], starts: Sequence[float]) -> None:
        """Some more characters of `spoken`, spaces included, and when each one starts."""
        for character, start in zip(characters, starts, strict=False):
            if not character.isspace() and not self._in_word:
                self._starts.append(float(start))
            self._in_word = not character.isspace()

    def lasts(self, seconds: float) -> None:
        """How long the whole audio is: with no real times, the guess is stretched to it."""
        self._total_s = seconds

    def plays(self, heard_at: float, seconds: float) -> None:
        """The next piece of its audio goes to the loudspeaker, which says when it is heard: later
        than expected if it had run dry."""
        self._begins_at = heard_at - self._given_s
        self._given_s += seconds

    def heard_at(self, index: int) -> float:
        """Infinite while the audio with that word has not been given to the loudspeaker."""
        start = self.start_of(index)
        return self._begins_at + start if start < self._given_s else math.inf

    @property
    def ahead(self) -> str:
        return " ".join(self.after.words[:AHEAD]) if self.after else ""

    def start_of(self, index: int) -> float:
        """When a written word is said: when the first of its words is."""
        index = self._first[index]
        known = len(self._starts)
        if index < known:
            return self._starts[index]
        if known:  # not stretched: if the audio was cut short, the rest is never heard
            return self._starts[-1] + self._guess(known - 1, index)
        whole, left = self._guess(0, len(self._said)), self._total_s - self.quiet_s
        stretch = left / whole if left > 0 and whole else 1.0
        return self.quiet_s + self._guess(0, index) * stretch

    def _guess(self, first: int, end: int) -> float:
        """From the start of a said word to that of another; the last word has no pause after it."""
        said = self._said[first:end]
        pauses = sum(
            PAUSES.get(word[-1], 0.0) for word in self._said[first : min(end, len(self._said) - 1)]
        )
        return sum(max(SHORTEST_S, len(word) * LETTER_S) for word in said) + pauses

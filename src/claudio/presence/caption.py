"""The words he is saying, in the bar. As many as there is room for stand still together: the one
being heard is lit, those before it are white, the next three come up. Then the others."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

from claudio.presence.messages import Word

NEXT = (0.49, 0.36, 0.23)  # how much the next words show
FADE_S = 0.16


class Seen(NamedTuple):
    word: str
    x: float  # from the first one in sight
    alpha: float
    lit: float  # 0 white, 1 in the colour of the bar


class Caption:
    """`measure` tells how wide some words are, all together."""

    def __init__(self, measure: Callable[[str], float]) -> None:
        self._measure = measure
        self._heard: Word | None = None
        self._sentence: list[str] = []
        self._words: list[str] = []  # of the sentence, a few before it and a few after
        self._start = 0  # of the sentence, among them
        self._places: list[tuple[float, float]] = []  # left and right of each one
        self._shown: list[tuple[float, float]] = []  # alpha and light of each one, now
        self._first = 0  # in sight

    def show(self, word: Word, room: float, passed: float) -> list[Seen]:
        """`passed`: seconds from the last picture."""
        if word != self._heard:
            self._take(word)
        heard = self._start + word.at
        self._first = 0
        for i in range(1, heard + 1):
            if not self._fits(i, room):
                self._first = i
        step, seen = passed / FADE_S, []
        for i in range(self._first, len(self._words)):
            if i > self._first and not self._fits(i, room):
                break
            alpha, lit = self._shown[i]
            ahead = i - heard
            goal = 1.0 if ahead <= 0 else NEXT[ahead - 1] if ahead <= len(NEXT) else 0.0
            alpha, lit = _nearer(alpha, goal, step), _nearer(lit, float(ahead == 0), step)
            self._shown[i] = alpha, lit
            if alpha:
                x = self._places[i][0] - self._places[self._first][0]
                seen.append(Seen(self._words[i], x, alpha, lit))
        return seen

    def _fits(self, index: int, room: float) -> bool:
        return self._places[index][1] - self._places[self._first][0] <= room

    def _take(self, word: Word) -> None:
        sentence = word.text.split()
        if word.at == 0 or sentence != self._sentence:
            end = self._start + len(self._sentence)
            announced = self._words[end:]
            if announced and sentence[: len(announced)] == announced:
                self._start, gone = end - self._first, self._first  # it goes on from those in sight
            else:
                self._start, gone = 0, len(self._words)
            del self._words[:gone], self._shown[:gone]
            self._places = []  # counted from the first word: to be measured again
        words = [*self._words[: self._start], *sentence, *word.ahead.split()]
        if words != self._words or not self._places:
            self._words, self._places = words, self._measured(words)
            self._shown = [*self._shown, *[(0.0, 0.0)] * len(words)][: len(words)]
        self._heard, self._sentence = word, sentence

    def _measured(self, words: list[str]) -> list[tuple[float, float]]:
        places = []
        for i, word in enumerate(words):
            right = self._measure(" ".join(words[: i + 1]))
            places.append((right - self._measure(word), right))
        return places


def _nearer(value: float, goal: float, step: float) -> float:
    return max(goal, value - step) if value > goal else min(goal, value + step)

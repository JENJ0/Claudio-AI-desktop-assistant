"""How the brain moves: Claudio's state and the cadence of the words he says (preview v10).
Only numbers: `Look` is what one picture needs, and `now` always comes from the caller."""

from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass
from typing import NamedTuple

from claudio.presence.shape import GOLDEN_ANGLE, Vec

MAX_STEP_S = 0.1  # after a pause (covered, PC asleep) it goes on from where it was, no jump
BOOT_S, SHUTTING_S = 4.0, 2.5  # the light comes up, or withdraws to the brain
RISE_S = 0.19
WAVES, HITS = 4, 6  # the last ones only: the shaders have this many places
LONG_AGO = 99.0
TIME_LIMIT_S = 3600.0  # the graphics card counts in 32 bits: after days it would move in jerks


class _State(NamedTuple):
    glow: float
    size: float
    listen: float
    think: float
    speak: float
    spin: float
    wave: float  # how strong a wave the change to this state sends
    pace: float = 1.0


STATES = {
    "boot": _State(0.55, 0.94, 0, 0, 0, 0.10, 0.5),
    "rest": _State(0.20, 0.90, 0, 0, 0, 0.05, 0.45, pace=0.45),
    "listen": _State(1.0, 1.16, 1, 0, 0, 0.16, 1.2),
    "think": _State(0.85, 1.02, 0, 1, 0, 0.42, 0.8),
    "speak": _State(0.92, 1.08, 0, 0, 1, 0.14, 1.0),
    "ask": _State(0.80, 1.05, 0.4, 0, 0, 0.08, 1.1),
    "off": _State(0.62, 0.84, 0, 0, 0, 0.02, 0.3, pace=0.3),
}


@dataclass(frozen=True)
class Look:
    time: float
    glow: float
    size: float
    listen: float
    think: float
    voice: float
    light: float  # 0 = grey, 1 = lit
    wave: float
    turn: float
    tilt: float
    hits: tuple[float, ...]  # direction and strength of the last words, 4 numbers each
    waves: tuple[float, ...]  # age of the last changes of state
    forces: tuple[float, ...]
    # The way done so far by what changes speed with the state, summed step by step. Time
    # multiplied by the speed of now would jump thousands of turns after a few hours.
    flow: float  # the streams behind the brain; backwards while he thinks
    pulses: float  # the lights along the wires
    orbit: float  # the little ring in the bar


class Mood:
    def __init__(self) -> None:
        self._state = "off"  # until told: grey, so that at the start the light can come up
        self._last: float | None = None
        self._time = self._listen = self._think = self._voice = self._light = self._turned = 0.0
        self._glow, self._size, self._spin = 0.1, 0.9, 0.03
        self._turn, self._tilt = _turn(0.0), 0.3
        self._flow = self._pulses = self._orbit = 0.0
        self._words: deque[tuple[float, str, float]] = deque()  # start, letters, strength
        self._hits: deque[tuple[float, Vec, float]] = deque(maxlen=HITS)
        self._waves: deque[tuple[float, float]] = deque(maxlen=WAVES)

    def set(self, state: str, now: float) -> None:
        if state == self._state:
            return
        self._waves.appendleft((now, STATES[state].wave))
        self._state = state
        if self._time > TIME_LIMIT_S:  # nobody sees it: the wave of the change is passing
            self._time = self._flow = self._pulses = 0.0
        if state != "speak":
            self._words.clear()

    def say(self, text: str, in_s: float, now: float) -> None:
        """A sentence starts to sound in `in_s`: from there every word has its moment. A long
        word lasts longer; a comma or a full stop leaves a pause."""
        self._words.clear()
        at = now + in_s
        for word in text.split():
            vowels = len(re.findall(r"[aeiouàèéìòù]+", word, re.I)) or 1
            letters = re.sub(r"[^a-zàèéìòù]", "", word.lower())
            self._words.append((at, letters, min(1.0, 0.5 + 0.14 * vowels)))
            pause = 0.52 if word[-1] in ".!?:" else 0.28 if word[-1] == "," else 0.0
            at += 0.07 + 0.15 * vowels + pause

    def step(self, now: float) -> Look:
        dt = 0.0 if self._last is None else min(MAX_STEP_S, max(0.0, now - self._last))
        self._last = now
        to = STATES[self._state]
        glow, size = to.glow, to.size
        if self._state == "off":  # it breathes
            glow += 0.22 * math.sin(now / 2.6)
            size += 0.015 * math.sin(now / 2.6)
            self._light = max(0.0, self._light - dt / SHUTTING_S)
        elif self._state == "boot":
            self._light = min(1.0, self._light + dt / BOOT_S)
        else:
            self._light = 1.0
        near = 1 - math.exp(-dt * 5)
        self._glow += (glow - self._glow) * near
        self._size += (size - self._size) * near
        self._listen += (to.listen - self._listen) * near
        self._think += (to.think - self._think) * near
        self._spin += (to.spin - self._spin) * near
        way = dt * to.pace
        self._time += way
        self._flow += way * (1 - 2.6 * self._think)
        self._pulses += way * (0.1 + 0.32 * self._glow)
        self._orbit += way * (1 + 3 * self._think + self._listen)
        self._turned += dt * self._spin
        self._turn = _turn(self._turned)
        while self._words and self._words[0][0] <= now:
            at, letters, force = self._words.popleft()
            self._hits.append((at, self._place(letters), force))
        heats = [_heat(now - at, force) for at, _, force in self._hits]
        voice = to.speak * min(1.0, 0.1 + max(heats, default=0.0))
        self._voice += (voice - self._voice) * (1 - math.exp(-dt * 6))
        wave = self._waves[0][1] * math.exp(-(now - self._waves[0][0]) / 0.26) if self._waves else 0
        hits = [
            x for (_, spot, _), heat in zip(self._hits, heats, strict=True) for x in (*spot, heat)
        ]
        none = WAVES - len(self._waves)
        return Look(
            time=self._time,
            glow=self._glow,
            size=self._size * (1 + 0.09 * wave),
            listen=self._listen,
            think=self._think,
            voice=self._voice,
            light=self._light,
            wave=wave * 0.75,
            turn=self._turn,
            tilt=self._tilt,
            hits=(*hits, *(0.0, 0.0, 1.0, 0.0) * (HITS - len(self._hits))),
            waves=(*(min(LONG_AGO, now - at) for at, _ in self._waves), *(LONG_AGO,) * none),
            forces=(*(force for _, force in self._waves), *(0.0,) * none),
            flow=self._flow,
            pulses=self._pulses,
            orbit=self._orbit,
        )

    def _place(self, letters: str) -> Vec:
        """The same word always moves the same place, on the side in sight."""
        number = 7
        for letter in letters:
            number = (number * 31 + ord(letter)) % 9973
        angle, radius = number * GOLDEN_ANGLE, 0.25 + 0.6 * (number % 97) / 97
        x, y = radius * math.cos(angle), radius * math.sin(angle)
        z = math.sqrt(1 - radius * radius)
        ca, sa = math.cos(self._turn), math.sin(self._turn)
        cb, sb = math.cos(self._tilt), math.sin(self._tilt)
        y, z = cb * y + sb * z, cb * z - sb * y
        return ca * x - sa * z, y, sa * x + ca * z


def _turn(turned: float) -> float:
    return -0.95 + 0.55 * math.sin(turned * 2)


def _heat(age: float, force: float) -> float:
    """A word pushes its place out in 0.19 s, then lets it come back slowly."""
    if age < 0:
        return 0.0
    up = min(1.0, age / RISE_S)
    return force * up * up * (3 - 2 * up) * math.exp(-max(0.0, age - RISE_S) * 2.9)

"""The echo of the reply playing now, as the barge-in listener hears it (G5 D2): a voice over a
question, or in the deaf start of the window that waits for its answer, counts only when it is
clearly louder than that echo."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

import numpy as np

from claudio.audio.vad import Endpointer
from claudio.audio.watch import loudest_dbfs

# A reply must have played this long for its echo to give a floor (Ruling 4 and 6: the 12
# monitor questions of prova M).
REPLY_ECHO_MIN_MS = 400
# Frames (80 ms) under the floor a kept stretch goes across: the least that keeps whole the
# «Confermo.» of 16/11 21:20:01, with one frame at -46 inside the word (T0, the user's card).
BRIDGE_FRAMES = 1


def recent_stretch(levels: Sequence[float], floor: float, bridge: int) -> range:
    """The most recent stretch of frames at or over `floor`: back from the last one over it,
    across runs of up to `bridge` frames under it (a short hole inside a word). Empty: none."""
    over = [i for i, level in enumerate(levels) if level >= floor]
    if not over:
        return range(0)
    start = over[-1]
    for i in reversed(over[:-1]):
        if start - i - 1 > bridge:
            break
        start = i
    return range(start, over[-1] + 1)


class ReplyEcho:
    """The loudest 32 ms, before the gain, of the frames heard while a reply plays, the
    barge-in phrases and their pre-roll left out (caso 13): a frame's level waits for the
    barge-in Endpointer's pre-roll before it counts, and a START drops the levels still
    waiting. A phrase Whisper wrote as the reply's own words counts with its level.

    Pure and fed frame by frame, so that scripts/prova_m_analisi.py can run the shipped rule
    on prova M's frames."""

    def __init__(self, min_dbfs: float, over_echo_db: float) -> None:
        self.min_dbfs = min_dbfs  # barge_in_min_dbfs: the floor is never under it
        self.over_echo_db = over_echo_db  # answer_over_echo_db
        self.started()

    def started(self) -> None:
        """A reply starts to sound: its echo is measured from here."""
        self._echo: float | None = None
        self._waiting: deque[tuple[int, float]] = deque()  # (sample it ends at, level)
        self._samples = 0  # heard since the reply started
        self._played_ms = 0.0
        self._phrase = False  # a barge-in phrase was going on at the last frame
        self._voice = False  # a voice had begun at the last frame, without its START

    def heard(self, frame: np.ndarray, gain_db: float, barge: Endpointer, phrase: bool) -> None:
        """`frame` (int16, captured at `gain_db`) just read by the barge-in listener `barge`,
        before its phrase is judged or it starts over. `phrase`: one of its phrases is going on
        (started, or between the slices of one cut at max_utterance_s)."""
        self._samples += len(frame)
        self._played_ms += 1000 * len(frame) / barge.sample_rate
        if not phrase:
            self._waiting.append((self._samples, loudest_dbfs(frame) - gain_db))
        pre_roll = barge.sample_rate * barge.settings.pre_roll_ms // 1000  # as its RingBuffer
        read = self._samples - len(barge.leftover())  # the samples its VAD has read
        while self._waiting and self._waiting[0][0] <= read - pre_roll:
            self._add(self._waiting.popleft()[1])  # out of reach of any pre-roll now
        if phrase and not self._phrase:
            self._waiting.clear()  # a START: they are the voice's pre-roll (caso 13)
        self._phrase = phrase
        self._voice = not barge.started and barge.speech_run_s > 0

    def echo_phrase(self, dbfs: float) -> None:
        """A phrase over the reply was its echo (Whisper wrote its words): its loudest 32 ms of
        voice, before the gain, count."""
        self._add(dbfs)

    def floor(self) -> float | None:
        """The level, before the gain, a voice heard over the reply must reach to be told from
        its echo: None when the reply played less than REPLY_ECHO_MIN_MS (every frame counts,
        under a voice too: Ruling 6), never under min_dbfs."""
        if self._played_ms < REPLY_ECHO_MIN_MS:
            return None
        echo = self._measured()
        return self.min_dbfs if echo is None else max(self.min_dbfs, echo + self.over_echo_db)

    def _measured(self) -> float | None:
        """The echo so far, the levels still waiting included, except under a voice begun
        without its START (Ruling 3): with its pre-roll that is the phrase going on."""
        levels = [] if self._voice else [level for _, level in self._waiting]
        if self._echo is not None:
            levels.append(self._echo)
        return max(levels, default=None)

    def _add(self, dbfs: float) -> None:
        self._echo = dbfs if self._echo is None else max(self._echo, dbfs)

"""At rest: every phrase said in the room is written by Whisper, and one that says the name is a
request, wherever the name is in it. The wake word models hear it only at the start."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass

import numpy as np

from claudio.assistant.core import Core
from claudio.assistant.kinds import State
from claudio.audio.vad import EndpointEvent
from claudio.intake import ANYWHERE
from claudio.metrics import Interaction
from claudio.router.normalizer import only_wake_words, request_after_name, says_name
from claudio.system import OFF

log = logging.getLogger("claudio.app")


@dataclass(frozen=True)
class RoomPhrase:
    """A phrase the speech detector closed at rest, before Whisper has written it."""

    audio: np.ndarray
    speech_end: float  # when its voice ended, and when the pause after it was long enough
    endpoint: float
    cut: bool  # closed at its longest: the voice goes on


class Resting(Core):
    def _on_room_frame(self, frame: np.ndarray, own: bool) -> None:
        """CLAUDIO's own sound, and what is said across it, is no phrase of the room."""
        if self.room is None or self.hear_at_rest is None or self.system.off:
            return
        if own:
            self.room.reset()
            return
        self._held.append(frame)  # after a lone name the request may have begun already
        event = self.room.process(frame)
        if event is EndpointEvent.TIMEOUT:
            self.room.reset()
        elif event is EndpointEvent.END:
            self._on_room_phrase()

    def _on_room_phrase(self) -> None:
        assert self.room is not None
        room, now = self.room, self.clock()
        phrase = RoomPhrase(room.audio(), now - room.trailing_silence_s, now, room.cut)
        stats, leftover = room.stats(), room.leftover()
        room.reset()
        if leftover.size:  # the start of what comes next, in the same frame
            room.process(leftover)
        noise = self.intake.noise
        far = noise is not None and stats["speech_dbfs"] < noise.min_speech_dbfs
        if far or stats["voice_ms"] < self.wake_min_voice_ms:
            return
        self._held.clear()
        task = asyncio.create_task(self._hear_room_phrase(phrase, self._room_run))
        self._room_checks.add(task)
        self._checks.add(task)
        task.add_done_callback(self._room_checks.discard)
        task.add_done_callback(self._checks.discard)

    async def _hear_room_phrase(self, phrase: RoomPhrase, run: int) -> None:
        """`run`: the rest the phrase was said in. Once it is over (the model woke CLAUDIO, he
        spoke, he was turned off) the phrase is somebody else's business, or nobody's."""
        assert self.hear_at_rest is not None
        start = self.clock()
        try:
            async with self._stt_lock:
                if run != self._room_run:
                    return
                text = await asyncio.to_thread(self.hear_at_rest, phrase.audio)
        except Exception:
            log.exception("Frase a riposo non trascritta")
            return
        if not text or run != self._room_run:
            return
        if says_name(text):
            self._answer_room_phrase(phrase, text, round((self.clock() - start) * 1000))
            return
        self._unnamed = (time.time(), text, phrase.audio)
        if self.room_log is not None:
            self.room_log(text)

    def _answer_room_phrase(self, phrase: RoomPhrase, text: str, ms: int) -> None:
        """The phrase takes the way of a request heard after the wake word. No beep: it is over,
        the reply comes next."""
        log.info("Nome sentito in una frase a riposo (%d ms): %r", ms, text)
        info = {"wake_word": ANYWHERE, "wake_score": 0.0}
        info |= {"second_chance": text, "second_chance_ms": ms}  # Whisper heard the name
        inter = self._interaction = Interaction(clock=self.clock, info=info)
        inter.mark("wake")
        self._heard_on, self._heard_gain = self._microphone(), self._gain_db()
        self._prewake = self._wake_audio = np.zeros(0, dtype=np.float32)
        self._recent.clear()
        self.endpointer.resume(phrase.audio)
        self.responder.prepare()
        if phrase.cut:  # heard to its end, then transcribed whole
            inter.mark("speech_start")
            self._listen_to_held()
            return
        inter.marks["speech_end"], inter.marks["endpoint"] = phrase.speech_end, phrase.endpoint
        # A command is done as heard, and a lone name only listens; with an action waiting the
        # name must pass Whisper's confidence, which only a request's own pass gives.
        alone = only_wake_words(text) and not self.responder.awaiting
        self._known_text = text if alone else self._command_in(text)
        self._set_state(State.TRANSCRIBING)
        self._listen_while_thinking()
        self._task = asyncio.create_task(self._handle_utterance(phrase.audio))

    def _command_in(self, text: str) -> str | None:
        """What of a phrase with the name a local command understands: all of it, or what
        follows the name."""
        said = (text, request_after_name(text))
        return next((t for t in said if t and self.responder.understands(t)), None)

    def _leave_room(self) -> None:
        """Something else has the turn, or CLAUDIO is off: what was heard so far is dropped."""
        self._room_run += 1
        if self.room is not None:
            self.room.reset()

    def _forget_room_when_off(self, what: str) -> None:
        if what == OFF:
            self._leave_room()
            self._unnamed = None

    @property
    def _room_busy(self) -> bool:
        """A phrase is being said at rest, or Whisper is writing it."""
        return bool(self._room_checks) or (self.room is not None and self.room.started)

"""Off, Whisper leaves the graphics card (4 GB) and only the wake word listens. Its call brings
him back in about 2 s: what is said meanwhile is kept, in memory, and heard as soon as he is."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Coroutine
from typing import Any

import numpy as np

from claudio.assistant.core import Core
from claudio.assistant.kinds import REST_MAX_S, State
from claudio.system import OFF, ON

log = logging.getLogger("claudio.app")

OFF_KEEP_S = 30.0  # off, he leaves this long after his last use
SLOW_NOTE = "La scheda video non è disponibile: ti capisco più lentamente."


class LightOff(Core):
    @property
    def _whisper_away(self) -> bool:
        return self.light_off and (self._whisper_leaving or not self.transcriber.loaded)

    def _leave_card_when_off(self) -> None:
        """At rest, frame by frame: off for long enough, with nothing left to hear."""
        idle_s = self.clock() - self._whisper_used
        if not self.light_off or not self.system.off or idle_s < OFF_KEEP_S:
            return
        if self._checks or self._whisper_away:
            return
        self._whisper_leaving = True
        self._in_background(self._send_whisper_away())

    async def _send_whisper_away(self) -> None:
        try:
            async with self._stt_lock:
                if self.system.off:  # else turned on while this waited
                    await asyncio.to_thread(self.transcriber.unload)
                    log.info("Da spento: Whisper ha lasciato la scheda video")
        except Exception:
            log.exception("Whisper non ha lasciato la scheda video")
        finally:
            self._whisper_leaving = False

    def _bring_whisper_back(self) -> None:
        if not self._whisper_returning:
            self._whisper_returning = True
            self._in_background(self._return_whisper())

    async def _return_whisper(self) -> None:
        start = self.clock()
        try:
            async with self._stt_lock:
                await asyncio.to_thread(self.transcriber.load)
            log.info(
                "Whisper è tornato in %.1f s (%s)", self.clock() - start, self.transcriber.device
            )
        except Exception:
            log.exception("Whisper non è tornato: ci riprovo a ogni frase")
        finally:
            self._whisper_returning = False
            self._whisper_used = self.clock()
        self._tell_if_slow()

    def _in_background(self, work: Coroutine[Any, Any, None]) -> None:
        task = asyncio.create_task(work)
        self._checks.add(task)
        task.add_done_callback(self._checks.discard)

    def _on_light_switch(self, what: str) -> None:
        if what == OFF:
            self._whisper_used = self.clock()
        elif what == ON:
            if self._whisper_away:
                self._bring_whisper_back()
            else:
                self._tell_if_slow()

    def _tell_if_slow(self) -> None:
        """Back on the processor, the card taken by something else: said once CLAUDIO is on."""
        if not self.light_off or self.system.off or self._whisper_away:
            return
        if self.transcriber.device != "cuda":
            # Not among the checks: it waits for its turn, and nothing waits for it.
            self._slow_note = asyncio.create_task(self.announce(SLOW_NOTE))

    def _hear_all_since_the_call(self, heard: np.ndarray, command: str | None) -> None:
        """CLAUDIO just woke on `heard`, all that was said from before the call until Whisper was
        back: more than the lead-in. `command`: the turn-on, when it is already in there: done as
        heard."""
        assert self._interaction is not None
        over = len(heard) >= int(REST_MAX_S * self.endpointer.sample_rate)  # and then not kept
        heard = np.concatenate((heard, *self._after_clip))
        self._after_clip = []
        if command is None and (over or not self.endpointer.started):
            self._prewake = heard  # the name alone: "accenditi" is still to come
            return
        self._prewake = heard[:0]  # it is the phrase itself now
        self.endpointer.resume(heard)
        self._interaction.mark("speech_start")
        if command is not None:
            self._known_text = command
            self._set_state(State.TRANSCRIBING)
            self._listen_while_thinking()
            self._task = asyncio.create_task(self._handle_utterance(heard))

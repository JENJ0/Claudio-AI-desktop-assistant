"""What happens between requests: the conversation kept and the window for an answer."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from claudio.assistant.core import Core
from claudio.assistant.kinds import NOT_FOR_ME, Going, State
from claudio.intake import CONVERSATION, FOLLOW_UP
from claudio.metrics import Interaction
from claudio.system import OFF, SHUTDOWN

log = logging.getLogger("claudio.app")


class Session(Core):
    async def _close_request(
        self, inter: Interaction, outcome: str, follow_up: bool, route_before: dict[str, Any]
    ) -> None:
        """The request's row, then what listens next. It also runs on a cancel. Nothing may wait
        between _finish and _listen_*: for that moment CLAUDIO looks free to announce,
        handle_typed and close_when_idle."""
        going = Going([])
        if follow_up and self._measured_pair(self._sound_output):
            # Also a question under REPLY_ECHO_MIN_MS (no floor): its phrase going on is never
            # judged as left over the reply, it is voice lost and the answer is asked again
            # (m5): the safe way.
            going = await self._going_at_handover()
        else:
            # also a question on a pair never measured: as before the answer over the question
            # (echo measured on 23/11)
            await self._judge_stranded()
        route = self.responder.last_route
        if route and route is not route_before:  # else it never reached the router
            inter.info.update(route)
        if self._silenced():  # off: no question survives, whoever armed it and when
            self.responder.cancel_pending()
        elif not follow_up:
            # An error or silence never leaves an action armed (a phrase said over the reply does:
            # it is the answer).
            cut = outcome in ("interrupted", "stopped") and self._takeover is None
            # A line for others in the session leaves an action that needs the name waiting.
            silence = self.responder.name_needed and self._dropped_in_session
            self.responder.cancel_pending(
                silence=silence, cut=cut, takeover=self._takeover is not None
            )
        if outcome == NOT_FOR_ME and self._session_until is not None:
            self._others_talking = True
        self._finish(outcome)
        if self._takeover is not None:
            self._listen_to_takeover()
        elif follow_up:
            self._listen_for_answer(going=going)
        elif self._keeps_conversation(outcome):
            restart = outcome == "ok" or self._stop_closes is False
            self._listen_for_answer(conversation=True, restart=restart)
        else:
            if self._stop_closes and not self.system.off:  # closed by a word over the request
                self._beep("cancel")
            self._set_session(0.0)

    def _keeps_conversation(self, outcome: str) -> bool:
        """After a reply the session is open. A phrase dropped inside it (the TV, noise, one
        Claude met with silence) is listened past, until the session's end. A stop word heard
        over the request decides."""
        system = self.system
        if self.conversation_s <= 0 or system.off or system.stopping:
            return False
        if self._stop_closes is not None:
            return not self._stop_closes
        dropped = self._dropped_in_session or outcome == NOT_FOR_ME
        return outcome == "ok" or (dropped and self._session_until is not None)

    @property
    def name_only(self) -> bool:
        """Somebody else is talking: Claude hears only what is said with the name (or right after
        it), until the session ends or the name is said. The commands need no name."""
        return self._others_talking

    @property
    def free(self) -> bool:
        """Whether something else may take the turn now: at rest, unless Whisper is writing a
        phrase that may be a request, or while the session waits and nobody is speaking or
        expected to (an answer, the request after the name)."""
        if self.state is State.IDLE:
            return not self._room_checks  # not a voice still going on: a TV would hold it forever
        if self.state is not State.LISTENING:
            return False
        assert self._interaction is not None
        info = self._interaction.info
        return (
            info.get("wake_word") == CONVERSATION
            and not info.keys() & {"relisten", "continued_from", "answer_window"}
            and not self._hearing_voice()
        )

    def _hearing_voice(self) -> bool:
        return self.endpointer.started or self.endpointer.speech_run_s > 0

    def _suspend_session(self) -> bool:
        """Take the turn once `free`: the waiting session stops listening, with no row and no
        word to its listeners; its end stays. True if it was listening."""
        listening = self.state is State.LISTENING
        if listening:
            self._interaction = None
            self._held.clear()
        self._set_state(State.RESPONDING)  # the wake word waits until this is over
        return listening

    def _resume_session(self, suspended: bool) -> None:
        """Give the turn back: to rest, or to the session set aside, until its same end."""
        self._set_state(State.IDLE)
        if self.system.stopping:
            self._set_session(0.0)
        elif suspended and self._session_until is not None:  # None: turned off meanwhile
            if self._session_open():
                self._listen_for_answer(conversation=True, restart=False)
            else:
                self._beep("cancel")
                self._set_session(0.0)

    def _session_open(self) -> bool:
        return self._session_until is not None and self.clock() < self._session_until

    @staticmethod
    def _answering(inter: Interaction) -> bool:
        """The short time for a question's answer: right after it, or after the name alone."""
        return inter.info.get("wake_word") == FOLLOW_UP or "answer_window" in inter.info

    def _set_session(self, seconds: float) -> None:
        """The only writer of the session's end: `seconds` from now, 0 or less to close it.
        The listeners are told each start, and each end once."""
        if seconds <= 0:
            self._others_talking = False
        if seconds <= 0 and self._session_until is None:
            return
        self._session_until = self.clock() + seconds if seconds > 0 else None
        self._tell(self._session_listeners, max(seconds, 0.0))

    def _start_session(self) -> None:
        """Claudio listens again after a phrase for him: the whole window from now."""
        self._set_session(0.0 if self.system.off else self.conversation_s)

    def _session_left_s(self) -> float:
        """The session's time left for the Endpointer, which also hears the frames held while
        Whisper worked: they are past already, so their length comes on top."""
        assert self._session_until is not None
        held = sum(map(len, self._held)) / self.endpointer.sample_rate
        return max(self._session_until - self.clock(), 0.0) + held

    def _end_expired_session(self) -> None:
        """The Endpointer counts only what it hears, not the deaf frames: the session ends on
        the clock. A voice already begun is heard whole."""
        if self.state is not State.LISTENING or self._hearing_voice():
            return
        assert self._interaction is not None
        in_session = self._interaction.info.get("wake_word") == CONVERSATION
        if in_session and (self.system.off or self.system.stopping):
            self._close_waiting_session()  # the tray was clicked during what was only a noise
        elif self._answering(self._interaction):
            return  # the answer window has its own time
        elif self._session_until is not None and self.clock() >= self._session_until:
            self._give_up()

    def _end_session_when_silenced(self, what: str) -> None:
        """Off, or "Esci" from the tray: an open session closes at once, without a frame (the
        microphone may be gone). A phrase under way is heard whole."""
        if what not in (OFF, SHUTDOWN):
            return
        listening = self.state is State.LISTENING and self._session_until is not None
        if listening and not self._hearing_voice():
            self._close_waiting_session()
        elif what == OFF:
            self._set_session(0.0)

    def _close_waiting_session(self) -> None:
        """Close a session nobody is speaking in, without a sound."""
        self._set_session(0.0)
        self._finish(outcome="timeout")

    def _give_up(self) -> None:
        """Nothing was said in time: back to rest, or, when only the answer to a question was
        awaited, back to the session until its end."""
        assert self._interaction is not None
        goes_on = (
            self._answering(self._interaction)
            and self._session_open()
            and not (self.system.off or self.system.stopping)
        )
        if goes_on:
            log.info("Nessuna risposta: la sessione continua")
        elif self._interaction.info.get("wake_word") == CONVERSATION:
            log.info("Fine della conversazione: torno in attesa della wake word")
        else:
            log.info("Nessuna richiesta dopo la wake word: torno in attesa")
        self._beep("cancel")
        # Silence: a question, Claude's or a local command's, keeps waiting (ACTION_TTL_S) for
        # "Hey Claudio, confermo" (24/10: the user answered 30 s later and it had been dropped).
        self.responder.cancel_pending(silence=True)
        self._finish(outcome="timeout")
        if goes_on:
            self._listen_for_answer(conversation=True, restart=False)
        else:
            self._set_session(0.0)

    def _listen_for_answer(
        self, conversation: bool = False, going: Going | None = None, restart: bool = True
    ) -> None:
        """Listen again at once, no wake word needed: the answer to the question just asked,
        or (`conversation`) another request within conversation_s of the reply. `going`: the
        phrase over the question still going when it ended, heard before the deaf frames.
        Without `restart` (a phrase was dropped) the session's end stays and what was heard
        while Whisper judged it is listened to. Only a question beeps."""
        kind = CONVERSATION if conversation else FOLLOW_UP
        if kind == FOLLOW_UP:  # the output and tail the question's own end just set
            log.info(
                "Finestra della risposta: uscita %s, coda %d ms",
                self._sound_output or "sconosciuta",
                self.own_sound.answer_ms,
            )
        self._interaction = Interaction(
            clock=self.clock, info={"wake_word": kind, "wake_score": 0.0}
        )
        self._interaction.mark("wake")
        self._heard_on, self._heard_gain = self._microphone(), self._gain_db()
        going = going or Going([])
        self._going, self._going_lost_ms = going.frames, going.lost_ms
        self._going_before = list(going.before)
        if restart:
            self._start_session()
            self._held.clear()  # heard before the reply: too old to listen to later
        # After a reply the bar says it, without a sound (the user 22/12). The answer already going
        # on gets no beep over it.
        if kind == FOLLOW_UP and not self._going:
            self._beep("wake")  # deaf until it and the question before it are out of the room
        self._listened = 0
        self._deaf.clear()
        self._deaf_heard = np.zeros(0, dtype=np.float32)
        self._deaf_lost = None
        self._prewake = np.zeros(0, dtype=np.float32)
        self._recent.clear()
        if restart:
            self.endpointer.reset(timeout_s=self.conversation_s if conversation else None)
            self._set_state(State.LISTENING)
        else:
            self.endpointer.reset(timeout_s=self._session_left_s())
            self._listen_to_held()

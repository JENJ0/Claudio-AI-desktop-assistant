"""What happens between requests: the conversation kept and the window for an answer."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from claudio.assistant.core import Core
from claudio.assistant.kinds import Going, State
from claudio.intake import CONVERSATION, FOLLOW_UP, Kind
from claudio.metrics import Interaction

log = logging.getLogger("claudio.app")


class Session(Core):
    async def _close_request(
        self, inter: Interaction, outcome: str, follow_up: bool, route_before: dict[str, Any]
    ) -> None:
        """The request's row, then what listens next. It also runs on a cancel. Nothing may wait
        between _finish and _listen_*: for that moment CLAUDIO looks IDLE to announce,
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
            self.responder.cancel_pending(cut=cut, takeover=self._takeover is not None)
        self._finish(outcome)
        if self._takeover is not None:
            self._listen_to_takeover()
        elif follow_up:
            self._listen_for_answer(going=going)
        elif self._keeps_conversation(outcome, inter):
            self._listen_for_answer(conversation=True)

    def _keeps_conversation(self, outcome: str, inter: Interaction) -> bool:
        """After a reply the window stays open. An empty phrase in the window (noise Whisper
        threw away as "Grazie a tutti") keeps it open once more while Claude's question waits
        for its answer (26/10: the window closed and the "Confermo." after it was lost)."""
        system = self.system
        if self.conversation_s <= 0 or system.off or system.stopping:
            return False
        if outcome == "ok":
            self._kept_after_empty = False
            return True
        if (
            outcome == Kind.EMPTY.value
            and inter.info.get("wake_word") == CONVERSATION
            and self.responder.answer_expected
            and not self._kept_after_empty
        ):
            self._kept_after_empty = True
            log.info("Frase vuota mentre aspetto una risposta: continuo ad ascoltare")
            return True
        return False

    def _listen_for_answer(self, conversation: bool = False, going: Going | None = None) -> None:
        """Listen again at once, no wake word needed: the answer to the question just asked,
        or (`conversation`) another request within conversation_s of the reply. `going`: the
        phrase over the question still going when it ended, heard before the deaf frames."""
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
        if not self._going:  # the answer already going on gets no beep over it
            self._beep("wake")  # deaf until it and the reply before it are out of the room
        self._listened = 0
        self._deaf.clear()
        self._deaf_heard = np.zeros(0, dtype=np.float32)
        self._deaf_lost = None
        self._prewake = np.zeros(0, dtype=np.float32)
        self._recent.clear()
        self.endpointer.reset(timeout_s=self.conversation_s if conversation else None)
        self._set_state(State.LISTENING)

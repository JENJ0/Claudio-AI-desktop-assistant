"""The reply said aloud: typed requests, announcements, cut replies and their rest."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from typing import Any

import numpy as np

from claudio.assistant.core import Core
from claudio.assistant.kinds import (
    CONTINUE_COMMAND,
    CUT_FINISH_S,
    TYPED_CANCELS_QUESTION,
    TYPED_NEEDS_VOICE,
    CutReply,
    State,
    _fixed_reply,
)
from claudio.intake import Hearing
from claudio.metrics import Interaction
from claudio.resume import (
    ACTION_STOPPED,
    RESUME_PREFIX,
    DrainedStream,
    ends_the_reply,
    is_story,
    remainder,
    worth_resuming,
)
from claudio.system import OFF, ON
from claudio.tts.sentence_splitter import joined_reply

log = logging.getLogger("claudio.app")


class Speaking(Core):
    async def handle_typed(self, text: str, speak: bool = False) -> str:
        """A message written in the chat window: the same router and Claude as a spoken
        request, between two spoken ones (never during). Silent unless `speak`: the reply is
        shown in the chat. Returns the reply."""
        while not self.free:  # a spoken request goes first
            await asyncio.sleep(0.05)
        suspended = self._suspend_session()  # no await since `free`
        inter = Interaction(clock=self.clock, info={"wake_word": "typed", "text": text})
        self._others_talking = False  # the user is here: his spoken answer needs no name
        inter.mark("stt_done")
        outcome = "ok"
        route_before = self.responder.last_route
        log.info("Scritto nella finestra: %r", text)
        cancelled = self._cancel_spoken_question()
        try:
            if self.on_heard is not None:
                self.on_heard(Hearing(typed=True))  # nothing misheard
            stream = self._marked(self.responder.respond(text), inter)
            if speak:
                await self._sound(
                    self.speaker.speak(
                        stream,
                        on_first_audio=lambda: self._mark_first_audio(inter),
                    )
                )
            else:
                async for _ in stream:
                    pass
        except Exception:
            outcome = "error"
            log.exception("Errore rispondendo al messaggio scritto")
        finally:
            # shortcut: the rest is shown in the chat, never spoken; upgrade when it should be said.
            if self._typed_continue(route_before):  # silent in the chat: show the rest instead
                rest, self._unsaid_rest = self._unsaid_rest, None
                if rest is not None:
                    inter.info["reply"] = rest.rest
            if self.responder.needs_voice:  # level 2-3: confirmed by voice only, never armed here
                self.responder.cancel_pending(cut=True)  # nor by "ho detto X": it was never asked
                note = TYPED_NEEDS_VOICE
                inter.info["reply"] = note
                outcome = "needs_voice"
            if self.responder.last_route is not route_before:  # else it never reached the router
                inter.info.update(self.responder.last_route)
            if cancelled:
                inter.info["reply"] = f"{cancelled} {inter.info.get('reply', '')}".strip()
            inter.mark("done")
            inter.info["outcome"] = outcome
            row = self.metrics.write(inter) if self.metrics else inter.summary()
            self.history.append(row)
            self.wake.reset()
            self._resume_session(suspended)
        return str(inter.info.get("reply", ""))

    def _cancel_spoken_question(self) -> str:
        """A question armed by voice is never answered by typing (a typed "sì" confirmed a
        level 2 action, found by Task 6's reviewer): it is cancelled and the text is a new
        request. Returns what the chat says about it ("" when nothing was waiting). The memory's
        "Quale dimentico?" is no spoken action: it can be answered by typing (`needs_voice`)."""
        if not self.responder.needs_voice:
            return ""
        log.info("Messaggio scritto con una domanda a voce in attesa: la annullo")
        note = TYPED_CANCELS_QUESTION
        self.responder.cancel_pending()
        return note

    async def _speak_reply(
        self,
        stream: AsyncIterator[str],
        inter: Interaction,
        on_first_audio: Callable[[], None],
        resumed: bool = False,
    ) -> None:
        """Speak a reply. The stream is read in a task of its own: when a new request cuts the
        reply, the rest still arrives and is kept to be resumed after it. A `resumed` reply
        is not the request's own (the session log keeps the answer)."""
        drained = DrainedStream(stream)
        text = self._echoed(drained.read()) if resumed else self._marked(drained.read(), inter)
        sounding = False

        def first_sound() -> None:
            # Own sound from its first sample, not while it waits for Claude's first words:
            # the microphone listens then (a "basta" while Claude thinks).
            nonlocal sounding
            sounding = True
            self.own_sound.started()
            self._echo_dbfs = None  # the echo level is the reply's own, like ReplyEcho's
            self._reply_cancel_run = self.barge_in.cancel_run() if self.barge_in else None
            if self.reply_echo is not None:
                self.reply_echo.started()  # each reply's echo is its own
            on_first_audio()

        try:
            await self.speaker.speak(text, on_first_audio=first_sound)
        finally:
            if sounding:
                self._sound_ended()
            handle = None
            heard = self._played_and_asked()  # also clears the early-answer mark, whatever the end
            if self._interrupted and not resumed:  # before the stream is closed
                handle = self.responder.reply_cut(heard)
                if handle is not None and not self._back_to_rest and self._may_be_story(drained):
                    self._unsaid_rest = None  # a newer Claude story: the older text is stale
            kept = self._takeover is not None and self.barge_in and self.barge_in.resume_s > 0
            if kept:
                self.responder.stop_acting()  # kept for its words: no action may follow from it
            # "continua" went back to an older reply: this one is dropped now, not read to its end.
            kept = kept and not self._back_to_rest
            if kept and (resumed or self.speaker.played):  # else not a word was heard: no "Dicevo"
                played, now = list(self.speaker.played), self.clock()
                unsure = bool(inter.info.get("stt_unsure"))
                self._cut = CutReply(drained, played, now, unsure, handle=handle)
            else:
                self._keep_stopped(drained, handle)
                drained.cancel()

    def _keep_stopped(self, drained: DrainedStream, handle: object | None) -> None:
        """ "basta" over Claude's reply that was already fully written: "continua" can say the
        rest for free. A stream still being written stays cancelled (no money for words nobody
        hears): then Claude continues from the history."""
        barge = self.barge_in
        if barge is None or handle is None or self._takeover is not None or not drained.ended:
            return
        if not self.speaker.played:
            return  # nothing was heard: nothing for "continua"
        # `awaiting` still matters for a question that was heard whole ("Confermi?"); one that was
        # not heard stays armed too (marked unheard), so it also ends here.
        if (
            self.responder.awaiting
            or self.responder.action_dropped(handle)
            or not is_story(drained.text, barge.resume_min_chars)
        ):
            return
        played = list(self.speaker.played)
        rest = remainder(drained.text, played)
        if rest:
            self._unsaid_rest = CutReply(drained, played, self.clock(), rest=rest, handle=handle)

    def _story_rest(self, resume: CutReply | None) -> bool:
        """Only a story waits for "continua" (the user, 13/11): never a short answer, which
        would take the story's place. A resumed reply was judged a story the first time."""
        if resume is None or resume.dropped or self.barge_in is None:
            return False
        if resume.story is not None:  # a "Dicevo: ..." keeps the verdict on what it resumed
            return resume.story
        return is_story(resume.stream.text, self.barge_in.resume_min_chars)

    def _may_be_story(self, drained: DrainedStream) -> bool:
        """A cut Claude reply that is a story, or still being written (no telling yet): a whole
        short answer leaves the older story waiting."""
        if not drained.ended:
            return True
        min_chars = self.barge_in.resume_min_chars if self.barge_in is not None else 0
        return is_story(drained.text, min_chars)

    def _typed_continue(self, route_before: dict[str, Any]) -> bool:
        route = self.responder.last_route
        return route is not route_before and route.get("command") == CONTINUE_COMMAND

    def _silenced(self) -> bool:
        return self.system.off

    def _end_questions_when_silenced(self, what: str) -> None:
        """Off (voice or tray): a question still waiting is over, so a "sì" after
        "accenditi" runs nothing."""
        if what == OFF:
            self.responder.cancel_pending()

    def _drop_deaf_when_switched(self, what: str) -> None:
        """Off or on again (voice or tray) inside a window's deaf start: its frames so far
        go. On again, they were heard while off: none reaches Whisper or a file. The phrase over
        the question going on goes too: the question is over."""
        if what in (OFF, ON):
            self._deaf.clear()
            self._deaf_heard = np.zeros(0, dtype=np.float32)
            self._deaf_lost = None
            self._going, self._going_before = [], []
        if what == ON and self.state is State.LISTENING:
            self._listen_again_from_here()

    def _listen_again_from_here(self) -> None:
        """On again from the tray while a window listens ("accenditi" said aloud is heard with
        the phrase already over): what it heard while off, a phrase begun then included, never
        reaches Whisper, the answer or a file (C1). The rest of a voice going on is a phrase of
        its own; the window keeps its deadline."""
        self.endpointer.restart()
        self._listened = 0
        self._prewake = self._prewake[:0]
        self._wake_audio = self._wake_audio[:0]  # a wake word heard while off, never checked
        if self._interaction is not None:
            self._interaction.marks.pop("speech_start", None)  # mark() keeps the first one
            self._interaction.info.pop("deaf_joined_ms", None)

    def _forget_rest_when_off(self, what: str) -> None:
        if what == OFF:
            self._unsaid_rest = None

    def _can_resume(self) -> bool:
        """There is a text to say again for "continua": recent, and Claudio is on."""
        rest = self._unsaid_rest
        if rest is None or self.barge_in is None:
            return False
        if self.system.off or self.clock() - rest.at > self.barge_in.rest_s:
            self._unsaid_rest = None
            return False
        return True

    async def _say_dropped(self, inter: Interaction) -> None:
        """The answer to a local request given over a reply whose action was stopped: it was
        left, and "Dicevo" does not repeat its promise."""
        text = ACTION_STOPPED
        self._reply_parts = []
        await self._speak_reply(_fixed_reply(text), inter, self._on_resume_audio, resumed=True)

    async def _unsaid(self, cut: CutReply | None) -> CutReply | None:
        """The reply this request cut, with its last words (Claude is usually done by now):
        `cut` with only the part that was not said, None when nothing is left or it is not
        worth going on with: a short reply, a question, or the answer to a phrase Whisper was
        unsure of that is still being written (no wait, no money for words nobody hears)."""
        if cut is None:
            return None
        assert self.barge_in is not None
        if cut.unsure and not cut.stream.ended:
            cut.stream.cancel()
            log.info("Non riprendo la risposta interrotta: rispondeva a una frase incerta")
            return None
        await cut.stream.finish(CUT_FINISH_S)
        if cut.handle is not None and self.responder.action_dropped(cut.handle):
            log.info("Non riprendo la risposta interrotta: la sua azione è stata fermata")
            return replace(cut, dropped=True)
        if self.responder.awaiting:
            return None  # it asked something ("Confermi?"): not a story to go on with
        if not cut.resumed and not worth_resuming(cut.stream.text, self.barge_in.resume_min_chars):
            # (a resumed reply was judged whole the first time: "Dicevo: <rest>" may be short)
            log.info("Non riprendo la risposta interrotta: troppo breve")
            return None
        rest = remainder(cut.stream.text, cut.played)
        return replace(cut, rest=rest) if rest else None

    async def _resume_reply(
        self, cut: CutReply, request: str, inter: Interaction, max_age_s: float
    ) -> None:
        """ "Dicevo: ..." and the rest of a reply, if it was cut no longer than `max_age_s` ago."""
        leaving = self.system.off or self.system.stopping
        if leaving or ends_the_reply(request) or self.clock() - cut.at > max_age_s:
            return  # "spegniti" or "chiuditi" cut it: nothing more is said
        # A resumed reply cut in its first sentence starts with "Dicevo:" already (13/11).
        rest = cut.rest.removeprefix(RESUME_PREFIX).lstrip()
        log.info("Riprendo la risposta interrotta: %r", rest[:60])
        inter.info["resumed"] = True
        self._reply_parts = []

        async def text() -> AsyncIterator[str]:
            yield f"{RESUME_PREFIX} {rest}"

        await self._speak_reply(text(), inter, self._on_resume_audio, resumed=True)
        if cut.handle is not None:
            self.responder.reply_cut(self._heard_in_all(cut), handle=cut.handle)
        if self._cut is not None:
            # Cut again: still the answer to the request it was judged on, not to this one.
            self._cut = replace(
                self._cut, unsure=cut.unsure, resumed=True, story=self._story_rest(cut)
            )

    def _heard_in_all(self, cut: CutReply) -> list[str]:
        """What the user heard of a resumed reply: the pieces before the one said again, then what
        started playing after "Dicevo:".
        shortcut: one resume; a reply cut again and resumed again loses the words before its
        first cut (and keeps its "Dicevo:"), upgrade when a real session shows it."""
        prefix = RESUME_PREFIX
        again = [p.removeprefix(prefix).strip() for p in self.speaker.played]
        return [*cut.played[:-1], *again]

    def _on_resume_audio(self) -> None:
        """The resumed reply can be cut again, like any other."""
        self._reset_barge_listener()
        self._set_state(State.SPEAKING)

    async def _echoed(self, stream: AsyncIterator[str]) -> AsyncIterator[str]:
        async for chunk in stream:
            self._reply_parts.append(chunk)  # its echo is recognised like any reply's
            yield chunk

    async def announce(self, text: str) -> None:
        """Say something of Claudio's own (e.g. "ready" at startup) between two requests,
        never over one."""
        while not self.free or self._silenced():  # off: after turn-on
            await asyncio.sleep(0.05)
        suspended = self._suspend_session()  # no await since `free`
        try:
            await self._sound(self.speaker.speak(_fixed_reply(text)))
        except Exception:
            log.exception("Avviso a voce non riuscito")
        finally:
            self.wake.reset()
            self._resume_session(suspended)

    async def _marked(self, stream: AsyncIterator[str], inter: Interaction) -> AsyncIterator[str]:
        parts: list[str] = []
        try:
            async for chunk in stream:
                inter.mark("first_text")
                parts.append(chunk)
                self._reply_parts.append(chunk)
                # At each chunk: the speaker may leave this stream open for good ("basta").
                inter.info["reply"] = joined_reply(parts)
                yield chunk
        finally:
            if parts:  # what was said, also when "basta" cut it short (session log, metrics)
                inter.info["reply"] = joined_reply(parts)

    def _mark_first_audio(self, inter: Interaction) -> None:
        inter.mark("first_audio")
        # Written straight in: mark() keeps the first occurrence, and so must this.
        inter.marks.setdefault("first_audible", inter.clock() + self.speaker.first_sound_delay_s)

    def _on_first_audio(self, inter: Interaction) -> None:
        self._mark_first_audio(inter)
        self._barge_pending = None
        if not self._listens_while_thinking:  # else a phrase may be under way: keep hearing it
            self._reset_barge_listener()
        self._listens_while_thinking = False  # from here the reply itself is what listens
        self._set_state(State.SPEAKING)

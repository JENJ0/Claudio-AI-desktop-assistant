"""The phrase being listened to: its end, its transcription and what to do with it."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from claudio.assistant.core import Core
from claudio.assistant.kinds import (
    CONTINUE_COMMAND,
    DEAF_JOIN_S,
    ECHO_GRACE_MS,
    ECHO_MARGIN_DB,
    ECHO_VOICE_MS,
    NOT_FOR_ME,
    OTHER_HEARINGS,
    BargeIn,
    CutReply,
    State,
    _distinct,
    _fixed_reply,
    _no_reply,
    _second_opinion,
)
from claudio.audio.reply_echo import BRIDGE_FRAMES, recent_stretch
from claudio.audio.vad import EndpointEvent
from claudio.audio.watch import loudest_dbfs
from claudio.config import NoiseSettings
from claudio.intake import (
    ANYWHERE,
    BARGE_IN,
    CONVERSATION,
    FOLLOW_UP,
    GUESSED_DROPS,
    NEVER_GUESSED,
    Decision,
    Doubt,
    Heard,
    Hearing,
    Kind,
    Recovery,
    Segment,
    Verdict,
    answer_close,
    unsure,
)
from claudio.metrics import Interaction
from claudio.resume import ends_the_reply
from claudio.router.normalizer import (
    GREETINGS,
    heard_wake_word,
    normalize,
    only_wake_words,
    split_at_wake_word,
)
from claudio.wakeword.verifier import clipped_name

log = logging.getLogger("claudio.app")


class Listening(Core):
    def _on_listen(self, frame: np.ndarray, own: bool = False) -> None:
        """`own`: CLAUDIO's own sound may be in the frame. A window that opened after CLAUDIO
        spoke (the conversation, the answer to "Confermi?") does not hear it: the end of the
        reply, or the question's beep, is still in the room. After a wake word, or the name
        alone said in the conversation window, the user may already be talking over the beep: that
        phrase is heard whole."""
        assert self._interaction is not None
        window = self._interaction.info.get("wake_word")
        if window == FOLLOW_UP:
            own = own and self.own_sound.own_for_answer  # the answer window has a shorter tail
        name_again = window == CONVERSATION and "relisten" in self._interaction.info
        if own and window in (CONVERSATION, FOLLOW_UP) and not name_again:
            if not self.endpointer.started:
                self._deaf.append(frame)  # kept: the phrase may have begun in it
            return
        frames = [frame]
        if window in (CONVERSATION, FOLLOW_UP) and not self._listened:  # its first frame heard
            frames = [*self._deaf_voice_kept(self._interaction), frame]
        for heard in frames:
            if self.state is not State.LISTENING:  # the phrase already ended
                break
            self._hear(heard)

    def _hear(self, frame: np.ndarray) -> None:
        """One frame the window listens to: the Endpointer, and what its event starts."""
        assert self._interaction is not None
        if not self.endpointer.started:
            self._listened += len(frame)
        event = self.endpointer.process(frame)
        # The state while it is heard, before the router: "spegniti" is said while on.
        self._interaction.off = self.system.off
        if event is EndpointEvent.START:
            self._interaction.mark("speech_start")
            self._join_deaf(self._interaction)
            if self._interaction.info.get("wake_word") == CONVERSATION:
                # The session outlasts a switch of microphone: the one that hears the phrase.
                self._heard_on, self._heard_gain = self._microphone(), self._gain_db()
                self.responder.prepare()  # no wake word in the conversation window
                sr = self.endpointer.sample_rate
                self._interaction.info["listened_ms"] = round(self._listened * 1000 / sr)
        elif event is EndpointEvent.TIMEOUT:
            self._give_up()
        elif event is EndpointEvent.END:
            now = self.clock()
            # The phrase really ended when the trailing silence began.
            self._interaction.marks["speech_end"] = now - self.endpointer.trailing_silence_s
            self._interaction.marks["endpoint"] = now
            self._held.clear()
            self._set_state(State.TRANSCRIBING)
            self._listen_while_thinking()
            self._task = asyncio.create_task(self._handle_utterance(self.endpointer.audio()))

    def _join_deaf(self, inter: Interaction) -> None:
        """The phrase began while the conversation window was still deaf (the reply's tail:
        echo_tail_ms goes mostly on the speakers' delay, 0.17-0.41 s on 30/10).
        When the voice was there as soon as the window listened, the loud end of the deaf
        frames is its start. Only a voice louder than CLAUDIO's echo can be: the reply's end
        never goes to Whisper. Not when the window heard its deaf voice already, over the
        echo measured (_deaf_voice_kept), and never in the one that answers "Confermi?"."""
        if not self._deaf:
            return
        frames = list(self._deaf)
        self._deaf.clear()
        self._deaf_heard = np.concatenate(frames).astype(np.float32) / 32768.0
        sr = self.endpointer.sample_rate
        if inter.info.get("wake_word") != CONVERSATION or self._listened > DEAF_JOIN_S * sr:
            return  # an answer, or a voice that began later: the deafness hid nothing of it
        if inter.info.get("deaf_kept_ms"):
            return
        voice = self._loud_end(frames)
        if not voice.size:
            return
        self.endpointer.prepend(voice)
        inter.info["deaf_joined_ms"] = round(len(voice) * 1000 / sr)
        log.info("La frase era cominciata mentre non ascoltavo: tengo anche quell'audio")

    def _loud_end(self, frames: list[np.ndarray]) -> np.ndarray:
        """The last frames, back to the first that is not a voice at the microphone: louder,
        before the gain, than barge_in_min_dbfs and the reply's echo level (float32)."""
        floor = self.barge_in.min_dbfs if self.barge_in is not None else BargeIn.min_dbfs
        echo = self._echo_level(self.barge_in, self._sound_output)
        if echo is not None:
            floor = max(floor, echo + ECHO_MARGIN_DB)
        kept: list[np.ndarray] = []
        for frame in reversed(frames):
            if self._before_gain(loudest_dbfs(frame)) < floor:
                break
            kept.append(frame.astype(np.float32) / 32768.0)
        return np.concatenate(kept[::-1]) if kept else np.zeros(0, dtype=np.float32)

    def _voice_before(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        """Of the frames heard before the phrase over the question going on, those as loud as a
        voice at the microphone (barge_in_min_dbfs, before the gain): a «no» that stopped before
        «va bene» began, which never reaches the floor (it raised it), counts as voice lost
        («il no conta»)."""
        if self.barge_in is None:
            return []
        floor = self.barge_in.min_dbfs
        return [f for f in frames if self._before_gain(loudest_dbfs(f)) >= floor]

    def _deaf_voice_kept(self, inter: Interaction) -> list[np.ndarray]:
        """A window's deaf frames to hear before its first frame heard: the
        most recent stretch clearly over the question's echo, before the gain (ReplyEcho), so
        a voice that goes on and a «sì» that ended while deaf are heard whole. In the session,
        all of them from the first clearly over the reply's echo: a request needs its first
        word and its pauses (22/12: a «Claudio, stop» lost in the reply's tail). Before the deaf
        frames, the phrase over the question still going when it ended. The audio before
        and after the stretch is lost (deaf_answer: a «no» after a «sì» counts), with the
        voice heard before that phrase. Nothing ([]) without a measured echo, on a microphone
        and output pair whose echo the 17/11 measurement never covered, or off."""
        floor = self._deaf_floor(self._sound_output)  # the question's, as its answer tail
        going, self._going = self._going, []
        heard_before, self._going_before = self._going_before, []
        # shortcut: _deaf keeps only the last DEAF_FRAMES (0.96 s): a longer deaf start would
        # join `going` to audio that does not follow it, and the bridge could cross the hole.
        # Deaf starts are 7 frames or less today; upgrade if the answer tail ever grows past it.
        frames = [*going, *self._deaf]
        if not frames or self.system.off:
            return []
        stretch = range(0)
        if floor is not None:
            levels = [self._before_gain(loudest_dbfs(frame)) for frame in frames]
            # Heard over the question, `going` has a floor of its own: its levels, down by as much.
            over = self._going_floor(self._sound_output)
            higher = 0.0 if over is None else over - floor
            levels[: len(going)] = [level - higher for level in levels[: len(going)]]
            stretch = recent_stretch(levels, floor, BRIDGE_FRAMES)
            if stretch and inter.info.get("wake_word") == CONVERSATION:
                first = next(i for i, level in enumerate(levels) if level >= floor)
                stretch = range(first, len(frames))
        kept = frames[stretch.start : stretch.stop]
        lost = [*frames[: stretch.start], *frames[stretch.stop :]]  # a «no» after it counts
        kept_ms = round(sum(map(len, kept)) * 1000 / self.endpointer.sample_rate)
        if floor is not None:
            inter.info["deaf_kept_ms"], inter.info["deaf_floor_dbfs"] = kept_ms, round(floor, 1)
        if kept or going:  # else the deaf audio is all lost, as _deaf_audio() reads it
            lost = [*self._voice_before(heard_before), *lost]
            audio = np.concatenate(lost) if lost else np.zeros(0, dtype=np.int16)
            self._deaf_lost = audio.astype(np.float32) / 32768.0
        if kept and stretch.start < len(going):
            inter.info["over_question"] = True
        if kept:
            log.info(
                "Tengo la frase cominciata mentre non ascoltavo (%d ms, sopra %.0f dBFS)",
                kept_ms,
                floor,
            )
        return kept

    async def _handle_utterance(self, audio: np.ndarray) -> None:
        inter = self._interaction
        assert inter is not None
        outcome = "ok"
        follow_up = False
        self._dropped_in_session = False
        self._interrupted = False
        self._takeover = None
        self._back_to_rest = False
        self._pending_rest = None
        # Not reset (asked_question reads it): a row takes the route only if this request
        # assigned a new one.
        route_before = self.responder.last_route
        # The reply before: the conversation window may be hearing its echo.
        self._said, self._reply_parts = "".join(self._reply_parts), []
        cut, self._cut = self._cut, None
        carried, self._carried = self._carried, None
        try:
            text, segments = await self._hear_phrase(audio, inter)
            decision = await self._decide(audio, text, inter, segments)
            outcome = decision.kind.value
            if decision.kind is Kind.RELISTEN:
                self._cut, cut = cut, None  # still the same request
                self._carried = carried
                self._relisten(inter, segments)
                return
            if decision.kind is Kind.CONTINUE:
                self._cut, cut = cut, None  # still the same request
                self._carried = carried
                self._continue(inter, audio, text)
                return
            if decision.dropped:
                inter.info["dropped"] = True  # not for the chat's archive
                self._log_drop(decision, inter)
                self._dropped_in_session = self._session_open()
                if self._dropped_in_session:
                    if self._answering(inter):  # the question is over: the user must hear it
                        self._beep("cancel")
                # A false wake ends in silence, unless it is where an open session closes.
                elif decision.kind is not Kind.FALSE_WAKE or self._session_until is not None:
                    await self._beep_now("cancel")
                return
            reply = await self._reply_to(decision, audio, segments, inter)
            # The reply this request cut, read to its end; or the story a cut local answer carried.
            resume = await self._unsaid(cut) or carried
            self._pending_rest = resume if self._story_rest(resume) else None
            if self._stop_before_reply:  # "basta" while Whisper worked: nothing is asked or said
                outcome = "stopped"
                if self._stop_closes is None:  # else the session's end decides the beep
                    await self._beep_now("cancel")
                return  # the reply is not started: the router and Claude never run
            cut = None
            self._set_state(State.RESPONDING)  # the listener armed at TRANSCRIBING goes on
            await self._speak_reply(
                reply, inter, on_first_audio=lambda: self._on_first_audio(inter)
            )
            outcome = self._reply_outcome(outcome)  # before the beep: it may be cancelled
            if outcome == "stopped" and self._stop_closes is None:
                await self._beep_now("cancel")
            # A confirmation question ("Confermi?"): the answer comes without the wake word.
            # A question that needs the name gets no window that does without it.
            follow_up = (
                self.responder.awaiting
                and not self.responder.name_needed
                and not self._interrupted
                and not self._silenced()
            )
            ok = outcome == "ok" and not follow_up and self._takeover is None
            await self._go_on(resume, decision.text, inter, route_before, ok)
        except Exception:
            outcome = "error"
            log.exception("Errore durante la richiesta")
            try:
                await self._beep_now("error")
            except Exception:
                log.exception("Impossibile riprodurre il segnale di errore")
        finally:
            if cut is not None:  # the request was dropped: the cut reply is not resumed
                cut.stream.cancel()
            if outcome not in (Kind.RELISTEN.value, Kind.CONTINUE.value):
                await self._close_request(inter, outcome, follow_up, route_before)

    async def _go_on(
        self,
        resume: CutReply | None,
        request: str,
        inter: Interaction,
        route_before: dict[str, Any],
        ok: bool,
    ) -> None:
        """What comes after the answer: "continua" says the missing text, a local answer given
        over a cut reply goes back to it ("Dicevo"), anything else keeps it for "continua"."""
        self._pending_rest = None  # from here it is resumed or kept in `_unsaid_rest`
        barge = self.barge_in
        if self.system.off:
            self._unsaid_rest = None  # nothing is kept while off
        if barge is None:
            return  # nothing is cut without it: nothing to go on with
        route = self.responder.last_route
        mine = route is not route_before  # else this request never reached the router
        if mine and route.get("command") == CONTINUE_COMMAND:
            rest, self._unsaid_rest = self._unsaid_rest, None
            if rest is not None and ok:
                await self._resume_reply(rest, request, inter, barge.rest_s)
            return
        # A question to Claude in between leaves the rest to "continua" (13/11).
        if resume is None:
            return
        local = mine and route.get("route") in ("local", "memory")
        if resume.dropped:
            if local and ok:
                await self._say_dropped(inter)
        elif local and ok and not resume.unsure:
            if self._unsaid_rest is resume:
                self._unsaid_rest = None  # a carried story: said now, not again with "continua"
            await self._resume_reply(resume, request, inter, barge.resume_s)
        elif not (self.system.off or ends_the_reply(request)) and self._story_rest(resume):
            if resume.unsure:
                # The answer to a phrase Whisper doubted never goes on by itself (30/10: "Dicevo:
                # Non è chiaro cosa intendi..." after a misheard "chiudi la chat"): only "continua".
                log.info("Risposta a una frase incerta: la riprendo solo con «continua»")
            elif local and self._takeover is not None:
                self._carried = resume  # this local answer was cut: the next request goes back
            self._unsaid_rest = resume

    async def _hear_phrase(
        self, audio: np.ndarray, inter: Interaction
    ) -> tuple[str, list[Segment]]:
        """The phrase as Whisper heard it: its text and Whisper's confidence in it. The Whisper
        lock is free again on return (_decide's passes take it themselves)."""
        self._candidates = None
        known, self._known_text = self._known_text, None
        continued, self._continued = self._continued, None
        if not self.endpointer.extended:
            continued = None  # left over from a phrase that ended another way
        async with self._stt_lock:
            if continued is not None and not self.endpointer.spoke_again:
                # Nothing more was said: the same phrase, no second Whisper pass.
                text = continued
                segments = list(self.stt_segments()) if self.stt_segments is not None else []
            elif known is not None:
                text, segments = known, []
            else:
                text = await asyncio.to_thread(self.transcriber.transcribe, audio)
                inter.whisper_prompt = getattr(self.transcriber, "last_prompt", "")
                segments = list(self.stt_segments()) if self.stt_segments is not None else []
                if inter.info.get("wake_word") == ANYWHERE:
                    text = self._command_in(text) or text
                # Off, the only command understood is "accenditi": the closed list looks
                # for that one (30/10: "Dai, accenditi." was the second transcription of an
                # attempt dropped as "Grazie a te.").
                text = await self._closed_list(audio, text, inter)
        inter.mark("stt_done")
        inter.info["text"] = text
        log.info("Trascritto: %r", self._kept(text))
        text = self._drop_echo_before_name(text, inter)
        if "closed_list_from" in inter.info:
            segments = []  # a known command now: the first pass's doubts no longer apply
        return text, segments

    def _drop_echo_before_name(self, text: str, inter: Interaction) -> str:
        """A request born from an interruption starts on the echo of the reply ("Ciao anche a te.
        Ehi Claudio."): what comes before the name, when the reply has just said it, is left out.
        Never when a local command understands the phrase or what is left: the cut makes none."""
        if inter.info.get("wake_word") != BARGE_IN or "relisten" in inter.info:
            return text  # after the relisten the audio is new: it has no echo to cut
        if self.responder.awaiting:
            return text  # a yes or a no to the open question may look like its words
        before, rest = split_at_wake_word(text)
        understands = self.responder.understands
        if not before or not self._is_echo(before, self._said):
            return text
        if understands(text) or understands(rest):
            return text
        # Only the name is left: it is the whole request unless a greeting leads it ("Ehi Claudio").
        if (
            only_wake_words(rest)
            and normalize(rest.split()[0], drop_fillers=False) not in GREETINGS
        ):
            return text
        log.info("Tolgo l'eco della risposta prima del nome: %r", self._kept(before))
        inter.info["echo_before_name"] = self._kept(before)
        inter.info["text"] = rest
        return rest

    async def _reply_to(
        self,
        decision: Decision,
        audio: np.ndarray,
        segments: Sequence[Segment],
        inter: Interaction,
    ) -> AsyncIterator[str]:
        """The reply to the phrase, not started yet: the router only runs once it is read. The
        one place where a request reaches the router."""
        if decision.kind is Kind.ASK:  # "Hai detto: ...?": the answer comes next
            if self._silenced():  # off meanwhile: nothing is asked
                self.responder.cancel_pending()
                return _no_reply()
            return _fixed_reply(decision.text)
        if not self.system.off:  # off: nothing goes to Claude, no n-best pass for it
            await self._tell_hearing(audio, decision.text, segments, inter)
        if not self.system.off:  # read again: the tray may have switched it off meanwhile
            self._tell(self._heard_listeners, decision.text)
        return self.responder.respond(decision.text, named=decision.named)

    def _reply_outcome(self, outcome: str) -> str:
        """`outcome`, unless the route or a barge-in says the reply ended another way."""
        route = self.responder.last_route
        if route.get("route") == "off":
            return "off"  # only "accenditi" is answered, without a sound otherwise
        if route.get("command") in ("stop", "end_session") or self._stop_before_reply:
            return "stopped"  # "basta" to a silent Claudio, or before the first word
        if route.get("silent"):
            return NOT_FOR_ME
        return "interrupted" if self._interrupted else outcome

    async def _decide(
        self,
        audio: np.ndarray,
        text: str,
        inter: Interaction,
        segments: Sequence[Segment],
    ) -> Decision:
        """`_decide_phrase`, then the reference level of the answers to come. Every phrase
        decided while no question was waiting (read before deciding: a recovered ASK opens one)
        replaces it: with its own level if the decision is a request (ANSWER, a recovered
        command, ASK), else with None (a window echo, noise, a barge-in, no level). A phrase
        decided while a question waits never touches it."""
        awaiting = self.responder.awaiting
        decision = await self._decide_phrase(audio, text, inter, segments)
        if not awaiting:
            self._request_level = self._level_of_request(decision, inter.info)
        if not decision.dropped and heard_wake_word(text):
            self._others_talking = False  # called by name: the user is talking to him again
        return decision

    async def _decide_phrase(
        self,
        audio: np.ndarray,
        text: str,
        inter: Interaction,
        segments: Sequence[Segment],
    ) -> Decision:
        """The request filter's decision. A false wake gets one more chance: the request may
        have been said after a pause, with the name only in the wake word audio. A short
        phrase no command understands gets Whisper's second opinion, then Claude's guess."""
        info = inter.info
        stats = self.endpointer.stats() if self.endpointer.started else None
        speech_dbfs = stats["speech_dbfs"] if stats is not None else None
        voice_ms: int | None = None
        # A resumed phrase began with audio whose voice the endpointer never counted.
        if stats is not None and not self.endpointer.resumed:
            voice_ms = int(stats["voice_ms"])
        relistened = "relisten" in info
        heard = Heard(
            wake_word=str(info.get("wake_word", "")),
            relistened=relistened,
            continued="continued_from" in info,
            cut=self.endpointer.cut and not self.system.off,  # off: no more of the room is kept
            # A name found at rest by Whisper alone counts for its own phrase: the one after a
            # lone name passes on Whisper's confidence (name_sure).
            second_chance="second_chance" in info
            and not (relistened and info.get("wake_word") == ANYWHERE),
            name_scored="name_scored" in info,
            speech_dbfs=speech_dbfs,
            segments=segments,
            deaf_voice_ms=self._deaf_voice_before_answer(info),
            below_request_db=self._below_request(speech_dbfs),
            voice_ms=voice_ms,
            prompt=inter.whisper_prompt,
            over_question="over_question" in info,
            others_talking=self._others_talking,
        )
        if heard.below_request_db is not None:
            info["below_request_db"] = round(heard.below_request_db, 1)
        if segments:  # for tuning the noise filter on real logs
            info["stt_no_speech"] = round(max(s.no_speech_prob for s in segments), 3)
            info["stt_logprob"] = round(min(s.avg_logprob for s in segments), 3)
        heard = replace(heard, name_sure=self._relistened_sure(info, heard))
        decision = self.intake.decide(text, heard, self.responder)
        if decision.kind is Kind.FALSE_WAKE and await self._name_before(inter):
            heard = replace(heard, name_heard=True)
            decision = self.intake.decide(text, heard, self.responder)
        # The name counts when the wake audio held it, not only the transcript (a lone "Claudio."
        # before the request, a near miss Whisper heard, a check of the wake word).
        named = heard.name_sure or heard.name_heard or heard.second_chance
        echo = self._window_echo(text, decision, heard, info)
        if echo and self._measured_pair(self._sound_output):
            # On trial (22/12): it dropped the user's "chiudi la barra" after "Ecco la barra.".
            # Where the echo was never measured it stays: "Apro la calcolatrice." opened it again
            # and again. If CLAUDIO ever answers himself (like_reply in metrics.jsonl), the
            # second opinion is to ask "Hai detto: ...?" instead.
            info["like_reply"] = True
            log.info("Somiglia alla mia risposta, ma qui l'eco non torna: %r", self._kept(text))
            echo = False
        if echo and not decision.dropped:
            log.info("La mia voce nel microfono dopo la risposta, la ignoro: %r", self._kept(text))
            return Decision(Kind.NOT_REQUEST, text, "echo")
        if decision.reason and not decision.dropped and decision.kind is not Kind.CONTINUE:
            info["intake"] = decision.reason  # quiet_answer, deaf_answer, unsure_yes: not counted
            log.info("Risposta non sentita (%s), la scarto: %r", decision.reason, self._kept(text))
        cut = "echo_before_name" in info and "relisten" not in info  # its audio still has the echo
        if not echo and not cut and self._may_recover(decision, heard):
            recovered = await self._recover_command(audio, decision.text, inter)
            if recovered is not None:
                return replace(recovered, named=named)
        if decision.dropped:
            # A cut phrase gets no guess: its segments are the whole phrase's, echo included.
            recovery = (None if cut else await self._recover(decision, heard, inter)) or decision
            return replace(recovery, named=named)
        return replace(decision, named=named)

    def _below_request(self, speech_dbfs: float | None) -> float | None:
        """For an answer (a question is waiting): how far under the reference request it is,
        both before the gain they were captured at, on the same microphone. None for any other
        phrase, or when there is no reference (answer_close then uses the fixed floor)."""
        if not self.responder.awaiting or self._request_level is None or speech_dbfs is None:
            return None
        microphone, request_dbfs = self._request_level
        if microphone != self._heard_on:
            return None
        return request_dbfs - (speech_dbfs - self._heard_gain)

    def _level_of_request(
        self, decision: Decision, info: dict[str, Any]
    ) -> tuple[str | None, float] | None:
        """Microphone and level (before the gain) of a request; None when it is not one."""
        if (
            decision.kind not in (Kind.ANSWER, Kind.ASK)
            or info.get("wake_word") == BARGE_IN
            or not self.endpointer.started
        ):
            return None
        speech_dbfs = self.endpointer.stats()["speech_dbfs"]
        if speech_dbfs is None:
            return None
        return self._heard_on, speech_dbfs - self._heard_gain

    def _relistened_sure(self, info: dict[str, Any], heard: Heard) -> bool:
        """The name of a lone-name phrase counts over an open question only if Whisper was sure
        of it: a hallucinated "Ehi Claudio." must not cancel the question."""
        if not heard.relistened or heard.name_scored:  # a scored name is a weaker one
            return False
        noise = self.intake.noise or NoiseSettings()
        sure = info.get("relisten_logprob", 0.0) >= noise.name_min_logprob
        return sure or not self.responder.awaiting

    def _window_echo(
        self, text: str, decision: Decision, heard: Heard, info: dict[str, Any]
    ) -> bool:
        """The end of the reply, still in the room when the conversation window opened (a
        speaker slower than measured): only a short phrase heard at once."""
        return (
            heard.wake_word == CONVERSATION
            and decision.kind is not Kind.CONTINUE
            and not self.responder.awaiting  # "sì" to "Confermi?" may be in the question
            and info.get("listened_ms", 0) <= ECHO_GRACE_MS
            and self.endpointer.stats()["voice_ms"] <= ECHO_VOICE_MS
            and self._is_echo(text, self._said)
        )

    def _may_recover(self, decision: Decision, heard: Heard) -> bool:
        """Worth Whisper's second opinion: a phrase about to go to Claude or to be dropped as
        no request, said close to the microphone, with Claudio on and awake and no question
        waiting for its answer. Never a voice far away (the TV), nor silence."""
        if (
            self.command_recovery is None
            or self.system.off  # off: one Whisper pass, for "accenditi" only
            or self.responder.awaiting  # a yes or a no: no command to look for
            # Claude just asked something: "Pasta." is the answer, not a misheard "basta".
            or self.responder.answer_expected
            # A memory request ("dimenticalo", "cosa ricordi di Anna?") is the router's, not
            # a misheard command: the recovery only knows the commands.
            or self.responder.understands(decision.text)
        ):
            return False
        if decision.kind is not Kind.ANSWER and (
            decision.kind not in GUESSED_DROPS or decision.reason in NEVER_GUESSED
        ):
            return False
        noise = self.intake.noise
        return noise is None or answer_close(heard, noise)

    async def _recover_command(
        self, audio: np.ndarray, text: str, inter: Interaction
    ) -> Decision | None:
        """Whisper's second opinion on a short phrase no command understands: the command it
        proposes, done at once (ANSWER) or asked about first ("Hai detto: ...?", ASK), None
        when there is none (stt/recovery.py, ~0.2 s, free). Any phrase can come through here,
        e.g. one said over Claudio's reply once put back together (reliability iteration, 2.2).
        It takes the Whisper lock itself: never call it holding it. Whether the phrase is worth
        it (not the echo, not an answer, not while off) is the caller's: see _may_recover()."""
        recovery = self.command_recovery
        if recovery is None or not recovery.wants(text):
            return None
        start = self.clock()
        try:
            async with self._stt_lock:
                found = await asyncio.to_thread(recovery, audio, text)
        except Exception:
            log.exception("Seconda opinione di Whisper non riuscita")
            return None
        if found is None:
            return None
        inter.info.update(found.info, recovery_ms=round((self.clock() - start) * 1000))
        if found.verdict is Verdict.ACT:
            log.info("Seconda opinione: %r era %r", text, found.text)
            inter.info.update(recovered_from=text, text=found.text)
            return Decision(Kind.ANSWER, found.text, "recovered")
        if found.verdict is Verdict.ASK:
            log.info("Seconda opinione incerta: %r, forse %r", text, found.text)
            inter.info["recovered_from"] = text  # not Haiku's guess, in the session log too
            return Decision(Kind.ASK, self.responder.propose(found.text), "recovered")
        log.info("Seconda opinione: %r, Whisper propone %r: scartata", text, found.text)
        return None

    async def _recover(
        self, decision: Decision, heard: Heard, inter: Interaction
    ) -> Decision | None:
        """A phrase about to be dropped may be a command Whisper misheard ("Spenditi." in the
        conversation window, "Audio Bust." after a reply): Claude's guess turns it into the
        command (sure enough), into "Hai detto: ...?" (not sure) or leaves the drop. The
        echo of Claudio's own voice, a voice far away and silence are never guessed."""
        if (
            self.guess is None
            or decision.kind not in GUESSED_DROPS
            or decision.reason in NEVER_GUESSED
        ):
            return None
        text = decision.text
        doubt = self._doubt(text, decision.reason, heard, inter, self._other_hearings(text))
        return (await self._guess_decision(doubt, "guessed", inter))[0]

    def _doubt(
        self,
        text: str,
        reason: str,
        heard: Heard,
        inter: Interaction,
        alternatives: tuple[str, ...],
    ) -> Doubt:
        """What is known about a phrase Claude is asked to read (a drop's guess)."""
        noise = self.intake.noise
        return Doubt(
            text=text,
            reason=reason,
            alternatives=alternatives,
            wake_word=str(inter.info.get("wake_word", "")),
            wake_score=float(inter.info.get("wake_score", 0.0)),
            name_heard=heard.name_heard or heard_wake_word(text) or clipped_name(text),
            close=(
                None if heard.speech_dbfs is None or noise is None else answer_close(heard, noise)
            ),
            logprob=min((s.avg_logprob for s in heard.segments), default=None),
            said_before=self._said,
        )

    async def _guess_decision(
        self, doubt: Doubt, reason: str, inter: Interaction
    ) -> tuple[Decision | None, Recovery | None]:
        """Haiku's reading of `doubt` as a Decision: the command done (ANSWER) or asked about
        first (ASK). None when it fails or the verdict is a drop; the Recovery is also returned
        (None: no call), for a reading no command matches."""
        assert self.guess is not None
        try:
            recovery = await self.guess(doubt)
        except Exception:
            log.exception("Ipotesi sulla frase incerta non riuscita")
            return None, None
        if recovery is None:
            return None, None
        inter.info.update(recovery.info)
        if recovery.verdict is Verdict.ACT:
            inter.info["guessed_from"] = doubt.text
            return Decision(Kind.ANSWER, recovery.said, reason), recovery
        if recovery.verdict is Verdict.ASK:
            inter.info["guessed_from"] = doubt.text
            return Decision(Kind.ASK, recovery.question, reason), recovery
        return None, recovery

    def _other_hearings(self, text: str) -> tuple[str, ...]:
        """Whisper's other guesses from the closed list, when it ran (no extra pass)."""
        return _distinct(text, self._candidates or (), OTHER_HEARINGS)

    def _log_drop(self, decision: Decision, inter: Interaction) -> None:
        text = self._kept(decision.text)
        if decision.kind is Kind.FALSE_WAKE:
            log.info("Wake word non confermata da Whisper, ignoro: %r", text)
        elif decision.kind is Kind.NOT_REQUEST:
            # Heard without the wake word: the TV or someone else talking, not a request.
            log.info("Non è una richiesta (%s), la lascio cadere: %r", decision.reason, text)
        elif decision.kind is Kind.NOISE:
            inter.info["drop_reason"] = "noise"
            inter.info["noise"] = decision.reason
            log.info("Rumore scambiato per parole (%s), ignoro: %r", decision.reason, text)

    async def _name_before(self, inter: Interaction) -> bool:
        """The request was said after a pause ("Hey Claudio" ... beep ... "come ti chiami?"):
        its transcript has no name, so Whisper listens to the wake word itself (~100 ms, only
        on requests that are not commands). "Hey, ciao" there is still a false wake."""
        if self.second_chance is None or not self._wake_audio.size or self.system.off:
            return False
        start = self.clock()
        try:
            async with self._stt_lock:
                text = (await asyncio.to_thread(self.second_chance, self._wake_audio)).text
        except Exception:
            log.exception("Verifica della wake word non riuscita")
            return False
        inter.info["wake_check_ms"] = round((self.clock() - start) * 1000)
        inter.info["wake_check"] = text
        if heard_wake_word(text):
            log.info("Nome sentito prima della richiesta: %r", text)
            return True
        return False

    async def _closed_list(self, audio: np.ndarray, text: str, inter: Interaction) -> str:
        """The first of Whisper's n-best transcriptions that a command understands with the
        verb heard, when the best one is not understood; `text` when none is (or there is
        nothing to fix): "chiudi chrome" never becomes "apri chrome", Claude gets it as heard."""
        if self.closed_list is None or not self.intake.wants_closed_list(text, self.responder):
            return text
        start = self.clock()
        try:
            candidates = await asyncio.to_thread(self.closed_list, audio)
        except Exception:
            log.exception("Lista chiusa non riuscita")
            return text
        self._candidates = candidates
        inter.info["closed_list_ms"] = round((self.clock() - start) * 1000)
        found = next((c for c in candidates if c != text and self._corrects(text, c)), None)
        if found is None:
            return text
        log.info("Lista chiusa: %r -> %r", self._kept(text), found)
        inter.info["closed_list_from"] = self._kept(text)
        return found

    def _corrects(self, text: str, candidate: str) -> bool:
        """`candidate` is understood and keeps the verb of `text`. A correction never closes
        the session: Whisper makes up "Grazie." on noise."""
        if not self.responder.understands(candidate) or self.responder.closes_session(candidate):
            return False
        if self.responder.keeps_verb(text, candidate):
            return True
        log.info(
            "Lista chiusa: %r scartata, cambia il verbo o perde il «non» di %r",
            self._kept(candidate),
            self._kept(text),
        )
        return False

    async def _tell_hearing(
        self,
        audio: np.ndarray,
        text: str,
        segments: Sequence[Segment],
        inter: Interaction,
    ) -> None:
        """Before the reply: how sure Whisper was. Only a request for Claude that Whisper
        doubted gets the note and the alternatives ("apri la cartella desi" -> also heard
        "apri la cartella Tesi", and the second opinion's proposal; with `alternatives` = 0 only the
        note); a local command or a yes/no never pays the extra pass.
        Also whether it was said to Claudio: in the conversation window, as an answer or over
        the reply, without the name, it may be the TV (the memory then asks first). And whether
        it may be for somebody else in the room: Claude may then stay silent."""
        if self.on_heard is None:
            return
        # As transcribed too: a doubtful "Claudio, confermo" gets here as "".
        name = heard_wake_word(text) or heard_wake_word(str(inter.info.get("text", "")))
        addressed = name or (
            inter.info.get("wake_word") not in (CONVERSATION, FOLLOW_UP, BARGE_IN)
            # A lone greeting woke it: not the name.
            and not (self.responder.name_needed and "relisten" in inter.info)
        )
        maybe_others = (
            (inter.info.get("wake_word") == CONVERSATION and not name)
            or inter.info.get("wake_word") == ANYWHERE
        ) and not (
            "relisten" in inter.info  # the request after the name alone
            or self.responder.awaiting
            or self.responder.answer_expected
        )
        hearing = Hearing(addressed=addressed, maybe_others=maybe_others)
        if (
            self.unsure_logprob is not None
            and text
            and unsure(segments, self.unsure_logprob)
            and not self.responder.awaiting
            and not self.responder.understands(text)
        ):
            alternatives = await self._alternatives(audio, text, inter)
            if self.alternatives > 0:
                alternatives += _second_opinion(text, alternatives, inter.info.get("recovery"))
            hearing = hearing._replace(unsure=True, alternatives=alternatives)
            inter.info["stt_unsure"] = True
            if hearing.alternatives:
                inter.info["stt_alternatives"] = list(hearing.alternatives)
            log.info("Whisper insicuro: %r, forse %s", text, list(hearing.alternatives))
        self.on_heard(hearing)

    async def _alternatives(
        self, audio: np.ndarray, text: str, inter: Interaction
    ) -> tuple[str, ...]:
        """Whisper's other guesses, different from `text`: the closed list's, or one more
        n-best pass when it did not run (a long request, a question)."""
        if self.alternatives <= 0 or self.closed_list is None:
            return ()
        candidates = self._candidates
        if candidates is None:
            start = self.clock()
            try:
                async with self._stt_lock:
                    candidates = await asyncio.to_thread(self.closed_list, audio)
            except Exception:
                log.exception("Trascrizioni alternative non riuscite")
                return ()
            inter.info["alternatives_ms"] = round((self.clock() - start) * 1000)
            self._candidates = candidates  # kept for the note to Claude
        return _distinct(text, candidates, self.alternatives)

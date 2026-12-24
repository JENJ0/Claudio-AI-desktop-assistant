"""What the microphone hears while CLAUDIO speaks or thinks: interruptions and echo."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence

import numpy as np

from claudio.assistant.core import Core
from claudio.assistant.kinds import (
    BARGE_PHRASE_MAX_S,
    BARGE_RESTART_S,
    ECHO_MARGIN_DB,
    WHILE_SPEAKING_S,
    BargeIn,
    Going,
    State,
    before_question,
    ends_question,
    question_sentences,
)
from claudio.audio.vad import Endpointer, EndpointEvent
from claudio.echo import echo_around_name, is_echo, recent_reply
from claudio.intake import (
    ANYWHERE,
    BARGE_IN,
    CONVERSATION,
    NoiseSettings,
    Segment,
    content_words,
    echo_of,
)
from claudio.metrics import Interaction
from claudio.router.normalizer import heard_wake_word, loses_not, normalize, said_in
from claudio.safety.confirmation import Answer, parse_answer, says_thanks
from claudio.tts.written import spoken

log = logging.getLogger("claudio.app")


class BargingIn(Core):
    def _on_barge_frame(self, frame: np.ndarray, barge: BargeIn) -> None:
        if self._takeover is not None:  # the reply is stopping: keep the rest of the request
            self._takeover[1].append(frame)
            return
        self._since_check.append(frame)
        ep = barge.endpointer
        event = ep.process(frame)
        if (short := ep.take_short_voice()) is not None and self.state is State.SPEAKING:
            self._note_short_voice(*short, ep.settings.min_speech_ms)
        self._barge_heard.append(frame)
        self._barge_fed += len(frame)
        read = self._barge_fed - len(ep.leftover())  # the samples its VAD has read
        if self.state is State.SPEAKING and self.reply_echo is not None:
            # Before the phrase is judged and the listener starts over: its state for this frame.
            phrase = ep.started or bool(self._barge_slices)
            self.reply_echo.heard(frame, self._gain_db(), ep, phrase)
        if event is EndpointEvent.START:
            if not self._barge_slices:  # a new phrase, not the rest of one
                self._phrase_stop_only = self.state is State.TRANSCRIBING
                self._phrase_from = read - len(ep.audio())
                self._phrase_piece = self._piece_playing()
            self._on_barge_voice(barge)
        elif event is EndpointEvent.TIMEOUT:
            self._barge_reset_at = read
            self._restart_barge(ep)
        elif event is EndpointEvent.END:
            audio, dbfs, cut = ep.audio(), ep.stats()["speech_dbfs"], ep.cut
            self._barge_reset_at = read
            self._restart_barge(ep)
            self._barge_slices.append((audio, dbfs))
            heard = sum(len(a) for a, _ in self._barge_slices)
            if cut and heard < BARGE_PHRASE_MAX_S * ep.sample_rate:
                # The voice goes on: this slice is only checked for "basta", the phrase is
                # judged whole when it ends (30/10: transcribed slice by slice, without the
                # prompt, "Apri la chat." came out "apri la ciotola" and "Grazie a te").
                if not self._barge_checking and self._before_gain(dbfs) >= barge.min_dbfs:
                    self._start_barge_check(audio, barge, dbfs, slice_only=True)
                return
            self._judge_barge_phrase(barge)
        elif self._barge_slices and not ep.started:
            since_cut = len(ep.listened())
            if (
                ep.quiet_s * 1000 >= ep.settings.end_silence_ms
                or since_cut >= BARGE_RESTART_S * ep.sample_rate
            ):
                # After a slice the voice stopped (a pause, not a dip of the VAD), or never came
                # back clearly: the phrase is over, with what was said since the cut.
                self._barge_slices.append((self._since_cut(ep), ep.stats()["speech_dbfs"]))
                self._barge_reset_at = read
                self._restart_barge(ep)
                self._judge_barge_phrase(barge)

    def _note_short_voice(self, length_ms: float, dbfs: float, needed_ms: int) -> None:
        """A voice over the reply that Whisper never hears: the data barge_in_min_speech_ms is
        tuned on (22/12: a «stop» was lost without a trace)."""
        log.info(
            "Voce breve mentre parlo, non la ascolto: %.0f ms (ne servono %d), "
            "%.0f dBFS (%.0f prima del guadagno)",
            length_ms,
            needed_ms,
            dbfs,
            self._before_gain(dbfs),
        )

    def _piece_playing(self) -> str:
        """The piece of the reply playing now ("": nothing plays).
        shortcut: the boundary of an answer over the question (the sentence
        right before it) is early. A piece counts from when its first block goes to the player,
        not when it is heard, and a phrase from its START, 300 ms after the voice began; with
        the fallback voice in groups (Qwen3-TTS, Kokoro: jack_group_chars) the piece before may hold
        more sentences. The session of 19/11 showed two answers begun 1.45 and 0.56 s before
        «Confermi?», over the sentence before (both were lost). Upgrade when a live session
        shows an answer begun earlier still, or a «sì» over the sentence before not meant as one."""
        played = self.speaker.played
        return played[-1] if self.state is State.SPEAKING and played else ""

    def _phrase_going(self, ep: Endpointer) -> Going:
        """The phrase the barge-in listener has open now: the one with a START (its slices
        too), else a voice begun without one yet, with the Endpointer's pre-roll before it, as
        scripts/prova_m_analisi.barge_phrases reads it. Its frames from the one its first sample
        is in."""
        read = self._barge_fed - len(ep.leftover())
        if ep.started or self._barge_slices:
            begin = self._phrase_from
        elif ep.speech_run_s > 0:
            pre_roll = ep.sample_rate * ep.settings.pre_roll_ms // 1000  # as its RingBuffer
            begin = max(read - pre_roll, self._barge_reset_at)
        else:
            return Going([])
        frames: list[np.ndarray] = []
        before: list[np.ndarray] = []  # back to where the listener last started over
        end = self._barge_fed  # where the frame looked at next ends
        for frame in reversed(self._barge_heard):
            if end > begin:
                frames.append(frame)
            elif end > self._barge_reset_at:
                before.append(frame)
            else:
                break
            end -= len(frame)
        head = self._barge_fed - sum(map(len, frames)) - begin  # > 0: it did not fit
        lost_ms = max(head, 0) * 1000 // ep.sample_rate
        return Going(frames[::-1], lost_ms, tuple(before[::-1]))

    def _on_barge_voice(self, barge: BargeIn) -> None:
        """A voice starts over the reply: `barge.mode` says what to do before Whisper hears it."""
        if self.state is not State.SPEAKING:
            return  # nothing is playing yet: only Whisper's words count
        if not self._barge_loud(barge):
            return
        if self._sounds_like_echo(barge):
            return  # no louder than CLAUDIO's own echo: wait for Whisper
        if barge.mode == "stop":
            # Everything heard so far is in the phrase (its slices too): nothing to add.
            self._take_over(self._barge_audio(barge.endpointer.partial()), "", rest=[])
        elif barge.mode == "duck":
            volume = self._duck_volume(barge)
            self.speaker.duck(volume)
            # Before the gain too: the level [conversation] barge_in_min_dbfs is tuned on.
            level = barge.endpointer.stats()["speech_dbfs"]
            log.info(
                "Abbasso la risposta a %.2f: voce a %.0f dBFS (%.0f prima del guadagno)",
                volume,
                level,
                self._before_gain(level),
            )

    def _barge_audio(self, more: np.ndarray) -> np.ndarray:
        """The phrase said over the reply so far: its slices, then `more` (float32)."""
        return np.concatenate([*(a for a, _ in self._barge_slices), more])

    @staticmethod
    def _since_cut(ep: Endpointer) -> np.ndarray:
        """What the barge-in listener heard since its last phrase, trailing silence trimmed
        to ~100 ms, as audio() does."""
        heard = ep.listened()
        keep = len(heard) - round(ep.quiet_s * ep.sample_rate) + ep.sample_rate // 10
        return heard[: max(min(keep, len(heard)), 0)]

    @staticmethod
    def _restart_barge(ep: Endpointer) -> None:
        """A new phrase for the barge-in listener: the samples after the last full window of
        the one that ended go into it, so a cut never leaves a hole in the phrase."""
        rest = ep.leftover()
        ep.reset(timeout_s=WHILE_SPEAKING_S)
        if rest.size:
            ep.process(rest)

    async def _wait_for_checks(self) -> None:
        """The reply ended: the checks of phrases heard earlier still running give their verdict
        first, or a request said then is lost."""
        running, waiting = set(self._checks), self._barge_pending is not None
        if running:
            await asyncio.wait(running)
        if waiting and (chained := set(self._checks) - running):
            # The phrase that waited behind them was fully said before the reply ended: its
            # check too, and no more: a TV going on does not chain further.
            await asyncio.wait(chained)

    async def _going_at_handover(self) -> Going:
        """The reply asked a question, whose answer window opens next. The phrases
        over it are judged first, as at any reply's end; the one still going is not judged
        here: it goes before the window's deaf frames, once."""
        barge = self.barge_in
        if barge is None:
            return Going([])
        await self._wait_for_checks()
        going = Going([]) if self._takeover is not None else self._phrase_going(barge.endpointer)
        self._barge_slices = []
        if going.frames:
            log.info(
                "Frase sopra la domanda ancora in corso: la sento con la risposta (%d ms)",
                sum(map(len, going.frames)) * 1000 // barge.endpointer.sample_rate + going.lost_ms,
            )
        return going

    async def _judge_stranded(self) -> None:
        """The reply ended while a phrase over it was still being said: what was heard of it
        (slices only checked for "basta", a phrase not closed yet) is judged now, as at its
        end. Said to CLAUDIO, it starts the next request without a beep (the person is still
        talking); anything else is left alone, as a phrase over the reply always was."""
        barge = self.barge_in
        if barge is None:
            return
        await self._wait_for_checks()
        ep = barge.endpointer
        if self._takeover is not None or not (self._barge_slices or ep.started):
            self._barge_slices = []
            return
        audio = self._barge_audio(ep.partial() if ep.started else self._since_cut(ep))
        dbfs = max([d for _, d in self._barge_slices] + [ep.stats()["speech_dbfs"]])
        self._barge_slices = []
        self._restart_barge(ep)
        if not audio.size or self._before_gain(dbfs) < barge.min_dbfs:
            return
        try:
            async with self._stt_lock:
                text = await asyncio.to_thread(barge.transcribe, audio)
            if (
                self._takeover is None
                and not self._phrase_stop_only  # begun in Whisper's time: not a new request
                and self._is_talking_to_me(text)
            ):
                # What the listener heard meanwhile is the same phrase going on.
                now = self._barge_audio(ep.partial() if ep.started else ep.listened())
                self._take_over(np.concatenate((audio, now)), text, rest=[])
                self._restart_barge(ep)
            else:
                self._left_alone(dbfs)
                log.info("Sentito mentre parlo, non è per me: %r", self._kept(text))
                # Kept like a phrase judged while the reply played (21:20:12 was not).
                if text and (saved := self._save_rejected(audio, "barge_ignored")):
                    log.info("Salvato in %s (%.0f dBFS)", saved, dbfs)
        except Exception:
            log.exception("Ascolto durante la risposta non riuscito")

    def _judge_barge_phrase(self, barge: BargeIn) -> None:
        """The phrase said over the reply is over: its slices, whole, go to Whisper."""
        slices, self._barge_slices = self._barge_slices, []
        if not slices:
            return
        audio = np.concatenate([a for a, _ in slices])
        dbfs = max(d for _, d in slices)
        if self._before_gain(dbfs) < barge.min_dbfs:
            # Logged with its level: the data barge_in_min_dbfs is tuned on.
            log.info(
                "Voce troppo debole mentre parlo (%.0f dBFS, %.0f prima del guadagno): ignorata",
                dbfs,
                self._before_gain(dbfs),
            )
            return
        if self._barge_checking:
            # Still looking at the last phrase: this one waits its turn, never dropped
            # (28/10: with the echo keeping Whisper busy, some "stop" were lost).
            prev = self._barge_pending
            if prev is not None:
                audio, dbfs = np.concatenate((prev[0], audio)), max(prev[1], dbfs)
            else:
                self._pending_piece, self._pending_request = self._phrase_piece, self._interaction
            self._barge_pending = (audio, dbfs)
            return
        self._start_barge_check(audio, barge, dbfs, piece=self._phrase_piece)

    def _start_barge_check(
        self,
        audio: np.ndarray,
        barge: BargeIn,
        dbfs: float,
        slice_only: bool = False,
        piece: str = "",
    ) -> None:
        """`slice_only`: a piece of a phrase still being said, checked for "basta" alone;
        the frames heard meanwhile still belong to the phrase. A phrase heard while Whisper
        works on the request is also checked for "basta" alone: it is not a new request.
        `piece`: the piece of the reply that played when the phrase began."""
        slice_only = slice_only or self._phrase_stop_only
        self._barge_checking = True
        if not slice_only:
            self._since_check.clear()
        task = asyncio.create_task(self._check_barge_in(audio, barge, dbfs, slice_only, piece))
        self._checks.add(task)
        task.add_done_callback(self._checks.discard)

    def _next_barge_check(self, barge: BargeIn) -> None:
        """The phrase heard while Whisper was busy, if the reply is still being spoken. Heard
        over a request now over, it is stale: it never starts with the new one."""
        pending, self._barge_pending = self._barge_pending, None
        if pending is None or self._pending_request is not self._interaction:
            return
        if self._hears_over_reply() and self._takeover is None:
            self._start_barge_check(pending[0], barge, pending[1], piece=self._pending_piece)

    def _sounds_like_echo(self, barge: BargeIn) -> bool:
        """The voice starting now is no louder than CLAUDIO's own echo already heard: with
        speakers the reply would keep lowering (or stopping) itself on its own voice."""
        return not self._over_echo(barge, barge.endpointer.stats()["speech_dbfs"])

    def _over_echo(self, barge: BargeIn | None, dbfs: float) -> bool:
        """`dbfs` (after the gain) is louder than the reply's echo, or no echo is known."""
        echo = self._echo_level(barge, self._output_playing())
        return echo is None or self._before_gain(dbfs) >= echo + ECHO_MARGIN_DB

    def _barge_loud(self, barge: BargeIn) -> bool:
        return self._before_gain(barge.endpointer.stats()["speech_dbfs"]) >= barge.min_dbfs

    async def _check_barge_in(
        self,
        audio: np.ndarray,
        barge: BargeIn,
        dbfs: float | None = None,
        slice_only: bool = False,
        piece: str = "",
    ) -> None:
        """Whisper on what was heard while speaking: "basta" stops the reply, other words
        stop it and become the next request, noise or CLAUDIO's own echo change nothing.
        `slice_only`: a piece of a phrase that goes on, which only "basta" can stop."""
        request = self._interaction  # the request whose reply it was heard over
        text = ""
        try:
            async with self._stt_lock:
                text = await asyncio.to_thread(barge.transcribe, audio)
                text = await self._resume_in_closed_list(audio, text)
        except Exception:
            log.exception("Ascolto durante la risposta non riuscito")
        finally:
            self._barge_checking = False
        if not self._hears_over_reply() or self._takeover is not None:
            self._barge_pending = None
            return  # the reply had already ended, or someone already took over
        if self._interaction is not request:
            # Heard over a reply now over, a question's answer window opened since:
            # stale, it answers nothing.
            self._next_barge_check(barge)
            return
        try:
            if not slice_only:
                self._judge_barge_in(text, audio, dbfs, piece)
            elif text and self.responder.is_stop(text):
                # Only a slice that is just "basta": a stop word inside a longer phrase ("e
                # basta") waits for the whole phrase, which may be a request.
                self._stop_reply(text)
            elif self._phrase_stop_only:
                self._left_alone(dbfs)
                if text:
                    log.info(
                        "Sentito mentre elaboravo, non è un 'basta': lo ignoro: %r",
                        self._kept(text),
                    )
        finally:
            self._next_barge_check(barge)

    def _hears_over_reply(self) -> bool:
        """The listener of the reply is on: the reply is spoken, or a spoken request is still
        being transcribed or answered."""
        return self.state is State.SPEAKING or (
            self._listens_while_thinking and self.state in (State.TRANSCRIBING, State.RESPONDING)
        )

    def _stop_reply(self, text: str, with_echo: Sequence[str] = ()) -> None:
        """A stop word was heard over the reply: it stops. Only some close the session too
        (closes_session), after the others it starts again.
        `with_echo`: the stop words of a phrase written together with the reply's echo."""
        if self.conversation_s > 0:  # without a session there is nothing to close or keep
            closes = any(map(self.responder.closes_session, with_echo or (text,)))
            self._stop_closes = closes or bool(self._stop_closes)
        if with_echo:
            log.info("Interrotto a voce (insieme alla mia eco): %r", self._kept(text))
        else:
            log.info("Interrotto a voce: %r", self._kept(text))
        if self.state is State.TRANSCRIBING:
            # The request is not answered yet: it ends as stopped before it reaches the router.
            self._stop_before_reply = True
            self._barge_slices = []
            return
        self._interrupted = True
        self._stop_before_reply = self.state is State.RESPONDING  # nothing has been said yet
        self._barge_slices = []
        if self._interaction is not None:
            self._interaction.info["barge_in"] = self._kept(text)
        self.speaker.interrupt()
        self.speaker.duck(None)

    async def _resume_in_closed_list(self, audio: np.ndarray, text: str) -> str:
        """ "Claudio, continuo." said over the reply (13/11): Whisper's n-best may hold
        "continua". Only a phrase with the name that no command understands, and not the
        reply's echo, pays for the extra pass. The caller holds the Whisper lock."""
        if (
            self.closed_list is None
            or not heard_wake_word(text)
            or not self.intake.wants_closed_list(text, self.responder)
            or self._is_echo(text)
        ):
            return text
        try:
            candidates = await asyncio.to_thread(self.closed_list, audio)
        except Exception:
            log.exception("Lista chiusa sopra la risposta non riuscita")
            return text
        found = next(
            (c for c in candidates if self.responder.is_resume(c) and not loses_not(text, c)), None
        )
        if found is None:
            return text
        log.info("Lista chiusa sopra la risposta: %r -> %r", self._kept(text), found)
        return found

    def _judge_barge_in(
        self, text: str, audio: np.ndarray, dbfs: float | None, piece: str = ""
    ) -> None:
        """`piece`: the piece of the reply that played when the phrase began."""
        if self._interaction is not None and dbfs is not None:
            self._interaction.info["barge_dbfs"] = round(dbfs, 1)
        if text and (self.responder.is_stop(text) or self._thanks_stop(text, dbfs)):
            self._stop_reply(text)
        elif text and self.responder.is_resume(text):
            self._go_on_asked(audio, text, dbfs)
        elif self._answers_question(text, dbfs, piece) or self._is_talking_to_me(text):
            # An answer over the question skips the check on its words: it is the echo's.
            self._take_over(audio, text)
        elif words := self._says_stop(text):
            self._stop_reply(text, with_echo=words)
        else:
            if self.barge_in is not None:  # before _left_alone gives the phrase to ReplyEcho
                self._learn_echo(dbfs, self.barge_in)
            self._left_alone(dbfs)
            log.info("Sentito mentre parlo, non è per me: %r", self._kept(text))
            if text and (saved := self._save_rejected(audio, "barge_ignored")):
                log.info("Salvato in %s (%.0f dBFS)", saved, dbfs if dbfs is not None else 0)
            self.speaker.duck(None)

    def _thanks_stop(self, text: str, dbfs: float | None) -> bool:
        """ "Grazie" or "ok, grazie" over a reply stops it (22/12). Whisper makes up a lone
        "Grazie." on noise, so only as a whole phrase, louder than the reply's echo, while the
        reply is being spoken, and never while an action waits for its yes."""
        return (
            self.state is State.SPEAKING
            and says_thanks(text)
            and not self.responder.awaiting
            and (dbfs is None or self._over_echo(self.barge_in, dbfs))
            and not self._is_echo(text)
        )

    def _learn_echo(self, dbfs: float | None, barge: BargeIn) -> None:
        """How loud the speakers come back, before the gain: quieter voices no longer lower
        the reply. Where none comes back it was a voice (23/11: the user's, -30), and a phrase
        louder than the margin over this reply's measured echo is one too (26/11: "Confermo."
        at -15 over an echo of -28). On a pair with an expected echo nothing is learnt."""
        if not self._heard_echo or dbfs is None or self._echo_free():
            return
        level = self._before_gain(dbfs)
        if (expected := self._expected_echo(barge, self._output_playing())) is not None:
            log.info(
                "Eco sentita a %.1f dBFS (eco attesa della coppia %.1f): non si impara",
                level,
                expected,
            )
            return
        measured = None if self.reply_echo is None else self.reply_echo.measured()
        margin = barge.echo_level_margin_db
        learnt = margin is None or (measured is not None and level <= measured + margin)
        before = self._echo_dbfs
        if learnt:
            self._echo_dbfs = level if before is None else max(before, level)
        log.info(
            "Eco sentita a %.1f dBFS (eco della risposta %s): livello d'eco %s",
            level,
            "n/d" if measured is None else f"{measured:.1f}",
            "invariato" if self._echo_dbfs == before else f"{self._echo_dbfs:.1f}",
        )

    def _left_alone(self, dbfs: float | None) -> None:
        """A phrase over the reply that Whisper heard and Claudio did not take (its echo, words
        not for it, anything else): its level before the gain is this reply's echo too, so an
        answer over the question must be louder than it (a voice over the reply
        before the question makes the answer wait for the window, as before the answer over the
        question)."""
        if self.reply_echo is not None and dbfs is not None:
            self.reply_echo.echo_phrase(self._before_gain(dbfs))

    def _measured_pair(self, output: str) -> bool:
        """The microphone in use now and `output` (a name, "": unknown) are a pair
        whose question echo was measured: part of each name, any case, in
        BargeIn.answer_over_echo_pairs (echo measured on 23/11) or, when its echo has been
        cancelled since the reply began, in cancelled_pairs: an AEC3 begun later lets the echo
        pass until it adapts, over a floor measured without it. A microphone without a name is
        never measured. The pairs' microphone part is short: the app knows only its first 31
        characters (microphone_key)."""
        barge = self.barge_in
        if barge is None:
            return False
        pairs = barge.answer_over_echo_pairs
        if self._echo_cancelled(barge):
            pairs += barge.cancelled_pairs
        return any(self._pair_in_use(mic, out, output) for mic, out in pairs)

    def _echo_cancelled(self, barge: BargeIn) -> bool:
        """One and the same cancellation has run since the reply began to sound."""
        return self._reply_cancel_run is not None and barge.cancel_run() == self._reply_cancel_run

    def _pair_in_use(self, microphone_part: str, output_part: str, output: str) -> bool:
        """Each part is in the name of the microphone in use now and of `output`, any case. A
        microphone without a name is in no pair."""
        microphone = (self._microphone() or "").casefold()
        return (
            microphone_part.casefold() in microphone and output_part.casefold() in output.casefold()
        )

    def _duck_volume(self, barge: BargeIn) -> float:
        """The volume of the reply while Whisper checks a voice over it: the first pair in
        use (the microphone and the output playing now) sets it, else barge.duck_volume."""
        output = self._output_playing()
        return next(
            (v for mic, out, v in barge.duck_volume_by_pair if self._pair_in_use(mic, out, output)),
            barge.duck_volume,
        )

    def _expected_echo(self, barge: BargeIn | None, output: str) -> float | None:
        """The fixed echo level (before the gain) of the first pair in use (the microphone and
        `output`), None if no pair has one. What is left of the echo comes first, while it has
        been cancelled since the reply began."""
        if barge is None:
            return None
        pairs = barge.echo_level_by_pair
        if self._echo_cancelled(barge):
            pairs = barge.cancelled_echo_level_by_pair + pairs
        return next((v for mic, out, v in pairs if self._pair_in_use(mic, out, output)), None)

    def _echo_level(self, barge: BargeIn | None, output: str) -> float | None:
        """The level under which a voice is taken for CLAUDIO's own echo: the pair's expected
        echo, else the one learnt in this reply (None: none known)."""
        expected = self._expected_echo(barge, output)
        return self._echo_dbfs if expected is None else expected

    def _answer_floor(self, output: str) -> float | None:
        """The level a voice over the question, or in its answer window's deaf start, must
        reach before the gain (ReplyEcho), when it came out of `output`. None: no echo measured,
        or measured on a microphone and output pair whose echo was never measured (it may be
        louder): that voice is left as before the answer over the question."""
        if self.reply_echo is None or not self._measured_pair(output):
            return None
        return self.reply_echo.floor()

    def _deaf_floor(self, output: str) -> float | None:
        """`_answer_floor` for a window's deaf start: the reply is over there, so what the
        cancellation leaves of it is known and quieter (cancelled_tail_level_by_pair). Without
        this a voice of the user's over the question counted as its echo, and the answers he gave at
        once were thrown away (22/12 21:53, a floor of -2.7). Where nothing comes back (an answer
        tail of 0: the headset) any voice at the microphone is his."""
        floor, barge = self._answer_floor(output), self.barge_in
        if floor is None or barge is None:
            return floor
        if self._answer_tail_on(output) == 0:
            return barge.min_dbfs
        if not self._echo_cancelled(barge):
            return floor
        tails = barge.cancelled_tail_level_by_pair
        tail = next((v for mic, out, v in tails if self._pair_in_use(mic, out, output)), floor)
        return min(floor, tail)

    def _going_floor(self, output: str) -> float | None:
        """`_answer_floor` for a phrase begun over the question and still going at its end: it was
        heard while the question played, over an echo louder than what is left after it. Never
        higher than the most that echo can be, where that is known; in the headset, as after it."""
        if self._answer_tail_on(output) == 0:
            return self._deaf_floor(output)
        floor, echo = self._answer_floor(output), self._expected_echo(self.barge_in, output)
        return floor if floor is None or echo is None else min(floor, echo + ECHO_MARGIN_DB)

    def _output_playing(self) -> str:
        """The output the reply is coming out of now ("": not known)."""
        try:
            return self.speaker.output_name
        except Exception:  # unknown: as an output never measured
            log.exception("Nome dell'uscita audio non disponibile")
            return ""

    def _answers_question(self, text: str, dbfs: float | None, piece: str) -> bool:
        """A yes or a no to the question waiting, begun while its own sentence or the one right
        before it played and clearly louder than its echo, before the gain: its answer,
        whatever its words share with the question ("Confermo." and
        "Confermi?"). Level 3 only with its explicit words. Begun earlier, or on an
        microphone and output pair never measured, it is judged as before."""
        question = self.responder.question_waiting
        floor = self._answer_floor(self._output_playing())
        if not text or question is None or floor is None or dbfs is None:
            return False
        asked, level = question
        over = ends_question(piece, asked)
        early = not over and before_question(piece, asked)
        if not (over or early) or parse_answer(text, level) is Answer.UNCLEAR:
            return False
        level_dbfs = self._before_gain(dbfs)
        if level_dbfs < floor:
            return False
        log.info(
            "Risposta sopra la domanda: %r (%.0f dBFS prima del guadagno, soglia %.0f)%s",
            self._kept(text),
            level_dbfs,
            floor,
            " (frase prima)" if early else "",  # an early answer, not the answer over the question
        )
        if early:  # early-answer mark: it answered, though the cut may come before it plays
            self._asked_over = question_sentences(asked)[-1]
        return True

    def _played_and_asked(self) -> list[str]:
        """What the cut reply played, and the question's sentence an answer begun over the one
        before took over (early-answer mark): it was answered, so it is not asked again."""
        played, asked, self._asked_over = list(self.speaker.played), self._asked_over, ""
        if asked and not said_in(asked, " ".join(played)):
            played.append(asked)
        return played

    def _go_on_asked(self, audio: np.ndarray, text: str, dbfs: float | None) -> None:
        """ "continua" said over a reply (13/11): with an older reply still waiting, this
        one stops and that one goes on; else it asks for what is playing, which goes on."""
        older = self._can_resume() or self._pending_rest is not None
        if older and not self._is_echo(text):
            self._back_to_rest = True
            self._take_over(audio, text)
            return
        self._left_alone(dbfs)
        log.info("Sto già continuando: %r", self._kept(text))
        self.speaker.duck(None)

    def _is_talking_to_me(self, text: str) -> bool:
        """Words said over the reply: two or more, the name or a command, and not the
        reply's own echo (with speakers instead of headphones). With needs_name only the
        name or a command."""
        self._heard_echo = False
        if not text:
            return False
        if self._is_echo(text):
            self._heard_echo = True
            log.info("La mia voce nel microfono, la ignoro: %r", self._kept(text))
            return False
        named = heard_wake_word(text)
        # A memory request over the reply needs the name: the TV's "da ora in poi..." is no
        # command.
        command = self.responder.understands(text, memory=False)
        if not (content_words(text) >= 2 or named or command):
            return False
        if self.barge_in is not None and self.barge_in.needs_name and not (named or command):
            log.info("Sentito mentre parlo, senza il mio nome: lo ignoro: %r", self._kept(text))
            return False
        return True

    def _says_stop(self, text: str) -> list[str]:
        """The stop words ("stop", "basta", "zitto"...) in `text` that the reply itself
        does not say: the user's voice mixed with the echo, which Whisper writes as one phrase."""
        reply = "".join(self._reply_parts)
        said = set(normalize(reply, drop_fillers=False).split())
        said |= set(normalize(" ".join(self.speaker.played), drop_fillers=False).split())
        said |= set(normalize(spoken(reply), drop_fillers=False).split())  # "StopAllTasks"
        return [
            w
            for w in normalize(text, drop_fillers=False).split()
            if w not in said and self.responder.is_stop(w)
        ]

    def _echo_free(self) -> bool:
        """The microphone and output in use now are a pair with a measured echo, and that output's
        answer tail is 0 ms: with the headset on the head CLAUDIO's voice does not reach the
        microphone (measured on 23/11); round the neck it may come back, so the text echo check
        stays. Only for the echo's level."""
        output = self._output_playing()
        return self._measured_pair(output) and self._answer_tail_on(output) == 0

    def _is_echo(self, text: str, reply: str | None = None) -> bool:
        """`text` is what CLAUDIO itself is saying (or `reply`, what it has just said), heard
        back."""
        recent = recent_reply(self.speaker.played, "".join(self._reply_parts) or reply or "")
        # After the reply only its end counts: a follow-up may reuse its words ("e Marte?").
        reply = "".join(self._reply_parts) if reply is None else recent
        if heard_wake_word(text):
            if not heard_wake_word(reply):
                return False  # the name is the user talking to CLAUDIO
            # The reply says it too (a story about CLAUDIO, 12/11): the words around it tell.
            return echo_around_name(text, " ".join(self.speaker.played), recent)
        min_similarity = self.barge_in.echo_similarity if self.barge_in is not None else 0.0
        return is_echo(text, recent, reply, min_similarity) or echo_of(text, reply)

    def _take_over(
        self, audio: np.ndarray, text: str, rest: list[np.ndarray] | None = None
    ) -> None:
        """Stop the reply: what was said over it (`audio`, then `rest`, by default the frames
        heard while Whisper listened) is the start of the next request."""
        log.info("Interrotto da una nuova richiesta: %r", self._kept(text))
        self._takeover = (audio, list(self._since_check) if rest is None else rest)
        self._takeover_capture = (self._microphone(), self._gain_db())
        self._since_check.clear()
        self._barge_slices = []
        self._interrupted = True
        assert self._interaction is not None
        self._interaction.info["barge_in"] = self._kept(text) or "voice"
        self.speaker.interrupt()
        self.speaker.duck(None)

    def _listen_to_takeover(self) -> None:
        """Listen to the rest of the request that interrupted the reply: no wake word, no beep
        (the person is still talking), the audio heard so far counts."""
        assert self._takeover is not None
        start, frames = self._takeover
        self._takeover = None
        self._heard_on, self._heard_gain = self._takeover_capture
        self._interaction = Interaction(
            clock=self.clock, info={"wake_word": BARGE_IN, "wake_score": 0.0}
        )
        self._interaction.mark("wake")
        self._interaction.mark("speech_start")
        self._prewake = np.zeros(0, dtype=np.float32)
        self._recent.clear()
        self._start_session()  # a request said over the reply is one for Claudio
        self.endpointer.resume(start, timeout_s=self.conversation_s or None)
        self._set_state(State.LISTENING)
        self.responder.prepare()
        for frame in frames:  # heard while the reply was stopping
            if self.state is not State.LISTENING:
                break
            self._on_listen(frame)

    def _relisten(self, inter: Interaction, segments: Sequence[Segment]) -> None:
        """The phrase was only the wake word (said again, or its tail after an early detection):
        listen for the request, starting from what was heard while transcribing. Said while
        CLAUDIO already listened (the conversation window, a barge-in) it is a new call: its beep.
        After a real wake word it is the wake word's own tail: no second beep. The request may
        pause to think from its first words (23/12: cut 0.4 s after "Dimmi in breve")."""
        log.info("Solo la wake word: ascolto la richiesta")
        inter.info["relisten"] = inter.info.pop("text")
        inter.info["relisten_logprob"] = round(
            min((s.avg_logprob for s in segments), default=0.0), 3
        )
        for stage in ("speech_start", "speech_end", "endpoint", "stt_done"):
            inter.marks.pop(stage, None)
        self._prewake = np.concatenate((self._prewake, self.endpointer.listened()))  # saved WAV
        self._start_session()  # the name alone: the whole window from here
        if self._name_surely_said(inter):
            self.responder.name_said()
        if self.responder.needs_voice:  # an action waits: only the short time for its answer
            inter.info["answer_window"] = True
            self.endpointer.reset(long_pause=True)
        else:
            left_s = None if self._session_until is None else self._session_left_s()
            self.endpointer.reset(timeout_s=left_s, long_pause=True)
        heard_by = inter.info.get("wake_word")
        if heard_by in (CONVERSATION, BARGE_IN, ANYWHERE) and not self._silenced():
            self._beep("wake")  # off: only "accenditi" counts, no beep
        if not self._silenced():
            self._tell(self._called_listeners, inter.info["relisten"])
        self._listen_to_held()

    def _name_surely_said(self, inter: Interaction) -> bool:
        """The lone phrase was the name (not a greeting): heard by Whisper and by a wake from
        rest, or, while already listening (Whisper alone), one Whisper was sure of."""
        if not heard_wake_word(inter.info["relisten"]) or "name_scored" in inter.info:
            return False
        if inter.info.get("wake_word") not in (CONVERSATION, BARGE_IN, ANYWHERE):
            return True
        noise = self.intake.noise or NoiseSettings()
        return inter.info["relisten_logprob"] >= noise.name_min_logprob

    def _continue(self, inter: Interaction, audio: np.ndarray, text: str) -> None:
        """The phrase was left halfway ("apri Chrome e cerca..."): keep listening up to
        continue_s for its end; then both parts are transcribed together, as one phrase."""
        log.info("Frase lasciata a metà, ascolto il resto: %r", self._kept(text))
        inter.info["continued_from"] = self._kept(text)
        self._continued = text
        for stage in ("speech_end", "endpoint", "stt_done"):
            inter.marks.pop(stage, None)
        self._prewake = np.concatenate((self._prewake, self.endpointer.listened()))  # saved WAV
        self.endpointer.extend(audio, wait_s=self.continue_s)
        self._listen_to_held()

    def _listen_to_held(self) -> None:
        """Listening again, starting from the frames heard while transcribing."""
        self._set_state(State.LISTENING)
        held = list(self._held)
        self._held.clear()
        for frame in held:
            if self.state is not State.LISTENING:  # the request already ended (or timed out)
                break
            self._on_listen(frame)

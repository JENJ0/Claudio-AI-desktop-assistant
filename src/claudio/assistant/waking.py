"""The wake word: clear and weak detections, near misses and Whisper's second chance."""

from __future__ import annotations

import asyncio
import logging
import math
from typing import Any

import numpy as np

from claudio.assistant.core import Core
from claudio.assistant.kinds import (
    LEAD_IN_S,
    PREWAKE_S,
    REST_MAX_S,
    WAKE_CHECK_DELAY_S,
    State,
)
from claudio.metrics import Interaction
from claudio.protocols import StrictWake
from claudio.router.normalizer import heard_wake_word, only_wake_words
from claudio.stt.recovery import NO_FIT, SecondHearing
from claudio.system import HIDDEN
from claudio.wakeword.verifier import clipped_name, unclear

log = logging.getLogger("claudio.app")


class Waking(Core):
    def _on_idle_frame(self, frame: np.ndarray, own: bool) -> None:
        """The wake word listens: a clear detection wakes CLAUDIO, a weak one or a near miss
        goes to Whisper's second chance."""
        if self._hears_itself(own):
            return
        if isinstance(self.wake, StrictWake):
            self.wake.strict = self.system.off
        heard_now = frame.astype(np.float32) / 32768.0
        self._recent.append(heard_now)
        self._wait_for_check(heard_now)
        detection = self.wake.process(frame)
        if self.system.off and self.second_chance is None:
            # Off without Whisper's check: only a clear wake (the strict threshold) gets the
            # phrase after it transcribed, to look for "accenditi".
            self.wake.pop_near_miss()
            if detection is not None:
                self._on_wake(*detection)
        elif detection is not None and self._weak(*detection):
            if self._checking:
                self._late.append(detection[1])
            else:
                log.debug("Wake word debole (%.2f): Whisper controlla il nome", detection[1])
            self._on_near_miss(*detection, detected=True)
        elif detection is not None:
            name, score = detection
            voice = self._wake_voice(name, score)
            if voice is None:
                self._on_wake(name, score)
            elif voice < self.wake_min_voice_ms:
                pass
            elif self.second_chance is not None and (
                self._short_burst or voice < self.free_min_voice_ms
            ):
                # Too little voice to wake unchecked, and the rest of the burst with it: the
                # voice grows by a block at a time while the model keeps firing.
                self._short_burst = True
                if self._checking:
                    self._late.append(score)
                self._on_near_miss(name, score, detected=True, short_voice_ms=voice)
            else:
                self._on_wake(name, score, wake_voice_ms=voice)
        else:
            self._silent_wake = False
            self._short_burst = False
            if (miss := self.wake.pop_near_miss()) is not None:
                self._on_near_miss(*miss)

    def _on_wake(self, name: str, score: float, **info: Any) -> None:
        self._interaction = Interaction(
            clock=self.clock, info={"wake_word": name, "wake_score": round(score, 3), **info}
        )
        self._interaction.mark("wake")
        self._heard_on, self._heard_gain = self._microphone(), self._gain_db()
        log.info("Wake word rilevata: %s (%.2f)", name, score)
        if not self.system.off:
            self._beep("wake")
        elif "second_chance" in info or "name_scored" in info:
            # Off, a soft tick once Whisper heard the name (or the sound scored as it):
            # "I heard you, say accenditi" (30/10). Never on the model's score alone,
            # which fires on noise.
            self._beep("tick")
        recent = self._recent.get()
        self._prewake = recent[-int(PREWAKE_S * self.endpointer.sample_rate) :]
        self._recent.clear()
        self._wake_audio = recent  # the wake word itself, for the verifier
        if self.audio_sink is not None:
            sr = self.endpointer.sample_rate
            self._interaction.info["prewake_ms"] = round(len(self._prewake) * 1000 / sr)
        # The wake word may fire late, while the request has already begun ("hey claudio che
        # ore sono" in one breath): the endpointer can prepend the speech heard just before.
        self.endpointer.reset(lead_in=self._lead_in())
        if self.endpointer.started:  # begun before the wake word: its END may come first
            self._interaction.mark("speech_start")
        self._set_state(State.LISTENING)
        self.responder.prepare()

    def _wake_voice(self, name: str, score: float) -> int | None:
        """Milliseconds of voice around a clear detection (None: no voice meter). A clear
        score needs a voice too, as a weak one does: 31/10 the headset's gate (-87 dBFS) woke
        CLAUDIO twice at 0.64 and 0.77 with nobody talking. Fired for several frames in a
        row on the same silence, it is logged and saved once (~6 ms a check)."""
        if self.voice_meter is None:
            return None
        heard = self._recent.get()
        voice = self.voice_meter(heard)
        if voice < self.wake_min_voice_ms and not self._silent_wake:
            self._silent_wake = True
            log.debug("Wake word su silenzio (%.2f, %d ms di voce): la ignoro", score, voice)
            self._log_near_miss(name, score, heard, rejected="no_voice", wake_voice_ms=voice)
        return voice

    def _weak(self, name: str, score: float) -> bool:
        """Whisper checks the name before CLAUDIO wakes: a low score, a noisy model, and
        every detection while off (only the name, or "accenditi", wakes it then)."""
        return self.second_chance is not None and (
            self.system.off or score < self.confirm_below or name in self.always_confirm
        )

    def _unsure_wake(self, name: str, score: float, text: str, voiced: bool) -> bool:
        """A "claudio" detection Whisper did not spell as the name: a clipped "l'audio" or
        "fraudio" (the model fires late, the "C" falls out), or nothing / "Grazie." at a strong
        score (a lone name is too short for Whisper: 0.86-0.95 lost on 26/10). It wakes, but
        the request must have the name or be a command: a "l'audio" at 0.33 trusted outright
        sent a stray "Ciao." to Haiku (26/10, 19:41). Only with verify on, never while off,
        and never on silence: an empty text counts only if the voice meter heard a voice
        (`voiced`; 30/10 14:00:43: a wake on audio too quiet for Whisper, "Nessuna richiesta")."""
        if not self.intake.verify_wake or name not in self.always_confirm or self.system.off:
            return False
        if clipped_name(text):
            return True
        return score >= self.unclear_min and unclear(text) and (bool(text.strip()) or voiced)

    def _lead_in(self) -> np.ndarray:
        """The last LEAD_IN_S before the detection, wake word included. Cutting the wake word
        out was worse on the user's 22 recordings (10 commands understood instead of 13): the
        command is glued to it, so its start went too; Whisper's prompt spells "Hey Jarvis"."""
        keep = int(LEAD_IN_S * self.endpointer.sample_rate)
        return self._prewake[-keep:] if keep else self._prewake[:0]

    def _on_near_miss(
        self,
        name: str,
        score: float,
        detected: bool = False,
        short_voice_ms: int | None = None,
    ) -> None:
        heard = self._recent.get()
        if self._checking and (short_voice_ms is not None or self._weak(name, score)):
            return  # the same phrase fires for many frames: Whisper is already listening to it
        if self.second_chance is None or self._checking or (self.system.off and not detected):
            self._log_near_miss(name, score, heard)  # off, a weak score is not worth Whisper
            return
        self._checking = True  # from now on: no second check, the microphone stays
        self._check_detected, self._check_short_ms, self._late = detected, short_voice_ms, []
        delay = int(self.endpointer.sample_rate * WAKE_CHECK_DELAY_S)
        self._waiting = (name, score, self.system.off)  # the state when it was heard
        self._wait_audio, self._wait_keep, self._wait_left = [heard], len(heard) + delay, delay
        self._wait_whole, self._after_clip = self._whisper_away, []
        if self._wait_whole:  # all that is said until he is back
            self._wait_keep = int(REST_MAX_S * self.endpointer.sample_rate)
            self._bring_whisper_back()

    def _wait_for_check(self, heard_now: np.ndarray) -> None:
        if self._waiting is None:
            if self._checking and self._wait_whole:
                self._after_clip.append(heard_now)  # said while Whisper hears what was kept
            return
        self._wait_audio.append(heard_now)
        self._wait_left -= len(heard_now)
        if self._wait_left <= 0 and not self._whisper_returning:
            self._start_check()

    def _start_check(self) -> None:
        """Whisper listens to the 2.5 s that end WAKE_CHECK_DELAY_S after the detection (a
        block may bring more than that: the excess is cut), or to all that was kept while he
        came back to the card."""
        assert self._waiting is not None
        name, score, off = self._waiting
        self._waiting = None
        audio = np.concatenate(self._wait_audio)[: self._wait_keep]
        self._wait_audio = []
        clip = audio if self._wait_whole else audio[-self._recent.capacity :]
        task = asyncio.create_task(self._second_chance(name, score, clip, off))
        self._checks.add(task)
        task.add_done_callback(self._checks.discard)

    async def _second_chance(self, name: str, score: float, heard: np.ndarray, off: bool) -> None:
        """One second chance at a time: the next waits until this one has decided (the
        closed list while off included)."""
        try:
            await self._hear_second_chance(name, score, heard, off)
        finally:
            self._checking = False
            self._whisper_used = self.clock()

    async def _hear_name(
        self, heard: np.ndarray
    ) -> tuple[SecondHearing, int | None, dict[str, Any]]:
        """What Whisper heard of `heard` (nothing if it failed or there was no voice to ask it
        about), the voice meter's reading and the row's fields for both."""
        assert self.second_chance is not None
        hearing = SecondHearing("", lambda texts: [NO_FIT] * len(texts))
        start, voice = self.clock(), None
        try:
            if self.voice_meter is not None:
                voice = await asyncio.to_thread(self.voice_meter, heard)
            if voice is None or voice >= self.wake_min_voice_ms:
                async with self._stt_lock:
                    hearing = await asyncio.to_thread(self.second_chance, heard)
        except Exception:
            log.exception("Seconda possibilità non riuscita")
        info: dict[str, Any] = {"second_chance_ms": round((self.clock() - start) * 1000)}
        if voice is not None:
            info["wake_voice_ms"] = voice
        return hearing, voice, info

    async def _hear_second_chance(
        self, name: str, score: float, heard: np.ndarray, off: bool
    ) -> None:
        hearing, voice, info = await self._hear_name(heard)
        text = hearing.text
        if self._late and max(self._late) > score:
            info["wake_peak"] = round(max(self._late), 3)
        if self._check_short_ms is not None:
            info["free_voice_ms"] = self._check_short_ms
        # A weak detection said fast often loses the name ("apri cancolatrice"): a command
        # counts. Off, the only command understood is "accenditi".
        weak = (
            (self._weak(name, score) or self._check_short_ms is not None)
            and bool(text)
            and self.responder.understands(text)
        )
        if self.state is State.IDLE and text and not (heard_wake_word(text) or weak):
            found = await self._turns_on(heard, text)
            if found is not None:
                log.info("Da spento, lista chiusa: %r -> %r", HIDDEN, found)
                info["second_chance_from"] = HIDDEN
                text, weak = found, True
        if self.state is not State.IDLE or self.system.off is not off:
            # The model itself woke CLAUDIO meanwhile, or the tray switched it: a row for the
            # record, no WAV (it was not rejected, and it is no negative to retrain the wake
            # word on).
            self._log_near_miss(name, score, heard, off=off, superseded=True, **info)
            return
        if voice is not None and voice < self.wake_min_voice_ms:
            log.debug("Seconda possibilità: nessuna voce (%d ms), niente da fare", voice)
            self._log_near_miss(name, score, heard, rejected="no_voice", **info)
            return
        if heard_wake_word(text) or weak:
            log.info("%s sentito %r (%s): attivo", *self._check_words(name, score, text, info))
            self._on_wake(name, score, second_chance=self._kept(text), **info)
            assert self._interaction is not None
            self._interaction.named = heard_wake_word(text)
            whole = not only_wake_words(text) and self.responder.understands(text)
            if self._wait_whole:
                self._hear_all_since_the_call(heard, text if whole else None)
            elif not self.endpointer.started and whole:
                # A command said whole before the wake word fired, too long ago for the
                # lead-in ("Claudio, accenditi." heard here, then a timeout): what the second
                # chance heard is the request; it ends with the usual pause.
                self.endpointer.resume(heard)
                self._interaction.mark("speech_start")
            return
        if self._unsure_wake(name, score, text, voiced=bool(voice)):
            # Not a second chance: the request must have the name or be a command (verify).
            log.info("Whisper non ha capito %r (punteggio %.2f): ascolto e verifico", text, score)
            self._on_wake(name, score, wake_unclear=text, **info)
            return
        forced = await self._forced_score(name, score, hearing, info)
        if self.state is not State.IDLE or self.system.off is not off:  # changed while scoring
            self._log_near_miss(name, score, heard, off=off, superseded=True, **info)
            return
        if forced:
            # Whisper wrote something else, but the sound is the name: only the listening opens,
            # the request still has to carry the name or a command (verify).
            log.info(
                "%s sentito %r (%s): attivo sul punteggio forzato %.2f",
                *self._check_words(name, score, text, info),
                info["name_fit"],
            )
            self._on_wake(name, score, name_scored=info["name_fit"], **info)
            if self._wait_whole:
                self._hear_all_since_the_call(heard, None)
            return
        # Maybe other people's words: `room_log` alone keeps them, for less time (22/12).
        head, _, detail = self._check_words(name, score, text, info)
        log.info("%s sentito %s (%s): niente da fare", head, "altro" if text else "niente", detail)
        self._log_near_miss(name, score, heard, rejected="no_name", **info)

    async def _forced_score(
        self, name: str, score: float, hearing: SecondHearing, info: dict[str, Any]
    ) -> bool:
        """Whisper did not write the name: the best forced score of the name texts on the same
        audio, put in `info["name_fit"]`; True if it reaches the model's minimum. Asked only
        for a model with a minimum whose own score is high enough (the encoder is in use)."""
        if name not in self.name_fit or not self.name_fit_texts:
            return False
        fit_min, score_min = self.name_fit[name]
        if score < score_min:
            return False
        start = self.clock()
        try:
            async with self._stt_lock:
                fits = await asyncio.to_thread(hearing.fit, self.name_fit_texts)
        except Exception:
            log.exception("Punteggio forzato del nome non riuscito")
            return False
        info["name_fit_ms"] = round((self.clock() - start) * 1000)
        best = max((f.mean for f in fits), default=NO_FIT.mean)
        if not math.isfinite(best):
            return False
        info["name_fit"] = round(best, 3)
        return best >= fit_min

    def _check_words(
        self, name: str, score: float, text: str, info: dict[str, Any]
    ) -> tuple[str, str, str]:
        """A check's log line: over its threshold Whisper only confirms the model (13/11: it
        read "Seconda possibilità ... 0.28" as a model under its 0.25). The score is the
        first frame over the threshold: the peak and the frames dropped while Whisper listened
        tell whether a word was cut (the evidence still awaited)."""
        if self._check_detected:
            head, side = "Conferma di Whisper: ha", "sopra"
        else:
            head, side = "Seconda possibilità: Whisper ha", "sotto"
        detail = f"{name} {score:.2f} {side} soglia"
        if self._late:
            detail += (
                f", picco {max(score, *self._late):.2f}, "
                f"{len(self._late)} blocchi sopra soglia durante il controllo"
            )
        return head, self._kept(text), f"{detail}, {info['second_chance_ms']} ms"

    async def _turns_on(self, heard: np.ndarray, text: str) -> str | None:
        """Off, a second chance that heard words but not the name: Whisper's other
        transcriptions, searched for "accenditi" (30/10: "Grazie a te." was heard, "Dai,
        accenditi." was the second guess). None: not off, nothing heard, or not found."""
        if not (self.system.off and text and self.closed_list is not None):
            return None
        try:
            async with self._stt_lock:
                candidates = await asyncio.to_thread(self.closed_list, heard)
        except Exception:
            log.exception("Lista chiusa da spento non riuscita")
            return None
        understands = self.responder.understands
        return next((c for c in candidates if understands(c)), None)

    def _log_near_miss(
        self, name: str, score: float, heard: np.ndarray, off: bool | None = None, **info: Any
    ) -> None:
        """An attempt that did not wake CLAUDIO: its audio, apart from the requests when there
        is a place for it (rejected_sink), and a metrics row. A noisy model (always_confirm)
        leaves only the audio (none for no_voice, so nothing at all: only hey_claudio's
        no_voice events are counted): a row for each misfire would fill the session log.
        The words are never in the row. Heard while `off` (default: now): no audio either."""
        off = self.system.off if off is None else off
        noisy = name in self.always_confirm
        sink, kind = self.audio_sink, "near_miss"
        if off or info.get("superseded") or info.get("rejected") == "no_voice":
            # superseded: the wake's own WAV has this audio. no_voice: a click or breath, no
            # words to label (53 empty WAVs in 23 min); the row counts it, except for a noisy model.
            sink = None
        elif self.rejected_sink is not None:  # named after why: no_name, barge_ignored
            sink, kind = self.rejected_sink, str(info.get("rejected", kind))
        elif noisy:
            sink = None
        audio_file = None
        if sink is not None:
            try:
                audio_file = sink(heard, kind)
                meta = {"name_fit": info["name_fit"]} if "name_fit" in info else {}
                self._note_wav(sink, audio_file, gain_db=self._gain_db(), **meta)
            except Exception:
                log.exception("Impossibile salvare l'audio della wake word mancata")
        if noisy:
            return
        inter = Interaction(
            clock=self.clock,
            info={"wake_word": name, "wake_score": round(score, 3), "outcome": "near_miss", **info},
            off=off,
        )
        if sink is not None:
            inter.info["audio_file"] = audio_file
        if self.metrics is not None:
            self.metrics.write(inter)

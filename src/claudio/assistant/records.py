"""What closes a request: its metrics row and saved audio, the sounds CLAUDIO makes and
what the microphone heard of them."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from claudio.assistant.core import Core
from claudio.assistant.kinds import LEVEL_OUTCOMES, QUIET_SPEECH_DBFS, State
from claudio.error_samples import save_error
from claudio.intake import BARGE_IN, CONVERSATION, FOLLOW_UP
from claudio.metrics import Interaction
from claudio.system import HIDDEN

log = logging.getLogger("claudio.app")


def _named_by(ts: float) -> str:
    """A file name for a phrase with no recording of its own, like the recorder's."""
    return f"{datetime.fromtimestamp(ts):%Y%m%d-%H%M%S}"


class Records(Core):
    def _finish(self, outcome: str) -> None:
        # The early-answer mark ends with its request: an answer judged at the handover
        # (_wait_for_checks) set it after the reply's cut, when the question had played whole.
        self._asked_over = ""
        inter = self._interaction
        if inter is not None:
            inter.mark("done")
            inter.info["outcome"] = outcome
            said_off = inter.off
            before_the_name = self._prewake[:0] if said_off else self._prewake  # said while off
            inter.off = inter.off and self.system.off  # on again: it was the turn-on, kept
            stats = self.endpointer.stats()
            inter.info.update(stats)
            if self.level is not None:
                inter.info["gain_db"] = self.level.gain_db
            deaf = self._measure_deaf(inter)
            if said_off:
                deaf = deaf[:0]  # the window's deaf start before the turn-on: heard while off too
            # Not a phrase said over the reply: louder than usual, with the reply's echo in it
            # (the user 25/10: the gain fell to +0 dB after one and the next requests were -42 dBFS).
            if self.endpointer.started and inter.info.get("wake_word") != BARGE_IN:
                if self.level is None:
                    self._check_level(stats["speech_dbfs"])
                elif (
                    outcome in LEVEL_OUTCOMES
                    and inter.info.get("text")
                    and self._heard_on == self._microphone()
                ):
                    # Only a request Whisper heard words in: noise, a breath or the TV says
                    # nothing about the voice (26/10 19:50: an empty phrase at -50 dBFS
                    # raised the gain, the next request saturated). And only on the
                    # microphone that heard it.
                    self.level.observe(stats)
            if self.audio_sink is not None and not inter.off:
                heard = np.concatenate((before_the_name, self.endpointer.listened()))
                try:
                    inter.info["audio_file"] = self.audio_sink(heard, outcome)
                except Exception:
                    log.exception("Impossibile salvare l'audio della richiesta")
                else:
                    self._note_request_wav(inter, deaf)
            elif inter.off and (inter.named or "name_scored" in inter.info):
                self._keep_name_heard_off()
            row = self.metrics.write(inter) if self.metrics else inter.summary()
            self.history.append(row)
        self._interaction = None
        self._listens_while_thinking = False  # whichever way the request ended
        self._stop_before_reply = False
        self.wake.reset()
        self._set_state(State.IDLE)

    def _keep_name_heard_off(self) -> None:
        """Off, the name was heard and no turn-on followed: the audio alone is kept, among the
        rejected ones, to hear what went wrong (the user, 22/12). Neither row nor log quotes it."""
        if self.rejected_sink is None:
            return
        try:
            heard = np.concatenate((self._prewake, self.endpointer.listened()))
            log.info("Nome sentito da spento: audio in %s", self.rejected_sink(heard, "off_name"))
        except Exception:
            log.exception("Impossibile salvare l'audio del nome sentito da spento")

    def _note_request_wav(self, inter: Interaction, deaf: np.ndarray) -> None:
        """Beside the request's WAV: Whisper's prompt and the gain it was captured with (read
        from inter.info: AutoGain has already moved on, for the next request), and the deaf
        start of a window's phrase with its length, and what of it the answer window kept."""
        meta: dict[str, Any] = {
            "whisper_prompt": inter.whisper_prompt,
            "gain_db": inter.info.get("gain_db", self.input_gain_db),
        }
        deaf_ms = self._save_deaf(inter, deaf)
        if deaf_ms is not None:
            meta["deaf_ms"] = deaf_ms
        for key in ("deaf_kept_ms", "deaf_floor_dbfs"):
            if key in inter.info:
                meta[key] = inter.info[key]
        self._note_wav(self.audio_sink, inter.info.get("audio_file"), **meta)

    def _save_deaf(self, inter: Interaction, deaf: np.ndarray) -> int | None:
        """What a window did not listen to before its phrase began, beside the phrase's WAV:
        the user can hear what the deafness hid. Its length in ms (None: nothing saved). Never
        stops the request."""
        save = getattr(self.audio_sink, "save_deaf", None)
        name = inter.info.get("audio_file")
        in_a_window = inter.info.get("wake_word") in (CONVERSATION, FOLLOW_UP)
        if save is None or name is None or not deaf.size or not in_a_window:
            return None
        try:
            save(name, deaf)
        except Exception:
            log.exception("Impossibile salvare l'audio sordo accanto al WAV %s", name)
            return None
        return round(len(deaf) * 1000 / self.endpointer.sample_rate)

    def _mark_error(self) -> bool:
        """ "Segna errore": copies the last phrase with a text, and the one said at rest without
        the name after it, from memory (it may be the TV, or the mistake). False: there is none."""
        if self.errors_dir is None:
            return False
        said = (r for r in reversed(self.history) if r.get("text"))
        row = next((r for r in said if r.get("command") != "mark_error"), None)
        if row is not None:
            file = row.get("audio_file")
            name = Path(file).stem if file else _named_by(row["ts"])
            folder = getattr(self.audio_sink, "directory", None)
            wav = folder / file if folder is not None and file else None
            save_error(self.errors_dir, name, row, wav)
        unnamed = self._unnamed
        if unnamed is not None and row is not None and unnamed[0] <= row["ts"]:
            unnamed = None  # said before that phrase
        if unnamed is not None:
            at, text, audio = unnamed
            name = f"{_named_by(at)}_unnamed"
            save_error(self.errors_dir, name, {"ts": at, "text": text}, audio=audio)
        return row is not None or unnamed is not None

    def _note_wav(self, sink: object, name: str | None, **meta: Any) -> None:
        """A note beside a saved WAV, if the sink writes them. Never stops the request."""
        note = getattr(sink, "note", None)
        if note is None or name is None:
            return
        try:
            note(name, meta)
        except Exception:
            log.exception("Impossibile salvare la nota accanto al WAV %s", name)

    def _deaf_voice_ms(self, deaf: np.ndarray | None = None) -> int | None:
        """How much voice the window's deaf start held, or `deaf` (None: not measured). Only
        for windows that opened deaf. Does not clear what was heard: `_measure_deaf` does, at
        the end."""
        deaf = self._deaf_audio() if deaf is None else deaf
        if not deaf.size or self.voice_meter is None:
            return None
        try:
            return self.voice_meter(deaf)
        except Exception:
            log.exception("Misura della voce sorda non riuscita")
            return None

    def _deaf_voice_before_answer(self, info: dict[str, Any]) -> int:
        """The voice lost while deaf before an answer in the window right after a question: its
        head may be missing ("no, aspetta" heard from "aspetta"). A later answer, through a new
        wake word, had no deaf stretch. What the answer window kept of it is not lost."""
        if not self.responder.awaiting or info.get("wake_word") not in (CONVERSATION, FOLLOW_UP):
            return 0
        # The head of a phrase over the question that did not fit: voice lost too.
        return (self._deaf_voice_ms(self._deaf_lost) or 0) + self._going_lost_ms

    def _deaf_audio(self) -> np.ndarray:
        """What the window heard while deaf (float32): taken when the phrase began, else the
        frames still held."""
        if self._deaf_heard.size or not self._deaf:
            return self._deaf_heard
        return np.concatenate(self._deaf).astype(np.float32) / 32768.0

    def _measure_deaf(self, inter: Interaction) -> np.ndarray:
        """Writes deaf_speech_ms: a "sì" said over the beep's tail used to be lost without a
        trace. Returns the deaf audio it clears, to be saved beside the WAV."""
        deaf = self._deaf_audio()
        voice = self._deaf_voice_ms()
        self._deaf.clear()
        self._deaf_heard = np.zeros(0, dtype=np.float32)
        self._deaf_lost = None
        if voice is not None:
            inter.info["deaf_speech_ms"] = voice
        return deaf

    # shortcut: the name comes from AutoGain; with the automatic gain off no pair is measured,
    # upgrade by letting the capture tell the app
    def _microphone(self) -> str | None:
        """The microphone AutoGain is following now (None: no automatic gain)."""
        return getattr(self.level, "microphone", None)

    def _gain_db(self) -> float:
        """The microphone's digital boost now: AutoGain's, else the configured one."""
        return self.level.gain_db if self.level is not None else self.input_gain_db

    def _before_gain(self, dbfs: float) -> float:
        """A level measured on the boosted microphone, as it was before the boost."""
        return dbfs - self._gain_db()

    def _save_rejected(self, audio: np.ndarray, kind: str) -> str | None:
        """Audio CLAUDIO heard and left alone, apart from the requests (None: not saved). Off
        (a phrase over "Mi spengo"): nothing heard stays."""
        if self.rejected_sink is None or self.system.off:
            return None
        try:
            saved = self.rejected_sink(audio, kind)
            self._note_wav(self.rejected_sink, saved, gain_db=self._gain_db())
            return saved
        except Exception:
            log.exception("Impossibile salvare l'audio scartato")
            return None

    def _kept(self, text: str) -> str:
        """What may stay on disk of a phrase just heard, in a log or a field. While off only
        the turn-on: its words are a command's and nothing else, and they are known here,
        once the phrase is transcribed; all the rest is hidden. The row of a request is
        cleaned as a whole: Interaction.off."""
        if not text or not self.system.off or self.responder.understands(text):
            return text
        return HIDDEN

    def _check_level(self, speech_dbfs: float) -> None:
        if speech_dbfs < QUIET_SPEECH_DBFS and not self._warned_quiet:
            self._warned_quiet = True
            log.warning(
                "Microfono basso: la voce arriva al massimo a %.0f dBFS (meglio tra -20 e -10). "
                "Aumenta il guadagno, per esempio CLAUDIO_AUDIO__INPUT_GAIN_DB=12 in .env",
                speech_dbfs,
            )

    async def _beep_now(self, kind: str) -> None:
        """A beep, except while off ("spegniti"): then CLAUDIO makes no sound at all."""
        if not self.system.off:
            await self._sound(self.speaker.beep(kind))

    async def _sound(self, play: Awaitable[None]) -> None:
        """Every sound of CLAUDIO's own is played through here (a reply, a beep, "Sono
        pronto"): nothing listens to it nor to its tail, the part the speakers still had
        queued when the player returned and the room's echo of it."""
        self.own_sound.started()
        try:
            await play
        finally:
            self._sound_ended()

    def _sound_ended(self) -> None:
        try:
            queued = self.speaker.queued_s()
        except Exception:  # a sound that never ends would leave CLAUDIO deaf for good
            log.exception("Durata dell'audio ancora in uscita non disponibile")
            queued = 0.0
        try:
            output = self.speaker.output_name
            tail = self._answer_tail_on(output)
        except Exception:  # the same: the sound must end, with an unknown output's tail
            log.exception("Nome dell'uscita audio non disponibile: coda della risposta di base")
            output, tail = "", self._answer_tail_default
        self._sound_output = output
        self.own_sound.answer_tail_ms = tail
        self.own_sound.ended(queued)

    def _answer_tail_on(self, output: str) -> int | None:
        """The answer tail of the output a sound came out of: the first key of
        answer_echo_tail_by_output in its name, else answer_echo_tail_ms."""
        name = output.casefold()
        return next(
            (ms for key, ms in self._answer_tails.items() if key in name),
            self._answer_tail_default,
        )

    def _beep(self, kind: str) -> None:
        """A beep played alongside: the sound starts now, before its task runs. While off
        ("spegniti") only the soft tick of a name Whisper heard is played."""
        if self.system.off and kind != "tick":
            return
        self.own_sound.started()
        task = asyncio.create_task(self.speaker.beep(kind))
        self._beeps.add(task)
        task.add_done_callback(self._beep_done)

    def _beep_done(self, task: asyncio.Task[None]) -> None:
        self._beeps.discard(task)
        self._sound_ended()

    def _hears_itself(self, own: bool) -> bool:
        """While CLAUDIO's own sound may be in the microphone the wake word does not listen
        and nothing is kept for the second chance or the lead-in: Whisper never hears CLAUDIO
        say the name (the user 28/10: the low beep that closes a conversation woke the "claudio"
        model at 0.6-0.8, beep after beep). Then the model starts clean."""
        if own:
            self._wake_stale = True
            return True
        if self._wake_stale:
            self._wake_stale = False
            self.wake.reset()
            self._recent.clear()
        return False

    async def wait_idle(self) -> None:
        if self._waiting is not None:  # the frames ended: nothing more to wait for
            self._start_check()
        if self._checks:
            await asyncio.gather(*self._checks, return_exceptions=True)
        # A request that listened again has started a new task: wait for that one too.
        while self._task is not None and not self._task.done():
            await asyncio.gather(self._task, return_exceptions=True)
        if self._beeps:
            await asyncio.gather(*self._beeps, return_exceptions=True)

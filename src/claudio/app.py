"""Orchestrator and state machine:
IDLE -> LISTENING -> TRANSCRIBING -> RESPONDING -> SPEAKING -> IDLE."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from claudio.assistant.barging import BargingIn

# Everything moved to kinds.py stays importable from here (tests, scripts).
from claudio.assistant.kinds import (  # noqa: F401
    BARGE_PHRASE_MAX_S,
    BARGE_RESTART_S,
    CONTINUE_COMMAND,
    CUT_FINISH_S,
    DEAF_FRAMES,
    DEAF_JOIN_S,
    ECHO_GRACE_MS,
    ECHO_MARGIN_DB,
    ECHO_VOICE_MS,
    GOING_FRAMES,
    HELD_FRAMES,
    HISTORY_MAX,
    LEAD_IN_S,
    LEVEL_OUTCOMES,
    OTHER_HEARINGS,
    PREWAKE_S,
    QUIET_SPEECH_DBFS,
    TYPED_CANCELS_QUESTION,
    TYPED_NEEDS_VOICE,
    WAKE_CHECK_DELAY_S,
    WAKE_CHECK_S,
    WHILE_SPEAKING_S,
    BargeIn,
    CutReply,
    Going,
    State,
    _distinct,
    _fixed_reply,
    _no_reply,
    _second_opinion,
    before_question,
    ends_question,
    question_sentences,
)
from claudio.assistant.light_off import LightOff
from claudio.assistant.listening import Listening
from claudio.assistant.records import Records
from claudio.assistant.resting import Resting
from claudio.assistant.session import Session
from claudio.assistant.speaking import Speaking
from claudio.assistant.waking import Waking
from claudio.audio.own_sound import OwnSound
from claudio.audio.reply_echo import ReplyEcho
from claudio.audio.ring_buffer import RingBuffer
from claudio.audio.vad import Endpointer
from claudio.config import NoiseSettings
from claudio.intake import (
    FOLLOW_UP,
    Doubt,
    Hearing,
    Recovery,
    RequestFilter,
    Segment,
)
from claudio.intake import addressed_to_claudio as addressed_to_claudio  # re-exported
from claudio.metrics import Interaction, MetricsWriter
from claudio.protocols import (
    LevelControl,
    Responder,
    Speaker,
    Transcriber,
    WakeWordDetector,
)
from claudio.stt.recovery import CommandRecovery, SecondHearing
from claudio.system import SystemControl

log = logging.getLogger(__name__)
T = TypeVar("T")


class Assistant(Waking, Resting, LightOff, Listening, Session, BargingIn, Speaking, Records):
    def __init__(
        self,
        wake: WakeWordDetector,
        endpointer: Endpointer,
        transcriber: Transcriber,
        responder: Responder,
        speaker: Speaker,
        metrics: MetricsWriter | None = None,
        clock: Callable[[], float] = time.perf_counter,
        audio_sink: Callable[[np.ndarray, str], str | None] | None = None,
        level: LevelControl | None = None,
        system: SystemControl | None = None,
        second_chance: Callable[[np.ndarray], SecondHearing] | None = None,
        conversation_s: float = 0.0,
        barge_in: BargeIn | None = None,
        verify_wake: bool = False,
        closed_list: Callable[[np.ndarray], list[str]] | None = None,
        closed_list_max_words: int = 0,
        claude_min_words: int | None = None,
        only_addressed: bool = True,
        noise: NoiseSettings | None = None,
        confirm_below: float = 0.0,
        always_confirm: frozenset[str] = frozenset(),
        name_fit_texts: tuple[str, ...] = (),
        name_fit: Mapping[str, tuple[float, float]] | None = None,
        unclear_min: float = 1.0,
        stt_segments: Callable[[], Sequence[Segment]] | None = None,
        unsure_logprob: float | None = None,
        alternatives: int = 0,
        on_heard: Callable[[Hearing], None] | None = None,
        continue_s: float = 0.0,
        echo_tail_ms: int = 0,
        answer_echo_tail_ms: int | None = None,
        answer_echo_tail_by_output: Mapping[str, int] | None = None,
        guess: Callable[[Doubt], Awaitable[Recovery | None]] | None = None,
        command_recovery: CommandRecovery | None = None,
        voice_meter: Callable[[np.ndarray], int] | None = None,
        wake_min_voice_ms: int = 0,
        free_min_voice_ms: int = 0,
        rejected_sink: Callable[[np.ndarray, str], str | None] | None = None,
        input_gain_db: float = 0.0,
        room: Endpointer | None = None,
        hear_at_rest: Callable[[np.ndarray], str | None] | None = None,
        room_log: Callable[[str], None] | None = None,
        errors_dir: Path | None = None,
        light_off: bool = False,
    ) -> None:
        self.wake = wake
        self.endpointer = endpointer
        self.transcriber = transcriber
        self.responder = responder
        self.speaker = speaker
        self.metrics = metrics
        self.clock = clock
        self.audio_sink = audio_sink  # saves what was heard; returns the file name
        self.level = level  # automatic microphone gain; None = only warn when it is too quiet
        self.system = system or SystemControl()  # "spegniti", shared with the router
        transcriber.hides_text = lambda: self.system.off  # Whisper's own logs: see _kept()
        transcriber.awaits_answer = lambda: self.responder.awaiting
        # Hears the last 1.5 s after a near miss (a score just under the threshold): if the
        # text has the wake word, CLAUDIO wakes anyway. None: near misses are only logged.
        self.second_chance = second_chance
        # Milliseconds of voice in that audio (Silero): under wake_min_voice_ms Whisper is not
        # even asked, and a clear detection does not wake. None: no check.
        self.voice_meter = voice_meter
        self.wake_min_voice_ms = wake_min_voice_ms
        # A clear "hey_claudio" with less voice than this goes through Whisper's check like a
        # weak one (26/11: two empty beeps had 128 and 288 ms). 0 = as before.
        self.free_min_voice_ms = free_min_voice_ms
        self._short_burst = False  # the burst under way began as a short free wake
        self._check_short_ms: int | None = None  # the voice of the short free wake being checked
        self._silent_wake = False  # the detection firing now was already rejected as silence
        # Saves what a second chance rejected, apart from the requests, with a cap of its own
        # (the negatives to retrain "claudio" on), and what was heard over a reply that was
        # not for CLAUDIO. None: near misses in audio_sink, as before.
        self.rejected_sink = rejected_sink
        # The microphone's digital boost when there is no AutoGain (level None).
        self.input_gain_db = input_gain_db
        # At rest every phrase `room` closes is written by `hear_at_rest` and looked for the name
        # (None: only the wake word models wake). What does not say it goes to `room_log`, and
        # the last one stays here too (when, text, audio), in memory only.
        self.room = room
        self.hear_at_rest = hear_at_rest
        self.room_log = room_log
        self._unnamed: tuple[float, str, np.ndarray] | None = None
        self.errors_dir = errors_dir  # where "segna errore" copies the last phrase heard
        # Off, Whisper leaves the graphics card (assistant/light_off.py); `_whisper_used`: when he
        # last had something to do there.
        self.light_off = light_off
        self._whisper_used = 0.0
        self._whisper_leaving = self._whisper_returning = False
        self._wait_whole = False  # the wake word's check hears all that was kept, not its end
        self._after_clip: list[np.ndarray] = []  # and what came while it did
        self._slow_note: asyncio.Task[None] | None = None
        self._room_run = 0  # changes each time CLAUDIO leaves the rest
        self._room_checks: set[asyncio.Task[None]] = set()
        self._known_text: str | None = None  # the request, when that pass already wrote it
        # Whether a phrase is a request: the rules live in intake.py. Their settings are also
        # attributes of the Assistant (properties below).
        self.intake = RequestFilter(
            verify_wake=verify_wake,
            claude_min_words=claude_min_words,
            only_addressed=only_addressed,
            closed_list_max_words=closed_list_max_words,
            noise=noise,
            continue_incomplete=continue_s > 0,
        )
        # Whisper's confidence in each segment of the last transcription (the noise filter).
        # None: not known, only the speech level is judged.
        self.stt_segments = stt_segments
        # After a reply, listen this long for another request without the wake word (0: off).
        self.conversation_s = conversation_s
        # A phrase left halfway ("apri Chrome e cerca...") waits this long for its end (0: off).
        self.continue_s = continue_s
        self._continued: str | None = None  # the text of the phrase that is going on
        self.barge_in = barge_in  # None: the microphone is ignored while speaking
        # The echo of the reply playing, measured by the listener over it. None: no listener,
        # no echo measured.
        self.reply_echo = (
            ReplyEcho(barge_in.min_dbfs, barge_in.answer_over_echo_db) if barge_in else None
        )
        # A detection scoring below this wakes CLAUDIO only if Whisper hears the name (the
        # second chance): a 0.34 on Claudio's own voice or the TV no longer beeps. 0: off.
        self.confirm_below = confirm_below
        # Wake word models whose every detection Whisper checks ("claudio" alone: noisy).
        self.always_confirm = always_confirm
        # The forced score of the name wakes a model when Whisper wrote something else: the
        # texts to score, and per model (name_fit_min, the model's own score minimum).
        self.name_fit_texts = name_fit_texts
        self.name_fit = dict(name_fit or {})
        self.unclear_min = unclear_min
        # audio -> Whisper's n-best: tried on a request no command understands.
        self.closed_list = closed_list
        # A request for Claude that Whisper doubted (a segment below `unsure_logprob`; None:
        # never judged) is passed on with up to `alternatives` other transcriptions, through
        # `on_heard`, called before every reply (None: Claude only gets the text).
        self.unsure_logprob = unsure_logprob
        self.alternatives = alternatives
        self.on_heard = on_heard
        # A phrase about to be dropped that may be a misheard command: Claude's guess
        # (LocalResponder.guess) answers it, asks "Hai detto: ...?" or lets it drop.
        self.guess = guess
        # A short phrase no command understands, about to go to Claude or to be dropped:
        # Whisper's second opinion, local and free, before Claude's guess (stt/recovery.py).
        self.command_recovery = command_recovery
        self._candidates: list[str] | None = None  # the closed list's n-best, when it ran
        self._barge_checking = False
        # A phrase heard over the reply while Whisper was busy (audio, loudest dBFS), the piece
        # of the reply that played when the first phrase in it began, and the request whose
        # reply it was heard over.
        self._barge_pending: tuple[np.ndarray, float] | None = None
        self._pending_piece = ""
        self._pending_request: Interaction | None = None
        # The slices of a phrase still being said over the reply (audio, loudest dBFS).
        self._barge_slices: list[tuple[np.ndarray, float]] = []
        # The barge-in listener since it started over: its last frames, the samples fed to it,
        # where its last phrase ended and where the phrase going on begins (its pre-roll
        # included), and the piece of the reply that played when that phrase began.
        self._barge_heard: deque[np.ndarray] = deque(maxlen=GOING_FRAMES)
        self._barge_fed = 0
        self._barge_reset_at = 0
        self._phrase_from = 0
        self._phrase_piece = ""
        # The question's sentence an answer begun over the one before took over before it
        # played (early-answer mark): the cut of the reply counts it as heard.
        self._asked_over = ""
        # The phrase over the question still going when it ended: before the answer window's
        # deaf frames, how long its head that did not fit lasted (ms), and the frames heard
        # before it since the listener last started over.
        self._going: list[np.ndarray] = []
        self._going_lost_ms = 0
        self._going_before: list[np.ndarray] = []
        # What the window heard while deaf, and what it was for this window (metrics).
        self._deaf: deque[np.ndarray] = deque(maxlen=DEAF_FRAMES)
        self._deaf_heard = np.zeros(0, dtype=np.float32)
        # The answer window kept the end of its deaf start: what came before it (None: none).
        self._deaf_lost: np.ndarray | None = None
        self._interrupted = False  # the reply being spoken was cut short by "basta"
        # A spoken request is being transcribed or answered and nothing has been said yet: the
        # microphone listens as it does over the reply. Typed requests and announcements never.
        self._listens_while_thinking = False
        # "basta" was heard before the first word: the request ends as stopped.
        self._stop_before_reply = False
        # A stop word heard over this request, in a session: True it closes it, False the
        # session starts again. None: none heard.
        self._stop_closes: bool | None = None
        # The phrase the listener is hearing began while Whisper worked on the request: it is
        # not a new request, only a "basta" in it counts.
        self._phrase_stop_only = False
        # A voice took over while CLAUDIO spoke: the start of the next request, then the frames
        # heard until the reply has stopped. None: nobody interrupted.
        self._takeover: tuple[np.ndarray, list[np.ndarray]] | None = None
        self._reply_parts: list[str] = []  # the reply being spoken (to recognise its echo)
        self._said = ""  # the reply before the request being handled
        # microphone and level (before the gain) of the last request: an answer is judged by it
        self._request_level: tuple[str | None, float] | None = None
        self._heard_echo = False  # the last phrase over the reply was CLAUDIO's own voice
        # The loudest echo of CLAUDIO's voice in the reply now playing (None: none, headphones).
        self._echo_dbfs: float | None = None
        # EchoCanceller.run when that reply began to sound (None: its echo was not cancelled).
        self._reply_cancel_run: int | None = None
        # When the microphone may be hearing CLAUDIO itself (a beep, a reply, their tail):
        # the wake word and the windows that open after CLAUDIO spoke do not listen then.
        self.own_sound = OwnSound(endpointer.sample_rate, echo_tail_ms, answer_echo_tail_ms)
        # The answer window's tail by the output a sound came out of (measured: none with the
        # headset); any other output gets answer_echo_tail_ms.
        self._answer_tail_default = answer_echo_tail_ms
        tails = answer_echo_tail_by_output or {}
        self._answer_tails = {name.casefold(): ms for name, ms in tails.items()}
        self._sound_output = ""  # the output the last sound came out of ("": not known)
        self._wake_stale = False  # the wake word model heard CLAUDIO: reset it before use
        # A reply cut by a new request, still read to its end: resumed once that request is
        # answered. None: no reply was cut.
        self._cut: CutReply | None = None
        # The text a "continua" says again: a cut reply that was not resumed by itself, or one
        # stopped with "basta" after it was fully written. None: nothing is missing.
        self._unsaid_rest: CutReply | None = None
        # "continua" cut the reply to go back to `_unsaid_rest`: the cut does not make it stale.
        self._back_to_rest = False
        # The reply this request cut, while its answer plays: kept for "continua" only after it.
        self._pending_rest: CutReply | None = None
        # The story a local answer was going back to, when a new request cut that answer: the
        # new request goes back to it instead (13/11: the time asked twice).
        self._carried: CutReply | None = None
        responder.can_resume = self._can_resume
        responder.mark_error = self._mark_error
        self.system.subscribe(self._forget_rest_when_off)  # also from the tray menu
        self.system.subscribe(self._end_questions_when_silenced)
        self.system.subscribe(self._drop_deaf_when_switched)
        self.system.subscribe(self._end_session_when_silenced)
        self.system.subscribe(self._forget_room_when_off)
        self.system.subscribe(self._on_light_switch)
        # When the listening session ends (self.clock()); None at rest and while off.
        self._session_until: float | None = None
        self._session_listeners: list[Callable[[float], None]] = []
        self._dropped_in_session = False  # the phrase just dropped leaves the session open
        self._others_talking = False  # Claude met a phrase of this session with silence
        self._listened = 0  # samples the window heard before its phrase began
        # Frames heard since the last phrase went to Whisper: if it was someone talking, they
        # are the rest of the request.
        self._since_check: deque[np.ndarray] = deque(maxlen=HELD_FRAMES)
        self._checking = False
        # The check under way: started by a detection over its threshold (Whisper confirms
        # the model) or by a near miss under it (a second chance), and the scores of the
        # detections it dropped while Whisper listened.
        self._check_detected = False
        self._late: list[float] = []
        # A check waits for WAKE_CHECK_DELAY_S of audio after its detection (the end of the
        # name is not yet in the clip when the model fires): what it was started by, the
        # audio it will hear and how much of the 200 ms is still to come.
        self._waiting: tuple[str, float, bool] | None = None  # name, score, off at the detection
        self._wait_audio: list[np.ndarray] = []
        self._wait_keep = self._wait_left = 0
        self._checks: set[asyncio.Task[None]] = set()
        self._stt_lock = asyncio.Lock()  # Whisper is used by one thing at a time
        self._recent = RingBuffer(int(endpointer.sample_rate * WAKE_CHECK_S))
        self._prewake = np.zeros(0, dtype=np.float32)
        self._wake_audio = np.zeros(0, dtype=np.float32)
        self._held: deque[np.ndarray] = deque(maxlen=HELD_FRAMES)
        self._warned_quiet = False
        self.state = State.IDLE
        self._state_listeners: list[Callable[[State], None]] = []
        self._heard_listeners: list[Callable[[str], None]] = []
        self._called_listeners: list[Callable[[str], None]] = []
        self._asking_listeners: list[Callable[[bool], None]] = []
        self._asking = False  # the answer window is open and its listeners were told
        self._interaction: Interaction | None = None
        # The microphone the request is heard on: the capture may move to another one before
        # the reply ends, and the phrase's level must not be credited to that one.
        self._heard_on: str | None = None
        # the gain the phrase was captured at (AutoGain may move it before the phrase is decided)
        self._heard_gain = 0.0
        self._takeover_capture: tuple[str | None, float] = (None, 0.0)  # same, for a takeover
        self._task: asyncio.Task[None] | None = None
        self._beeps: set[asyncio.Task[None]] = set()
        # Finished interactions (for tests/benchmarks). Bounded: always-on runs last for weeks.
        self.history: deque[dict[str, Any]] = deque(maxlen=HISTORY_MAX)

    def subscribe(self, listener: Callable[[State], None]) -> None:
        """Call `listener(state)` after every change of state, on the event loop thread: it must
        return at once (the on-screen presence hands the state to its own process)."""
        self._state_listeners.append(listener)

    def subscribe_heard(self, listener: Callable[[str], None]) -> None:
        """Call `listener(text)` once for every spoken phrase that reaches the router, never
        while off. On the event loop thread, as `subscribe`."""
        self._heard_listeners.append(listener)

    def subscribe_called(self, listener: Callable[[str], None]) -> None:
        """Call `listener(text)` when a phrase was the name (or a greeting) alone: CLAUDIO waits
        for the request, and `subscribe_heard` says nothing of it. Never while off. On the event
        loop thread, as `subscribe`."""
        self._called_listeners.append(listener)

    def subscribe_asking(self, listener: Callable[[bool], None]) -> None:
        """Call `listener(True)` when the window for the answer to CLAUDIO's question listens,
        `listener(False)` as soon as it stops (phrase ended, silence), before the answer is
        transcribed. It listens again, with a new `True`, after the name alone or a phrase
        left halfway. On the event loop thread, as `subscribe`."""
        self._asking_listeners.append(listener)

    def subscribe_session(self, listener: Callable[[float], None]) -> None:
        """Call `listener(seconds)` with the time left each time the listening session starts
        or starts again, `listener(0.0)` once when it closes or Claudio is turned off. Nothing
        for a phrase said to others. On the event loop thread, as `subscribe`."""
        self._session_listeners.append(listener)

    def _tell(self, listeners: list[Callable[[T], None]], value: T) -> None:
        for listener in listeners:
            try:
                listener(value)
            except Exception:  # whoever watches never stops the listening
                log.exception("Avviso alla presenza non riuscito")

    def _set_state(self, state: State) -> None:
        if state != self.state:
            log.debug("Stato: %s -> %s", self.state, state)
            if self.state is State.IDLE:
                self._leave_room()
            self.state = state
            for listener in self._state_listeners:
                try:
                    listener(state)
                except Exception:  # whoever watches never stops the listening
                    log.exception("Avviso del cambio di stato non riuscito")
            inter = self._interaction  # every way into and out of the answer window
            asking = (
                state is State.LISTENING
                and inter is not None
                and inter.info.get("wake_word") == FOLLOW_UP
            )
            if asking != self._asking:
                self._asking = asking
                self._tell(self._asking_listeners, asking)

    @property
    def checking_wake(self) -> bool:
        """Whisper is checking a wake word, a near miss or a phrase at rest: the state is still
        IDLE, but the phrase is being listened to."""
        return self._checking or self._room_busy

    async def run(self, frames: AsyncIterator[np.ndarray]) -> None:
        log.info("Pronto: in ascolto della wake word")
        try:
            async for frame in frames:
                await self.handle_frame(frame)
                if self.system.stopping and self.state is State.IDLE:  # after "A presto."
                    log.info("Spegnimento richiesto a voce: chiudo")
                    break
        finally:
            await self.wait_idle()

    async def handle_frame(self, frame: np.ndarray) -> None:
        if self._waiting is not None and self.state is not State.IDLE:
            self._start_check()  # no more idle frames to wait for: the check hears what it has
        own = self.own_sound.in_frame(len(frame))  # CLAUDIO's own sound may be in it
        if self.state == State.IDLE:
            self._on_idle_frame(frame, own)
            if self.state is State.IDLE:
                self._on_room_frame(frame, own)
                self._leave_card_when_off()
        elif self.state == State.LISTENING:
            self._on_listen(frame, own)
            self._end_expired_session()
        elif self.state == State.TRANSCRIBING:
            self._held.append(frame)  # the request itself, if the phrase was only the wake word
            self._on_thinking_frame(frame, own)
        elif self.state == State.RESPONDING:
            if self._interaction is not None:  # a spoken phrase, on which Claude may stay silent:
                self._held.append(frame)  # what is said meanwhile is listened to after it
            self._on_thinking_frame(frame, own)
        elif self.state == State.SPEAKING and self.barge_in is not None:
            self._on_barge_frame(frame, self.barge_in)

    def _on_thinking_frame(self, frame: np.ndarray, own: bool) -> None:
        """Before the first word of a spoken request's reply the listener of the reply is on,
        except for CLAUDIO's own sound (a beep)."""
        if self._listens_while_thinking and self.barge_in is not None and not own:
            self._on_barge_frame(frame, self.barge_in)

    def _listen_while_thinking(self) -> None:
        """Arm the listener over the reply for a request being transcribed or answered."""
        self._listens_while_thinking = self.barge_in is not None
        self._stop_before_reply = False
        self._stop_closes = None
        self._phrase_stop_only = False
        self._barge_pending = None
        self._reset_barge_listener()

    def _reset_barge_listener(self) -> None:
        if self.barge_in is not None:
            self.barge_in.endpointer.reset(timeout_s=WHILE_SPEAKING_S)
            self._since_check.clear()
            self._barge_slices = []
            self._barge_heard.clear()
            self._barge_fed = self._barge_reset_at = 0

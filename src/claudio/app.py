"""Orchestrator and state machine:
IDLE -> LISTENING -> TRANSCRIBING -> RESPONDING -> SPEAKING -> IDLE."""

from __future__ import annotations

import asyncio
import enum
import logging
import math
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import numpy as np

from claudio.audio.own_sound import OwnSound
from claudio.audio.reply_echo import BRIDGE_FRAMES, ReplyEcho, recent_stretch
from claudio.audio.ring_buffer import RingBuffer
from claudio.audio.vad import Endpointer, EndpointEvent
from claudio.audio.watch import loudest_dbfs
from claudio.config import NoiseSettings
from claudio.echo import echo_around_name, is_echo, recent_reply
from claudio.intake import (
    BARGE_IN,
    CONVERSATION,
    FOLLOW_UP,
    GUESSED_DROPS,
    NEVER_GUESSED,
    PRECALL,
    Decision,
    Doubt,
    Heard,
    Hearing,
    Kind,
    Recovery,
    RequestFilter,
    Segment,
    Verdict,
    answer_close,
    content_words,
    echo_of,
    unsure,
)
from claudio.intake import addressed_to_claudio as addressed_to_claudio  # re-exported
from claudio.metrics import Interaction, MetricsWriter
from claudio.protocols import (
    LevelControl,
    Responder,
    Speaker,
    StrictWake,
    Transcriber,
    WakeWordDetector,
)
from claudio.resume import (
    ACTION_STOPPED,
    RESUME_PREFIX,
    DrainedStream,
    ends_the_reply,
    is_story,
    remainder,
    worth_resuming,
)
from claudio.router.normalizer import (
    GREETINGS,
    heard_wake_word,
    normalize,
    only_wake_words,
    said_in,
    split_at_wake_word,
)
from claudio.safety.confirmation import Answer, parse_answer
from claudio.stt.recovery import NO_FIT, CommandRecovery, SecondHearing
from claudio.system import HIDDEN, OFF, ON, PAUSE, SystemControl
from claudio.tts.sentence_splitter import SentenceSplitter, joined_reply
from claudio.wakeword.verifier import clipped_name, unclear

log = logging.getLogger(__name__)

PREWAKE_S = 1.5  # audio kept before the wake word: one-breath phrases and the saved WAV
ECHO_MARGIN_DB = 3.0  # a voice must be this much louder than the echo to lower the reply
HELD_FRAMES = 100  # frames kept while transcribing (~8 s), replayed if we listen again
LEAD_IN_S = PREWAKE_S  # one breath: how much of the audio before the detection Whisper gets
# What Whisper hears to check the name. The "claudio" model fires late, on the next word when
# the user speaks in one breath: in 1.5 s the "C" was cut off and Whisper wrote "l'audio" (25/10).
WAKE_CHECK_S = 2.5
WAKE_CHECK_DELAY_S = 0.2  # the check's clip ends this long after the block that started it
QUIET_SPEECH_DBFS = -30.0  # loudest 32 ms of a phrase below this: the microphone is too quiet
HISTORY_MAX = 200  # finished interactions kept in memory
WHILE_SPEAKING_S = 3600.0  # the barge-in listener never times out while CLAUDIO speaks
CONTINUE_COMMAND = "continue_reply"  # config/commands.toml: "continua", action "resume"
CUT_FINISH_S = 5.0  # a cut reply still arriving from Claude: wait this long for the rest
# The outcomes of a request that was really said to Claudio: the microphone level learns from
# these only (a false wake, noise, the TV in the conversation window or a timeout are not it).
LEVEL_OUTCOMES = frozenset({"ok", "interrupted", "stopped", "paused"})
# The conversation window is deaf while the reply can still be in the room: a phrase heard
# later than this once it listens cannot be the reply's echo, whatever words it shares with
# it (28-29/10: "apri la chat" after "Chiudo la chat." was dropped as CLAUDIO's own voice).
ECHO_GRACE_MS = 300
# Nor can a phrase with more voice than this: the echo left after the reply and its tail is a
# fading word or two (29/10: 3 s of "non si dice sono sempre ragione..." said over the end of
# the reply were dropped as its echo).
ECHO_VOICE_MS = 1000
OTHER_HEARINGS = 3  # of Whisper's other guesses, given to Claude with a phrase to guess
NEARBY_CHARS = 1000  # of the PC's folder, program and window names given to the pre-call
# A phrase said over the reply is judged whole: its slices are only checked for "basta" while
# the voice goes on, up to this long (then it is judged anyway: the TV never pauses).
BARGE_PHRASE_MAX_S = 8.0
# After a slice, no clear voice and no pause for this long: the phrase is judged as it is.
BARGE_RESTART_S = 1.5
# What a window heard while it was deaf (the reply's tail, the beep) is kept this long, and
# put before a phrase whose voice was already there when the window began to listen.
DEAF_FRAMES = 12  # ~1 s of 80 ms frames
DEAF_JOIN_S = 0.3
# The phrase over a question still going when it ends goes before the answer window's deaf
# frames (G5 D2, T7), up to this many 80 ms frames (BARGE_PHRASE_MAX_S): longer, its head is lost.
GOING_FRAMES = 100


class State(enum.StrEnum):
    IDLE = "idle"
    LISTENING = "listening"
    TRANSCRIBING = "transcribing"
    RESPONDING = "responding"
    SPEAKING = "speaking"


@dataclass
class BargeIn:
    """Listens while CLAUDIO speaks: its own endpointer (its own, stricter VAD, so the
    request's stats stay intact) and a quick Whisper pass on each phrase. "basta" stops the
    reply; other words said close to the microphone stop it too and become the next request.

    `mode`: "duck" lowers the reply as soon as a loud voice starts and stops it when Whisper
    hears words; "stop" stops it at once; "confirm" waits for Whisper at full volume.
    `min_dbfs`: the loudest 32 ms of the voice must reach this before the microphone's gain
    (the TV and the echo do not): AutoGain moves by up to 12 dB, the room does not.
    `needs_name`: a new request said over the reply must have the name ("Claudio, che ore
    sono") or be a local command; "basta" always works. With speakers the reply's echo is
    never taken for a request (the user 26/10: it answered its own voice).
    `echo_similarity`: 0-100, a phrase whose letters are this close to what was just said
    is the echo (echo.py); 0 = only the word check."""

    endpointer: Endpointer
    transcribe: Callable[[np.ndarray], str]
    mode: str = "duck"
    min_dbfs: float = -42.0
    # A voice over a question, or in its answer window's deaf start, counts only this many dB
    # over the question's echo measured while it played (ReplyEcho), and never under min_dbfs.
    answer_over_echo_db: float = 10.0
    # Only on these (microphone, output) pairs, part of each name in any case: the microphone in
    # use and the output the question came out of. Prova M measured their echo; on any other
    # pair such a voice is left as before G5 D2 (Ruling 17).
    answer_over_echo_pairs: tuple[tuple[str, str], ...] = ()
    duck_volume: float = 0.3
    # (microphone part, output part, volume): on the first pair in use the reply is lowered to
    # that volume instead of duck_volume (parts as in answer_over_echo_pairs).
    duck_volume_by_pair: tuple[tuple[str, str, float], ...] = ()
    # (microphone part, output part, dBFS before the gain): on the first pair in use this is the
    # reply's echo level, fixed: it replaces the one learnt per reply, and nothing is learnt there.
    echo_level_by_pair: tuple[tuple[str, str, float], ...] = ()
    # A phrase taken for echo sets the echo level only if it is at most this many dB over the
    # echo ReplyEcho measured in this reply (None: no cap, as before 26/11: a loud "Confermo."
    # taken for echo kept the level up for the whole session).
    echo_level_margin_db: float | None = None
    needs_name: bool = False
    echo_similarity: float = 70.0
    # A reply cut by a new request goes on ("Dicevo: ...") after that request is answered,
    # if it took less than this (0: never) and the reply was long enough to be worth it.
    resume_s: float = 60.0
    resume_min_chars: int = 200
    # "continua" says again the text still missing of a cut reply for this long (the time after
    # which Claude's context starts over too).
    rest_s: float = 300.0


@dataclass(frozen=True)
class CutReply:
    """A reply a new request cut short: the stream still reading it, the sentences that had
    started playing, when it was cut, whether it answered a request Whisper was
    unsure of, whether it was already a resumed one ("Dicevo: ...") and (once read) the part
    not said."""

    stream: DrainedStream
    played: list[str]
    at: float
    unsure: bool = False
    resumed: bool = False
    rest: str = ""
    handle: object | None = None  # Claude's turn that was cut: "Dicevo" completes its history
    dropped: bool = False  # its action was stopped: not resumed, the words would repeat the promise
    story: bool | None = None  # judged on the original reply once resumed; None: judge its text


class Going(NamedTuple):
    """The phrase over a question still going when the question ended (G5 D2, T7): its frames
    from the first of its pre-roll, up to GOING_FRAMES, and how long its head that did not fit
    lasted (ms): voice lost, as the deaf voice before an answer is. `before`: the frames before
    it since the barge-in listener last started over (Ruling 20)."""

    frames: list[np.ndarray]
    lost_ms: int = 0
    before: tuple[np.ndarray, ...] = ()


def ends_question(piece: str, question: str) -> bool:
    """`piece`, a piece of the reply, is the end of `question`: the sentence that asks it."""
    said = normalize(piece, drop_fillers=False).split()
    asked = normalize(question, drop_fillers=False).split()
    return bool(said) and asked[-len(said) :] == said


def question_sentences(question: str) -> list[str]:
    """`question` in the sentences the voice says: the last one asks it."""
    splitter = SentenceSplitter(max_chars=len(question) + 1)
    return splitter.feed(question) + splitter.flush()


def before_question(piece: str, question: str) -> bool:
    """`piece` ends what `question` says before its last sentence, the one that asks: an answer
    begun over it counts as one begun over the question (rule A, G5 D3: in the S bis the user's
    «Confermo.» began there twice)."""
    sentences = question_sentences(question)
    return len(sentences) > 1 and ends_question(piece, " ".join(sentences[:-1]))


class Assistant:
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
        self.system = system or SystemControl()  # pause and "spegniti", shared with the router
        transcriber.hides_text = lambda: self.system.off  # Whisper's own logs: see _kept()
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
        self._reading = ""  # Haiku's pre-call reading of a request no command matches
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
        # included), and the piece of the reply that played when that phrase began (T7).
        self._barge_heard: deque[np.ndarray] = deque(maxlen=GOING_FRAMES)
        self._barge_fed = 0
        self._barge_reset_at = 0
        self._phrase_from = 0
        self._phrase_piece = ""
        # The question's sentence an answer begun over the one before took over before it
        # played (rule A, R1): the cut of the reply counts it as heard.
        self._asked_over = ""
        # The phrase over the question still going when it ended: before the answer window's
        # deaf frames, how long its head that did not fit lasted (ms), and the frames heard
        # before it since the listener last started over (Ruling 20).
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
        # When the microphone may be hearing CLAUDIO itself (a beep, a reply, their tail):
        # the wake word and the windows that open after CLAUDIO spoke do not listen then.
        self.own_sound = OwnSound(endpointer.sample_rate, echo_tail_ms, answer_echo_tail_ms)
        # The answer window's tail by the output a sound came out of (prova M: none with the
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
        # new request goes back to it instead (H2 ter 13/11, the time asked twice).
        self._carried: CutReply | None = None
        responder.can_resume = self._can_resume
        self.system.subscribe(self._forget_rest_when_off)  # also from the tray menu
        self.system.subscribe(self._end_questions_when_silenced)
        self.system.subscribe(self._drop_deaf_when_switched)
        self._kept_after_empty = False  # the window already outlived one empty phrase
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

    def _set_state(self, state: State) -> None:
        if state != self.state:
            log.debug("Stato: %s -> %s", self.state, state)
            self.state = state

    @property
    def checking_wake(self) -> bool:
        """Whisper is checking a wake word or a near miss: the state is still IDLE, but the
        phrase is being listened to."""
        return self._checking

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
        elif self.state == State.LISTENING:
            self._on_listen(frame, own)
        elif self.state == State.TRANSCRIBING:
            self._held.append(frame)  # the request itself, if the phrase was only the wake word
            self._on_thinking_frame(frame, own)
        elif self.state == State.RESPONDING:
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
            # "I heard you, say accenditi" (the user 30/10). Never on the model's score alone,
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
        if self.second_chance is None or self._checking:
            self._log_near_miss(name, score, heard)
            return
        self._checking = True  # from now on: no second check, the microphone stays
        self._check_detected, self._check_short_ms, self._late = detected, short_voice_ms, []
        delay = int(self.endpointer.sample_rate * WAKE_CHECK_DELAY_S)
        self._waiting = (name, score, self.system.off)  # the state when it was heard
        self._wait_audio, self._wait_keep, self._wait_left = [heard], len(heard) + delay, delay

    def _wait_for_check(self, heard_now: np.ndarray) -> None:
        if self._waiting is None:
            return
        self._wait_audio.append(heard_now)
        self._wait_left -= len(heard_now)
        if self._wait_left <= 0:
            self._start_check()

    def _start_check(self) -> None:
        """Whisper listens to the 2.5 s that end WAKE_CHECK_DELAY_S after the detection (a
        block may bring more than that: the excess is cut)."""
        assert self._waiting is not None
        name, score, off = self._waiting
        self._waiting = None
        audio = np.concatenate(self._wait_audio)[: self._wait_keep]
        self._wait_audio = []
        clip = audio[-self._recent.capacity :]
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
            self._log_near_miss(
                name, score, heard, off=off, second_chance=text, superseded=True, **info
            )
            return
        if voice is not None and voice < self.wake_min_voice_ms:
            log.debug("Seconda possibilità: nessuna voce (%d ms), niente da fare", voice)
            self._log_near_miss(name, score, heard, rejected="no_voice", **info)
            return
        if heard_wake_word(text) or weak:
            log.info("%s sentito %r (%s): attivo", *self._check_words(name, score, text, info))
            self._on_wake(name, score, second_chance=self._kept(text), **info)
            if (
                not self.endpointer.started
                and not only_wake_words(text)
                and self.responder.understands(text)
            ):
                # A command said whole before the wake word fired, too long ago for the
                # lead-in ("Claudio, accenditi." heard here, then a timeout): what the second
                # chance heard is the request; it ends with the usual pause.
                self.endpointer.resume(heard)
                assert self._interaction is not None
                self._interaction.mark("speech_start")
            return
        if self._unsure_wake(name, score, text, voiced=bool(voice)):
            # Not a second chance: the request must have the name or be a command (verify).
            log.info("Whisper non ha capito %r (punteggio %.2f): ascolto e verifico", text, score)
            self._on_wake(name, score, wake_unclear=text, **info)
            return
        forced = await self._forced_score(name, score, hearing, info)
        if self.state is not State.IDLE or self.system.off is not off:  # changed while scoring
            self._log_near_miss(
                name, score, heard, off=off, second_chance=text, superseded=True, **info
            )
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
            return
        log.info("%s sentito %r (%s): niente da fare", *self._check_words(name, score, text, info))
        self._log_near_miss(name, score, heard, second_chance=text, rejected="no_name", **info)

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
        """A check's log line: over its threshold Whisper only confirms the model (H2 quater,
        13/11, read "Seconda possibilità ... 0.28" as a model under its 0.25). The score is the
        first frame over the threshold: the peak and the frames dropped while Whisper listened
        tell whether a word was cut (the evidence T2 of plan W waits for)."""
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
        Heard while `off` (default: now): no audio, and none of its words in the row."""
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

    def _on_listen(self, frame: np.ndarray, own: bool = False) -> None:
        """`own`: CLAUDIO's own sound may be in the frame. A window that opened after CLAUDIO
        spoke (the conversation, the answer to "Confermi?") does not hear it: the end of the
        reply and the beep are still in the room. After a wake word, or the name alone said
        in the conversation window, the user may already be talking over the beep: that phrase is
        heard whole."""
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
        if window == FOLLOW_UP and not self._listened:  # the first frame the window hears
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
                self.responder.prepare()  # no wake word in the conversation window
                sr = self.endpointer.sample_rate
                self._interaction.info["listened_ms"] = round(self._listened * 1000 / sr)
        elif event is EndpointEvent.TIMEOUT:
            if self._interaction.info.get("wake_word") == CONVERSATION:
                log.info("Fine della conversazione: torno in attesa della wake word")
            else:
                log.info("Nessuna richiesta dopo la wake word: torno in attesa")
            self._beep("cancel")
            # Silence: a question, Claude's or a local command's, keeps waiting (ACTION_TTL_S) for
            # "Hey Claudio, confermo" (24/10: the user answered 30 s later and it had been dropped).
            self.responder.cancel_pending(silence=True)
            self._finish(outcome="timeout")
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
        """The phrase began while the conversation window was still deaf (the reply's tail,
        the beep: echo_tail_ms goes mostly on the speakers' delay, 0.17-0.41 s on 30/10).
        When the voice was there as soon as the window listened, the loud end of the deaf
        frames is its start. Only a voice louder than CLAUDIO's echo can be: the reply's end
        never goes to Whisper. Never in the window that answers "Confermi?": that one keeps
        its deaf voice before its first frame heard, over the question's echo
        (_deaf_voice_kept)."""
        if not self._deaf:
            return
        frames = list(self._deaf)
        self._deaf.clear()
        self._deaf_heard = np.concatenate(frames).astype(np.float32) / 32768.0
        sr = self.endpointer.sample_rate
        if inter.info.get("wake_word") != CONVERSATION or self._listened > DEAF_JOIN_S * sr:
            return  # an answer, or a voice that began later: the deafness hid nothing of it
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
        (Ruling 20, «il no conta»)."""
        if self.barge_in is None:
            return []
        floor = self.barge_in.min_dbfs
        return [f for f in frames if self._before_gain(loudest_dbfs(f)) >= floor]

    def _deaf_voice_kept(self, inter: Interaction) -> list[np.ndarray]:
        """The answer window's deaf frames to hear before its first frame heard (G5 D2): the
        most recent stretch clearly over the question's echo, before the gain (ReplyEcho), so
        a voice that goes on and a «sì» that ended while deaf are heard whole. Before the deaf
        frames, the phrase over the question still going when it ended (T7). The audio before
        and after the stretch is lost (deaf_answer: a «no» after a «sì» counts, I3), with the
        voice heard before that phrase (Ruling 20). Nothing ([]) without a measured echo (caso
        6), on a microphone and output pair whose echo prova M never measured (Ruling 17) or off
        (caso 12)."""
        floor = self._answer_floor(self._sound_output)  # the question's, as its answer tail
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
            stretch = recent_stretch(levels, floor, BRIDGE_FRAMES)
        kept = frames[stretch.start : stretch.stop]
        lost = [*frames[: stretch.start], *frames[stretch.stop :]]  # a «no» after it counts (I3)
        kept_ms = round(sum(map(len, kept)) * 1000 / self.endpointer.sample_rate)
        if floor is not None:
            inter.info["deaf_kept_ms"], inter.info["deaf_floor_dbfs"] = kept_ms, round(floor, 1)
        if kept or going:  # else the deaf audio is all lost, as _deaf_audio() reads it
            lost = [*self._voice_before(heard_before), *lost]
            audio = np.concatenate(lost) if lost else np.zeros(0, dtype=np.int16)
            self._deaf_lost = audio.astype(np.float32) / 32768.0
        if kept:
            log.info(
                "Tengo la risposta cominciata mentre non ascoltavo (%d ms, sopra %.0f dBFS)",
                kept_ms,
                floor,
            )
        return kept

    async def _handle_utterance(self, audio: np.ndarray) -> None:
        inter = self._interaction
        assert inter is not None
        outcome = "ok"
        follow_up = False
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
                self._log_drop(decision, inter)
                if decision.kind is not Kind.FALSE_WAKE:  # a false wake ends in silence
                    await self._beep_now("cancel")
                return
            reply = await self._reply_to(decision, audio, segments, inter)
            # The reply this request cut, read to its end; or the story a cut local answer carried.
            resume = await self._unsaid(cut) or carried
            self._pending_rest = resume if self._story_rest(resume) else None
            if self._stop_before_reply:  # "basta" while Whisper worked: nothing is asked or said
                outcome = "stopped"
                await self._beep_now("cancel")
                return  # the reply is not started: the router and Claude never run
            cut = None
            self._set_state(State.RESPONDING)  # the listener armed at TRANSCRIBING goes on
            await self._speak_reply(
                reply, inter, on_first_audio=lambda: self._on_first_audio(inter)
            )
            outcome = self._reply_outcome(outcome)  # before the beep: it may be cancelled
            if outcome in ("paused", "stopped"):
                await self._beep_now("cancel")
            # A confirmation question ("Confermi?"): the answer comes without the wake word.
            follow_up = self.responder.awaiting and not self._interrupted and not self._silenced()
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
        # A question to Claude in between leaves the rest to "continua" (the user, H2 bis 13/11).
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
        self._reading = ""
        continued, self._continued = self._continued, None
        if not self.endpointer.extended:
            continued = None  # left over from a phrase that ended another way
        async with self._stt_lock:
            if continued is not None and not self.endpointer.spoke_again:
                # Nothing more was said: the same phrase, no second Whisper pass.
                text = continued
                segments = list(self.stt_segments()) if self.stt_segments is not None else []
            else:
                text = await asyncio.to_thread(self.transcriber.transcribe, audio)
                inter.whisper_prompt = getattr(self.transcriber, "last_prompt", "")
                segments = list(self.stt_segments()) if self.stt_segments is not None else []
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
            if self._silenced():  # off or paused meanwhile: nothing is asked
                self.responder.cancel_pending()
                return _no_reply()
            return _fixed_reply(decision.text)
        if not self.system.off:  # off: nothing goes to Claude, no n-best pass for it
            await self._tell_hearing(audio, decision.text, segments, inter)
        return self.responder.respond(decision.text, named=decision.named)

    def _reply_outcome(self, outcome: str) -> str:
        """`outcome`, unless the route or a barge-in says the reply ended another way."""
        route = self.responder.last_route
        if route.get("route") == "off":
            return "off"  # only "accenditi" is answered, without a sound otherwise
        if route.get("route") == "paused":
            return "paused"  # only the system commands are answered
        if route.get("command") == "stop" or self._stop_before_reply:
            return "stopped"  # "basta": the conversation is over
        return "interrupted" if self._interrupted else outcome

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
        else:  # also a question on a pair never measured: as before G5 D2 (Ruling 17, D4)
            await self._judge_stranded()
        route = self.responder.last_route
        if route and route is not route_before:  # else it never reached the router
            inter.info.update(route)
        if self._silenced():  # off or paused: no question survives, whoever armed it and when
            self.responder.cancel_pending()
        elif not follow_up:
            # An error or silence never leaves an action armed (a phrase said over the reply does:
            # it is the answer); a real cut also drops the offer.
            cut = outcome in ("interrupted", "stopped") and self._takeover is None
            self.responder.cancel_pending(cut=cut, takeover=self._takeover is not None)
        self._finish(outcome)
        if self._takeover is not None:
            self._listen_to_takeover()
        elif follow_up:
            self._listen_for_answer(going=going)
        elif self._keeps_conversation(outcome, inter):
            self._listen_for_answer(conversation=True)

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
        heard = Heard(
            wake_word=str(info.get("wake_word", "")),
            relistened="relisten" in info,
            continued="continued_from" in info,
            second_chance="second_chance" in info,
            name_scored="name_scored" in info,
            speech_dbfs=speech_dbfs,
            segments=segments,
            deaf_voice_ms=self._deaf_voice_before_answer(info),
            below_request_db=self._below_request(speech_dbfs),
            voice_ms=voice_ms,
            prompt=inter.whisper_prompt,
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
        if decision.kind is Kind.ANSWER and not cut:
            precalled = await self._precall(audio, decision, heard, inter)
            if precalled is not None:
                return replace(precalled, named=named)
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
            or self.system.paused  # paused: only the system commands, as they were heard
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
        e.g. one said over Claudio's reply once put back together (IT-1, 2.2). It takes the
        Whisper lock itself: never call it holding it. Whether the phrase is worth it (not the
        echo, not an answer, not while paused or off) is the caller's: see _may_recover()."""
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

    async def _precall(
        self,
        audio: np.ndarray,
        decision: Decision,
        heard: Heard,
        inter: Interaction,
    ) -> Decision | None:
        """A request Whisper was unsure of and no command understands, before it goes to the
        main model: Haiku reads it (brain/guess.py, [guess] precall). A command it reads is
        decided as a guess is (done, or "Hai detto: ...?"; levels 2-3 ask by themselves), any
        other reading goes to Claude with the request in `_reading`. None: nothing changes."""
        text = decision.text
        if (
            self.guess is None
            or self.on_heard is None
            or self.unsure_logprob is None
            or not text
            or self._silenced()
            or not unsure(heard.segments, self.unsure_logprob)
            or self.responder.awaiting
            or self.responder.answer_expected  # Claude just asked: this is its answer
            or self.responder.understands(text)
        ):
            return None
        alternatives = await self._alternatives(audio, text, inter)
        names = getattr(self.transcriber, "vocabulary", None)  # Whisper's prompt names
        doubt = self._doubt(
            text,
            PRECALL,
            heard,
            inter,
            alternatives,
            nearby=(names() if names else "")[:NEARBY_CHARS],
            # shortcut: the last request's command, empty after a Claude reply; upgrade when
            # the pre-call needs the last local command whatever came between
            last_command=str(self.responder.last_route.get("command", "")),
        )
        decided, recovery = await self._guess_decision(doubt, "precall", inter)
        if decided is None and recovery is not None:
            self._reading = recovery.said
        return decided

    def _doubt(
        self,
        text: str,
        reason: str,
        heard: Heard,
        inter: Interaction,
        alternatives: tuple[str, ...],
        **more: str,
    ) -> Doubt:
        """What is known about a phrase Claude is asked to read (a drop's guess, the pre-call)."""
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
            **more,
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
            log.info("Non è una richiesta, fine della conversazione: %r", text)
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
        """`candidate` is understood and keeps the verb of `text`."""
        if not self.responder.understands(candidate):
            return False
        if self.responder.keeps_verb(text, candidate):
            return True
        log.info(
            "Lista chiusa: %r scartata, il verbo non è in %r",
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
        the reply, without the name, it may be the TV (the memory then asks first)."""
        if self.on_heard is None:
            return
        addressed = inter.info.get("wake_word") not in (CONVERSATION, FOLLOW_UP, BARGE_IN) or (
            heard_wake_word(text)
        )
        hearing = Hearing(addressed=addressed)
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
            hearing = Hearing(True, alternatives, addressed, self._reading)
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
            self._candidates = candidates  # the pre-call and the note to Claude share one pass
        return _distinct(text, candidates, self.alternatives)

    def _keeps_conversation(self, outcome: str, inter: Interaction) -> bool:
        """After a reply the window stays open. An empty phrase in the window (noise Whisper
        threw away as "Grazie a tutti") keeps it open once more while Claude's question waits
        for its answer (26/10: the window closed and the "Confermo." after it was lost)."""
        system = self.system
        if self.conversation_s <= 0 or system.paused or system.off or system.stopping:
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
        if not self._going:  # the answer already going on gets no beep over it (IT-1, T7)
            self._beep("wake")  # deaf until it and the reply before it are out of the room
        self._listened = 0
        self._deaf.clear()
        self._deaf_heard = np.zeros(0, dtype=np.float32)
        self._deaf_lost = None
        self._prewake = np.zeros(0, dtype=np.float32)
        self._recent.clear()
        self.endpointer.reset(timeout_s=self.conversation_s if conversation else None)
        self._set_state(State.LISTENING)

    def _on_barge_frame(self, frame: np.ndarray, barge: BargeIn) -> None:
        if self._takeover is not None:  # the reply is stopping: keep the rest of the request
            self._takeover[1].append(frame)
            return
        self._since_check.append(frame)
        ep = barge.endpointer
        event = ep.process(frame)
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

    def _piece_playing(self) -> str:
        """The piece of the reply playing now ("": nothing plays).
        shortcut: the boundary of an answer over the question (rule A, G5 D3: from the sentence
        right before it) is early. A piece counts from when its first block goes to the player,
        not when it is heard, and a phrase from its START, 300 ms after the voice began; with
        the fallback voice in groups (Voice, Kokoro: jack_group_chars) the piece before may hold
        more sentences. The S bis (19/11) showed two answers begun 1.45 and 0.56 s before
        «Confermi?», over the sentence before (caso 10 lost both). Upgrade when a live session
        shows an answer begun earlier still, or a «sì» over the sentence before not meant as one."""
        played = self.speaker.played
        return played[-1] if self.state is State.SPEAKING and played else ""

    def _phrase_going(self, ep: Endpointer) -> Going:
        """The phrase the barge-in listener has open now: the one with a START (its slices
        too), else a voice begun without one yet, with the Endpointer's pre-roll before it
        (Ruling 3), as scripts/prova_m_analisi.barge_phrases reads it. Its frames from the one
        its first sample is in."""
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
        """The reply asked a question, whose answer window opens next (G5 D2, T7). The phrases
        over it are judged first, as at any reply's end; the one still going is not judged
        here: it goes before the window's deaf frames, once (caso 14)."""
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
            # (the user 28/10: with the echo keeping Whisper busy, some "stop" were lost).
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
        over a request now over, it is stale (caso 14): it never starts with the new one."""
        pending, self._barge_pending = self._barge_pending, None
        if pending is None or self._pending_request is not self._interaction:
            return
        if self._hears_over_reply() and self._takeover is None:
            self._start_barge_check(pending[0], barge, pending[1], piece=self._pending_piece)

    def _sounds_like_echo(self, barge: BargeIn) -> bool:
        """The voice starting now is no louder than CLAUDIO's own echo already heard: with
        speakers the reply would keep lowering (or stopping) itself on its own voice."""
        echo = self._echo_level(barge, self._output_playing())
        if echo is None:
            return False
        speech = self._before_gain(barge.endpointer.stats()["speech_dbfs"])
        return speech < echo + ECHO_MARGIN_DB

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
            # Heard over a reply now over, a question's answer window opened since (caso 14):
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

    def _stop_reply(self, text: str, with_echo: bool = False) -> None:
        """ "basta" was heard over the reply: it stops, and the conversation with it.
        `with_echo`: "stop" said over the reply, written together with the reply's echo."""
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
        """ "Claudio, continuo." said over the reply (H2 ter, 13/11): Whisper's n-best may hold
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
        found = next((c for c in candidates if self.responder.is_resume(c)), None)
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
        if text and self.responder.is_stop(text):
            self._stop_reply(text)
        elif text and self.responder.is_resume(text):
            self._go_on_asked(audio, text, dbfs)
        elif self._answers_question(text, dbfs, piece) or self._is_talking_to_me(text):
            # An answer over the question (T7) skips the check on its words: it is the echo's.
            self._take_over(audio, text)
        elif self._says_stop(text):
            self._stop_reply(text, with_echo=True)
        else:
            if self.barge_in is not None:  # before _left_alone gives the phrase to ReplyEcho
                self._learn_echo(dbfs, self.barge_in)
            self._left_alone(dbfs)
            log.info("Sentito mentre parlo, non è per me: %r", self._kept(text))
            if text and (saved := self._save_rejected(audio, "barge_ignored")):
                log.info("Salvato in %s (%.0f dBFS)", saved, dbfs if dbfs is not None else 0)
            self.speaker.duck(None)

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
        answer over the question must be louder than it (I2, the user: a voice over the reply
        before the question makes the answer wait for the window, as before G5 D2)."""
        if self.reply_echo is not None and dbfs is not None:
            self.reply_echo.echo_phrase(self._before_gain(dbfs))

    def _measured_pair(self, output: str) -> bool:
        """The microphone in use now and `output` (a name, "": unknown) are a pair prova M
        measured the question's echo on: part of each name in BargeIn.answer_over_echo_pairs,
        any case (Ruling 17, D4). A microphone without a name is never measured. The pairs'
        microphone part is short: the app knows only its first 31 characters (microphone_key)."""
        pairs = self.barge_in.answer_over_echo_pairs if self.barge_in is not None else ()
        return any(self._pair_in_use(mic, out, output) for mic, out in pairs)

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
        `output`), None if no pair has one."""
        pairs = barge.echo_level_by_pair if barge is not None else ()
        return next((v for mic, out, v in pairs if self._pair_in_use(mic, out, output)), None)

    def _echo_level(self, barge: BargeIn | None, output: str) -> float | None:
        """The level under which a voice is taken for CLAUDIO's own echo: the pair's expected
        echo, else the one learnt in this reply (None: none known)."""
        expected = self._expected_echo(barge, output)
        return self._echo_dbfs if expected is None else expected

    def _answer_floor(self, output: str) -> float | None:
        """The level a voice over the question, or in its answer window's deaf start, must
        reach before the gain (ReplyEcho), when it came out of `output`. None: no echo measured,
        or measured on a microphone and output pair whose echo prova M never saw (it may be
        louder): that voice is left as before G5 D2."""
        if self.reply_echo is None or not self._measured_pair(output):
            return None
        return self.reply_echo.floor()

    def _output_playing(self) -> str:
        """The output the reply is coming out of now ("": not known)."""
        try:
            return self.speaker.output_name
        except Exception:  # unknown: as an output never measured
            log.exception("Nome dell'uscita audio non disponibile")
            return ""

    def _answers_question(self, text: str, dbfs: float | None, piece: str) -> bool:
        """A yes or a no to the question waiting, begun while its own sentence or the one right
        before it played (G5 D3, rule A) and clearly louder than its echo, before the gain (G5
        D2, T7): its answer, whatever its words share with the question ("Confermo." and
        "Confermi?"). Level 3 only with its explicit words. Begun earlier (caso 10), or on an
        microphone and output pair never measured (Ruling 17), it is judged as before."""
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
            " (frase prima)" if early else "",  # rule A, not T7
        )
        if early:  # R1: it answered the question, though the cut may come before it plays
            self._asked_over = question_sentences(asked)[-1]
        return True

    def _played_and_asked(self) -> list[str]:
        """What the cut reply played, and the question's sentence an answer begun over the one
        before took over (R1, G5 D3): it was answered, so rule 6 does not ask it again."""
        played, asked, self._asked_over = list(self.speaker.played), self._asked_over, ""
        if asked and not said_in(asked, " ".join(played)):
            played.append(asked)
        return played

    def _go_on_asked(self, audio: np.ndarray, text: str, dbfs: float | None) -> None:
        """ "continua" said over a reply (the user, 13/11): with an older reply still waiting, this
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

    def _says_stop(self, text: str) -> bool:
        """A stop word ("stop", "basta", "zitto"...) somewhere in `text` that the reply itself
        does not say: the user's voice mixed with the echo, which Whisper writes as one phrase."""
        reply = "".join(self._reply_parts)
        said = set(normalize(reply, drop_fillers=False).split())
        said |= set(normalize(" ".join(self.speaker.played), drop_fillers=False).split())
        return any(
            w not in said and self.responder.is_stop(w)
            for w in normalize(text, drop_fillers=False).split()
        )

    def _echo_free(self) -> bool:
        """The microphone and output in use now are a pair prova M measured, and that output's
        answer tail is 0 ms: with the headset on the head CLAUDIO's voice does not reach the
        microphone (D4); round the neck it may come back, so the text echo check stays. Only for
        the echo's level."""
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
            # The reply says it too (a story about CLAUDIO, H2 12/11): the words around it tell.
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
        After a real wake word it is the wake word's own tail: no second beep."""
        log.info("Solo la wake word: ascolto la richiesta")
        inter.info["relisten"] = inter.info.pop("text")
        inter.info["relisten_logprob"] = round(
            min((s.avg_logprob for s in segments), default=0.0), 3
        )
        for stage in ("speech_start", "speech_end", "endpoint", "stt_done"):
            inter.marks.pop(stage, None)
        self._prewake = np.concatenate((self._prewake, self.endpointer.listened()))  # saved WAV
        self.endpointer.reset()
        if inter.info.get("wake_word") in (CONVERSATION, BARGE_IN) and not self._silenced():
            self._beep("wake")  # off or paused only the system commands count: no beep
        self._listen_to_held()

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

    async def handle_typed(self, text: str, speak: bool = False) -> str:
        """A message written in the chat window: the same router and Claude as a spoken
        request, between two spoken ones (never during). Silent unless `speak`: the reply is
        shown in the chat. Returns the reply."""
        while self.state is not State.IDLE:  # a spoken request goes first
            await asyncio.sleep(0.05)
        self._set_state(State.RESPONDING)  # the wake word waits until this is answered
        inter = Interaction(clock=self.clock, info={"wake_word": "typed", "text": text})
        inter.mark("stt_done")
        outcome = "ok"
        route_before = self.responder.last_route
        log.info("Scritto nella finestra: %r", text)
        cancelled = self._cancel_spoken_question()
        try:
            if self.on_heard is not None:
                self.on_heard(Hearing())  # typed: nothing misheard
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
                self.responder.cancel_pending()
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
            self._set_state(State.IDLE)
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
            if self.reply_echo is not None:
                self.reply_echo.started()  # each reply's echo is its own
            on_first_audio()

        try:
            await self.speaker.speak(text, on_first_audio=first_sound)
        finally:
            if sounding:
                self._sound_ended()
            handle = None
            heard = self._played_and_asked()  # also clears what R1 kept, whatever the end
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
        # `awaiting` still matters for a question that was heard whole ("Lo uso?"); one that was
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
        """Only a story waits for "continua" (the user, H2 ter 13/11): never a short answer, which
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
        return self.system.off or self.system.paused

    def _end_questions_when_silenced(self, what: str) -> None:
        """Off or paused (voice or tray): a question still waiting is over, so a "sì" after
        "accenditi" or during the pause runs nothing."""
        if what in (OFF, PAUSE):
            self.responder.cancel_pending()

    def _drop_deaf_when_switched(self, what: str) -> None:
        """Off or on again (voice or tray) inside a window's deaf start: its frames so far go
        (caso 12). On again, they were heard while off: none reaches Whisper or a file. The
        phrase over the question going on goes too: the question is over."""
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
            return None  # it asked something ("Lo uso?"): not a story to go on with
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
        if self.system.off or ends_the_reply(request) or self.clock() - cut.at > max_age_s:
            return  # off ("spegniti" cut it): nothing more is said
        # A resumed reply cut in its first sentence starts with "Dicevo:" already (H2 bis 13/11).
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
        while self.state is not State.IDLE or self._silenced():  # off or paused: after turn-on
            await asyncio.sleep(0.05)
        self._set_state(State.RESPONDING)  # the wake word waits until this is said
        try:
            await self._sound(self.speaker.speak(_fixed_reply(text)))
        except Exception:
            log.exception("Avviso a voce non riuscito")
        finally:
            self.wake.reset()
            self._set_state(State.IDLE)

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

    def _finish(self, outcome: str) -> None:
        # R1's mark ends with its request: an answer judged at the handover (_wait_for_checks)
        # set it after the reply's cut, when the question had played whole.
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
            row = self.metrics.write(inter) if self.metrics else inter.summary()
            self.history.append(row)
        self._interaction = None
        self._listens_while_thinking = False  # whichever way the request ended
        self._stop_before_reply = False
        self.wake.reset()
        self._set_state(State.IDLE)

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
        # The head of a phrase over the question that did not fit (T7): voice lost too.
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


def _distinct(text: str, candidates: Sequence[str], limit: int) -> tuple[str, ...]:
    """Up to `limit` of `candidates` that differ from `text` and from each other."""
    seen = {normalize(text, drop_fillers=False)}
    out: list[str] = []
    for candidate in candidates:
        key = normalize(candidate, drop_fillers=False)
        if key and key not in seen:
            seen.add(key)
            out.append(candidate)
    return tuple(out[:limit])


def _second_opinion(
    text: str, alternatives: Sequence[str], proposal: str | None
) -> tuple[str, ...]:
    """The recovery's proposal, past the alternatives' limit, unless empty or already there."""
    key = normalize(proposal or "", drop_fillers=False)
    known = {normalize(t, drop_fillers=False) for t in (text, *alternatives)}
    return (proposal,) if proposal and key and key not in known else ()


async def _no_reply() -> AsyncIterator[str]:
    return
    yield  # makes this an async generator


async def _fixed_reply(text: str) -> AsyncIterator[str]:
    """A fixed sentence of Claudio's own, as a reply stream."""
    yield text


# A typed message came while a question was waiting for a spoken answer.
TYPED_CANCELS_QUESTION = "Ho annullato la domanda a voce."

# A level 2-3 action written in the chat window: it is confirmed by voice only.
TYPED_NEEDS_VOICE = "Questa azione va confermata a voce: chiedimela parlando."

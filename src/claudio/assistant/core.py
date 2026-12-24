"""The state every part of the assistant shares, declared once for the type checker: the
parts are mixins of one class, and Assistant.__init__ (claudio.app) assigns it all."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np

from claudio.assistant.kinds import BargeIn, CutReply, Going, State
from claudio.audio.own_sound import OwnSound
from claudio.audio.reply_echo import ReplyEcho
from claudio.audio.ring_buffer import RingBuffer
from claudio.audio.vad import Endpointer
from claudio.intake import Doubt, Hearing, Recovery, RequestFilter, Segment
from claudio.metrics import Interaction, MetricsWriter
from claudio.protocols import LevelControl, Responder, Speaker, Transcriber, WakeWordDetector
from claudio.stt.recovery import CommandRecovery, SecondHearing
from claudio.system import SystemControl

T = TypeVar("T")


class Core:
    wake: WakeWordDetector
    endpointer: Endpointer
    transcriber: Transcriber
    responder: Responder
    speaker: Speaker
    metrics: MetricsWriter | None
    clock: Callable[[], float]
    audio_sink: Callable[[np.ndarray, str], str | None] | None
    level: LevelControl | None
    system: SystemControl
    second_chance: Callable[[np.ndarray], SecondHearing] | None
    voice_meter: Callable[[np.ndarray], int] | None
    wake_min_voice_ms: int
    free_min_voice_ms: int
    _short_burst: bool
    _check_short_ms: int | None
    _silent_wake: bool
    rejected_sink: Callable[[np.ndarray, str], str | None] | None
    input_gain_db: float
    intake: RequestFilter
    stt_segments: Callable[[], Sequence[Segment]] | None
    conversation_s: float
    continue_s: float
    _continued: str | None
    barge_in: BargeIn | None
    reply_echo: ReplyEcho | None
    confirm_below: float
    always_confirm: frozenset[str]
    name_fit_texts: tuple[str, ...]
    name_fit: dict[str, tuple[float, float]]
    unclear_min: float
    closed_list: Callable[[np.ndarray], list[str]] | None
    unsure_logprob: float | None
    alternatives: int
    on_heard: Callable[[Hearing], None] | None
    guess: Callable[[Doubt], Awaitable[Recovery | None]] | None
    command_recovery: CommandRecovery | None
    _candidates: list[str] | None
    _barge_checking: bool
    _barge_pending: tuple[np.ndarray, float] | None
    _pending_piece: str
    _pending_request: Interaction | None
    _barge_slices: list[tuple[np.ndarray, float]]
    _barge_heard: deque[np.ndarray]
    _barge_fed: int
    _barge_reset_at: int
    _phrase_from: int
    _phrase_piece: str
    _asked_over: str
    _going: list[np.ndarray]
    _going_lost_ms: int
    _going_before: list[np.ndarray]
    _deaf: deque[np.ndarray]
    _deaf_heard: np.ndarray
    _deaf_lost: np.ndarray | None
    _interrupted: bool
    _listens_while_thinking: bool
    _stop_before_reply: bool
    _stop_closes: bool | None
    _phrase_stop_only: bool
    _takeover: tuple[np.ndarray, list[np.ndarray]] | None
    _reply_parts: list[str]
    _said: str
    _request_level: tuple[str | None, float] | None
    _heard_echo: bool
    _echo_dbfs: float | None
    _reply_cancel_run: int | None
    own_sound: OwnSound
    _answer_tail_default: int | None
    _answer_tails: dict[str, int]
    _sound_output: str
    _wake_stale: bool
    _cut: CutReply | None
    _unsaid_rest: CutReply | None
    _back_to_rest: bool
    _pending_rest: CutReply | None
    _carried: CutReply | None
    room: Endpointer | None
    hear_at_rest: Callable[[np.ndarray], str | None] | None
    room_log: Callable[[str], None] | None
    _unnamed: tuple[float, str, np.ndarray] | None
    errors_dir: Path | None
    light_off: bool
    _whisper_used: float
    _whisper_leaving: bool
    _whisper_returning: bool
    _wait_whole: bool
    _after_clip: list[np.ndarray]
    _slow_note: asyncio.Task[None] | None
    _room_run: int
    _room_checks: set[asyncio.Task[None]]
    _known_text: str | None
    _session_until: float | None
    _session_listeners: list[Callable[[float], None]]
    _dropped_in_session: bool
    _others_talking: bool
    _listened: int
    _since_check: deque[np.ndarray]
    _checking: bool
    _check_detected: bool
    _late: list[float]
    _waiting: tuple[str, float, bool] | None
    _wait_audio: list[np.ndarray]
    _wait_keep: int
    _wait_left: int
    _checks: set[asyncio.Task[None]]
    _stt_lock: asyncio.Lock
    _recent: RingBuffer
    _prewake: np.ndarray
    _wake_audio: np.ndarray
    _held: deque[np.ndarray]
    _warned_quiet: bool
    state: State
    _state_listeners: list[Callable[[State], None]]
    _heard_listeners: list[Callable[[str], None]]
    _called_listeners: list[Callable[[str], None]]
    _asking_listeners: list[Callable[[bool], None]]
    _asking: bool
    _interaction: Interaction | None
    _heard_on: str | None
    _heard_gain: float
    _takeover_capture: tuple[str | None, float]
    _task: asyncio.Task[None] | None
    _beeps: set[asyncio.Task[None]]
    history: deque[dict[str, Any]]

    if TYPE_CHECKING:  # defined by one part, called by another

        def _set_state(self, state: State) -> None: ...
        def _tell(self, listeners: list[Callable[[T], None]], value: T) -> None: ...

        def _listen_while_thinking(self) -> None: ...

        async def _handle_utterance(self, audio: np.ndarray) -> None: ...

        def _command_in(self, text: str) -> str | None: ...

        def _leave_room(self) -> None: ...

        def _listen_to_held(self) -> None: ...

        @property
        def free(self) -> bool: ...

        def _suspend_session(self) -> bool: ...

        def _resume_session(self, suspended: bool) -> None: ...

        def _session_open(self) -> bool: ...

        @staticmethod
        def _answering(inter: Interaction) -> bool: ...

        def _set_session(self, seconds: float) -> None: ...

        def _start_session(self) -> None: ...

        def _session_left_s(self) -> float: ...

        def _end_expired_session(self) -> None: ...

        def _give_up(self) -> None: ...

        def _reset_barge_listener(self) -> None: ...

        async def _going_at_handover(self) -> Going: ...

        async def _judge_stranded(self) -> None: ...

        def _measured_pair(self, output: str) -> bool: ...

        def _echo_level(self, barge: BargeIn | None, output: str) -> float | None: ...

        def _answer_floor(self, output: str) -> float | None: ...

        def _deaf_floor(self, output: str) -> float | None: ...

        def _going_floor(self, output: str) -> float | None: ...

        def _played_and_asked(self) -> list[str]: ...

        def _is_echo(self, text: str, reply: str | None = None) -> bool: ...

        def _listen_to_takeover(self) -> None: ...

        def _relisten(self, inter: Interaction, segments: Sequence[Segment]) -> None: ...

        def _continue(self, inter: Interaction, audio: np.ndarray, text: str) -> None: ...

        def _on_listen(self, frame: np.ndarray, own: bool = False) -> None: ...

        def _finish(self, outcome: str) -> None: ...

        def _note_wav(self, sink: object, name: str | None, **meta: Any) -> None: ...

        def _deaf_voice_before_answer(self, info: dict[str, Any]) -> int: ...

        def _microphone(self) -> str | None: ...

        def _gain_db(self) -> float: ...

        def _before_gain(self, dbfs: float) -> float: ...

        def _save_rejected(self, audio: np.ndarray, kind: str) -> str | None: ...

        def _kept(self, text: str) -> str: ...

        async def _beep_now(self, kind: str) -> None: ...

        async def _sound(self, play: Awaitable[None]) -> None: ...

        def _sound_ended(self) -> None: ...

        def _answer_tail_on(self, output: str) -> int | None: ...

        def _beep(self, kind: str) -> None: ...

        def _hears_itself(self, own: bool) -> bool: ...

        async def _close_request(
            self, inter: Interaction, outcome: str, follow_up: bool, route_before: dict[str, Any]
        ) -> None: ...

        async def _speak_reply(
            self,
            stream: AsyncIterator[str],
            inter: Interaction,
            on_first_audio: Callable[[], None],
            resumed: bool = False,
        ) -> None: ...

        def _story_rest(self, resume: CutReply | None) -> bool: ...

        def _silenced(self) -> bool: ...

        def _can_resume(self) -> bool: ...

        def _mark_error(self) -> bool: ...

        async def announce(self, text: str) -> None: ...

        @property
        def _whisper_away(self) -> bool: ...

        def _bring_whisper_back(self) -> None: ...

        def _hear_all_since_the_call(self, heard: np.ndarray, command: str | None) -> None: ...

        async def _say_dropped(self, inter: Interaction) -> None: ...

        async def _unsaid(self, cut: CutReply | None) -> CutReply | None: ...

        async def _resume_reply(
            self, cut: CutReply, request: str, inter: Interaction, max_age_s: float
        ) -> None: ...

        def _on_first_audio(self, inter: Interaction) -> None: ...

        def _start_check(self) -> None: ...

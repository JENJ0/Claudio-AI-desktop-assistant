"""The state every part of the assistant shares, declared once for the type checker: the
parts are mixins of one class, and Assistant.__init__ (claudio.app) assigns it all."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from claudio.assistant.kinds import BargeIn, CutReply, State
from claudio.audio.own_sound import OwnSound
from claudio.audio.reply_echo import ReplyEcho
from claudio.audio.ring_buffer import RingBuffer
from claudio.audio.vad import Endpointer
from claudio.intake import Doubt, Hearing, Recovery, RequestFilter, Segment
from claudio.metrics import Interaction, MetricsWriter
from claudio.protocols import LevelControl, Responder, Speaker, Transcriber, WakeWordDetector
from claudio.stt.recovery import CommandRecovery, SecondHearing
from claudio.system import SystemControl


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
    _kept_after_empty: bool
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
    _interaction: Interaction | None
    _heard_on: str | None
    _heard_gain: float
    _takeover_capture: tuple[str | None, float]
    _task: asyncio.Task[None] | None
    _beeps: set[asyncio.Task[None]]
    history: deque[dict[str, Any]]

    if TYPE_CHECKING:  # defined by one part, called by another

        def _set_state(self, state: State) -> None: ...

        def _start_check(self) -> None: ...

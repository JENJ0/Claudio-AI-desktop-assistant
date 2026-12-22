"""Constants, small types and pure functions of the assistant (see claudio.app)."""

from __future__ import annotations

import enum
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from claudio.audio.vad import Endpointer
from claudio.resume import DrainedStream
from claudio.router.normalizer import normalize
from claudio.tts.sentence_splitter import SentenceSplitter

PREWAKE_S = 1.5  # audio kept before the wake word: one-breath phrases and the saved WAV
ECHO_MARGIN_DB = 3.0  # a voice must be this much louder than the echo to lower the reply
HELD_FRAMES = 100  # frames kept while transcribing (~8 s), replayed if we listen again
LEAD_IN_S = PREWAKE_S  # one breath: how much of the audio before the detection Whisper gets
# What Whisper hears to check the name. The "claudio" model fires late, on the next word when
# the user speaks in one breath: in 1.5 s the "C" was cut off and Whisper wrote "l'audio" (25/10).
WAKE_CHECK_S = 2.5
REST_MAX_S = 8.0  # the longest phrase heard at rest, in memory only (the user, 21/12)
WAKE_CHECK_DELAY_S = 0.2  # the check's clip ends this long after the block that started it
QUIET_SPEECH_DBFS = -30.0  # loudest 32 ms of a phrase below this: the microphone is too quiet
NOT_FOR_ME = "not_for_me"  # the outcome of a phrase Claude met with silence
HISTORY_MAX = 200  # finished interactions kept in memory
WHILE_SPEAKING_S = 3600.0  # the barge-in listener never times out while CLAUDIO speaks
CONTINUE_COMMAND = "continue_reply"  # config/commands.toml: "continua", action "resume"
CUT_FINISH_S = 5.0  # a cut reply still arriving from Claude: wait this long for the rest
# The outcomes of a request that was really said to Claudio: the microphone level learns from
# these only (a false wake, noise, the TV in the conversation window or a timeout are not it).
LEVEL_OUTCOMES = frozenset({"ok", "interrupted", "stopped"})
# The conversation window is deaf while the reply can still be in the room: a phrase heard
# later than this once it listens cannot be the reply's echo, whatever words it shares with
# it (28-29/10: "apri la chat" after "Chiudo la chat." was dropped as CLAUDIO's own voice).
ECHO_GRACE_MS = 300
# Nor can a phrase with more voice than this: the echo left after the reply and its tail is a
# fading word or two (29/10: 3 s of "non si dice sono sempre ragione..." said over the end of
# the reply were dropped as its echo).
ECHO_VOICE_MS = 1000
OTHER_HEARINGS = 3  # of Whisper's other guesses, given to Claude with a phrase to guess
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
# frames (answer over the question), up to this many 80 ms frames (BARGE_PHRASE_MAX_S): longer, its
# head is lost.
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
    # use and the output the question came out of. Their echo was measured; on any other
    # pair such a voice is left as before the answer over the question.
    answer_over_echo_pairs: tuple[tuple[str, str], ...] = ()
    # More such pairs, measured with the echo cancelled: they count only while it is, without a
    # break since the reply began to sound. cancel_run: EchoCanceller.run.
    cancelled_pairs: tuple[tuple[str, str], ...] = ()
    cancel_run: Callable[[], int | None] = lambda: None
    duck_volume: float = 0.3
    # (microphone part, output part, volume): on the first pair in use the reply is lowered to
    # that volume instead of duck_volume (parts as in answer_over_echo_pairs).
    duck_volume_by_pair: tuple[tuple[str, str, float], ...] = ()
    # (microphone part, output part, dBFS before the gain): on the first pair in use this is the
    # reply's echo level, fixed: it replaces the one learnt per reply, and nothing is learnt there.
    echo_level_by_pair: tuple[tuple[str, str, float], ...] = ()
    # The same, for what the cancellation leaves of that echo: these come first, under the same
    # condition as cancelled_pairs.
    cancelled_echo_level_by_pair: tuple[tuple[str, str, float], ...] = ()
    # And for what is left of it once the reply is over: a voice in a window's deaf start never has
    # to be louder than this, however loud the voices over the reply were.
    cancelled_tail_level_by_pair: tuple[tuple[str, str, float], ...] = ()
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
    """The phrase over a question still going when the question ended: its frames
    from the first of its pre-roll, up to GOING_FRAMES, and how long its head that did not fit
    lasted (ms): voice lost, as the deaf voice before an answer is. `before`: the frames before
    it since the barge-in listener last started over."""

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
    begun over it counts as one begun over the question (on 19/11 the user's
    «Confermo.» began there twice)."""
    sentences = question_sentences(question)
    return len(sentences) > 1 and ends_question(piece, " ".join(sentences[:-1]))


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

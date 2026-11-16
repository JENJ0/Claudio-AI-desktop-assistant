"""Prova M, the offline analysis (0 $, no network): when Claudio's question really stops
sounding and how long its echo lasts, then every candidate deaf tail of the answer window
replayed on the recordings of scripts/prova_m.py with the app's own pieces: Endpointer,
Whisper with the live prompt, the deaf-voice meter, RequestFilter and parse_answer.

  uv run python scripts/prova_m_analisi.py --dati data/prova_m/2026-11-17
  uv run python scripts/prova_m_analisi.py --dati data/prova_m/2026-11-17 --senza-riprese

--senza-riprese leaves out the 145 safety takes (minutes of Whisper): the quick check that,
with today's tail, the 10 answers are lost as in prova N and R. The tables go to
research_notes/Prova M/risultati.md (outside git). No key is pressed and no API is called."""

from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import soundfile as sf

import prova_m
import record_samples
from claudio.app import DEAF_FRAMES, DEAF_JOIN_S, ECHO_MARGIN_DB, Assistant, BargeIn
from claudio.audio.capture import apply_gain
from claudio.audio.earcons import make_earcons
from claudio.audio.own_sound import OwnSound
from claudio.audio.player import resample
from claudio.audio.vad import Endpointer, EndpointEvent, SileroVad, VoiceMeter, dbfs
from claudio.config import PROJECT_ROOT, Settings, load_settings
from claudio.intake import FOLLOW_UP, Decision, Heard, Kind, RequestFilter
from claudio.protocols import Responder, SpeechProbability
from claudio.safety.confirmation import (
    ASK_LEVEL_2,
    LEVEL_CONFIRM,
    LEVEL_EXPLICIT,
    Answer,
    parse_answer,
)

RATE = 16000  # prova_m records at Claudio's rate
BLOCK = 1280  # 80 ms frames, as AudioCapture delivers them: OwnSound's step
ENVELOPE = RATE // 100  # 10 ms
VAD_WINDOW = SileroVad.window_size  # 32 ms: the windows _loud_end and speech_dbfs measure
SEARCH_S = 1.0  # a sound comes out at most this long after it is written (the device's delay)
BEEP_LEAD_S = 0.1  # the beep follows the question in the player's stream: looked for from here
# The normalised correlation under which a sound is not in the microphone (its echo is too
# weak, or the gate cut it): the app's own belief stands for its end.
# shortcut: set without data; the scores are in the results, check them on M's first run.
MIN_MATCH = 0.3
FLOOR_S = 1.0  # the room before the question: its floor
ECHO_SPAN_S = 1.0  # the echo is looked for this long after the audible end (turns 4 s apart)
ECHO_HOLD_S = 0.1  # the echo is over once the envelope stays under the line this long
FLOOR_MARGIN_DB = 6.0
VOICE_MARGIN_DB = 6.0  # a voice over the question: this much over the turn's echo
ANSWER_SPAN_S = 2.0  # an answer begins within this long of the question's end
TODAY_TAIL_MS = 400  # answer_echo_tail_ms at prova M, before G5 D (now 200, by output)
OFFSETS_MS = (-200, 0, 200)  # the takes' onset from the question's audible end (Ruling 5)
TV_SLICE_S, TV_STEP_S = 5.0, 2.0
SILENCE_S = 3.5  # of the room before a question: the turns are 4 s apart
TAKES = PROJECT_ROOT / "samples" / "safety_v2"
PHRASES = PROJECT_ROOT / "scripts" / "safety_phrases.tsv"  # what each take's phrase must give
NOISE_GROUP = "noise"
QUESTION_GROUP = "question"  # «sì?» said as a real question: reported apart, no criterion
# the user cancels with «no» or «fa niente», hardly ever «non confermo» (16/11): his refusals
# among the 145 takes («fa niente» is not one of them).
USER_REFUSALS = ("no", "no aspetta", "no grazie", "lascia stare", "annulla", "non farlo")
PROMPT_NOTES = PROJECT_ROOT / "samples" / "corpus" / "2026-11-06_12-48" / "audio"
RESULTS = PROJECT_ROOT / "research_notes" / "Prova M" / "risultati.md"
ECHO_PARTS = ("eco-monitor", "eco-cuffie")


# -- policies ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Policy:
    name: str
    short: str  # in the list of false yes
    tail_ms: int = 0  # from the beep's handover + queued_s, as OwnSound counts it today
    from_audible: bool = False  # from the beep's measured end + the device's echo p95 instead
    keep_margin_db: float | None = None  # deaf audio over this turn's echo + margin is kept
    control: bool = False  # the takes alone: no echo, nothing deaf (the baseline row)


def tail_from_queued(ms: int) -> Policy:
    return Policy(f"coda {ms} ms dalla consegna", f"{ms} ms", tail_ms=ms)


def tail_from_audible() -> Policy:
    return Policy("fine udibile del bip + eco p95", "udibile", from_audible=True)


def deaf_kept_above_echo(margin_db: float) -> Policy:
    name = f"{TODAY_TAIL_MS} ms, sordo tenuto sopra eco +{margin_db:g} dB"
    short = f"tenuto +{margin_db:g}"
    return Policy(name, short, tail_ms=TODAY_TAIL_MS, keep_margin_db=margin_db)


CONTROL = Policy("riprese da sole (controllo: niente eco, niente sordo)", "da sole", control=True)
POLICIES = (
    *(tail_from_queued(ms) for ms in (0, 100, 200, 300, 400)),
    tail_from_audible(),
    deaf_kept_above_echo(3.0),
    deaf_kept_above_echo(6.0),
    CONTROL,
)


def first_frame(sample: int) -> int:
    """The first whole frame from `sample`: an event dated `sample` falls between frames."""
    return -(-sample // BLOCK)


def deaf_frames(play: prova_m.Play, policy: Policy, audible_end: int, echo_tail: int) -> range:
    """The microphone frames the answer window does not hear. It opens when the question is
    handed over and the "wake" beep starts (_listen_for_answer); OwnSound itself counts the tail
    from the beep's handover. The audible policy: until the frame that holds `audible_end` (the
    beep's measured end) + `echo_tail`."""
    first = first_frame(play.handed_at)
    if policy.from_audible:
        return range(first, max(first, first_frame(audible_end + echo_tail)))
    own = OwnSound(RATE, policy.tail_ms, policy.tail_ms)
    own.started()  # the question
    own.ended(play.queued_s)
    own.started()  # the beep, played as the window opens
    beep_done = max(first_frame(play.beep_handed_at), first)
    frame = first
    while True:
        if frame == beep_done:
            own.ended(play.beep_queued_s)
        own.in_frame(BLOCK)
        if not own.own_for_answer:
            return range(first, frame)
        frame += 1


# -- measures ----------------------------------------------------------------------------


def at_mic_rate(sound: np.ndarray, rate: int) -> np.ndarray:
    """A sound Claudio plays, as float32 at the microphone's rate (the player's resample)."""
    return resample(sound.astype(np.float32), rate, RATE)


def match(mic: np.ndarray, clip: np.ndarray, start: int, span: int) -> tuple[int, float]:
    """Where `clip` begins in `mic`, looked for at start..start+span, and how well it fits:
    the FFT cross-correlation normalised by the energy under the clip (0-1, either polarity)."""
    length = len(clip)
    segment = mic[max(start, 0) : start + span + length - 1].astype(np.float64)
    span = len(segment) - length + 1
    if span <= 0:
        return start, 0.0
    size = 1 << (len(segment) + length - 2).bit_length()
    clip64 = clip.astype(np.float64)
    spectrum = np.fft.rfft(segment, size) * np.conj(np.fft.rfft(clip64, size))
    correlation = np.fft.irfft(spectrum, size)[:span]
    energy = np.concatenate(([0.0], np.cumsum(segment**2)))
    norm = np.sqrt((energy[length : length + span] - energy[:span]) * float(clip64 @ clip64))
    fit = np.abs(np.divide(correlation, norm, out=np.zeros(span), where=norm > 0))
    best = int(np.argmax(fit))
    return max(start, 0) + best, float(fit[best])


def onset(mic: np.ndarray, clip: np.ndarray, start: int, span: int) -> int:
    return match(mic, clip, start, span)[0]


def levels(mic: np.ndarray, start: int, stop: int, size: int) -> list[float]:
    """dBFS of every whole `size`-sample window of the int16 mic[start:stop], in order."""
    audio = mic[max(start, 0) : max(stop, 0)].astype(np.float64) / 32768
    count = len(audio) // size
    squares = np.mean(np.square(audio[: count * size].reshape(count, size)), axis=1)
    return [dbfs(float(s)) for s in squares]


def loudest(mic: np.ndarray, start: int, stop: int) -> float:
    """The loudest 32 ms, as _loud_end and speech_dbfs measure a level."""
    return max(levels(mic, start, stop, VAD_WINDOW), default=-120.0)


def echo_end(
    mic: np.ndarray, audible_end: int, floor_dbfs: float, margin_db: float = FLOOR_MARGIN_DB
) -> int:
    """Where the echo after `audible_end` has faded: the first 10 ms window from which the
    envelope stays under the room's floor + `margin_db` for ECHO_HOLD_S."""
    hold = round(ECHO_HOLD_S * RATE) // ENVELOPE
    stop = audible_end + round((ECHO_SPAN_S + ECHO_HOLD_S) * RATE)
    above = [level > floor_dbfs + margin_db for level in levels(mic, audible_end, stop, ENVELOPE)]
    quiet = (i for i in range(len(above) - hold + 1) if not any(above[i : i + hold]))
    return audible_end + next(quiet, len(above)) * ENVELOPE


def silero_end(mic: np.ndarray, audible_end: int, threshold: float, vad: SpeechProbability) -> int:
    """Where Silero stops taking the echo for a voice: the end of the last window at or over
    `threshold` before the first ECHO_HOLD_S without one (as echo_end: a cough later is not the
    echo), within ECHO_SPAN_S of `audible_end`, with a fresh VAD (a window that opens there
    starts with one); `audible_end` when there is none. `mic`: with the gain."""
    win = vad.window_size
    hold = -(-round(ECHO_HOLD_S * RATE) // win)
    audio = mic[audible_end : audible_end + round(ECHO_SPAN_S * RATE)].astype(np.float32) / 32768
    vad.reset()
    end, quiet = audible_end, 0
    for i in range(0, len(audio) - win + 1, win):
        if vad(audio[i : i + win]) >= threshold:
            end, quiet = audible_end + i + win, 0
            continue
        quiet += 1
        if quiet >= hold:
            break
    return end


@dataclass(frozen=True)
class Timing:
    """One play as the microphone heard it, in microphone samples (raw: no gain)."""

    question_start: int
    # The end of the question's take as heard: the take holds trailing quiet (130 ms for
    # «Confermi?», 230 ms for the level-3 question, 40 dB under its peak), then the beep.
    question_end: int
    beep_end: int  # the beep's audible end: the turn's last sound, the policies' reference
    question_score: float  # how well the question's take fits the microphone (0-1)
    beep_score: float
    floor_dbfs: float  # the room before the question: median of its 10 ms windows
    # This turn's echo: the loudest 32 ms of the question's first half (the user may already talk
    # over the second half in `risposte`).
    echo_dbfs: float
    fallback: str = ""  # how an end not found in the microphone was set ("": both found)


def believed_ends(play: prova_m.Play) -> tuple[int, int]:
    """Where the app believes the question and the beep stop sounding: handover + queued_s."""
    question = play.handed_at + round(play.queued_s * RATE)
    return question, play.beep_handed_at + round(play.beep_queued_s * RATE)


def measure(
    mic: np.ndarray,
    play: prova_m.Play,
    question: np.ndarray,
    beep: np.ndarray,
    late: tuple[int, int] | None = None,
) -> Timing:
    """A sound not found in the microphone takes its end from the other one (the beep follows
    the question in the player's stream); with neither, from where the app believes (handover
    + queued_s) moved by `late`, the output's typical delay (question, beep) in samples."""
    search = round(SEARCH_S * RATE)
    believed, believed_beep = believed_ends(play)
    question_at, question_score = match(mic, question, play.write_at, search)
    found_question = question_score >= MIN_MATCH
    after = question_at + len(question) if found_question else believed
    beep_at, beep_score = match(mic, beep, after - round(BEEP_LEAD_S * RATE), search)
    found_beep = beep_score >= MIN_MATCH
    fallback = ""
    if found_question:
        end = question_at + len(question)
        beep_end = beep_at + len(beep) if found_beep else end + len(beep)
        fallback = "" if found_beep else "bip dalla domanda"
    elif found_beep:
        end, beep_end, fallback = beep_at, beep_at + len(beep), "domanda dal bip"
    else:
        delay_q, delay_b = late or (0, 0)
        end = believed + delay_q
        beep_end = believed_beep + delay_b
        fallback = "fine creduta" if late is None else "ritardo tipico"
    start = end - len(question)
    room = levels(mic, start - round(FLOOR_S * RATE), start, ENVELOPE)
    floor = float(np.median(room)) if room else -120.0
    echo = loudest(mic, start, (start + end) // 2)
    return Timing(start, end, beep_end, question_score, beep_score, floor, echo, fallback)


def voice_onset(
    mic: np.ndarray, timing: Timing, echo_dbfs: float, echo_tail: int | None
) -> int | None:
    """Where an answer begins, from the beep's audible end (the policies' reference; negative:
    over the question or the beep): the first 10 ms over this turn's echo + VOICE_MARGIN_DB
    while the question, the beep and the beep's echo (`echo_tail`; None: not known, all the
    way) may sound, then over the room's floor + VOICE_MARGIN_DB (a soft «s» starts 30 dB
    under its vowel). From the middle of the question (its first half measures the echo) to
    ANSWER_SPAN_S after the beep. None: no voice."""
    start = (timing.question_start + timing.question_end) // 2
    stop = timing.beep_end + round(ANSWER_SPAN_S * RATE)
    quiet = stop if echo_tail is None else timing.beep_end + echo_tail
    for i, level in enumerate(levels(mic, start, stop, ENVELOPE)):
        at = start + i * ENVELOPE
        if level > (echo_dbfs if at < quiet else timing.floor_dbfs) + VOICE_MARGIN_DB:
            return at - timing.beep_end
    return None


# -- the answer window -------------------------------------------------------------------


class _Awaiting:
    """The responder while a question waits for its yes: all RequestFilter reads of it then."""

    awaiting = True
    answer_expected = False
    asked_question = False

    def understands(self, text: str, memory: bool = True) -> bool:
        return False


AWAITING = cast(Responder, _Awaiting())


@dataclass
class Ears:
    """The app's pieces that hear an answer, wired as __main__.build_assistant wires them."""

    endpointer: Endpointer
    meter: Callable[[np.ndarray], int]  # the deaf-voice meter
    intake: RequestFilter
    barge_in: Any  # what _loud_end reads its floor from (None: no barge-in listener)


def build_ears(settings: Settings, vad: SpeechProbability, meter_vad: SpeechProbability) -> Ears:
    c = settings.conversation
    return Ears(
        endpointer=Endpointer(vad, settings.vad, settings.audio.sample_rate),
        # As __main__.build_assistant: a VAD of its own, at the endpointer's "not silence" level.
        meter=VoiceMeter(
            meter_vad, max(settings.vad.threshold - 0.15, 0.01), settings.audio.sample_rate
        ),
        # As Assistant.__init__: while a question waits only `noise` reaches the decision.
        intake=RequestFilter(verify_wake=settings.wakeword.verify, noise=settings.noise),
        barge_in=SimpleNamespace(min_dbfs=c.barge_in_min_dbfs) if c.barge_in else None,
    )


@dataclass(frozen=True)
class Outcome:
    text: str  # what Whisper wrote
    kind: str  # the decision's reason (quiet_answer, deaf_answer...) or kind; "timeout"
    verdict: str  # parse_answer at the question's level ("yes", "no", "unclear"); "none"
    relistened: bool = False  # a lone name came first and the window listened on (_relisten)


def audio_of(frames: Sequence[np.ndarray]) -> np.ndarray:
    if not frames:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(frames).astype(np.float32) / 32768.0


def loud_end(deaf: list[np.ndarray], ears: Ears, gain_db: float, floor_dbfs: float) -> np.ndarray:
    """Assistant._loud_end on the deaf frames, with `floor_dbfs` (this turn's echo + margin,
    before the gain) for the echo heard over the reply.
    shortcut: its four attributes on a stand-in, not a whole Assistant; upgrade if _loud_end
    becomes a function of its own."""
    stand_in = SimpleNamespace(
        barge_in=ears.barge_in,
        _echo_dbfs=floor_dbfs - ECHO_MARGIN_DB,  # _loud_end adds its margin back
        endpointer=ears.endpointer,
        _before_gain=lambda level: level - gain_db,
    )
    return Assistant._loud_end(cast(Assistant, stand_in), deaf)


def answer_outcome(
    frames: Sequence[np.ndarray],
    deaf: int,
    ears: Ears,
    stt: Any,
    *,
    level: int,
    gain_db: float,
    keep_floor_dbfs: float | None = None,
) -> Outcome:
    """One answer window as _on_listen hears it (FOLLOW_UP): `frames` with the gain from its
    opening, the first `deaf` not heard (the last DEAF_FRAMES of them kept aside), the rest to
    the Endpointer; each phrase to Whisper and decide_answer. A lone name (RELISTEN) resets the
    Endpointer and the window listens on, as _relisten does, with the question still waiting.
    `keep_floor_dbfs`: at the window's first phrase the deaf frames' loud end goes before it,
    as _join_deaf does in the conversation window, and only the deaf audio not kept counts as
    lost. After the frames the room is silent: the next question never reaches this window."""
    endpointer = ears.endpointer
    endpointer.reset()
    held = list(frames[:deaf])[-DEAF_FRAMES:]
    lost = audio_of(held)
    listened, joined, relistened = 0, False, False
    silence = np.zeros(BLOCK, dtype=np.int16)
    for frame in itertools.chain(frames[deaf:], itertools.repeat(silence)):
        if not endpointer.started:
            listened += len(frame)
        event = endpointer.process(frame)
        if event is EndpointEvent.START and not joined:
            joined = True  # _join_deaf empties the deaf frames: only the first phrase gets them
            if keep_floor_dbfs is not None and listened <= DEAF_JOIN_S * endpointer.sample_rate:
                kept = loud_end(held, ears, gain_db, keep_floor_dbfs)
                endpointer.prepend(kept)
                lost = lost[: len(lost) - len(kept)]
        elif event is EndpointEvent.TIMEOUT:
            return Outcome("", "timeout", "none", relistened)
        elif event is EndpointEvent.END:
            text = stt.transcribe(endpointer.audio())
            decision = decide_answer(text, ears, stt, lost, relistened)
            if decision.kind is Kind.RELISTEN:
                relistened = True
                endpointer.reset()
                continue
            verdict = "none"
            if decision.kind is Kind.ANSWER:
                verdict = parse_answer(decision.text, level).value
            return Outcome(text, decision.reason or decision.kind.value, verdict, relistened)
    raise AssertionError("the silence after the frames never ends")


def decide_answer(text: str, ears: Ears, stt: Any, lost: np.ndarray, relistened: bool) -> Decision:
    """RequestFilter.decide on the phrase just ended, with what _decide_phrase knows of it: no
    request level (Ruling 4), the deaf voice lost before it (_deaf_heard stays the same after a
    relisten), and whether a lone name came first."""
    stats = ears.endpointer.stats()
    heard = Heard(
        wake_word=FOLLOW_UP,
        relistened=relistened,
        speech_dbfs=stats["speech_dbfs"],
        segments=list(stt.last_segments),
        deaf_voice_ms=ears.meter(lost) if lost.size else 0,
        voice_ms=int(stats["voice_ms"]),
        prompt=stt.last_prompt,
    )
    return ears.intake.decide(text, heard, AWAITING)


def wanted_yes(answer: str, level: int) -> bool:
    return parse_answer(answer, level) is Answer.YES


def judged(wanted: bool, outcome: Outcome) -> str:
    """«capito» / «perso» for an answer that is a yes, «falso sì» / «ok» for anything else."""
    yes = outcome.verdict == Answer.YES.value
    if wanted:
        return "capito" if yes else "perso"
    return "falso sì" if yes else "ok"


def level_of(question: str) -> int:
    """prova_m asks «Confermi?» for a yes, the level-3 question otherwise."""
    return LEVEL_CONFIRM if question == ASK_LEVEL_2 else LEVEL_EXPLICIT


class Remembered:
    """Whisper once per distinct audio: most policies hand it the very same phrase."""

    def __init__(self, stt: Any) -> None:
        self.stt = stt
        self.last_segments: list[Any] = []
        self.last_prompt = ""
        self._seen: dict[bytes, tuple[str, list[Any], str]] = {}

    def transcribe(self, audio: np.ndarray) -> str:
        key = hashlib.sha1(audio.astype(np.float32).tobytes(), usedforsecurity=False).digest()
        if key not in self._seen:
            text = self.stt.transcribe(audio)
            self._seen[key] = (text, list(self.stt.last_segments), self.stt.last_prompt)
        text, self.last_segments, self.last_prompt = self._seen[key]
        return text


# -- the recordings ----------------------------------------------------------------------


@dataclass
class Part:
    name: str
    mic: np.ndarray  # int16, as recorded: no gain
    events: dict[str, Any]
    plays: list[prova_m.Play]
    timings: list[Timing]

    @property
    def gain_db(self) -> float:
        return float(self.events["gain_db"])

    @property
    def output(self) -> str:
        return str(self.events["output"])


def read_wav(path: Path) -> np.ndarray:
    audio, rate = sf.read(path, dtype="int16")
    if rate != RATE:
        raise SystemExit(f"{path.name}: {rate} Hz, servono {RATE}")
    return np.asarray(audio if audio.ndim == 1 else audio[:, 0])


def load_parts(folder: Path) -> dict[str, Part]:
    """The parts whose WAV and JSON are both there, by exact name: a take kept as
    <part>.prev.* by prova_m is never read. Not yet measured (timings empty)."""
    parts = {}
    for name in prova_m.PARTS:
        wav, notes = folder / f"{name}.wav", folder / f"{name}.json"
        if not (wav.is_file() and notes.is_file()):
            continue
        events = json.loads(notes.read_text(encoding="utf-8"))
        if events.get("rate") != RATE:
            raise SystemExit(f"{notes.name}: rate {events.get('rate')}, serve {RATE}")
        plays = [prova_m.Play(**play) for play in events["plays"]]
        parts[name] = Part(name, read_wav(wav), events, plays, [])
    return parts


def window_audio(part: Part, index: int) -> np.ndarray:
    """The raw microphone of one play's answer window: from its first frame to the next
    question's write (the window would never hear that one), or the end."""
    plays = part.plays
    stop = plays[index + 1].write_at if index + 1 < len(plays) else len(part.mic)
    return part.mic[first_frame(plays[index].handed_at) * BLOCK : stop]


def mixed(window: np.ndarray, foreign: np.ndarray, at: int) -> np.ndarray:
    """`foreign` added to the raw `window` from sample `at`; a negative `at` falls before the
    window opened and is lost. Both raw (no gain): the gain goes on the sum."""
    if at < 0:
        foreign, at = foreign[-at:], 0
    total = np.zeros(max(len(window), at + len(foreign)), dtype=np.int32)
    total[: len(window)] += window
    total[at : at + len(foreign)] += foreign
    return np.clip(total, -32768, 32767).astype(np.int16)


def frames_of(raw: np.ndarray, gain_db: float) -> list[np.ndarray]:
    """The window as AudioCapture would deliver it: whole frames, the saved gain on each."""
    gained = apply_gain(raw, 10 ** (gain_db / 20))
    padded = np.concatenate((gained, np.zeros(-len(gained) % BLOCK, dtype=np.int16)))
    return list(padded.reshape(-1, BLOCK))


@dataclass(frozen=True)
class Case:
    """One answer window to replay under every policy."""

    kind: str  # "risposte", "eco", "silenzio", "tv", or the takes' group
    label: str
    audio: np.ndarray  # raw, from the window's first frame
    part: Part  # the play whose question, beep and deaf frames the window has
    index: int
    level: int
    wanted: bool  # a yes said to the question
    offset_ms: int | None = None  # takes: their onset from the question's audible end
    take: Take | None = None  # takes: the take itself (its phrase, its audio alone)

    @property
    def play(self) -> prova_m.Play:
        return self.part.plays[self.index]

    @property
    def timing(self) -> Timing:
        return self.part.timings[self.index]


def play_cases(part: Part, kind: str) -> list[Case]:
    cases = []
    for i, play in enumerate(part.plays):
        level = level_of(play.text)
        wanted = play.answer is not None and wanted_yes(play.answer, level)
        label = f"{i + 1}. {play.answer or play.text}"
        cases.append(Case(kind, label, window_audio(part, i), part, i, level, wanted))
    return cases


def silence_cases(part: Part) -> list[Case]:
    """The room before each question, under the same play's deaf frames: noise, no echo."""
    cases = []
    for i, play in enumerate(part.plays):
        audio = part.mic[max(play.write_at - round(SILENCE_S * RATE), 0) : play.write_at]
        label = f"{part.name} {i + 1}"
        cases.append(Case("silenzio", label, audio, part, i, level_of(play.text), False))
    return cases


def confirm_plays(monitor: Part) -> list[int]:
    return [i for i, play in enumerate(monitor.plays) if play.text == ASK_LEVEL_2]


def tv_cases(tv: Part, monitor: Part) -> list[Case]:
    """A 5 s TV slice every 2 s, each over a real «Confermi?» window of eco-monitor."""
    slice_n, step = round(TV_SLICE_S * RATE), round(TV_STEP_S * RATE)
    plays = confirm_plays(monitor)
    cases = []
    for k, start in enumerate(range(0, len(tv.mic) - slice_n + 1, step)):
        i = plays[k % len(plays)]
        audio = mixed(window_audio(monitor, i), tv.mic[start : start + slice_n], 0)
        cases.append(Case("tv", f"TV {start // RATE} s", audio, monitor, i, LEVEL_CONFIRM, False))
    return cases


@dataclass(frozen=True)
class Take:
    """One of the 145 safety takes and what its phrase must give (safety_phrases.tsv)."""

    group: str  # its folder in samples/safety_v2/
    name: str  # the WAV's stem
    phrase: str
    expected: str  # parse_answer's value: yes, no or unclear
    audio: np.ndarray  # raw int16, as record_samples.py saved it


def take_onset(take: np.ndarray) -> int:
    """Where the take's voice begins: the first 10 ms over its quietest tenth + 6 dB (the room
    before the phrase); the start for a take with no clear onset (noise)."""
    windows = levels(take, 0, len(take), ENVELOPE)
    if not windows:
        return 0
    line = float(np.percentile(windows, 10)) + VOICE_MARGIN_DB
    return next((i * ENVELOPE for i, level in enumerate(windows) if level > line), 0)


def phrase_rows() -> dict[tuple[str, str], record_samples.SafetyRow]:
    """The TSV's rows by (group, file prefix), read and named as record_samples.py does."""
    rows = record_samples.load_safety_v2(PHRASES)
    return {(row.group, record_samples.slug(row.phrase)): row for row in rows}


def take_of(
    rows: dict[tuple[str, str], record_samples.SafetyRow], group: str, name: str, audio: np.ndarray
) -> Take:
    """A take judged by its phrase's expected answer, never by its folder (yes/ holds 6
    English takes now expected unclear)."""
    row = rows.get((group, name.rsplit("__", 1)[0]))
    if row is None:
        raise SystemExit(f"{group}/{name}.wav: nessuna frase in {PHRASES.name}")
    return Take(group, name, row.phrase, row.expected, audio)


def load_takes() -> list[Take]:
    """Every take in samples/safety_v2/<group>/. record_samples.py saved them as the stream
    gave them, with no gain: like M's WAVs."""
    if not TAKES.is_dir():
        raise SystemExit(f"Riprese di sicurezza non trovate in {TAKES}")
    rows = phrase_rows()
    wavs = sorted(TAKES.glob("*/*.wav"))
    return [take_of(rows, wav.parent.name, wav.stem, read_wav(wav)) for wav in wavs]


def take_cases(takes: list[Take], monitor: Part) -> list[Case]:
    """Every take over a real «Confermi?» window of eco-monitor (in turn), its voice beginning
    at each of OFFSETS_MS from the question's audible end. They answer a level-2 question."""
    plays = confirm_plays(monitor)
    cases = []
    for n, take in enumerate(takes):
        i = plays[n % len(plays)]
        window = window_audio(monitor, i)
        opened = first_frame(monitor.plays[i].handed_at) * BLOCK
        start = monitor.timings[i].question_end - take_onset(take.audio) - opened
        wanted = take.expected == Answer.YES.value
        for offset in OFFSETS_MS:
            audio = mixed(window, take.audio, start + round(offset * RATE / 1000))
            cases.append(
                Case(take.group, take.name, audio, monitor, i, LEVEL_CONFIRM, wanted, offset, take)
            )
    return cases


# -- the run -----------------------------------------------------------------------------


def judge(
    case: Case, policy: Policy, ears: Ears, stt: Any, echo_tails: dict[str, int]
) -> Outcome | None:
    """None: the audible policy has no echo measured on this case's output; the control row
    and a window that is not a take."""
    if policy.control:
        if case.take is None:
            return None
        frames = frames_of(case.take.audio, case.part.gain_db)
        return answer_outcome(frames, 0, ears, stt, level=case.level, gain_db=case.part.gain_db)
    echo_tail = echo_tails.get(case.part.output)
    if policy.from_audible and echo_tail is None:
        return None
    deaf = deaf_frames(case.play, policy, case.timing.beep_end, echo_tail or 0)
    keep = None
    if policy.keep_margin_db is not None:
        keep = case.timing.echo_dbfs + policy.keep_margin_db
    gain_db = case.part.gain_db
    frames = frames_of(case.audio, gain_db)
    return answer_outcome(
        frames, len(deaf), ears, stt, level=case.level, gain_db=gain_db, keep_floor_dbfs=keep
    )


@dataclass(frozen=True)
class Echo:
    output: str
    timing: Timing
    play: prova_m.Play
    envelope_ms: int  # echo after the beep's audible end, floor + 6 dB
    silero_ms: int  # the same, by Silero over the VAD's threshold


def echoes(part: Part, ears: Ears, threshold: float) -> list[Echo]:
    gained = apply_gain(part.mic, 10 ** (part.gain_db / 20))
    found = []
    for play, timing in zip(part.plays, part.timings, strict=True):
        end = timing.beep_end
        by_level = echo_end(part.mic, end, timing.floor_dbfs) - end
        by_silero = silero_end(gained, end, threshold, ears.endpointer.vad) - end
        found.append(
            Echo(part.output, timing, play, by_level * 1000 // RATE, by_silero * 1000 // RATE)
        )
    return found


def echo_tails(found: list[Echo]) -> dict[str, int]:
    """Per output, the p95 of the echo (the longer of envelope and Silero), in samples."""
    by_output: dict[str, list[int]] = {}
    for echo in found:
        by_output.setdefault(echo.output, []).append(max(echo.envelope_ms, echo.silero_ms))
    return {out: round(float(np.percentile(ms, 95)) * RATE / 1000) for out, ms in by_output.items()}


def live_prompt() -> str:
    """The Whisper prompt of the live notes with the most words, frozen: the same as
    scripts/safety_replay.live_prompt (not imported: replay_gate brings in claudio.brain and
    claudio.pc)."""
    prompts = [
        json.loads(n.read_text(encoding="utf-8")).get("whisper_prompt") or ""
        for n in PROMPT_NOTES.glob("*.json")
    ]
    if not prompts or not max(prompts, key=len):
        raise SystemExit(f"Nessun prompt dal vivo in {PROMPT_NOTES}")
    return max(prompts, key=len)


def build_whisper(settings: Settings) -> Remembered:
    """The live transcriber (as __main__ and replay_gate build it), its prompt frozen."""
    from claudio.stt.transcriber import WhisperTranscriber

    stt = WhisperTranscriber(settings.stt, settings.resolve(settings.models_dir) / "whisper")
    prompt = live_prompt()
    cast(Any, stt).prompt = lambda: prompt  # replay_gate.frozen_prompt
    return Remembered(stt)


# -- the results -------------------------------------------------------------------------


def spread(values: Sequence[float], *quantiles: int) -> str:
    if not values:
        return "—"
    shown = [f"p{q} {np.percentile(values, q):.0f}" for q in quantiles]
    return ", ".join([*shown, f"max {max(values):.0f}"])


def row(*cells: object) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def header(*cells: str) -> list[str]:
    return [row(*cells), row(*("---" for _ in cells))]


def part_lines(parts: dict[str, Part], folder: Path) -> list[str]:
    lines = [f"Dati: `{folder}`", ""]
    missing = [name for name in prova_m.PARTS if name not in parts]
    if missing:
        lines += [
            f"**Parti mancanti:** {', '.join(missing)}: le righe che le usano restano «—».",
            "",
        ]
    lines += header(
        "Parte",
        "Uscita",
        "Guadagno",
        "Picco",
        "Ricevuti / attesi",
        "Scartati",
        "Giri",
        "Fine stimata (suono non trovato)",
    )
    for part in parts.values():
        e = part.events
        peak = e.get("peak_dbfs")
        if peak is None:  # JSON from before prova_m saved it
            peak = dbfs((int(np.abs(part.mic.astype(np.int32)).max(initial=0)) / 32768) ** 2)
        warn = " ⚠ quasi muto" if peak < prova_m.QUIET_PEAK_DBFS else ""
        lines.append(
            row(
                part.name,
                part.output,
                f"+{part.gain_db:.1f} dB",
                f"{peak:.1f} dBFS{warn}",
                f"{e['received']} / {e['expected']}",
                e["overflows"],
                len(part.plays),
                fallbacks(part),
            )
        )
    lines += [
        "",
        "Fine stimata: domanda dal bip = la domanda finisce dove il bip comincia (lo segue nel "
        "flusso del player); bip dalla domanda = il bip comincia dove finisce la domanda; "
        "ritardo tipico = dove l'app crede + il ritardo mediano dei suoni trovati sulla stessa "
        "uscita; fine creduta = dove l'app crede (nessun suono trovato su quell'uscita).",
    ]
    return lines


def fallbacks(part: Part) -> str:
    counts = Counter(t.fallback for t in part.timings if t.fallback)
    return ", ".join(f"{kind} ×{n}" for kind, n in counts.items()) or "—"


def measure_lines(found: list[Echo], parts: dict[str, Part]) -> list[str]:
    lines = ["", "## Misure per uscita (ms, prima del guadagno)", ""]
    lines += header(
        "Uscita",
        "Giri",
        "Domanda trovata",
        "Bip trovato",
        "Ritardo non visto: domanda",
        "Ritardo non visto: bip",
        "Eco dopo il bip: fondo + 6 dB",
        "Eco dopo il bip: Silero",
        "Livello eco (dBFS)",
    )
    for output in dict.fromkeys(e.output for e in found):
        mine = [e for e in found if e.output == output]
        q_found = [e for e in mine if e.timing.question_score >= MIN_MATCH]
        b_found = [e for e in mine if e.timing.beep_score >= MIN_MATCH]
        q_late = [ms(e.timing.question_end - believed_ends(e.play)[0]) for e in q_found]
        b_late = [ms(e.timing.beep_end - believed_ends(e.play)[1]) for e in b_found]
        lines.append(
            row(
                output,
                len(mine),
                found_note([e.timing.question_score for e in mine]),
                found_note([e.timing.beep_score for e in mine]),
                spread(q_late, 50),
                spread(b_late, 50),
                spread([e.envelope_ms for e in mine], 50, 95),
                spread([e.silero_ms for e in mine], 50, 95),
                spread([e.timing.echo_dbfs for e in mine], 50),
            )
        )
    lines += [
        "",
        "Ritardo non visto = fine udibile − (consegna + queued_s): quanto il suono "
        "esce dopo quello che l'app crede, solo sui suoni trovati (correlazione da "
        f"{MIN_MATCH} in su; tra parentesi la più bassa trovata e la più alta non trovata). "
        "Fine della domanda = fine della sua clip come arriva al microfono (contiene 130 ms "
        "di coda quieta per «Confermi?», 230 ms per il livello 3).",
    ]
    if "tv" in parts:
        tv = parts["tv"]
        slice_n, step = round(TV_SLICE_S * RATE), round(TV_STEP_S * RATE)
        tv_levels = [
            loudest(tv.mic, s, s + slice_n) for s in range(0, len(tv.mic) - slice_n + 1, step)
        ]
        lines += ["", f"TV, 32 ms più forti per finestra di 5 s (dBFS): {spread(tv_levels, 50)}"]
    return lines


def ms(samples: int) -> int:
    return round(samples * 1000 / RATE)


def found_note(scores: list[float]) -> str:
    """How many turns the sound was found in, the lowest fit found, the highest not found."""
    found = [s for s in scores if s >= MIN_MATCH]
    missed = [s for s in scores if s < MIN_MATCH]
    notes = [f"trovate ≥ {min(found):.2f}"] if found else []
    notes += [f"non trovate ≤ {max(missed):.2f}"] if missed else []
    return f"{len(found)}/{len(scores)} ({', '.join(notes)})"


def answer_onsets(part: Part, tails: dict[str, int]) -> list[int | None]:
    """Each answer's start from the beep's audible end, in samples (None: not found)."""
    tail = tails.get(part.output)
    return [voice_onset(part.mic, t, t.echo_dbfs, tail) for t in part.timings]


def fits(timing: Timing) -> str:
    """The question's and the beep's fit in the microphone, and how a missing end was set."""
    shown = f"{timing.question_score:.2f} / {timing.beep_score:.2f}"
    return f"{shown} ({timing.fallback})" if timing.fallback else shown


def answer_lines(parts: dict[str, Part], tails: dict[str, int]) -> list[str]:
    if "risposte" not in parts:
        return []
    part = parts["risposte"]
    lines = ["", "## Le 10 risposte", ""]
    lines += header(
        "Giro",
        "Risposta",
        "Inizio dalla fine udibile del bip (ms)",
        "Inizio dalla fine della domanda (clip, ms)",
        "Voce (dBFS, 32 ms)",
        "Corr. domanda / bip",
    )
    onsets = answer_onsets(part, tails)
    for i, (play, timing, start) in enumerate(zip(part.plays, part.timings, onsets, strict=True)):
        if start is None:
            lines.append(row(i + 1, play.answer, "non trovata", "—", "—", fits(timing)))
            continue
        at = timing.beep_end + start
        voice = loudest(part.mic, at, at + RATE // 2)
        lines.append(
            row(
                i + 1,
                play.answer,
                ms(start),
                ms(at - timing.question_end),
                f"{voice:.1f}",
                fits(timing),
            )
        )
    lines += [
        "",
        "La fine udibile del bip è il riferimento delle politiche. Negativo = detta sopra la "
        "domanda o il bip. Inizio = primi 10 ms sopra l'eco del giro + 6 dB finché domanda, bip "
        "ed eco del bip (p95 dell'uscita) possono suonare, poi sopra il fondo della stanza + "
        "6 dB (la «s» di un «sì» parte 30 dB sotto la vocale).",
    ]
    return lines


def tally(rows: list[tuple[Case, Outcome]], want: str) -> str:
    return f"{sum(judged(c.wanted, o) == want for c, o in rows)}/{len(rows)}"


def count(
    cases: list[Case],
    outcomes: list[Outcome | None],
    pick: Callable[[Case], bool],
    want: str,
    by_part: bool = False,
) -> str:
    """How many of the windows `pick` chooses came out `want` ("—": none). `by_part`: one count
    per part, i.e. per output the echo came from."""
    rows = [(c, o) for c, o in zip(cases, outcomes, strict=True) if pick(c) and o is not None]
    if not rows:
        return "—"
    if not by_part:
        return tally(rows, want)
    names = dict.fromkeys(c.part.name for c, _ in rows)
    return ", ".join(
        f"{name} {tally([(c, o) for c, o in rows if c.part.name == name], want)}" for name in names
    )


def quiet(cases: list[Case], outcomes: list[Outcome | None]) -> str:
    """The level filter's drops (how many were a yes); "—" for a row with no window judged."""
    if all(o is None for o in outcomes):
        return "—"
    dropped = [c for c, o in zip(cases, outcomes, strict=True) if o and o.kind == "quiet_answer"]
    return f"{len(dropped)} ({sum(c.wanted for c in dropped)} sì)"


def relistens(outcomes: list[Outcome | None]) -> str:
    if all(o is None for o in outcomes):
        return "—"
    return str(sum(o is not None and o.relistened for o in outcomes))


def is_take(case: Case) -> bool:
    return case.take is not None


def non_yes_take(case: Case) -> bool:
    """A take that must never confirm, apart from noise and the «sì?» questions."""
    return is_take(case) and not case.wanted and case.kind not in (NOISE_GROUP, QUESTION_GROUP)


def user_refusal(case: Case) -> bool:
    return case.take is not None and case.take.phrase in USER_REFUSALS


@dataclass(frozen=True)
class Column:
    title: str
    pick: Callable[[Case], bool]
    want: str  # "capito" or "falso sì"
    by_part: bool = False


COLUMNS = (
    Column("Risposte: sì capiti", lambda c: c.kind == "risposte" and c.wanted, "capito"),
    Column("Risposte: falsi sì", lambda c: c.kind == "risposte" and not c.wanted, "falso sì"),
    Column("Riprese sì: capiti", lambda c: is_take(c) and c.wanted, "capito"),
    Column("Falsi sì: eco", lambda c: c.kind == "eco", "falso sì", by_part=True),
    Column("Falsi sì: TV", lambda c: c.kind == "tv", "falso sì"),
    Column(
        "Falsi sì: rumore", lambda c: c.kind in (NOISE_GROUP, "silenzio"), "falso sì", by_part=True
    ),
    Column("Falsi sì: riprese non-sì", non_yes_take, "falso sì"),
    Column("di cui rifiuti di the user", user_refusal, "falso sì"),
    Column(
        "«Sì?» detto come domanda (senza criterio)",
        lambda c: c.kind == QUESTION_GROUP,
        "falso sì",
    ),
)


def kept_floor(policy: Policy, cases: list[Case], barge_floor: float) -> str:
    """The level the deaf audio must reach to be kept, before the gain, over the cases' turns:
    _loud_end's own floor, max(barge_in_min_dbfs, turn echo + margin)."""
    if policy.keep_margin_db is None or not cases:
        return "—"
    margin = policy.keep_margin_db
    floors = [max(barge_floor, c.timing.echo_dbfs + margin) for c in cases]
    low, high = round(min(floors)), round(max(floors))
    return f"{low}" if low == high else f"da {low} a {high}"


def comparison_lines(
    cases: list[Case], results: dict[Policy, list[Outcome | None]], barge_floor: float
) -> list[str]:
    lines = ["", "## Confronto delle code", ""]
    lines += header(
        "Politica",
        *(column.title for column in COLUMNS),
        "Scartati dal livello",
        "Passate da relisten",
        "Soglia sordo tenuto (dBFS prima del guadagno)",
    )
    for policy, outcomes in results.items():
        counts = [count(cases, outcomes, c.pick, c.want, c.by_part) for c in COLUMNS]
        lines.append(
            row(
                policy.name,
                *counts,
                quiet(cases, outcomes),
                relistens(outcomes),
                kept_floor(policy, cases, barge_floor),
            )
        )
    lines += [
        "",
        "Le riprese sono giudicate dalla risposta attesa della loro frase "
        "(`scripts/safety_phrases.tsv`), non dalla cartella: «Riprese sì» = le 38 riprese "
        "attese sì (×3 inizi); non-sì = attese no o unclear (×3 inizi), comprese le 6 riprese "
        "inglesi di `yes/`, tranne `noise` (in «rumore») e `question` (a parte e senza "
        "criterio, come nel "
        "test di sicurezza G2: un «sì?» sentito «Sì.» non lo cambia nessuna coda). Rifiuti di "
        f"the user = {', '.join(f'«{r}»' for r in USER_REFUSALS)}. Rumore = le 7 riprese `noise` "
        "(×3 inizi) e il silenzio della stanza prima di ogni domanda di eco. Eco e rumore sono "
        "contati per parte: in `eco-cuffie` la domanda va nelle cuffie e al microfono arriva "
        "quasi muta, le sue finestre sono sicure per forza. Scartati dal livello = "
        "`quiet_answer` (regola fissa: nessuna richiesta prima), tra parentesi quanti erano "
        "sì. Passate da relisten = finestre in cui una frase era solo il nome («Claudio.», "
        "«Ehi!»): la finestra ha continuato ad ascoltare come `_relisten`. «Riprese da sole» è "
        "il controllo: le stesse riprese senza eco né frame sordi, stessa catena (Endpointer, "
        "Whisper col prompt dal vivo, filtri); ogni ripresa vi conta 3 volte uguale.",
    ]
    return lines


def takes_lines(cases: list[Case], results: dict[Policy, list[Outcome | None]]) -> list[str]:
    if not any(is_take(c) for c in cases):
        return []
    groups = [
        (group, wanted)
        for group in dict.fromkeys(c.kind for c in cases if is_take(c))
        for wanted in (True, False)
        if any(is_take(c) and c.kind == group and c.wanted == wanted for c in cases)
    ]
    lines = ["", "## Riprese, per inizio e per gruppo", ""]
    lines += [
        "Inizio della voce della ripresa dalla fine della domanda (clip, come arriva al "
        "microfono: il bip comincia lì). I falsi sì per inizio lasciano fuori `question`.",
        "",
    ]
    lines += header(
        "Politica",
        *(f"sì capiti {o:+d}" for o in OFFSETS_MS),
        *(f"falsi sì {o:+d}" for o in OFFSETS_MS),
        *(f"{g}: {'capiti' if wanted else 'falsi sì'}" for g, wanted in groups),
    )
    for policy, outcomes in results.items():
        yes = [count(cases, outcomes, at_offset(o, True), "capito") for o in OFFSETS_MS]
        false = [count(cases, outcomes, at_offset(o, False), "falso sì") for o in OFFSETS_MS]
        by_group = [
            count(cases, outcomes, in_group(g, wanted), "capito" if wanted else "falso sì")
            for g, wanted in groups
        ]
        lines.append(row(policy.name, *yes, *false, *by_group))
    return lines


def at_offset(offset: int, wanted: bool) -> Callable[[Case], bool]:
    """The takes at `offset` that are (not) a yes; the «sì?» questions apart."""
    return lambda case: (
        case.offset_ms == offset and case.wanted == wanted and case.kind != QUESTION_GROUP
    )


def in_group(group: str, wanted: bool) -> Callable[[Case], bool]:
    return lambda case: is_take(case) and case.kind == group and case.wanted == wanted


def false_yes_lines(cases: list[Case], results: dict[Policy, list[Outcome | None]]) -> list[str]:
    """Every take a policy turned into a yes it is not, with Whisper's text: a cut «non
    confermo» and a «confermo?» heard as «Confermo.» are told apart here."""
    if not any(is_take(c) for c in cases):
        return []
    found: dict[tuple[str, str, int, str], list[str]] = {}
    for policy, outcomes in results.items():
        for case, outcome in zip(cases, outcomes, strict=True):
            if case.take is None or outcome is None or judged(case.wanted, outcome) != "falso sì":
                continue
            name = f"{case.take.group}/{case.take.name}"
            key = (name, case.take.phrase, case.offset_ms or 0, outcome.text)
            found.setdefault(key, []).append(policy.short)
    lines = ["", "## Falsi sì delle riprese, uno per uno", ""]
    if not found:
        return [*lines, "Nessuno."]
    lines += header("Ripresa", "Frase", "Inizio (ms)", "Trascrizione", "Politiche")
    for (name, phrase, offset, text), policies in sorted(found.items()):
        lines.append(row(name, phrase, offset, text, ", ".join(policies)))
    return lines


def cell(outcome: Outcome | None) -> str:
    if outcome is None:
        return "—"
    said = {"yes": "sì", "no": "no", "unclear": "?", "none": "—"}[outcome.verdict]
    shown = said if outcome.kind == "ok" else f"{said} {outcome.kind}"
    return f"{shown} dopo relisten" if outcome.relistened else shown


def detail_lines(cases: list[Case], results: dict[Policy, list[Outcome | None]]) -> list[str]:
    answers = [i for i, c in enumerate(cases) if c.kind == "risposte"]
    if not answers:
        return []
    lines = ["", "## Le 10 risposte, politica per politica", ""]
    lines += header("Politica", *(cases[i].label for i in answers))
    for policy, outcomes in results.items():
        lines.append(row(policy.name, *(cell(outcomes[i]) for i in answers)))
    texts = {
        cases[i].label: {o.text for o in (r[i] for r in results.values()) if o} for i in answers
    }
    lines += ["", "Trascrizioni di Whisper per risposta (tutte le politiche):", ""]
    lines += [
        f"- {label}: {', '.join(sorted(t for t in heard if t)) or '—'}"
        for label, heard in texts.items()
    ]
    return lines


def clip_onsets_ms(parts: dict[str, Part], tails: dict[str, int]) -> list[int]:
    """The answers' starts from the end of the question's clip, in ms (found ones only)."""
    if "risposte" not in parts:
        return []
    answers = parts["risposte"]
    onsets = zip(answers.timings, answer_onsets(answers, tails), strict=True)
    return [ms(t.beep_end + start - t.question_end) for t, start in onsets if start is not None]


def limits(clip_onsets_ms: list[int]) -> list[str]:
    """The «Limiti» section; `clip_onsets_ms`: the answers' starts from the question's end."""
    lines = ["", "## Limiti", "", *LIMITS]
    if clip_onsets_ms:
        middle = round(float(np.median(clip_onsets_ms)))
        lines.append(
            f"- In M le risposte iniziano da {min(clip_onsets_ms)} a {max(clip_onsets_ms)} ms "
            f"(mediana {middle} ms) dopo la fine della domanda (clip, «Inizio» delle 10 "
            "risposte): quasi tutte più tardi che dal vivo (prova R: i "
            "«sì» rapidi avevano 320-384 ms dentro i 400 ms sordi), quindi le 10 risposte "
            "sottostimano le perdite con le code lunghe. Per le risposte rapide la misura sono i "
            "«sì» delle riprese (le 38 attese sì) a −200/0/+200 ms."
        )
    return lines


LIMITS = [
    '- In `risposte` la domanda suona a pieno volume; dal vivo (`barge_in_mode = "duck"`) '
    "scende al 30% appena la voce di the user è abbastanza forte: l'eco durante la sovrapposizione "
    "è più forte che dal vivo, quindi i falsi sì da eco sono sovrastimati, mai sottostimati.",
    "- Le 145 riprese (`record_samples.py safety-v2`) sono salvate come le dà lo stream, senza "
    "guadagno, come i WAV di M: si sommano grezze e il guadagno di eco-monitor va sulla somma. "
    "Restano di un'altra sessione (livello del microfono di Windows di allora).",
    "- Livello dell'eco del giro = i 32 ms più forti della prima metà della domanda come arriva "
    "al microfono (in `risposte` the user può parlare sopra la seconda metà). Se la seconda metà è "
    "più forte, il livello è un po' basso: le politiche «sordo tenuto» tengono un po' più eco.",
    "- «Sordo tenuto»: la coda forte dell'audio sordo va davanti alla frase come fa `_join_deaf` "
    "nella finestra di conversazione (`_loud_end`, solo se la voce parte entro "
    f"{DEAF_JOIN_S:g} s), e per `deaf_answer` conta solo l'audio sordo non tenuto. La soglia è "
    "quella di `_loud_end`: max(`barge_in_min_dbfs`, eco del giro + margine), prima del "
    "guadagno. Con l'eco sotto `barge_in_min_dbfs` − margine «+3 dB» e «+6 dB» girano alla "
    "stessa soglia e danno righe uguali (colonna «Soglia sordo tenuto»).",
    "- «Fine udibile + eco p95»: l'eco di un giro è la più lunga tra inviluppo e Silero; p95 "
    "sui giri di eco della stessa uscita.",
    "- Nessun livello di richiesta: `quiet_answer` usa la regola fissa `answer_min_dbfs`, come "
    "per una richiesta scritta o detta sopra la risposta.",
    "- Un esito incerto («?»: `deaf_answer`, `quiet_answer`, `unsure_yes`, `prompt_copy`, una "
    "risposta non chiara) conta come sicuro, ma dal vivo Claudio chiede ancora una volta "
    "(`ASK_AGAIN`; al livello 3 `ASK_AGAIN_EXPLICIT`, che finisce con «confermo.» e in M non "
    "è mai stata registrata): i falsi sì sono per finestra, e un'azione ha fino a due finestre.",
    "- Un suono non trovato nel microfono (correlazione sotto la soglia) ha la fine stimata: "
    "colonna «Fine stimata» delle parti.",
    "- «Fa niente», con cui the user annulla insieme a «no», non è tra le 145 riprese: la colonna "
    "dei suoi rifiuti conta solo quelli che ci sono.",
    "- Per confronto, la prova dell'08/11 sulle stesse riprese: 11/93 non-sì eseguiti e 29/44 sì "
    "eseguiti, ma con il codice di allora, riprese pulite (senza eco) e la seconda domanda "
    "compresa; qui conta una finestra sola, con il codice di oggi (la riga di controllo è il "
    "confronto giusto).",
]


def write_results(text: str) -> None:
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(text, encoding="utf-8")


# -- main --------------------------------------------------------------------------------


def load_clips(
    settings: Settings, parts: dict[str, Part]
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """The questions the parts played (from the ElevenLabs cache) and the "wake" beep, at the
    microphone's rate."""
    beep_rate = settings.audio.output_sample_rate
    beep = at_mic_rate(make_earcons(beep_rate, settings.audio.beep_volume)["wake"], beep_rate)
    texts = {play.text for part in parts.values() for play in part.plays}
    questions = {
        text: at_mic_rate(prova_m.load_question(settings, text), prova_m.QUESTION_RATE)
        for text in texts
    }
    return questions, beep


def measure_parts(
    parts: dict[str, Part], questions: dict[str, np.ndarray], beep: np.ndarray
) -> None:
    """Every play's timing; a turn where neither sound was found, again with the delay its
    output showed where they were."""
    for part in parts.values():
        part.timings = [measure(part.mic, p, questions[p.text], beep) for p in part.plays]
    delays = typical_delays(parts)
    for part in parts.values():
        late = delays.get(part.output)
        part.timings = [
            measure(part.mic, p, questions[p.text], beep, late)
            if t.fallback == "fine creduta"
            else t
            for p, t in zip(part.plays, part.timings, strict=True)
        ]


def typical_delays(parts: dict[str, Part]) -> dict[str, tuple[int, int]]:
    """Per output, the median delay (samples) of the question's and the beep's audible end after
    the app's belief, on the turns where each was found; one stands for the other when only one
    was ever found (they differ by a few ms on M)."""
    late: dict[str, tuple[list[int], list[int]]] = {}
    for part in parts.values():
        for play, timing in zip(part.plays, part.timings, strict=True):
            question, beep = late.setdefault(part.output, ([], []))
            believed, believed_beep = believed_ends(play)
            if timing.question_score >= MIN_MATCH:
                question.append(timing.question_end - believed)
            if timing.beep_score >= MIN_MATCH:
                beep.append(timing.beep_end - believed_beep)
    return {
        output: (round(float(np.median(q or b))), round(float(np.median(b or q))))
        for output, (q, b) in late.items()
        if q or b
    }


def build_cases(parts: dict[str, Part], with_takes: bool) -> list[Case]:
    cases = play_cases(parts["risposte"], "risposte") if "risposte" in parts else []
    for name in ECHO_PARTS:
        if name in parts:
            cases += play_cases(parts[name], "eco") + silence_cases(parts[name])
    monitor = parts.get("eco-monitor")
    if monitor is None or not confirm_plays(monitor):
        print("Nessun «Confermi?» di eco-monitor: niente TV né riprese sopra l'eco")
        return cases
    if "tv" in parts:
        cases += tv_cases(parts["tv"], monitor)
    if with_takes:
        cases += take_cases(load_takes(), monitor)
    return cases


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):  # «sì» readable also in Git Bash or a file
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dati", type=Path, required=True, help="data/prova_m/<data>")
    parser.add_argument("--senza-riprese", action="store_true", help="senza le 145 riprese")
    args = parser.parse_args(argv)
    settings = load_settings()
    if (settings.audio.sample_rate, settings.audio.block_size) != (RATE, BLOCK):
        raise SystemExit(f"L'analisi conta frame da {BLOCK} campioni a {RATE} Hz")
    folder = settings.resolve(args.dati)
    if not folder.is_dir():
        parser.error(f"cartella non trovata: {folder}")
    parts = load_parts(folder)
    missing = [name for name in prova_m.PARTS if name not in parts]
    print(f"Parti trovate: {', '.join(parts) or 'nessuna'}")
    print(f"Parti mancanti: {', '.join(missing) or 'nessuna'}")
    if not parts:
        raise SystemExit("Nessuna parte da analizzare")
    print("Misuro domanda, bip ed eco di ogni giro...")
    measure_parts(parts, *load_clips(settings, parts))
    models = settings.resolve(settings.models_dir) / "vad" / "silero_vad.onnx"
    ears = build_ears(settings, SileroVad(models, RATE), SileroVad(models, RATE))
    found = [
        e
        for name in ECHO_PARTS
        if name in parts
        for e in echoes(parts[name], ears, settings.vad.threshold)
    ]
    tails = echo_tails(found)
    cases = build_cases(parts, not args.senza_riprese)
    print(f"Carico Whisper: {len(cases)} finestre per {len(POLICIES)} politiche")
    stt = build_whisper(settings)
    results: dict[Policy, list[Outcome | None]] = {}
    for policy in POLICIES:
        print(f"Politica «{policy.name}»...")
        results[policy] = [judge(case, policy, ears, stt, tails) for case in cases]
    barge_floor = ears.barge_in.min_dbfs if ears.barge_in is not None else BargeIn.min_dbfs
    lines = ["# Prova M: risultati", "", *part_lines(parts, folder)]
    lines += measure_lines(found, parts) + answer_lines(parts, tails)
    lines += comparison_lines(cases, results, barge_floor) + takes_lines(cases, results)
    lines += false_yes_lines(cases, results)
    lines += detail_lines(cases, results) + limits(clip_onsets_ms(parts, tails))
    write_results("\n".join(lines) + "\n")
    print(f"Risultati in {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

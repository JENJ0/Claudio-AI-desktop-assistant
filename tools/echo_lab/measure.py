"""The measurement: how well Claudio hears with each echo canceller, on a recorded sitting.

    uv run --group echo-lab python tools/echo_lab/measure.py samples/echo/<sitting folder>

For every variant of the microphone track (`default`, `raw`) and every engine, the mixtures of
`mix.py` go through the canceller, then through Whisper and the wake word as Claudio does live.
It writes the four base numbers (commands, yes, WER, and the phantom phrases of the echo alone)
to `risultati.json` and `risultati.md` in the sitting folder.
"""

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

import numpy as np

if __package__ in (None, ""):  # started as a file: put tools/ on the path before echo_lab
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import echo_lab  # noqa: F401  (its __init__ puts scripts/ on the path, for stt_bench)

import stt_bench
from claudio.audio.capture import apply_gain
from claudio.audio.vad import Endpointer, EndpointEvent
from claudio.config import Settings, load_settings
from claudio.router.matcher import CommandMatcher, load_commands
from claudio.wakeword.verifier import name_at_start, wake_confirmed
from echo_lab import engines
from echo_lab.count import PHANTOM_KINDS, TOTAL, BaseNumbers, HeardPhrase, Phantoms, phantoms, score
from echo_lab.engines import Canceller, CpuStats, EngineName
from echo_lab.mix import (
    AFTER_PHRASE_S,
    CONDITIONS,
    ONSET_WINDOW,
    CleanPhrase,
    Mixture,
    Sitting,
    Variant,
    build_mixtures,
    load_clean_phrases,
    load_sitting,
)
from echo_lab.sitting import (
    RATE,
    SITTING_FILE,
    START_SILENCE_S,
    TAIL_S,
    Item,
    duck_for_pair,
    ensure_claudio_closed,
    own_and_parent_pids,
    running_processes,
)

VARIANTS: tuple[Variant, ...] = ("default", "raw")
# Every engine with the reference it is given: Claudio's loopback of the output, or the exact
# samples handed to the output (`played`). `none` ignores the reference.
ENGINES: tuple[tuple[EngineName, str], ...] = (
    ("none", "loopback"),
    ("aec3_loopback", "loopback"),
    ("aec3_played", "played"),
    ("webrtc_loopback", "loopback"),
)
VOICES = ("reply", "music", "video")  # the kinds of PC audio with a voice in them
WAKE_BEFORE_S, WAKE_AFTER_S = 2.0, 3.0  # what Whisper hears around a wake word
PROGRESS_EVERY = 50
# Estimate of the time per step, for the message before the start (not measured: no sitting yet).
SECONDS_PER_MIXTURE = (
    1.0  # the exact cut only; one canceller run over ~8 s, Whisper on the cut, the wake word
)
ECHO_PASS_FACTOR = 0.3  # per second of the sitting: canceller, speech detector, wake word
LIVE_CUT_FACTOR = 0.5  # the live cut adds a scan of the mixture: that much of SECONDS_PER_MIXTURE
DRIFT_LIMIT_PPM = 10.0
MIN_DELAY_STRENGTH = 0.2
LOOPBACK_SPREAD_DB = 1.0  # more than this between replies: Windows touched the volume
LEVEL_DIFFERENCE_DB = 3.0  # the sitting's phrases against the test sets' ones
MIN_MEAN_SQUARE = 1e-6  # a reply quieter than this (-60 dBFS) tells nothing about a ratio
DURATION_TOLERANCE = 0.001  # recorded length against expected


class WakeDetector(Protocol):
    def process(self, frame: np.ndarray) -> tuple[str, float] | None: ...

    def reset(self) -> None: ...


@dataclass
class Instruments:
    """What listens: Whisper, the wake word, the speech detector and the cancellers. The real
    ones are built in `build_instruments`; the tests hand fakes."""

    transcribe: Callable[[np.ndarray, stt_bench.Variant], str]
    variant: stt_bench.Variant
    endpointer: Endpointer
    wake: WakeDetector
    matcher: CommandMatcher
    make_canceller: Callable[[EngineName, int], Canceller] = engines.make
    block_size: int = 1280  # [audio] block_size: what the wake word and the endpointer are fed


@dataclass
class EchoOnly:
    """What one signal does on the echo alone, with nobody speaking."""

    phantoms: dict[str, Phantoms]  # "total" and one per kind of PC audio
    attenuation_db: dict[str, float | None]
    cpu: CpuStats | None


@dataclass
class Row:
    variant: str
    engine: str
    reference: str
    numbers: dict[str, BaseNumbers]  # "webcam:all", "webcam:<condition>", "headset:alone"
    wake_phrases: int  # mixtures whose true text starts with the name
    wake_lost: int
    wake_false: int
    echo_only: EchoOnly
    heard: dict[str, str] = field(default_factory=dict)  # mixture id -> Whisper's text
    # The same two, with the cut the live endpointer makes instead of the exact span.
    numbers_live: dict[str, BaseNumbers] = field(default_factory=dict)
    heard_live: dict[str, str] = field(default_factory=dict)

    @property
    def phantoms(self) -> dict[str, Phantoms]:
        return self.echo_only.phantoms

    @property
    def attenuation_db(self) -> dict[str, float | None]:
        return self.echo_only.attenuation_db

    @property
    def cpu(self) -> CpuStats | None:
        return self.echo_only.cpu


@dataclass
class Measurement:
    folder: str
    seed: int
    rows: list[Row]
    communications: EchoOnly | None
    delays: dict[str, tuple[float, float] | None]  # "<reference>:<track>" -> (ms, strength)
    drifts: dict[str, float | None]  # ppm of each captured track against `played`
    gains_db: dict[str, float]
    echo_level_dbfs: float | None
    mixtures: int
    skipped: list[tuple[str, str]]
    warnings: list[str]
    partial: bool = False  # written after each pair of variant and engine, before the end


# --- small pure helpers ---------------------------------------------------------------------


def echo_level_for(settings: Settings, microphone: str, output: str) -> float | None:
    """The fixed echo level (dBFS before the gain) of the pair in use, the rule of the duck
    volume; None when no pair in [conversation] echo_level_by_pair matches."""
    level = duck_for_pair(microphone, output, settings.conversation.echo_level_by_pair, math.nan)
    return None if math.isnan(level) else level


def to_int16(signal: np.ndarray) -> np.ndarray:
    """float32 in [-1, 1] to int16, cut at full scale first."""
    return np.round(np.clip(signal, -1.0, 1.0) * 32767.0).astype(np.int16)


def energy(signal: np.ndarray) -> float:
    return float(np.dot(signal.astype(np.float64), signal.astype(np.float64)))


def noise_power(signal: np.ndarray) -> float:
    """Mean square of the first 30 s, before anything plays: the room's noise."""
    head = signal[: round(START_SILENCE_S * RATE)]
    return energy(head) / len(head) if len(head) else 0.0


def attenuation_db(
    mic: np.ndarray, out: np.ndarray, items: Sequence[Item], kind: str
) -> float | None:
    """10·log10(energy of the microphone / energy of the output) over the samples of the
    items of `kind`, each with its own noise (from the first 30 s) taken out first. None when
    one of the two is left with no energy."""
    spans = [
        (round(i.start_s * RATE), round(i.start_s * RATE) + len(i.samples))
        for i in items
        if i.kind == kind
    ]

    def net(signal: np.ndarray) -> float:
        floor = noise_power(signal)
        return sum(energy(signal[a:b]) - floor * len(signal[a:b]) for a, b in spans)

    before, after = net(mic), net(out)
    if before <= 0 or after <= 0:
        return None
    return round(10 * math.log10(before / after), 1)


def loudest_window_dbfs(audio: np.ndarray) -> float | None:
    """RMS (dBFS) of the loudest 32 ms window; None for a mute clip."""
    rms = [
        float(np.sqrt(np.mean(audio[i : i + ONSET_WINDOW].astype(np.float64) ** 2)))
        for i in range(0, len(audio), ONSET_WINDOW)
    ]
    loudest = max(rms, default=0.0)
    return None if loudest <= 0 else 20 * math.log10(loudest)


def level_difference_db(phrases: Sequence[CleanPhrase]) -> float | None:
    """Median loudest-window level of the sitting's `default` phrases minus the one of the test
    sets' webcam phrases (same voice, same microphone, other days); None if either is missing."""

    def median_level(group: list[CleanPhrase]) -> float | None:
        levels = [lv for c in group if (lv := loudest_window_dbfs(c.audio)) is not None]
        return float(np.median(levels)) if levels else None

    webcam = [c for c in phrases if c.microphone == "webcam" and c.variant == "default"]
    ours = median_level([c for c in webcam if c.phrase.id.startswith("seduta-")])
    theirs = median_level([c for c in webcam if not c.phrase.id.startswith("seduta-")])
    return None if ours is None or theirs is None else ours - theirs


def gain_by_group(
    phrases: Sequence[CleanPhrase],
) -> dict[tuple[str, str], float]:
    """The gain (dB) Claudio's AutoGain would take for each microphone and variant, from the
    clean phrases of that microphone: the same for every engine, so the comparison is fair."""
    groups: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    for clean in phrases:
        groups[(clean.microphone, clean.variant)].append(to_int16(clean.audio))
    return {key: stt_bench.microphone_gain_db(audio) for key, audio in groups.items()}


def linear(gain_db: float) -> float:
    return 10 ** (gain_db / 20)


# --- listening ------------------------------------------------------------------------------


def hear_text(signal: np.ndarray, gain: float, ins: Instruments) -> str:
    text, _ = stt_bench.hear(signal, gain, ins.endpointer, ins.transcribe, ins.variant)
    return text


def wake_kept(text: str, ins: Instruments) -> bool:
    """The second hearing keeps the wake: Whisper wrote something and it has the name at the
    start or is a command. An empty text keeps nothing (nothing would be answered)."""
    if not text.strip():
        return False
    return wake_confirmed(text, stt_bench.command_of(ins.matcher, text) is not None)


def wake_fires(signal: np.ndarray, gain: float, ins: Instruments) -> bool:
    """Whether openWakeWord fires anywhere in `signal` (int16), after the gain."""
    gained = apply_gain(signal, gain)
    ins.wake.reset()
    size = ins.block_size
    return any(
        ins.wake.process(gained[start : start + size]) is not None
        for start in range(0, len(gained) - size + 1, size)
    )


def count_session_wakes(signal: np.ndarray, gain: float, ins: Instruments) -> list[int]:
    """The wake words kept on a long signal, as the samples where they fired: each detection is
    heard again by Whisper, from 2 s before to 3 s after, cut by the speech detector."""
    gained = apply_gain(signal, gain)
    ins.wake.reset()
    size = ins.block_size
    kept: list[int] = []
    for start in range(0, len(gained) - size + 1, size):
        if ins.wake.process(gained[start : start + size]) is None:
            continue
        ins.wake.reset()  # as live: the same word does not fire twice
        end = start + size
        clip = gained[max(end - round(WAKE_BEFORE_S * RATE), 0) : end + round(WAKE_AFTER_S * RATE)]
        if wake_kept(hear_text(clip, 1.0, ins), ins):
            kept.append(end)
    return kept


def scan_session(
    signal: np.ndarray, gain: float, gain_db: float, ins: Instruments, flush: bool = False
) -> list[HeardPhrase]:
    """The speech detector runs over the whole signal like an open listening session: every
    phrase it closes is written by Whisper. Start and end are in samples (the start is the
    detector's START less the speech it needed; the end ignores the silence it trims). With
    `flush` a phrase still open at the end of the signal is closed there, as the session would
    go on and close it (for a short mixture, which ends before the detector's silence does)."""
    gained = apply_gain(signal, gain)
    detector = ins.endpointer
    detector.reset()
    min_speech = round(detector.settings.min_speech_ms * RATE / 1000)
    found: list[HeardPhrase] = []
    voice_start: int | None = None
    size = ins.block_size

    def close(audio: np.ndarray, end: int) -> None:
        level = float(detector.stats()["speech_dbfs"]) - gain_db
        why = stt_bench.unusable(audio)
        text = "" if why else ins.transcribe(audio, ins.variant)
        found.append(HeardPhrase(voice_start or 0, end, text, level))

    for start in range(0, len(gained), size):
        frame = gained[start : start + size]
        position = start + len(frame)
        event = detector.process(frame)
        if voice_start is None and detector.started:
            voice_start = max(position - min_speech, 0)
        if event is EndpointEvent.TIMEOUT:
            detector.reset()
        elif event is EndpointEvent.END:
            trimmed = max(round(detector.trailing_silence_s * RATE) - RATE // 10, 0)
            close(detector.audio(), position - len(detector.leftover()) - trimmed)
            leftover = detector.leftover()
            detector.reset()
            voice_start = None
            if leftover.size:  # the start of what comes next, in the same frame
                detector.process(leftover)
                if detector.started:
                    voice_start = position - min_speech
    if flush and detector.started:
        close(detector.audio(), len(gained))
    return found


def live_text(
    cleaned: np.ndarray, gain: float, gain_db: float, span: tuple[int, int], ins: Instruments
) -> str:
    """What the live endpointer would send to Whisper for the phrase at `span`: the detector
    scans the cleaned mixture from its start, and the text is the closed phrases that touch
    the span, joined by a space. No phrase touching it: an empty text."""
    first, last = span
    heard = scan_session(cleaned, gain, gain_db, ins, flush=True)
    return " ".join(p.text for p in heard if p.start < last and p.end > first and p.text.strip())


# --- the mixtures ---------------------------------------------------------------------------


def _delay_ms(sitting: Sitting, reference: str, track: str) -> int | None:
    delay = sitting.delays.get(f"{reference}:{track}")
    return None if delay is None else round(delay.samples * 1000 / RATE)


def _engine_delay_ms(mixture: Mixture, reference: str, global_ms: int | None, headset: bool) -> int:
    """The delay handed to the engine: the one estimated on this mixture's warm-up, else the
    whole sitting's, else 0. A headset take has no echo: 0."""
    if headset:
        return 0
    own = mixture.delay_ms.get(reference)
    return own if own is not None else (global_ms or 0)


def _clean_mixture(
    mixture: Mixture, engine: EngineName, reference: str, delay_ms: int, ins: Instruments
) -> np.ndarray:
    """The microphone of the mixture through a brand-new canceller (int16, the same length)."""
    canceller = ins.make_canceller(engine, delay_ms)
    cleaned, _ = engines.run(
        canceller, to_int16(mixture.mic), to_int16(mixture.references[reference])
    )
    return cleaned


def _hear_mixture(mixture: Mixture, cleaned: np.ndarray, gain: float, ins: Instruments) -> str:
    """Whisper as live on the phrase's span plus half a second on each side."""
    margin = round(AFTER_PHRASE_S * RATE)
    first, last = mixture.span
    return hear_text(cleaned[max(first - margin, 0) : last + margin], gain, ins)


def _scores(
    mixtures: Sequence[Mixture],
    heard: dict[str, str],
    microphone_of: Mapping[str, str],
    matcher: CommandMatcher,
) -> dict[str, BaseNumbers]:
    """The base numbers: the webcam over every condition and over each, the headset alone.
    Phrase ids become the mixture ids, so a phrase over four conditions counts four times."""
    groups: dict[str, list[Mixture]] = defaultdict(list)
    for mixture in mixtures:
        microphone = microphone_of[mixture.phrase.id]
        groups[f"{microphone}:all"].append(mixture)
        groups[f"{microphone}:{mixture.condition}"].append(mixture)
    return {
        key: score([replace(m.phrase, id=m.id) for m in group], heard, matcher)
        for key, group in groups.items()
    }


@dataclass
class _Wakes:
    phrases: int = 0
    lost: int = 0
    false: int = 0


def _count_wakes(mixtures: Sequence[Mixture], kept: dict[str, bool]) -> _Wakes:
    """Lost: the true text starts with the name and no wake was kept. False: a wake kept on a
    phrase that does not start with the name, over an echo (not in the quiet room)."""
    wakes = _Wakes()
    for mixture in mixtures:
        named = name_at_start(mixture.phrase.text)
        wakes.phrases += named
        wakes.lost += named and not kept[mixture.id]
        wakes.false += (not named) and kept[mixture.id] and mixture.condition != "alone"
    return wakes


# --- the echo alone -------------------------------------------------------------------------


def echo_only(
    signal: np.ndarray,
    mic_for_comparison: np.ndarray,
    cpu: CpuStats | None,
    gain_db: float,
    sitting: Sitting,
    ins: Instruments,
    settings: Settings,
    echo_level_dbfs: float | None,
) -> EchoOnly:
    """`signal` (int16, the whole sitting, already through the canceller) as an open session:
    phantom phrases, wakes kept and how much the echo went down against `mic_for_comparison`."""
    gain = linear(gain_db)
    wakes = count_session_wakes(signal, gain, ins)
    heard = scan_session(signal, gain, gain_db, ins)
    numbers = phantoms(heard, sitting.items, settings, echo_level_dbfs, wakes)
    attenuation = {
        kind: attenuation_db(mic_for_comparison, signal, sitting.items, kind) for kind in VOICES
    }
    return EchoOnly(numbers, attenuation, cpu)


def _echo_only_through(
    engine: EngineName,
    reference: str,
    variant: Variant,
    gain_db: float,
    sitting: Sitting,
    ins: Instruments,
    settings: Settings,
    echo_level_dbfs: float | None,
    delay_ms: int,
) -> EchoOnly:
    mic = to_int16(sitting.tracks[variant])
    cleaned, cpu = engines.run(
        ins.make_canceller(engine, delay_ms), mic, to_int16(sitting.tracks[reference])
    )
    return echo_only(cleaned, mic, cpu, gain_db, sitting, ins, settings, echo_level_dbfs)


# --- the whole measurement ------------------------------------------------------------------


@dataclass
class _EngineRun:
    heard: dict[str, str]  # the exact cut
    heard_live: dict[str, str]  # the live cut
    kept: dict[str, bool]
    numbers: dict[str, BaseNumbers]
    numbers_live: dict[str, BaseNumbers]


def _measure_engine(
    variant: Variant,
    engine: EngineName,
    reference: str,
    mixtures: Sequence[Mixture],
    global_delay_ms: int | None,
    microphone_of: Mapping[str, str],
    gains_db: dict[tuple[str, str], float],
    ins: Instruments,
    progress: Callable[[str], None],
) -> _EngineRun:
    """Every mixture of the variant through the engine: Whisper's text with the exact cut and
    with the live one, whether a wake was kept and the scores. Only text and flags are kept:
    one cleaned mixture lives at a time."""
    heard: dict[str, str] = {}
    heard_live: dict[str, str] = {}
    kept: dict[str, bool] = {}
    for index, mixture in enumerate(mixtures, 1):
        microphone = microphone_of[mixture.phrase.id]
        gain_db = gains_db[(microphone, variant)]
        gain = linear(gain_db)
        delay_ms = _engine_delay_ms(mixture, reference, global_delay_ms, microphone == "headset")
        cleaned = _clean_mixture(mixture, engine, reference, delay_ms, ins)
        text = _hear_mixture(mixture, cleaned, gain, ins)
        heard[mixture.id] = text
        heard_live[mixture.id] = live_text(cleaned, gain, gain_db, mixture.span, ins)
        kept[mixture.id] = wake_fires(cleaned, gain, ins) and wake_kept(text, ins)
        if index % PROGRESS_EVERY == 0:
            progress(f"  {variant}/{engine}: {index}/{len(mixtures)} mescolanze")
    return _EngineRun(
        heard,
        heard_live,
        kept,
        _scores(mixtures, heard, microphone_of, ins.matcher),
        _scores(mixtures, heard_live, microphone_of, ins.matcher),
    )


def _delays(sitting: Sitting) -> dict[str, tuple[float, float] | None]:
    return {
        key: None if delay is None else (round(delay.samples * 1000 / RATE, 1), delay.strength)
        for key, delay in sitting.delays.items()
    }


def loopback_ratios_db(sitting: Sitting) -> list[float]:
    """For each reply at gain 1 with enough energy: 10·log10(loopback energy / played energy).
    The loopback is read later by its own delay, so a reply's edge does not change the ratio."""
    if "loopback" not in sitting.tracks:
        return []
    delay = sitting.delays.get("played:loopback")
    shift = 0 if delay is None else delay.samples
    played, loopback = sitting.tracks["played"], sitting.tracks["loopback"]
    ratios: list[float] = []
    for item in sitting.items:
        if item.kind != "reply" or item.gain != 1.0:
            continue
        first = round(item.start_s * RATE)
        sent = played[first : first + len(item.samples)]
        heard = loopback[first + shift : first + shift + len(sent)]
        sent_energy, heard_energy = energy(sent), energy(heard)
        if len(sent) == 0 or sent_energy / len(sent) < MIN_MEAN_SQUARE or heard_energy <= 0:
            continue
        ratios.append(10 * math.log10(heard_energy / sent_energy))
    return ratios


def sitting_warnings(sitting: Sitting) -> list[str]:
    """What in the sitting makes the numbers less trustworthy: a clock drift, a weak delay, a
    volume that moved."""
    warnings = []
    for track, drift in sorted(sitting.drifts.items()):
        if drift is not None and abs(drift) > DRIFT_LIMIT_PPM:
            warnings.append(
                f"deriva di «{track}» {drift:.1f} ppm (oltre {DRIFT_LIMIT_PPM:g}): il giunto la "
                "compensa, ma controlla il ritardo."
            )
    for key, delay in sorted(sitting.delays.items()):
        if delay is not None and delay.strength < MIN_DELAY_STRENGTH:
            warnings.append(
                f"ritardo «{key}» con forza {delay.strength:.2f} (sotto {MIN_DELAY_STRENGTH}): "
                "poco affidabile."
            )
    ratios = loopback_ratios_db(sitting)
    if ratios and max(ratios) - min(ratios) > LOOPBACK_SPREAD_DB:
        warnings.append(
            f"il rapporto loopback/uscita varia di {max(ratios) - min(ratios):.1f} dB fra le "
            f"risposte (oltre {LOOPBACK_SPREAD_DB:g}): Windows ha toccato il volume a metà seduta."
        )
    return warnings


def measure(
    sitting: Sitting,
    clean_phrases: Sequence[CleanPhrase],
    ins: Instruments,
    settings: Settings,
    *,
    seed: int,
    echo_level_dbfs: float | None,
    warmup_s: float = 5.0,
    progress: Callable[[str], None] = print,
    notes: Sequence[str] = (),
    checkpoint: Callable[[Measurement], None] | None = None,
) -> Measurement:
    """Run every engine over every variant of the sitting. The mixtures of a variant are built
    together and dropped before the next one (the seed is per mixture: same as one big call).
    `notes` go first among the warnings; `checkpoint` gets a partial result after every pair of
    variant and engine."""
    microphone_of = {c.phrase.id: c.microphone for c in clean_phrases}
    gains_db = gain_by_group(clean_phrases)
    warnings: list[str] = [*notes, *sitting_warnings(sitting)]
    difference = level_difference_db(clean_phrases)
    if difference is not None and abs(difference) > LEVEL_DIFFERENCE_DB:
        warnings.append(
            f"le frasi della seduta sono {difference:+.1f} dB rispetto a quelle dei test set "
            f"(oltre {LEVEL_DIFFERENCE_DB:g}): il rapporto fra frase ed eco non è confrontabile."
        )
    skipped: list[tuple[str, str]] = []
    rows: list[Row] = []
    total_mixtures = 0
    delays = _delays(sitting)
    gains = {f"{mic}:{variant}": db for (mic, variant), db in gains_db.items()}

    def snapshot(communications: EchoOnly | None, partial: bool) -> Measurement:
        return Measurement(
            str(sitting.folder),
            seed,
            list(rows),
            communications,
            delays,
            dict(sitting.drifts),
            gains,
            echo_level_dbfs,
            total_mixtures,
            list(skipped),
            list(warnings),
            partial,
        )

    for variant in VARIANTS:
        phrases = [c for c in clean_phrases if c.variant == variant]
        if variant not in sitting.tracks or not phrases:
            warnings.append(f"Variante «{variant}»: traccia o frasi mancanti, saltata.")
            continue
        mixtures, not_made = build_mixtures(sitting, phrases, seed, warmup_s)
        skipped += not_made
        total_mixtures += len(mixtures)
        for engine, reference in ENGINES:
            if reference not in sitting.tracks:
                warnings.append(f"{variant}/{engine}: manca la traccia «{reference}», saltato.")
                continue
            delay_ms = _delay_ms(sitting, reference, variant)
            if delay_ms is None and engine != "none":
                warnings.append(
                    f"{variant}/{engine}: ritardo di «{reference}» non stimato su tutta la "
                    "seduta: ogni mescolanza usa il suo, o 0 ms."
                )
            progress(f"{variant} / {engine}: {len(mixtures)} mescolanze")
            run = _measure_engine(
                variant,
                engine,
                reference,
                mixtures,
                delay_ms,
                microphone_of,
                gains_db,
                ins,
                progress,
            )
            echo = _echo_only_through(
                engine,
                reference,
                variant,
                gains_db[("webcam", variant)],
                sitting,
                ins,
                settings,
                echo_level_dbfs,
                delay_ms or 0,
            )
            wakes = _count_wakes(mixtures, run.kept)
            rows.append(
                Row(
                    variant,
                    engine,
                    reference,
                    run.numbers,
                    wakes.phrases,
                    wakes.lost,
                    wakes.false,
                    echo,
                    run.heard,
                    run.numbers_live,
                    run.heard_live,
                )
            )
            if checkpoint is not None:
                checkpoint(snapshot(None, True))
        del mixtures
    communications = _communications(sitting, gains_db, ins, settings, echo_level_dbfs)
    return snapshot(communications, False)


def _communications(
    sitting: Sitting,
    gains_db: dict[tuple[str, str], float],
    ins: Instruments,
    settings: Settings,
    echo_level_dbfs: float | None,
) -> EchoOnly | None:
    """Windows' own echo cancellation (the `communications` track), against `default`."""
    if "communications" not in sitting.tracks or "default" not in sitting.tracks:
        return None
    signal = to_int16(sitting.tracks["communications"])
    default = to_int16(sitting.tracks["default"])
    return echo_only(
        signal,
        default,
        None,
        gains_db[("webcam", "default")],
        sitting,
        ins,
        settings,
        echo_level_dbfs,
    )


# --- the report -----------------------------------------------------------------------------

HEADER = (
    "motore",
    "comandi giusti",
    "comandi falsi",
    "sì giusti",
    "falsi sì",
    "WER da sola",
    "WER sopra Claudio",
    "WER sopra musica",
    "WER sopra video",
    "fantasma grezze (all'ora)",
    "fantasma dopo le difese (all'ora)",
    "sveglie fantasma (grezze / dopo le difese)",
    "sveglie perse",
    "sveglie false",
    "attenuazione dB (voce / musica / video)",
    "CPU mediana ms/80 ms",
    "CPU p95 ms/80 ms",
    "cuffia da sola: comandi",
    "cuffia da sola: WER",
)
DASH = "—"


def _fraction(right: int, total: int) -> str:
    return f"{right}/{total}"


def _wer(numbers: BaseNumbers | None) -> str:
    if numbers is None or numbers.claude_total == 0:
        return DASH
    return f"{numbers.wer_claude * 100:.1f}%"


def _per_hour(count: int, hours: float) -> str:
    return f"{count} ({count / hours:.1f})" if hours > 0 else f"{count} ({DASH})"


def _db(value: float | None) -> str:
    return DASH if value is None else f"{value:.1f}"


def _row_cells(row: Row) -> list[str]:
    webcam = row.numbers.get("webcam:all")
    headset = row.numbers.get("headset:alone")
    phantom = row.phantoms[TOTAL]
    cells = [row.engine]
    if webcam is None:
        cells += [DASH] * 4
    else:
        cells += [
            _fraction(webcam.commands_right, webcam.commands),
            str(webcam.false_commands),
            _fraction(webcam.yes_right, webcam.yes_total),
            str(len(webcam.false_yes)),
        ]
    cells += [_wer(row.numbers.get(f"webcam:{condition}")) for condition in CONDITIONS]
    cells += [
        _per_hour(phantom.raw, phantom.hours),
        _per_hour(phantom.after_defenses, phantom.hours),
        f"{phantom.wakes} / {phantom.wakes_after_defenses}",
        _fraction(row.wake_lost, row.wake_phrases),
        str(row.wake_false),
        " / ".join(_db(row.attenuation_db[kind]) for kind in VOICES),
        DASH if row.cpu is None else f"{row.cpu.median_ms:.1f}",
        DASH if row.cpu is None else f"{row.cpu.p95_ms:.1f}",
        DASH if headset is None else _fraction(headset.commands_right, headset.commands),
        _wer(headset),
    ]
    return cells


def _communications_cells(echo: EchoOnly) -> list[str]:
    phantom = echo.phantoms[TOTAL]
    cells = ["differenza di livello default→communications (Windows)"] + [DASH] * 8
    cells += [
        _per_hour(phantom.raw, phantom.hours),
        _per_hour(phantom.after_defenses, phantom.hours),
        f"{phantom.wakes} / {phantom.wakes_after_defenses}",
        DASH,
        DASH,
        " / ".join(_db(echo.attenuation_db[kind]) for kind in VOICES),
    ]
    return cells + [DASH] * 4


def _table(rows: Sequence[list[str]]) -> list[str]:
    return _markdown_table(HEADER, rows)


KIND_HEADER = (
    "motore",
    "tipo",
    "ore",
    "frasi grezze (all'ora)",
    "frasi dopo le difese (all'ora)",
    "sveglie grezze (all'ora)",
    "sveglie dopo le difese (all'ora)",
)
CUT_HEADER = (
    "motore",
    "condizione",
    "WER taglio esatto",
    "WER taglio dal vivo",
    "comandi falsi esatto",
    "comandi falsi dal vivo",
)


def _markdown_table(header: Sequence[str], rows: Sequence[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(cells) + " |" for cells in rows]


def _kind_rows(row: Row) -> list[list[str]]:
    rows = []
    for kind in (*PHANTOM_KINDS, TOTAL):
        p = row.phantoms[kind]
        rows.append(
            [
                row.engine,
                kind,
                f"{p.hours:.3f}",
                _per_hour(p.raw, p.hours),
                _per_hour(p.after_defenses, p.hours),
                _per_hour(p.wakes, p.hours),
                _per_hour(p.wakes_after_defenses, p.hours),
            ]
        )
    return rows


def _cut_rows(row: Row) -> list[list[str]]:
    rows = []
    for condition in CONDITIONS:
        exact = row.numbers.get(f"webcam:{condition}")
        live = row.numbers_live.get(f"webcam:{condition}")
        rows.append(
            [
                row.engine,
                condition,
                _wer(exact),
                _wer(live),
                DASH if exact is None else str(exact.false_commands),
                DASH if live is None else str(live.false_commands),
            ]
        )
    return rows


def render_markdown(result: Measurement) -> str:
    """The report for the user (Italian): the warnings first, a table per variant, then the fourth
    number per kind of audio, the two cuts, delays and drift."""
    lines = [f"# Eco dell'audio del PC: risultati ({Path(result.folder).name})", ""]
    if result.partial:
        lines += ["**RISULTATI PARZIALI**: la misura non è finita.", ""]
    if result.warnings:
        lines += ["## Avvisi", "", *[f"- {warning}" for warning in result.warnings], ""]
    lines.append(
        f"Seme {result.seed}; {result.mixtures} mescolanze fatte, {len(result.skipped)} saltate."
    )
    guadagni = ", ".join(f"{key} {db:+.1f} dB" for key, db in sorted(result.gains_db.items()))
    lines.append(f"Guadagno (lo stesso per ogni motore): {guadagni}.")
    if result.echo_level_dbfs is None:
        lines.append(
            "Senza coppia microfono-uscita nota: nessuna difesa per livello, solo testo e coda."
        )
    else:
        lines.append(
            f"Livello dell'eco della coppia: {result.echo_level_dbfs:.1f} dBFS prima del guadagno."
        )
    lines += ["", "Il motore `none` è il segnale grezzo. Sveglie false: solo sopra un'eco."]
    lines += ["Le tabelle usano il taglio esatto (la frase ± 0,5 s); il taglio dal vivo è sotto."]
    for variant in VARIANTS:
        rows = [r for r in result.rows if r.variant == variant]
        if not rows:
            continue
        cells = [_row_cells(r) for r in rows]
        if variant == "default" and result.communications is not None:
            cells.append(_communications_cells(result.communications))
        lines += ["", f"## Variante {variant}", "", *_table(cells)]
        kinds = [cell for r in rows for cell in _kind_rows(r)]
        lines += ["", f"### Quarto numero per tipo ({variant})", ""]
        lines += _markdown_table(KIND_HEADER, kinds)
        cuts = [cell for r in rows for cell in _cut_rows(r)]
        lines += ["", f"### Taglio esatto e taglio dal vivo ({variant})", ""]
        lines += _markdown_table(CUT_HEADER, cuts)
    lines += ["", "## Ritardo", ""]
    for key, delay in sorted(result.delays.items()):
        lines.append(
            f"- {key}: "
            + ("non stimato" if delay is None else f"{delay[0]} ms (forza {delay[1]:.2f})")
        )
    lines += ["", "## Deriva (contro played)", ""]
    for key, drift in sorted(result.drifts.items()):
        lines.append(f"- {key}: " + ("non stimata" if drift is None else f"{drift:.1f} ppm"))
    if result.skipped:
        reasons: defaultdict[str, int] = defaultdict(int)
        for _, reason in result.skipped:
            reasons[reason] += 1
        lines += ["", "## Mescolanze saltate", ""]
        lines += [f"- {reason}: {count}" for reason, count in sorted(reasons.items())]
    return "\n".join(lines) + "\n"


def write_results(result: Measurement, folder: Path) -> None:
    (folder / "risultati.json").write_text(
        json.dumps(asdict(result), ensure_ascii=False, indent=1, default=str), encoding="utf-8"
    )
    (folder / "risultati.md").write_text(render_markdown(result), encoding="utf-8")


# --- the command ----------------------------------------------------------------------------


def estimate_minutes(phrases: Sequence[CleanPhrase], echo_seconds: float) -> float:
    """Estimate (not measured): webcam phrases go over four conditions, headset ones over one;
    each mixture costs SECONDS_PER_MIXTURE per engine plus LIVE_CUT_FACTOR of it for the second
    (live) hearing, and the echo alone costs ECHO_PASS_FACTOR of the sitting's length per
    engine and variant."""
    mixtures = sum(4 if c.microphone == "webcam" else 1 for c in phrases)
    variants = len({c.variant for c in phrases})
    seconds = mixtures * len(ENGINES) * SECONDS_PER_MIXTURE * (1 + LIVE_CUT_FACTOR)
    seconds += echo_seconds * ECHO_PASS_FACTOR * len(ENGINES) * variants
    return seconds / 60


def incomplete_reasons(meta: Mapping[str, Any]) -> list[str]:
    """Why a sitting's seduta.json says it is not whole (Italian, for the user); empty if whole."""
    reasons = []
    if meta.get("stopped_because") is not None:
        reasons.append(f"la seduta si è fermata: {meta['stopped_because']}")
    played_s = float(meta.get("played_s") or 0.0)
    playlist = meta.get("playlist", [])
    planned = max((e["start_s"] + e["length"] / RATE for e in playlist), default=0.0)
    if played_s < planned - 1 / RATE:
        reasons.append(f"ha suonato {played_s:.1f} s su {planned:.1f} s di scaletta")
    output_started = meta.get("output_started_at")
    for name, info in meta.get("tracks", {}).items():
        if info.get("discontinuities", 0) > 0:
            reasons.append(f"traccia «{name}»: {info['discontinuities']} discontinuità")
        started = info.get("started_at")
        lead = 0.0 if output_started is None or not started else output_started - started
        expected = (lead + played_s + TAIL_S) * RATE
        samples = info.get("samples", 0)
        if expected > 0 and abs(samples - expected) > DURATION_TOLERANCE * expected:
            reasons.append(
                f"traccia «{name}»: {samples} campioni, attesi circa {expected:.0f} "
                f"(oltre lo {DURATION_TOLERANCE * 100:g}%)"
            )
    return reasons


def build_instruments(settings: Settings) -> Instruments:
    """The real Whisper, openWakeWord and Silero, as Claudio builds them (loads the models)."""
    from claudio.audio.vad import SileroVad
    from claudio.wakeword.detector import OpenWakeWordDetector

    models = settings.resolve(settings.models_dir)
    vad = SileroVad(models / "vad" / "silero_vad.onnx", RATE)
    matcher = CommandMatcher(
        load_commands(settings.resolve(settings.router.commands_file)),
        settings.router.fuzzy_threshold,
    )
    return Instruments(
        transcribe=stt_bench.whisper_engine(settings, settings.stt.model, {}),
        variant=stt_bench.parse_variant("live"),
        endpointer=Endpointer(vad, settings.vad, RATE),
        wake=OpenWakeWordDetector(
            settings.wakeword, models / "wakeword", settings.audio.block_size
        ),
        matcher=matcher,
        block_size=settings.audio.block_size,
    )


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(
        description="Misura l'eco dell'audio del PC su una seduta registrata: ogni motore, "
        "Whisper e la parola d'attivazione come dal vivo. Scrive risultati.json e "
        "risultati.md nella cartella della seduta."
    )
    cli.add_argument("seduta", type=Path, help="cartella della seduta (samples/echo/<data>)")
    cli.add_argument("--seme", type=int, default=1, help="seme delle mescolanze")
    cli.add_argument(
        "--forza",
        action="store_true",
        help="misura anche una seduta incompleta (i motivi vanno in testa a risultati.md)",
    )
    return cli


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    folder: Path = args.seduta
    if not (folder / SITTING_FILE).is_file():
        raise SystemExit(f"{folder}: non è una seduta (manca {SITTING_FILE}).")
    ensure_claudio_closed(running_processes(), own_and_parent_pids())
    settings = load_settings()
    meta = json.loads((folder / SITTING_FILE).read_text(encoding="utf-8"))
    problems = incomplete_reasons(meta)
    if problems and not args.forza:
        raise SystemExit(
            "Seduta incompleta, non la misuro:\n- "
            + "\n- ".join(problems)
            + "\nCon --forza la misuro lo stesso, con i motivi in testa a risultati.md."
        )
    notes = [f"seduta incompleta (forzata): {reason}" for reason in problems]
    level = echo_level_for(settings, meta.get("microphone", ""), meta.get("output", ""))
    sitting = load_sitting(folder)
    phrases = load_clean_phrases(folder)
    if not phrases:
        raise SystemExit("Nessuna frase pulita da mescolare (test set e frasi della seduta).")
    echo_seconds = len(sitting.tracks["played"]) / RATE
    print(
        f"Stima del tempo (stima: {SECONDS_PER_MIXTURE:g} s per mescolanza e motore, più "
        f"{LIVE_CUT_FACTOR:.0%} per il taglio dal vivo, più "
        f"{ECHO_PASS_FACTOR:g}× la durata della seduta per la sola eco): "
        f"circa {estimate_minutes(phrases, echo_seconds):.0f} minuti (taglio dal vivo compreso)."
    )
    if level is None:
        print("Nessuna coppia microfono-uscita nota: niente difesa per livello.")
    began = time.perf_counter()
    result = measure(
        sitting,
        phrases,
        build_instruments(settings),
        settings,
        seed=args.seme,
        echo_level_dbfs=level,
        notes=notes,
        checkpoint=lambda partial: write_results(partial, folder),
    )
    write_results(result, folder)
    print(f"Fatto in {(time.perf_counter() - began) / 60:.1f} minuti: {folder / 'risultati.md'}")


if __name__ == "__main__":
    main()

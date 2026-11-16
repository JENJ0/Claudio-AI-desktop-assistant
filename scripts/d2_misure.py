"""G5 D2, Task 0: the measures before the code (0 $, no network), on recordings already made.

  uv run python scripts/d2_misure.py
  uv run python scripts/d2_misure.py --senza-whisper   # 0b without the transcriptions

0b  the deaf parts of 16/11 evening (logs/audio/20261116-21*.deaf.wav): levels per frame, what
    each margin and bridge keeps, Whisper large-v3 with the note's prompt on the kept part and
    the main WAV.
0c  the reply's echo: prova M (from the question's first half to the whole question and the
    beep, and REPLY_ECHO_MIN_MS), the ElevenLabs cache, the barge_ignored phrases.
0d  two microphones at once: data/stt_testset_v2 (VOICE_DBFS, CLEARER_DB, CLEANER_DB, the
    dead check of T3).
0e  how often: the logs since 12/11 and logs/metrics.jsonl.

Tables in research_notes/D2/misure.md (outside git). No microphone is opened, no key pressed;
only numbers and Whisper's texts are written, never audio."""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

import prova_m_analisi as pa
from claudio.audio.devices import DEAD_DBFS
from claudio.audio.vad import dbfs
from claudio.config import PROJECT_ROOT, Settings, load_settings
from claudio.safety.confirmation import (
    ASK_LEVEL_2,
    LEVEL_CONFIRM,
    LEVEL_EXPLICIT,
    Answer,
    parse_answer,
)

AUDIO = PROJECT_ROOT / "logs" / "audio"
REJECTED = AUDIO / "rejected"
LOG = PROJECT_ROOT / "logs" / "claudio.log.jsonl"
METRICS = PROJECT_ROOT / "logs" / "metrics.jsonl"
CACHE = PROJECT_ROOT / "data" / "eleven_cache"
TESTSET = PROJECT_ROOT / "data" / "stt_testset_v2"
PROVA_M = PROJECT_ROOT / "data" / "prova_m" / "2026-11-17"
RESULTS = PROJECT_ROOT / "research_notes" / "D2" / "misure.md"
TONIGHT = "20261116-21*.deaf.wav"
SINCE = datetime(2026, 11, 12)  # local time: 0e reads the logs from here
WITHIN_DB = 3.0  # REPLY_ECHO_MIN_MS: the stretch's loudest reaches the whole question's within this
VOICE_PERCENTILE, VOICE_BELOW_DB = 5, 6.0  # the brief's VOICE_DBFS: this percentile on the C270
VOICE_DBFS = -34.0  # Ruling 5 (the user's choice), raw: what the counts of T3's R1 use
FLOOR_PERCENTILE = 10  # a microphone's floor: this percentile of its 80 ms frames
SWITCH_DEAD_S = 2.0  # T3's R1: the microphone in use dead this long...
VOICE_FRAMES = 3  # ...while another heard this many frames over VOICE_DBFS
HEADSET, WEBCAM = "Microfono_2-_Wireless_Stereo_H", "Microfono_Logi_C270_HD_WebCam"
CACHE_RATE = 24000
# R2 («sente meglio») was dropped by the user («ordine finché vive», Ruling 4): its margins stay
# here only as the record of why.
MARGIN_GRID = range(0, 31)  # dB tried for CLEARER_DB and CLEANER_DB
OUTPUT_LINE = re.compile(r"^Uscita audio: (.+?) \(latenza")
SAID = re.compile(
    r"^(La mia voce nel microfono, la ignoro|Sentito mentre parlo, non è per me): ['\"](.*)['\"]$"
)
QUESTION = re.compile(r"Conferma richiesta \(livello (\d)\)")


# -- shared -------------------------------------------------------------------------------


def read_pcm(path: Path, rate: int = pa.RATE) -> np.ndarray:
    audio, found = sf.read(path, dtype="int16")
    if found != rate:
        raise SystemExit(f"{path.name}: {found} Hz, servono {rate}")
    return np.asarray(audio if audio.ndim == 1 else audio[:, 0])


def frame_levels(audio: np.ndarray, gain_db: float = 0.0) -> list[float]:
    """The loudest 32 ms of every 80 ms frame (as _loud_end reads it), before the gain."""
    return [pa.frame_dbfs(f) - gain_db for f in pa.frames_of(audio, 0.0)]


def stem_time(stem: str) -> datetime:
    return datetime.strptime(stem[:15], "%Y%m%d-%H%M%S")


def log_rows(since: datetime) -> list[tuple[datetime, str]]:
    """The log's lines from `since`, in local time."""
    rows = []
    for line in LOG.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        at = datetime.fromisoformat(row["ts"]).astimezone().replace(tzinfo=None)
        if at >= since:
            rows.append((at, str(row["msg"])))
    return rows


def output_at(rows: list[tuple[datetime, str]], at: datetime) -> str:
    """The audio output in use at `at`: the last «Uscita audio» line before it."""
    found = "?"
    for when, msg in rows:
        if when > at:
            break
        match = OUTPUT_LINE.match(msg)
        if match:
            found = match.group(1)
    return found


def metrics_rows(since: datetime) -> list[dict[str, Any]]:
    start = since.timestamp()
    rows = []
    for line in METRICS.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("ts", 0) >= start:
            rows.append(row)
    return rows


def spread(values: Sequence[float]) -> str:
    if not values:
        return "—"
    return f"p50 {np.percentile(values, 50):.0f}, min {min(values):.0f}, max {max(values):.0f}"


# -- 0c: the reply's echo -------------------------------------------------------------------


@dataclass(frozen=True)
class QuestionEcho:
    """One echo question of prova M, before the gain (dBFS, loudest 32 ms)."""

    output: str
    text: str
    first_half: float  # the question's first half, as heard (prova M's echo level)
    whole: float  # the whole question as heard
    with_beep: float  # the question and the beep
    measured: float | None  # T5 and Ruling 3: the frames that arrived while it played
    deaf: float  # the deaf frames with the tail the output ships
    min_ms: int  # REPLY_ECHO_MIN_MS for this question


def echo_min_ms(levels: Sequence[float], whole: float) -> int:
    """How long, from the reply's write, the frames' loudest takes to come within WITHIN_DB of
    the whole question's loudest (in whole frames)."""
    loudest = -np.inf
    for k, level in enumerate(levels):
        loudest = max(loudest, level)
        if loudest >= whole - WITHIN_DB:
            return (k + 1) * pa.BLOCK * 1000 // pa.RATE
    return len(levels) * pa.BLOCK * 1000 // pa.RATE


def question_echoes(settings: Settings, ears: pa.Ears) -> list[QuestionEcho]:
    parts = pa.load_parts(PROVA_M)
    pa.measure_parts(parts, *pa.load_clips(settings, parts))
    found = []
    for name in pa.ECHO_PARTS:
        part = parts[name]
        for i, (play, t) in enumerate(zip(part.plays, part.timings, strict=True)):
            write = pa.first_frame(play.write_at) * pa.BLOCK
            heard = frame_levels(part.mic[write : -(-t.question_end // pa.BLOCK) * pa.BLOCK])
            speaking = pa.frames_of(pa.speaking_of(part, i), part.gain_db)
            measured = pa.heard_speaking(speaking, part.gain_db, ears).echo_dbfs
            tail = ears.answer_tail_ms(part.output)
            deaf = len(pa.deaf_frames(play, pa.Policy("", "", tail_ms=tail), 0, 0))
            window = frame_levels(pa.window_audio(part, i))[:deaf]
            found.append(
                QuestionEcho(
                    part.output,
                    play.text,
                    t.echo_dbfs,
                    pa.loudest(part.mic, t.question_start, t.question_end),
                    pa.loudest(part.mic, t.question_start, t.beep_end),
                    measured,
                    max(window, default=-120.0),
                    echo_min_ms(heard, max(heard)),
                )
            )
    return found


def echo_lines(found: list[QuestionEcho]) -> list[str]:
    lines = ["", "## 0c. Eco della risposta in M (dBFS prima del guadagno, 32 ms più forti)", ""]
    lines += pa.header(
        "Uscita",
        "Domande",
        "Prima metà della domanda",
        "Tutta la domanda",
        "Domanda + bip",
        "Misurata (T5: frame mentre suona)",
        "Frame sordi (coda spedita)",
        "Sordi − misurata (dB)",
        "Durata per arrivare a 3 dB dal massimo (ms)",
    )
    for output in dict.fromkeys(e.output for e in found):
        mine = [e for e in found if e.output == output]
        measured = [e.measured for e in mine if e.measured is not None]
        growth = [e.deaf - e.measured for e in mine if e.measured is not None]
        lines.append(
            pa.row(
                output,
                len(mine),
                spread([e.first_half for e in mine]),
                spread([e.whole for e in mine]),
                spread([e.with_beep for e in mine]),
                spread(measured),
                spread([e.deaf for e in mine]),
                spread(growth),
                spread([e.min_ms for e in mine]),
            )
        )
    lines += ["", "Per domanda:", ""]
    lines += pa.header(
        "Uscita", "Domanda", "Prima metà", "Tutta", "+ bip", "Misurata", "Sordi", "Durata (ms)"
    )
    for e in found:
        lines.append(
            pa.row(
                short(e.output),
                "«Confermi?»" if e.text == ASK_LEVEL_2 else "livello 3",
                f"{e.first_half:.1f}",
                f"{e.whole:.1f}",
                f"{e.with_beep:.1f}",
                fmt(e.measured),
                f"{e.deaf:.1f}",
                e.min_ms,
            )
        )
    monitor = [e.min_ms for e in found if short(e.output) == "monitor"]
    lines += [
        "",
        f"REPLY_ECHO_MIN_MS, la durata più lunga sulle {len(monitor)} domande del monitor "
        f"(Ruling 4): **{max(monitor)} ms** (frame contati dalla scrittura della domanda finché "
        f"il più forte arriva entro {WITHIN_DB:g} dB dal più forte di tutta la domanda come si "
        "sente). Sulle cuffie la «domanda» è silenzio digitale con un picco isolato e la soglia "
        "è comunque `barge_in_min_dbfs`.",
        "Misurata = come la misurerà T5 con il Ruling 3: i frame dalla scrittura della domanda "
        "alla consegna, quelli in attesa compresi, senza frasi del barge-in, voce aperta e "
        "loro pre-roll.",
    ]
    return lines


def loudest_32ms(audio: np.ndarray, rate: int) -> float:
    """dBFS of the loudest 32 ms window of float `audio`."""
    window = round(0.032 * rate)
    count = len(audio) // window
    squares = np.mean(np.square(audio[: count * window].reshape(count, window)), axis=1)
    return max((dbfs(float(s)) for s in squares), default=-120.0)


def beep_lines(settings: Settings) -> list[str]:
    """The «wake» beep against the questions, both digital as the player gets them: the beep's
    echo stands over the question's by about this much whatever the room (Minor 10)."""
    from claudio.audio.earcons import make_earcons
    from claudio.tts.eleven_cache import TakeCache, eleven_profile

    rate = settings.audio.output_sample_rate
    wake = make_earcons(rate, settings.audio.beep_volume)["wake"]  # int16
    beep = loudest_32ms(wake.astype(np.float64) / 32768, rate)
    cache = TakeCache(CACHE, eleven_profile(settings.tts))
    lines = ["", "### Bip e domanda, digitali (32 ms più forti)", ""]
    lines.append(f"- Bip «wake» (`beep_volume` {settings.audio.beep_volume:g}): {beep:.1f} dBFS.")
    for text in dict.fromkeys(play["text"] for play in m_plays()):
        take = cache.load(text, CACHE_RATE)
        if take is None:
            lines.append(f"- «{text}»: non in cache.")
            continue
        question = loudest_32ms(take.astype(np.float64) / 32768, CACHE_RATE)
        lines.append(f"- «{text}»: {question:.1f} dBFS; bip − domanda = {beep - question:+.1f} dB.")
    return lines


def m_plays() -> list[dict[str, Any]]:
    plays: list[dict[str, Any]] = json.loads((PROVA_M / "eco-monitor.json").read_text("utf-8"))[
        "plays"
    ]
    return plays


def short(output: str) -> str:
    return "cuffie" if "headset" in output.casefold() else "monitor"


def fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}"


def cache_lines(settings: Settings) -> list[str]:
    """The ElevenLabs takes in the cache: the questions against the other fixed lines."""
    from claudio.tts.eleven_cache import TakeCache, eleven_profile
    from claudio.tts.fixed import fixed_pieces

    cache = TakeCache(CACHE, eleven_profile(settings.tts))
    m_texts = {p["text"] for p in m_plays()}
    names = {cache.key(text): text for text in [*fixed_pieces(settings), *m_texts]}
    rows = []
    for wav in sorted(CACHE.glob("*.wav")):
        audio = read_pcm(wav, CACHE_RATE).astype(np.float64) / 32768
        loud = loudest_32ms(audio, CACHE_RATE)
        rows.append(
            (
                names.get(wav.stem, "(non riconosciuta: altro profilo di voce)"),
                loud,
                len(audio) / CACHE_RATE,
            )
        )
    questions = [r for r in rows if r[0] in m_texts]
    others = [r[1] for r in rows if r[0] not in m_texts]
    lines = ["", "### Clip in cache (`data/eleven_cache`, 32 ms più forti)", ""]
    lines += pa.header("Frase", "32 ms più forti (dBFS)", "Durata (s)")
    lines += [
        pa.row(text, f"{loud:.1f}", f"{s:.2f}")
        for text, loud, s in sorted(rows, key=lambda r: -r[1])
    ]
    if others:
        middle = float(np.median(others))
        lines += [""] + [
            f"«{t}»: {loud - middle:+.1f} dB rispetto alla mediana delle altre "
            f"{len(others)} ({middle:.1f})."
            for t, loud, _ in questions
        ]
    return lines


@dataclass(frozen=True)
class Rejected:
    stem: str
    output: str
    gain_db: float | None
    after_gain: float
    text: str  # what the log says it heard ("" not found)
    echo: bool  # judged its own voice («La mia voce nel microfono»)


def rejected_phrases(rows: list[tuple[datetime, str]]) -> list[Rejected]:
    found = []
    for wav in sorted(REJECTED.glob("*_barge_ignored.wav")):
        note = wav.with_suffix(".json")
        gain = json.loads(note.read_text("utf-8")).get("gain_db") if note.is_file() else None
        at = stem_time(wav.stem)
        near = [
            m for when, m in rows if at - timedelta(seconds=3) <= when <= at + timedelta(seconds=1)
        ]
        said = [SAID.match(m) for m in near]
        texts = [s.group(2) for s in said if s]
        echo = any(s.group(1).startswith("La mia voce") for s in said if s)
        loud = max(frame_levels(read_pcm(wav)), default=-120.0)
        found.append(
            Rejected(wav.stem, output_at(rows, at), gain, loud, texts[-1] if texts else "", echo)
        )
    return found


def rejected_lines(found: list[Rejected]) -> list[str]:
    lines = ["", "### Frasi `barge_ignored` (`logs/audio/rejected/`)", ""]
    lines += pa.header(
        "File",
        "Uscita",
        "Guadagno",
        "Dopo il guadagno",
        "Prima del guadagno",
        "Presa per eco",
        "Testo nel log",
    )
    for r in found:
        before = "—" if r.gain_db is None else f"{r.after_gain - r.gain_db:.1f}"
        gain = "—" if r.gain_db is None else f"+{r.gain_db:.1f}"
        lines.append(
            pa.row(
                r.stem,
                short(r.output) if r.output != "?" else "?",
                gain,
                f"{r.after_gain:.1f}",
                before,
                "sì" if r.echo else "no",
                r.text or "—",
            )
        )
    lines += [""]
    known = [r for r in found if r.output != "?"]
    for output in dict.fromkeys(short(r.output) for r in known):
        levels = [
            r.after_gain - r.gain_db
            for r in known
            if r.gain_db is not None and short(r.output) == output
        ]
        lines.append(
            f"- {output}: prima del guadagno {spread(levels)} "
            f"({len(levels)} con il guadagno nella nota)"
        )
    return lines


# -- 0b: tonight's deaf parts ---------------------------------------------------------------


@dataclass
class DeafPart:
    stem: str
    output: str
    window: str  # the metrics row's wake_word (follow_up: the answer window)
    outcome: str
    deaf_speech_ms: int | None
    gain_db: float
    prompt: str
    frames: list[np.ndarray]  # as saved: with the gain
    levels: list[float]  # before the gain
    main: np.ndarray  # the window's WAV, float32


def deaf_parts(rows: list[tuple[datetime, str]], metrics: list[dict[str, Any]]) -> list[DeafPart]:
    by_file = {m.get("audio_file"): m for m in metrics}
    found = []
    for wav in sorted(AUDIO.glob(TONIGHT)):
        stem = wav.name.removesuffix(".deaf.wav")
        note = json.loads((AUDIO / f"{stem}.json").read_text("utf-8"))
        gain = float(note.get("gain_db", 0.0))
        raw = read_pcm(wav)
        row = by_file.get(f"{stem}.wav", {})
        main = read_pcm(AUDIO / f"{stem}.wav").astype(np.float32) / 32768
        found.append(
            DeafPart(
                stem,
                output_at(rows, stem_time(stem)),
                str(row.get("wake_word", "?")),
                str(row.get("outcome", "?")),
                row.get("deaf_speech_ms"),
                gain,
                note.get("whisper_prompt") or "",
                pa.frames_of(raw, 0.0),
                frame_levels(raw, gain),
                main,
            )
        )
    return found


class Whisper:
    """large-v3 on the GPU as the coordinator runs it, beam 5, Italian, no VAD filter."""

    def __init__(self) -> None:
        from claudio.stt.transcriber import register_cuda_dlls

        register_cuda_dlls()
        from faster_whisper import WhisperModel

        self.model = WhisperModel(
            "large-v3",
            download_root=str(PROJECT_ROOT / "models" / "whisper"),
            local_files_only=True,
            device="cuda",
            compute_type="float16",
        )

    def __call__(self, audio: np.ndarray, prompt: str) -> str:
        segments, _ = self.model.transcribe(
            audio, language="it", initial_prompt=prompt or None, beam_size=5, vad_filter=False
        )
        said = [f"{s.text.strip()} (lp {s.avg_logprob:.2f})" for s in segments]
        return " | ".join(said) or "''"


def floors_by_margin(echo: float, barge_floor: float) -> dict[float, list[float]]:
    """The floor of each margin, margins with the same floor together."""
    floors: dict[float, list[float]] = {}
    for margin in pa.OVER_ECHO_DB:
        floors.setdefault(max(barge_floor, echo + margin), []).append(margin)
    return floors


def deaf_lines(
    found: list[DeafPart],
    echo: dict[str, float],
    barge_floor: float,
    whisper: Callable[[np.ndarray, str], str],
) -> list[str]:
    lines = ["", "## 0b. Le parti sorde del 16/11 sera", ""]
    lines += [
        "Eco della risposta per uscita (non registrata stasera): la misurata più forte di M "
        "(T5) sulla stessa uscita: "
        + ", ".join(f"{short(o)} {v:.1f} dBFS" for o, v in echo.items())
        + f". Soglia = max({barge_floor:g}, eco + margine).",
        "",
    ]
    lines += pa.header(
        "File",
        "Uscita",
        "Finestra",
        "Esito",
        "deaf_speech_ms",
        "Livelli per frame (prima del guadagno)",
        "Tenuto (ms), per soglia: N=0/1/2",
        "Whisper sul WAV",
        "Whisper su tenuto + WAV",
    )
    for part in found:
        out_echo = echo.get(part.output, max(echo.values()))
        kept_cells, texts = [], {}
        for floor, margins in floors_by_margin(out_echo, barge_floor).items():
            stretches = [pa.recent_stretch(part.levels, floor, n) for n in pa.BRIDGES]
            names = "/".join(f"+{m:g}" for m in margins)
            kept_cells.append(
                f"{names} ({floor:.0f}): " + "/".join(str(len(s) * 80) for s in stretches)
            )
            for s in stretches:
                if s and (s.start, s.stop) not in texts:
                    kept = np.concatenate(part.frames[s.start : s.stop]).astype(np.float32) / 32768
                    texts[(s.start, s.stop)] = whisper(
                        np.concatenate((kept, part.main)), part.prompt
                    )
        heard = whisper(part.main, part.prompt)
        kept_text = (
            "; ".join(f"frame {a}-{b - 1}: {t}" for (a, b), t in texts.items()) or "niente tenuto"
        )
        lines.append(
            pa.row(
                part.stem,
                short(part.output),
                part.window,
                part.outcome,
                part.deaf_speech_ms if part.deaf_speech_ms is not None else "—",
                "[" + ", ".join(f"{v:.0f}" for v in part.levels) + "]",
                "; ".join(kept_cells),
                heard,
                kept_text,
            )
        )
    return lines


# -- 0d: two microphones ---------------------------------------------------------------------


@dataclass(frozen=True)
class Heard:
    voice: float  # the loudest 32 ms
    floor: float  # FLOOR_PERCENTILE of the 80 ms frames
    levels: list[float]

    @property
    def clean(self) -> float:
        return self.voice - self.floor


def heard(path: Path) -> Heard:
    levels = frame_levels(read_pcm(path))
    return Heard(max(levels), float(np.percentile(levels, FLOOR_PERCENTILE)), levels)


def switch_counts(
    pairs: Sequence[tuple[Heard, Heard]], clearer: float, cleaner: float
) -> tuple[int, int]:
    """(phrases that would leave the headset for the webcam, phrases that would leave the
    webcam for the headset): another microphone with voice and voice-less-floor this much over
    the one in use (T3's R2, per phrase). `pairs`: (headset, webcam)."""
    leave = sum(w.voice >= h.voice + clearer and w.clean >= h.clean + cleaner for h, w in pairs)
    back = sum(h.voice >= w.voice + clearer and h.clean >= w.clean + cleaner for h, w in pairs)
    return leave, back


def dead_while_voice(dead: Sequence[float], other: Sequence[float], voice_dbfs: float) -> bool:
    """T3's R1 in one phrase: `dead` under DEAD_DBFS for SWITCH_DEAD_S while `other` had
    VOICE_FRAMES frames over `voice_dbfs` in that time."""
    span = round(SWITCH_DEAD_S * pa.RATE / pa.BLOCK)
    for end in range(span, min(len(dead), len(other)) + 1):
        silent = all(level < DEAD_DBFS for level in dead[end - span : end])
        voices = sum(level >= voice_dbfs for level in other[end - span : end])
        if silent and voices >= VOICE_FRAMES:
            return True
    return False


def summary(name: str, pairs: Sequence[tuple[Heard, Heard]], pick: Callable[..., Heard]) -> str:
    mine = [pick(*pair) for pair in pairs]
    return (
        f"- {name}: voce {spread([h.voice for h in mine])}, fondo {spread([h.floor for h in mine])}"
        f", pulito {spread([h.clean for h in mine])}."
    )


def voice_rule(voices: Sequence[float]) -> float:
    """The brief's VOICE_DBFS: VOICE_PERCENTILE of the user's voice on the C270, less
    VOICE_BELOW_DB (Ruling 5 chose VOICE_DBFS instead)."""
    return float(np.percentile(voices, VOICE_PERCENTILE)) - VOICE_BELOW_DB


def voice_spans(levels: Sequence[float], voice_dbfs: float) -> tuple[int, int]:
    """(the SWITCH_DEAD_S spans of `levels`, one per frame, with VOICE_FRAMES frames at or over
    `voice_dbfs`: R1's «another microphone heard a voice»; the spans in all)."""
    span = round(SWITCH_DEAD_S * pa.RATE / pa.BLOCK)
    starts = range(len(levels) - span + 1)
    voiced = sum(sum(v >= voice_dbfs for v in levels[k : k + span]) >= VOICE_FRAMES for k in starts)
    return voiced, len(starts)


def dead_runs(levels: Sequence[float]) -> list[int]:
    """The runs of frames under DEAD_DBFS, in frames."""
    runs, run = [], 0
    for level in [*levels, 0.0]:
        if level < DEAD_DBFS:
            run += 1
        elif run:
            runs.append(run)
            run = 0
    return runs


def r1_voice(levels: Sequence[float], voice_dbfs: float) -> bool:
    """R1's «another microphone heard a voice»: VOICE_FRAMES frames at or over `voice_dbfs`
    inside one SWITCH_DEAD_S span (a phrase shorter than that is one span)."""
    span = min(round(SWITCH_DEAD_S * pa.RATE / pa.BLOCK), len(levels))
    starts = range(len(levels) - span + 1)
    return any(sum(v >= voice_dbfs for v in levels[k : k + span]) >= VOICE_FRAMES for k in starts)


def voice_lines(pairs: Sequence[tuple[Heard, Heard]]) -> list[str]:
    """VOICE_DBFS (Ruling 5) against the user on the C270 and M's TV on the headset (IMPORTANT 2)."""
    webcam = [r1_voice(w.levels, VOICE_DBFS) for _, w in pairs]
    tv = frame_levels(read_pcm(PROVA_M / "tv.wav"))
    voiced, spans = voice_spans(tv, VOICE_DBFS)
    runs = dead_runs(tv)
    span = round(SWITCH_DEAD_S * pa.RATE / pa.BLOCK)
    frame_ms = pa.BLOCK * 1000 // pa.RATE
    return [
        f"- Con VOICE_DBFS = {VOICE_DBFS:g} (Ruling 5): frasi di the user con almeno {VOICE_FRAMES} "
        f"frame ≥ {VOICE_DBFS:g} dentro {SWITCH_DEAD_S:g} s sulla C270 (farebbero scattare R1 se "
        "le cuffie fossero mute): "
        f"**{sum(webcam)}/{len(webcam)}**.",
        f"- TV di M (microfono delle cuffie, {len(tv) * frame_ms / 1000:.0f} s, senza guadagno): "
        f"finestre di {SWITCH_DEAD_S:g} s (una per frame) con almeno {VOICE_FRAMES} frame ≥ "
        f"{VOICE_DBFS:g}: **{voiced}/{spans}**; frame ≥ {VOICE_DBFS:g}: "
        f"{sum(v >= VOICE_DBFS for v in tv)}/{len(tv)}; corse di «muto» sotto {DEAD_DBFS:g}: "
        f"{len(runs)}, la più lunga {max(runs, default=0) * frame_ms} ms, da {SWITCH_DEAD_S:g} s "
        f"in su {sum(r >= span for r in runs)}.",
        "- La TV sentita dalla C270 non è misurata (nessuna registrazione): rischio aperto.",
    ]


def microphone_lines() -> list[str]:
    phrases = sorted(p.name for p in (TESTSET / HEADSET).glob("*.wav"))
    pairs = [(heard(TESTSET / HEADSET / n), heard(TESTSET / WEBCAM / n)) for n in phrases]
    voice_dbfs = voice_rule([w.voice for _, w in pairs])
    lines = ["", "## 0d. Due microfoni insieme (`data/stt_testset_v2`, senza guadagno)", ""]
    lines += pa.header(
        "Frase",
        "Cuffie: voce",
        "fondo",
        "voce − fondo",
        "C270: voce",
        "fondo",
        "voce − fondo",
        "Δ voce (cuffie − C270)",
        "Δ pulito",
    )
    for name, (h, w) in zip(phrases, pairs, strict=True):
        lines.append(
            pa.row(
                name.removesuffix(".wav"),
                f"{h.voice:.1f}",
                f"{h.floor:.1f}",
                f"{h.clean:.1f}",
                f"{w.voice:.1f}",
                f"{w.floor:.1f}",
                f"{w.clean:.1f}",
                f"{h.voice - w.voice:+.1f}",
                f"{h.clean - w.clean:+.1f}",
            )
        )
    lines += [
        "",
        summary("Cuffie", pairs, lambda h, w: h),
        summary("C270", pairs, lambda h, w: w),
        f"- Δ voce {spread([h.voice - w.voice for h, w in pairs])}; "
        f"Δ pulito {spread([h.clean - w.clean for h, w in pairs])}.",
        f"- La regola del brief, p{VOICE_PERCENTILE} della voce sulla C270 − "
        f"{VOICE_BELOW_DB:g} dB, dava {voice_dbfs:.1f} dBFS; il Ruling 5 sceglie "
        f"**VOICE_DBFS = {VOICE_DBFS:g}**.",
        *voice_lines(pairs),
    ]
    lines += ["", "R2 («sente meglio») è stato tolto da the user; i margini restano come prova:"]
    lines += margin_lines(pairs)
    dead = [
        (n, a, b)
        for n, (h, w) in zip(phrases, pairs, strict=True)
        for a, b in (
            ("cuffie", dead_while_voice(h.levels, w.levels, VOICE_DBFS)),
            ("C270", dead_while_voice(w.levels, h.levels, VOICE_DBFS)),
        )
        if b
    ]
    lowest = min(min(h.levels + w.levels) for h, w in pairs)
    lines.append(
        f"- Morto mentre l'altro sente voce (sotto {DEAD_DBFS:g} dBFS per {SWITCH_DEAD_S:g} s, "
        f"l'altro {VOICE_FRAMES} frame sopra VOICE_DBFS): "
        + (", ".join(f"frase {n} {mic}" for n, mic, _ in dead) if dead else "nessuna frase")
        + f" (frame più basso di tutte: {lowest:.1f} dBFS)."
    )
    return lines


def margin_lines(pairs: Sequence[tuple[Heard, Heard]]) -> list[str]:
    """The (CLEARER_DB, CLEANER_DB) pairs where no phrase leaves the headset and most leave the
    webcam for it."""
    need = len(pairs) // 2 + 1
    ok = [(c, k) for c in MARGIN_GRID for k in MARGIN_GRID if valid(pairs, c, k, need)]
    lines = [
        "",
        f"Coppie (CLEARER_DB, CLEANER_DB) da 0 a {MARGIN_GRID[-1]} dB: nessuna frase lascia le "
        f"cuffie e almeno {need}/{len(pairs)} le scelgono partendo dalla C270:",
        "",
    ]
    if not ok:
        return [*lines, "nessuna."]
    lines += pa.header("CLEARER_DB", "CLEANER_DB da", "a", "Frasi che scelgono le cuffie")
    for clearer in sorted({c for c, _ in ok}):
        cleaners = [k for c, k in ok if c == clearer]
        low, high = min(cleaners), max(cleaners)
        back = f"{switch_counts(pairs, clearer, low)[1]} / {switch_counts(pairs, clearer, high)[1]}"
        lines.append(pa.row(clearer, low, high, back))
    leave = [(w.voice - h.voice, w.clean - h.clean) for h, w in pairs]
    lines += [
        "",
        "Frasi che scelgono le cuffie: con CLEANER_DB al minimo / al massimo della riga. La C270 "
        f"sopra le cuffie, al massimo: voce {max(v for v, _ in leave):+.1f} dB, pulito "
        f"{max(c for _, c in leave):+.1f} dB (non per forza nella stessa frase).",
    ]
    return lines


def valid(pairs: Sequence[tuple[Heard, Heard]], clearer: float, cleaner: float, need: int) -> bool:
    leave, back = switch_counts(pairs, clearer, cleaner)
    return leave == 0 and back >= need


# -- 0e: how often ----------------------------------------------------------------------------


@dataclass
class Episode:
    """A question asked by voice: what the barge-in listener judged while its reply played
    (until the reply's metrics line, the handover) and after it, before the next transcription."""

    at: datetime
    level: int
    during: list[str]  # the barge-in lines while the reply played
    after: list[str]  # the barge-in lines after the handover


BARGE_LINES = (
    "Abbasso la risposta",
    "La mia voce nel microfono",
    "Sentito mentre parlo",
    "Voce troppo debole mentre parlo",
    "Risposta di nuovo a volume pieno",
)


def episodes(rows: list[tuple[datetime, str]]) -> list[Episode]:
    found = []
    for i, (at, msg) in enumerate(rows):
        asked = QUESTION.search(msg)
        if not asked:
            continue
        episode, handed = Episode(at, int(asked.group(1)), [], []), False
        for _, later in rows[i + 1 :]:
            if later.startswith("Latenza udibile"):
                handed = True
            elif later.startswith("Trascritto") or QUESTION.search(later):
                break
            elif later.startswith(BARGE_LINES):
                (episode.after if handed else episode.during).append(later)
        found.append(episode)
    return found


def answers_in(lines: Sequence[str], level: int) -> list[str]:
    """The phrases among `lines` that are an answer to the question (yes or no), once each."""
    said = dict.fromkeys(m.group(2) for m in map(SAID.match, lines) if m)
    wanted = LEVEL_EXPLICIT if level >= 3 else LEVEL_CONFIRM
    return [t for t in said if parse_answer(t, wanted) in (Answer.YES, Answer.NO)]


def frequency_lines(rows: list[tuple[datetime, str]], metrics: list[dict[str, Any]]) -> list[str]:
    found = episodes(rows)
    during = [(e, t) for e in found for t in answers_in(e.during, e.level)]
    after = [(e, t) for e in found for t in answers_in(e.after, e.level)]
    going = [
        e
        for e in found
        if any(m.startswith("Abbasso") for m in e.during)
        and not any(
            SAID.match(m) or m.startswith(("Voce troppo", "Risposta di nuovo"))
            for m in e.during[-1:]
        )
    ]
    windows = [m for m in metrics if m.get("wake_word") == "follow_up" and "deaf_speech_ms" in m]
    deaf = [m for m in windows if m["deaf_speech_ms"] >= 100]
    weak = sum(m.startswith("Voce troppo") for e in found for m in e.during)
    lines = ["", f"## 0e. Frequenza (log e metriche dal {SINCE:%d/%m})", ""]
    lines += [
        f"- Domande a voce («Conferma richiesta»): {len(found)}; con righe del barge-in mentre "
        f"la risposta suonava: {sum(bool(e.during) for e in found)}.",
        "- Risposte (sì/no) sopra la risposta con la domanda, giudicate prima della consegna: "
        + listed([f"{e.at:%d/%m %H:%M:%S} «{t}»" for e, t in during]),
        "- Giudicate dopo la consegna (ancora in corso quando la domanda è stata consegnata): "
        + listed([f"{e.at:%d/%m %H:%M:%S} «{t}»" for e, t in after]),
        "- Domande con una voce abbassata e non ancora giudicata alla consegna (l'ultima riga "
        "del barge-in è «Abbasso»): " + listed([f"{e.at:%d/%m %H:%M:%S}" for e in going]),
        f"- Righe «Voce troppo debole mentre parlo» durante una risposta con domanda: {weak} "
        "(senza testo: livello sotto `barge_in_min_dbfs`).",
        f"- Finestre della risposta (`follow_up` con `deaf_speech_ms`): {len(windows)}; con "
        "`deaf_speech_ms` ≥ 100: " + listed([deaf_window(m) for m in deaf]),
        "",
        "Dal log non si sa se la frase è stata detta sopra la frase della domanda o sopra quella "
        "prima: le risposte «giudicate prima della consegna» sono un massimo.",
    ]
    return lines


def listed(items: Sequence[str]) -> str:
    return f"{len(items)}" + (": " + "; ".join(items) if items else "") + "."


def deaf_window(row: dict[str, Any]) -> str:
    at = datetime.fromtimestamp(row["ts"])
    said = f"{row.get('outcome')} «{row.get('text', '')}»"
    return f"{at:%d/%m %H:%M:%S} {row['deaf_speech_ms']} ms, {said}"


# -- main -------------------------------------------------------------------------------------


def not_heard(audio: np.ndarray, prompt: str) -> str:
    return "— (senza Whisper)"


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--senza-whisper", action="store_true", help="0b senza trascrizioni")
    args = parser.parse_args(argv)
    settings = load_settings()
    models = settings.resolve(settings.models_dir) / "vad" / "silero_vad.onnx"
    from claudio.audio.vad import SileroVad

    ears = pa.build_ears(settings, *(SileroVad(models, pa.RATE) for _ in range(3)))
    barge_floor = settings.conversation.barge_in_min_dbfs
    rows = log_rows(SINCE - timedelta(days=12))  # the barge_ignored phrases go back to 05/11
    metrics = metrics_rows(SINCE)
    print("0c: eco della risposta in M...")
    echoes = question_echoes(settings, ears)
    loudest: dict[str, float] = {}
    for e in echoes:
        if e.measured is not None:
            loudest[e.output] = max(loudest.get(e.output, -120.0), e.measured)
    print("0b: parti sorde di stasera...")
    whisper = not_heard if args.senza_whisper else Whisper()
    lines = ["# D2, Task 0: misure", ""]
    lines += deaf_lines(deaf_parts(rows, metrics), loudest, barge_floor, whisper)
    lines += echo_lines(echoes) + cache_lines(settings) + beep_lines(settings)
    lines += rejected_lines(rejected_phrases(rows))
    print("0d, 0e...")
    lines += microphone_lines() + frequency_lines([r for r in rows if r[0] >= SINCE], metrics)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Risultati in {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

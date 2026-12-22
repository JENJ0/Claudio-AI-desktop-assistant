"""How often Whisper writes «Claudio» where nobody said it, and whether it writes it where
the user did, in the middle or at the end of a phrase.

    uv run python tools/echo_lab/name_anywhere.py <samples folder>

The wake word models only hear the name at the start (0 of 20 elsewhere, 21/12/2026), so at rest
every phrase the speech detector closes would go to Whisper and the name be looked for in the
text. Three kinds of recordings, each heard as Claudio hears at rest: the tapes of the final
tests (the user reads a list, then minutes of video), the PC's sounds alone, and 20 phrases with the
name inside. Twice: with today's prompt, which holds the name, and without those sentences.
Tapes and sounds also go without the canceller: more of the video gets through, the nearest
thing here to other people talking. Numbers and invented names (with their text, to be checked)
go to `misura/nome-ovunque.json` next to the 20 phrases, outside Git."""

import argparse
import json
import re
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

if __package__ in (None, ""):  # started as a file: put tools/ on the path before echo_lab
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import echo_lab  # noqa: F401  (its __init__ puts scripts/ on the path, for stt_bench)

import stt_bench
from claudio.audio.echo_cancel import EchoCanceller
from claudio.config import Settings, load_settings
from claudio.router.normalizer import after_wake_word, heard_wake_word
from echo_lab import engines
from echo_lab.count import HeardPhrase, Phrase
from echo_lab.measure import (
    Closed,
    Instruments,
    build_instruments,
    closed_phrases,
    echo_only_delay_ms,
    linear,
    to_int16,
    written,
)
from echo_lab.mix import load_sitting
from echo_lab.sitting import RATE, ensure_claudio_closed, own_and_parent_pids, running_processes
from echo_lab.tape_score import cancel_tape, load_list, load_tape, reference_given, similar

LISTS = Path(__file__).parent
TAPES = {  # each with the list read on it
    "2026-12-20_20-10-03": "prova_finale.tsv",
    "2026-12-21_10-55-42": "prova_finale.tsv",
    "2026-12-21_11-14-45": "prova_cuffia.tsv",
}
SOUNDS = "2026-12-20_15-49-55"  # replies, beeps, music and videos: nobody speaks
SOUNDS_GAIN_DB = 2.9  # the webcam's in RAW, from that sitting's own measurement
INSIDE = "2026-12-21_22-22-48"  # phrases 1-20 have the name, 21 is a video in the headset
LIVE, UNCANCELLED = "dal vivo", "senza cancellazione"
# Written before the measurement (the user, 21/12/2026).
MAX_FALSE_PER_HOUR, MIN_TRUE_OF_20, MAX_MEDIAN_MS = 1.0, 18, 300.0

Said = Callable[[int, int], bool]  # somebody said the name between these samples


@dataclass(frozen=True)
class NameCount:
    true_names: int
    false_names: int
    phrases: int  # all of them: each one is work for the graphics card


@dataclass(frozen=True)
class Recording:
    name: str
    how: str  # LIVE or UNCANCELLED
    hours: float
    closed: list[Closed]
    said: Callable[[Sequence[HeardPhrase]], Said]


def count_names(phrases: Sequence[HeardPhrase], said: Said) -> NameCount:
    named = [p for p in phrases if heard_wake_word(p.text)]
    true = sum(said(p.start, p.end) for p in named)
    return NameCount(true, len(named) - true, len(phrases))


def read_aloud(heard: Sequence[HeardPhrase], lines: Sequence[Phrase]) -> Said:
    """On a tape the name was said where what follows it looks like what follows it in a line, in
    any order: he read some twice, and some right after a reply. The others (the name alone, a
    line misheard) count as invented and are printed, to be checked by hand."""
    after = [after_wake_word(line.text) for line in lines if heard_wake_word(line.text)]
    spans = {
        (p.start, p.end)
        for p in heard
        if (rest := after_wake_word(p.text)) and any(similar(line, rest) for line in after)
    }
    return lambda start, end: (start, end) in spans


def without_name(prompt: str) -> str:
    sentences = re.split(r"(?<=[.?!])\s+", prompt)
    return " ".join(s for s in sentences if not heard_wake_word(s))


def _recordings(
    name: str,
    cleaned: np.ndarray,
    mic: np.ndarray,
    gain_db: float,
    said: Callable[[Sequence[HeardPhrase]], Said],
    ins: Instruments,
) -> list[Recording]:
    return [
        Recording(
            name,
            how,
            len(signal) / RATE / 3600,
            closed_phrases(signal, linear(gain_db), gain_db, ins),
            said,
        )
        for how, signal in ((LIVE, cleaned), (UNCANCELLED, mic))
    ]


def tape(
    folder: Path, lines: Sequence[Phrase], ins: Instruments, settings: Settings
) -> list[Recording]:
    recorded, size = load_tape(folder), settings.audio.block_size
    delay = recorded.meta.get("reference_delay_ms", settings.echo.reference_delay_ms)
    cleaned = cancel_tape(
        recorded.mic,
        reference_given(recorded),
        size,
        lambda reference: EchoCanceller(reference, RATE, size, delay),
    )
    said = partial(read_aloud, lines=lines)
    return _recordings(folder.name, cleaned, recorded.mic, recorded.gain_db, said, ins)


def sounds(folder: Path, ins: Instruments) -> list[Recording]:
    """Only Claudio's own voice says the name here ("di' Claudio, accenditi")."""
    sitting = load_sitting(folder)
    mic, loopback = to_int16(sitting.tracks["raw"]), to_int16(sitting.tracks["loopback"])
    delay = echo_only_delay_ms(sitting, "loopback", "raw", None)
    cleaned, _ = engines.run(engines.make("aec3_loopback", delay), mic, loopback)
    named = [
        (round(i.start_s * RATE), round(i.start_s * RATE) + len(i.samples))
        for i in sitting.items
        if i.text and heard_wake_word(i.text)
    ]

    def said(start: int, end: int) -> bool:
        return any(start < last and end > first for first, last in named)

    return _recordings(folder.name, cleaned, mic, SOUNDS_GAIN_DB, lambda _: said, ins)


def clips(folder: Path, ins: Instruments, settings: Settings) -> list[list[Closed]]:
    """The 21 readings with the headset, each one's phrases: no echo there, so the canceller is
    given silence, as live."""
    size, delay = settings.audio.block_size, settings.echo.reference_delay_ms
    files = sorted((folder / "frasi" / "default").glob("*.wav"))
    audio = [sf.read(f, dtype="int16")[0] for f in files]
    gain_db = stt_bench.microphone_gain_db(audio[:20])
    found = []
    for clip in audio:
        cleaned = cancel_tape(
            clip,
            np.zeros_like(clip),
            size,
            lambda reference: EchoCanceller(reference, RATE, size, delay),
        )
        found.append(closed_phrases(cleaned, linear(gain_db), gain_db, ins, flush=True))
    return found


def measure(
    prompt: str,
    recordings: Sequence[Recording],
    inside: Sequence[Sequence[Closed]],
    ins: Instruments,
) -> dict[str, Any]:
    """One prompt: how many names in each recording, the invented ones, and Whisper's time."""
    ms: list[float] = []

    def write(closed: Sequence[Closed]) -> list[HeardPhrase]:
        heard = []
        for phrase in closed:
            began = time.perf_counter()
            heard.append(written(phrase, ins))
            ms.append((time.perf_counter() - began) * 1000)
        return heard

    rows: list[dict[str, Any]] = []
    names: list[dict[str, Any]] = []
    for recording in recordings:
        heard = write(recording.closed)
        said = recording.said(heard)
        row = {"registrazione": recording.name, "come": recording.how, "ore": recording.hours}
        rows.append(row | asdict(count_names(heard, said)))
        names += [
            {"registrazione": recording.name, "come": recording.how}
            | {"secondi": round(p.start / RATE, 1), "testo": p.text}
            | {"detto": said(p.start, p.end)}
            for p in heard
            if heard_wake_word(p.text)
        ]
    texts = [" ".join(p.text for p in write(closed)) for closed in inside]
    live = [r for r in rows if r["come"] == LIVE]
    return {
        "suggerimento": prompt,
        "righe": rows,
        "nomi": names,
        "inventati_all_ora": sum(r["false_names"] for r in live) / sum(r["ore"] for r in live),
        "trovati_su_20": sum(heard_wake_word(t) for t in texts[:20]),
        "persi": [i for i, t in enumerate(texts[:20], 1) if not heard_wake_word(t)],
        "inventati_nel_silenzio": sum(heard_wake_word(t) for t in texts[20:]),
        "ms_mediana": statistics.median(ms),
        "ms_p95": stt_bench.p95(ms),
    }


def _where(name: dict[str, Any]) -> str:
    return f"{name['registrazione']} {name['come']} a {name['secondi']} s"


def show_differences(today: dict[str, Any], without: dict[str, Any]) -> None:
    """The names only one prompt writes: one said for real is nearly always in both."""
    for label, one, other in (("solo oggi", today, without), ("solo senza", without, today)):
        there = {_where(name) for name in other["nomi"]}
        print(f"\nNomi scritti {label}:")
        for name in one["nomi"]:
            if _where(name) not in there:
                print(f"    {_where(name)}: {name['testo']}")


def show(result: dict[str, Any]) -> None:
    print(f"\nSuggerimento: {result['suggerimento']}")
    for row in result["righe"]:
        print(
            f"  {row['registrazione']} {row['come']:20} {row['ore'] * 60:5.1f} min  "
            f"{row['phrases']:3} frasi  nomi veri {row['true_names']:2}  "
            f"inventati {row['false_names']}"
        )
    for name in result["nomi"]:
        if not name["detto"]:
            print(f"    ? {_where(name)}: {name['testo']}")
    checks = (
        ("inventati all'ora (dal vivo)", result["inventati_all_ora"], "<=", MAX_FALSE_PER_HOUR),
        ("trovati su 20", result["trovati_su_20"], ">=", MIN_TRUE_OF_20),
        ("ms per frase, mediana", result["ms_mediana"], "<=", MAX_MEDIAN_MS),
    )
    for label, value, sign, limit in checks:
        passes = value <= limit if sign == "<=" else value >= limit
        print(
            f"  {label}: {value:.1f} (serve {sign} {limit:g}) {'passa' if passes else 'NON passa'}"
        )
    print(f"  persi: {result['persi']}; p95 {result['ms_p95']:.0f} ms")


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description="Il nome cercato con Whisper in ogni frase.")
    cli.add_argument("samples", type=Path, help="la cartella samples con nastro/ ed echo/")
    folder: Path = cli.parse_args(argv).samples
    ensure_claudio_closed(running_processes(), own_and_parent_pids())
    settings = load_settings()
    ins = build_instruments(settings)
    recordings = [
        r
        for name, lines in TAPES.items()
        for r in tape(folder / "nastro" / name, load_list(LISTS / lines), ins, settings)
    ]
    recordings += sounds(folder / "echo" / SOUNDS, ins)
    inside = clips(folder / "echo" / INSIDE, ins, settings)
    results = []
    today = settings.stt.initial_prompt
    for prompt in (today, without_name(today)):
        settings.stt.initial_prompt = prompt  # the engine of build_instruments reads it each time
        results.append(measure(prompt, recordings, inside, ins))
        show(results[-1])
    show_differences(*results)
    target = folder / "echo" / INSIDE / "misura" / "nome-ovunque.json"
    target.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nScritto in {target}")


if __name__ == "__main__":
    main()

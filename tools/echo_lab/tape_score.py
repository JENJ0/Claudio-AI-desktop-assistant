"""The final test's tape, scored offline without the canceller and with AEC3.

    uv run python tools/echo_lab/tape_score.py samples/nastro/<folder> --lista <list.tsv>

The tape (`claudio --nastro`) holds the microphone before the canceller and the PC's audio.
the user read the phrases of the list while Claudio spoke, then there were minutes of video or music.
The tape goes through the speech detector and Whisper twice (as is, and through AEC3 fed with the
recorded reference), the list is matched to what was heard, and `risultati-nastro.md` and
`risultati-nastro.json` land next to the tape with the numbers and the verdict of each threshold.
The report never carries the phrases' texts: only numbers and the ids of the wrong phrases.
"""

import argparse
import json
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import soundfile as sf
from scipy.stats import binomtest

if __package__ in (None, ""):  # started as a file: put tools/ on the path before echo_lab
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import echo_lab  # noqa: F401  (its __init__ puts scripts/ on the path, for stt_bench)

import stt_bench
from claudio.audio.devices import has_name
from claudio.audio.echo_cancel import EchoCanceller
from claudio.config import Settings, load_settings
from claudio.router.matcher import CommandMatcher
from claudio.safety.confirmation import Answer
from echo_lab.count import HeardPhrase, Phrase, score
from echo_lab.measure import Instruments, build_instruments, linear, scan_session
from echo_lab.mix import Condition

TAPE_WAV = "nastro.wav"
TAPE_JSON = "nastro.json"
REPORT_NAME = "risultati-nastro"
ENGINES = ("none", "aec3_loopback")
MIN_SIMILARITY = 0.5  # expected text against heard text, to take a heard phrase for a list one
OVER_CLAUDIO_FACTOR = 2 / 3  # with AEC3 at most two thirds of the wrong words without it
ALONE_MARGIN = 0.01  # WER with the normal wake may rise by 1 point...
SIGN_TEST_P = 0.05  # ...unless the sign test says it is not Whisper's noise
MIN_PHRASES = 10  # fewer phrases than this in a group: the verdict is not judgeable
MIN_PC_SECONDS = 60.0  # less tape than this after the list: "from the PC" is not judgeable
GAIN_WARN_DB = 1.0  # the gain moved by more than this during the tape: warn
ANSWERS = {"yes": Answer.YES, "no": Answer.NO, "unclear": Answer.UNCLEAR}

Labelled = list[tuple[Phrase, HeardPhrase | None, Condition]]


class _Canceller(Protocol):
    def process(self, block: np.ndarray) -> np.ndarray: ...


CancellerFactory = Callable[[Callable[[int], np.ndarray | None]], _Canceller]


@dataclass(frozen=True)
class Tape:
    mic: np.ndarray  # channel 0, int16
    reference: np.ndarray  # channel 1, int16
    sample_rate: int
    gain_db: float
    speaking: list[tuple[int, int]]
    meta: dict[str, Any] = field(default_factory=dict)  # nastro.json as it is


@dataclass
class TapeNumbers:
    commands_right: int
    commands: int
    false_commands: int
    yes_right: int
    yes_total: int
    false_yes: list[str]
    wer_alone: float
    alone_total: int
    wrong_alone: list[str]
    wer_over_claudio: float
    over_claudio_total: int
    wrong_over_claudio: list[str]
    pc_phrases: int
    alone_wers: dict[str, float] = field(default_factory=dict)  # per phrase, for the sign test
    heard_texts: dict[str, str] = field(default_factory=dict)  # never written to the report


# --- reading the tape and the list ----------------------------------------------------------


def longest(first: Any, changes: Sequence[Sequence[Any]], total: int) -> Any:
    """The value that held for the most samples: `first` from sample 0, then each
    `[sample, value]` of `changes` until the next one or `total`."""
    starts = [(0, first), *((int(at), value) for at, value in changes)]
    spans: dict[Any, int] = {}
    for (start, value), (end, _) in zip(starts, [*starts[1:], (total, None)], strict=True):
        spans[value] = spans.get(value, 0) + max(end - start, 0)
    return max(spans, key=lambda value: spans[value])


def load_tape(folder: Path) -> Tape:
    wav, meta_file = folder / TAPE_WAV, folder / TAPE_JSON
    if not wav.is_file() or not meta_file.is_file():
        raise SystemExit(f"{folder}: non è un nastro (mancano {TAPE_WAV} o {TAPE_JSON}).")
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    if meta.get("gain_db") is None:
        raise SystemExit(
            f"{meta_file}: il guadagno del microfono non è stato letto (gain_db nullo): "
            "senza non so come l'ha sentito Claudio. Rifai la registrazione."
        )
    audio, rate = sf.read(wav, dtype="int16", always_2d=True)
    if audio.shape[1] != 2 or rate != meta.get("sample_rate"):
        raise SystemExit(f"{wav}: attesi 2 canali a {meta.get('sample_rate')} Hz.")
    return Tape(
        audio[:, 0].copy(),
        audio[:, 1].copy(),
        int(rate),
        # The gain that held longest: the first block may be on Windows' muted headset.
        float(longest(float(meta["gain_db"]), meta.get("gain_changes", []), len(audio))),
        [(int(a), int(b)) for a, b in meta["speaking"]],
        meta,
    )


def load_list(path: Path) -> list[Phrase]:
    """TSV `text<TAB>expected answer` (`yes`, `no`, `unclear` or empty); ids are f1, f2, ..."""
    phrases: list[Phrase] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        text, _, answer = line.partition("\t")
        answer = answer.strip().lower()
        if answer and answer not in ANSWERS:
            raise SystemExit(f"{path}, riga {number}: risposta attesa «{answer}» sconosciuta.")
        phrases.append(Phrase(f"f{len(phrases) + 1}", text.strip(), ANSWERS.get(answer)))
    if not phrases:
        raise SystemExit(f"{path}: la lista è vuota.")
    return phrases


# --- matching the list to what was heard ----------------------------------------------------


def _plain(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def _similar(expected: str, heard: str) -> bool:
    return SequenceMatcher(None, _plain(expected), _plain(heard)).ratio() >= MIN_SIMILARITY


def _match_in_order(heard: Sequence[HeardPhrase], expected: Sequence[Phrase]) -> list[int | None]:
    """For each list phrase the index of the first heard phrase (with a text) after the previous
    match that looks like it; None when there is none."""
    cursor = 0
    found: list[int | None] = []
    for phrase in expected:
        index = next(
            (
                i
                for i in range(cursor, len(heard))
                if heard[i].text.strip() and _similar(phrase.text, heard[i].text)
            ),
            None,
        )
        found.append(index)
        if index is not None:
            cursor = index + 1
    return found


def _missed_position(
    heard: Sequence[HeardPhrase], matches: Sequence[int | None], position: int
) -> int:
    """Where a missed phrase was, to tell its condition: halfway between the end of the previous
    match and the start of the next one (the one that is there, if only one is)."""
    before = next((heard[m].end for m in reversed(matches[:position]) if m is not None), None)
    after = next((heard[m].start for m in matches[position + 1 :] if m is not None), None)
    if before is not None and after is not None:
        return (before + after) // 2
    return before if before is not None else (after or 0)


def _condition(start: int, speaking: Sequence[tuple[int, int]]) -> Condition:
    over = any(first <= start < last for first, last in speaking)
    return "claudio" if over else "alone"


def label_list(
    heard_by_engine: Mapping[str, Sequence[HeardPhrase]],
    expected: Sequence[Phrase],
    speaking: Sequence[tuple[int, int]],
) -> list[tuple[Phrase, Condition]]:
    """The condition of each list phrase, decided once for both engines: from where its match
    begins in the pass without cancellation, else in the AEC3 pass, else (missed in both) halfway
    between its neighbours in the pass without."""
    first, *others = ENGINES
    matches = {name: _match_in_order(heard_by_engine[name], expected) for name in ENGINES}
    conditions: list[tuple[Phrase, Condition]] = []
    for position, phrase in enumerate(expected):
        start = None
        for name in (first, *others):
            if matches[name][position] is not None:
                start = heard_by_engine[name][matches[name][position]].start  # type: ignore[index]
                break
        if start is None:
            start = _missed_position(heard_by_engine[first], matches[first], position)
        conditions.append((phrase, _condition(start, speaking)))
    return conditions


def label_phrases(
    heard: Sequence[HeardPhrase],
    expected: Sequence[Phrase],
    speaking: Sequence[tuple[int, int]],
    conditions: Sequence[Condition] | None = None,
) -> Labelled:
    """The list in order, each phrase with what was heard for it (None: missed, counts as empty
    text) and its condition: `claudio` if it began while Claudio spoke, else `alone`. With
    `conditions` (from `label_list`) those are used as they are."""
    matches = _match_in_order(heard, expected)
    labelled: Labelled = []
    for position, (phrase, match) in enumerate(zip(expected, matches, strict=True)):
        found = None if match is None else heard[match]
        if conditions is not None:
            condition = conditions[position]
        else:
            start = found.start if found else _missed_position(heard, matches, position)
            condition = _condition(start, speaking)
        labelled.append((phrase, found, condition))
    return labelled


def music_start(
    heard_by_engine: Mapping[str, Sequence[HeardPhrase]],
    expected: Sequence[Phrase],
    music_from_s: float | None,
    sample_rate: int = 16000,
) -> int:
    """Where the PC's phrases begin, one sample for both engines: the latest end of a matched
    list phrase in either pass, or `music_from_s` seconds from the tape's start when given."""
    if music_from_s is not None:
        return int(music_from_s * sample_rate)
    ends = [
        heard[m].end
        for heard in heard_by_engine.values()
        for m in _match_in_order(heard, expected)
        if m is not None
    ]
    return max(ends, default=0)


def phrases_from_the_pc(heard: Sequence[HeardPhrase], boundary: int) -> int:
    """The phrases with a text that begin after `boundary`: the minutes of video or music,
    where nobody speaks."""
    return sum(1 for h in heard if h.text.strip() and h.start > boundary)


# --- the numbers and the verdicts -----------------------------------------------------------


def score_tape(labelled: Labelled, pc_phrases: int, matcher: CommandMatcher) -> TapeNumbers:
    texts = {phrase.id: (found.text if found else "") for phrase, found, _ in labelled}
    base = score([phrase for phrase, _, _ in labelled], texts, matcher)
    questions = [(p, c) for p, _, c in labelled if p.expected_answer is None]

    def group(condition: Condition) -> tuple[float, list[str]]:
        rows = [p for p, c in questions if c == condition]
        wer = stt_bench.wer([p.text for p in rows], [texts[p.id] for p in rows])
        return wer, [p.id for p in rows if stt_bench.wer([p.text], [texts[p.id]]) > 0]

    wer_alone, wrong_alone = group("alone")
    wer_claudio, wrong_claudio = group("claudio")
    return TapeNumbers(
        base.commands_right,
        base.commands,
        base.false_commands,
        base.yes_right,
        base.yes_total,
        base.false_yes,
        wer_alone,
        sum(c == "alone" for _, c in questions),
        wrong_alone,
        wer_claudio,
        sum(c == "claudio" for _, c in questions),
        wrong_claudio,
        pc_phrases,
        {p.id: stt_bench.wer([p.text], [texts[p.id]]) for p, c in questions if c == "alone"},
        texts,
    )


def _sign_test(without: TapeNumbers, with_aec: TapeNumbers) -> tuple[int, int, float]:
    """Worse, better and the two-sided p of the sign test, phrase by phrase (ties dropped)."""
    pairs = [
        (without.alone_wers[i], w)
        for i, w in with_aec.alone_wers.items()
        if i in without.alone_wers
    ]
    worse = sum(after > before for before, after in pairs)
    better = sum(after < before for before, after in pairs)
    p = binomtest(worse, worse + better, 0.5).pvalue if worse + better else 1.0
    return worse, better, float(p)


def verdicts(
    without: TapeNumbers,
    with_aec: TapeNumbers,
    not_yes: int = 0,
    pc_seconds: float = 0.0,
) -> dict[str, dict[str, Any]]:
    """Each verdict has `passes` and `judgeable`: below the minimums nothing is judged (the
    empty comparisons would pass). `not_yes` counts the list's expected answers that are not a
    yes; `pc_seconds` the tape left after the list."""
    worse, better, p = _sign_test(without, with_aec)
    rise = with_aec.wer_alone - without.wer_alone
    alone_fails = rise > ALONE_MARGIN and p < SIGN_TEST_P and worse > better
    over = min(without.over_claudio_total, with_aec.over_claudio_total)
    alone = min(without.alone_total, with_aec.alone_total)
    return {
        "over_claudio": {
            "passes": with_aec.wer_over_claudio <= without.wer_over_claudio * OVER_CLAUDIO_FACTOR,
            "threshold": "parole sbagliate con AEC3 al massimo due terzi di quelle senza",
            "judgeable": over >= MIN_PHRASES,
            "why": f"{over} frasi sopra Claudio (ne servono {MIN_PHRASES})",
        },
        "alone": {
            "passes": not alone_fails,
            "threshold": "WER non oltre +1 punto, giudicato con il test del segno",
            "judgeable": alone >= MIN_PHRASES,
            "why": f"{alone} frasi da sola (ne servono {MIN_PHRASES})",
            "worse": worse,
            "better": better,
            "p": p,
        },
        "false_yes": {
            "passes": len(with_aec.false_yes) <= len(without.false_yes),
            "threshold": "i falsi sì non salgono",
            "judgeable": not_yes >= MIN_PHRASES,
            "why": f"{not_yes} risposte attese non «sì» (ne servono {MIN_PHRASES})",
        },
        "from_the_pc": {
            "passes": with_aec.pc_phrases == 0,
            "threshold": "0 frasi dal PC con AEC3",
            "judgeable": pc_seconds >= MIN_PC_SECONDS,
            "why": f"{pc_seconds:.0f} s di nastro dopo la lista (ne servono {MIN_PC_SECONDS:.0f})",
        },
    }


def header_warnings(tape: Tape) -> list[str]:
    """What makes the tape a poor copy of what Claudio heard, for the top of the report."""
    meta, warnings = tape.meta, []
    if not tape.speaking:
        warnings.append(
            "Il nastro non ha intervalli in cui Claudio parla: la condizione «sopra Claudio» "
            "è vuota (il collegamento allo stato di Claudio potrebbe essere rotto)."
        )
    if "cancel" not in meta:
        warnings.append(
            "Nastro vecchio, senza i campi sulle impostazioni, sul microfono e sui vuoti: "
            "non posso controllare che sia stato registrato come previsto."
        )
        return warnings
    if not meta["cancel"]:
        warnings.append("La cancellazione era spenta (cancel falso): Claudio sentiva il microfono.")
    raw = meta.get("raw_microphones", [])
    changes = meta.get("microphone_changes", [])
    microphone = str(longest(meta.get("microphone", ""), changes, len(tape.mic)))
    if changes:
        warnings.append(
            f"Il microfono è cambiato durante il nastro: conta «{microphone}», aperto più a lungo, "
            f"con il suo guadagno ({tape.gain_db:+.1f} dB)."
        )
    if not any(name and name.lower() in microphone.lower() for name in raw):
        warnings.append(
            f"Il microfono aperto («{microphone}») non è tra quelli in modo RAW "
            f"({', '.join(raw) or 'nessuno'}): Claudio non l'ha aperto come lo si assume."
        )
    drift = [abs(db - tape.gain_db) for _, db in meta.get("gain_changes", [])]
    if drift and max(drift) > GAIN_WARN_DB:
        warnings.append(
            f"Il guadagno è cambiato di {max(drift):.1f} dB durante il nastro: il punteggio usa "
            f"{tape.gain_db:+.1f} dB per tutto."
        )
    gaps = meta.get("gaps", [])
    if gaps:
        missing = sum(seconds for _, seconds in gaps)
        warnings.append(
            f"Ci sono {len(gaps)} vuoti nel tempo del WAV ({missing:.1f} s in tutto): "
            "la linea del tempo non coincide più con i log dopo il primo."
        )
    if meta.get("dropped", 0):
        warnings.append(f"{meta['dropped']} blocchi persi (coda piena).")
    return warnings


def _numbers_dict(numbers: TapeNumbers) -> dict[str, Any]:
    return {
        key: value
        for key, value in numbers.__dict__.items()
        if key not in ("heard_texts", "alone_wers")
    }


def render_markdown(report: dict[str, Any]) -> str:
    names = list(report["numbers"])
    lines = ["# Eco dell'audio del PC: il nastro della prova finale", ""]
    for warning in report.get("warnings", []):
        lines.append(f"> **Attenzione:** {warning}")
    if report.get("warnings"):
        lines.append("")
    lines.append(
        f"Guadagno del microfono (lo stesso per ogni colonna): {report['gain_db']:+.1f} dB."
    )
    lines += ["", "| numero | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]

    def row(label: str, cell: Callable[[dict[str, Any]], str]) -> None:
        lines.append(f"| {label} | " + " | ".join(cell(report["numbers"][n]) for n in names) + " |")

    row("comandi giusti", lambda n: f"{n['commands_right']}/{n['commands']}")
    row("comandi falsi", lambda n: str(n["false_commands"]))
    row("falsi sì (id)", lambda n: f"{len(n['false_yes'])} ({', '.join(n['false_yes']) or '—'})")
    row("sì giusti", lambda n: f"{n['yes_right']}/{n['yes_total']}")
    row("WER da sola", lambda n: f"{n['wer_alone'] * 100:.1f}% su {n['alone_total']}")
    row(
        "WER sopra Claudio",
        lambda n: f"{n['wer_over_claudio'] * 100:.1f}% su {n['over_claudio_total']}",
    )
    row("frasi sbagliate da sola (id)", lambda n: ", ".join(n["wrong_alone"]) or "—")
    row("frasi sbagliate sopra Claudio (id)", lambda n: ", ".join(n["wrong_over_claudio"]) or "—")
    row("frasi dal PC", lambda n: str(n["pc_phrases"]))
    lines += ["", "## Verdetto delle soglie (AEC3 contro nessuna cancellazione)", ""]
    labels = {
        "over_claudio": "Sopra Claudio",
        "alone": "Con la sveglia normale",
        "false_yes": "Falsi sì",
        "from_the_pc": "Frasi dal PC",
    }
    for key, label in labels.items():
        verdict = report["verdicts"][key]
        if not verdict["judgeable"]:
            lines.append(f"- **{label}**: non giudicabile ({verdict['why']})")
            continue
        outcome = "passa" if verdict["passes"] else "NON passa"
        lines.append(f"- **{label}**: {outcome} ({verdict['threshold']})")
    sign = report["verdicts"]["alone"]
    lines.append(
        f"- Test del segno su «da sola»: {sign['worse']} frasi peggio, {sign['better']} meglio, "
        f"p = {sign['p']:.3f}."
    )
    return "\n".join(lines) + "\n"


def write_report(
    folder: Path,
    results: dict[str, TapeNumbers],
    gain_db: float = 0.0,
    not_yes: int = 0,
    pc_seconds: float = 0.0,
    warnings: Sequence[str] = (),
) -> dict[str, Any]:
    """`risultati-nastro.md` and `.json` in `folder`; `results` has `none` and `aec3_loopback`."""
    report = {
        "gain_db": gain_db,
        "warnings": list(warnings),
        "numbers": {name: _numbers_dict(n) for name, n in results.items()},
        "verdicts": verdicts(results["none"], results["aec3_loopback"], not_yes, pc_seconds),
    }
    (folder / f"{REPORT_NAME}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (folder / f"{REPORT_NAME}.md").write_text(render_markdown(report), encoding="utf-8")
    return report


# --- running the tape -----------------------------------------------------------------------


def reference_given(tape: Tape) -> np.ndarray:
    """What AEC3 heard live: silence on an output of `no_echo_outputs`, else channel 1."""
    resting = has_name(tape.meta.get("output", ""), tape.meta.get("no_echo_outputs", []))
    return np.zeros_like(tape.reference) if resting else tape.reference


def cancel_tape(
    mic: np.ndarray, reference: np.ndarray, block_size: int, factory: CancellerFactory
) -> np.ndarray:
    """The microphone through a canceller block by block, the reference being the block of
    channel 1 that goes with the block in progress. A tail shorter than a block is dropped."""
    position = 0

    def current_reference(size: int) -> np.ndarray:
        return reference[position : position + size]

    canceller = factory(current_reference)
    blocks = []
    for position in range(0, len(mic) - block_size + 1, block_size):
        blocks.append(canceller.process(mic[position : position + block_size]))
    return np.concatenate(blocks) if blocks else mic[:0]


def _make_factory(
    settings: Settings, sample_rate: int, delay_ms: int | None = None
) -> CancellerFactory:
    """`delay_ms` is the tape's reference delay; None: the settings' one."""
    delay = settings.echo.reference_delay_ms if delay_ms is None else delay_ms

    def factory(reference: Callable[[int], np.ndarray | None]) -> _Canceller:
        return EchoCanceller(reference, sample_rate, settings.audio.block_size, delay)

    return factory


def run_tape(
    tape: Tape,
    phrases: Sequence[Phrase],
    ins: Instruments,
    settings: Settings,
    music_from_s: float | None = None,
) -> tuple[dict[str, TapeNumbers], int]:
    """The numbers of both engines and the sample where the PC's phrases begin."""
    size = settings.audio.block_size
    whole = len(tape.mic) // size * size
    delay = tape.meta.get("reference_delay_ms")  # what Claudio ran with, not today's settings
    signals = {
        "none": tape.mic[:whole],
        "aec3_loopback": cancel_tape(
            tape.mic, reference_given(tape), size, _make_factory(settings, tape.sample_rate, delay)
        ),
    }
    heard_by_engine = {}
    for name, signal in signals.items():
        print(f"Ascolto il nastro: {name}…")
        heard_by_engine[name] = scan_session(signal, linear(tape.gain_db), tape.gain_db, ins)
    conditions = [c for _, c in label_list(heard_by_engine, phrases, tape.speaking)]
    boundary = music_start(heard_by_engine, phrases, music_from_s, tape.sample_rate)
    results: dict[str, TapeNumbers] = {}
    for name, heard in heard_by_engine.items():
        labelled = label_phrases(heard, phrases, tape.speaking, conditions)
        results[name] = score_tape(labelled, phrases_from_the_pc(heard, boundary), ins.matcher)
    return results, boundary


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(
        description="Rifà passare il nastro della prova finale senza cancellazione e con AEC3 "
        "e scrive risultati-nastro.md e .json accanto al nastro."
    )
    cli.add_argument("nastro", type=Path, help="cartella del nastro (samples/nastro/<cartella>)")
    cli.add_argument("--lista", type=Path, required=True, help="TSV: testo<TAB>risposta attesa")
    cli.add_argument(
        "--musica-da",
        type=float,
        default=None,
        metavar="SECONDI",
        help="secondi dall'inizio del nastro da cui contano le frasi dal PC "
        "(di solito si trova da sola: la fine dell'ultima frase della lista)",
    )
    return cli


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    tape = load_tape(args.nastro)
    phrases = load_list(args.lista)
    settings = load_settings()
    results, boundary = run_tape(
        tape, phrases, build_instruments(settings), settings, args.musica_da
    )
    not_yes = sum(p.expected_answer not in (None, Answer.YES) for p in phrases)
    pc_seconds = max(0.0, (len(tape.mic) - boundary) / tape.sample_rate)
    report = write_report(
        args.nastro, results, tape.gain_db, not_yes, pc_seconds, header_warnings(tape)
    )
    print((args.nastro / f"{REPORT_NAME}.md").read_text(encoding="utf-8"))
    print(f"Scritto in {args.nastro} ({len(report['verdicts'])} soglie).")


if __name__ == "__main__":
    main()

"""What went wrong in a day of real use, read from Claudio's own logs. It only reads, and prints.

    uv run python scripts/usage_report.py                    # today
    uv run python scripts/usage_report.py --day 2026-12-23 --root C:\\path\\of\\Claudio

What the user said is in the report: it stays on this PC.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import statistics
import sys
from collections.abc import Iterable, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime
from io import TextIOWrapper
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

from claudio.router.matcher import CommandMatcher, load_commands

PROJECT_ROOT = Path(__file__).resolve().parent.parent
Row = dict[str, Any]

COMMAND = "comando scartato"
LOST = "risposta persa"
FAILED = "azione non riuscita"
SILENT = "azione non riuscita, finita in silenzio"
DOUBTED = "accettata, ma Whisper dubitava (inventata?)"
NOISE = "frase scartata"
AGAIN = "richiesta ripetuta entro un minuto"
ERROR = "errore"

NOT_TAKEN = {"noise", "near_miss", "empty", "not_for_me", "conversation_end", "timeout"}
LOST_ANSWERS = {"asked_again", "unclear", "not_seen"}
DOUBT_LOGPROB = -0.8  # the filter's own line for "Whisper doubts it"
AGAIN_S, AGAIN_SCORE = 60, 85
REFERENCE_MS = {"locale": 800, "conferma": 2294, "Claude": 2340}  # 14/11, end of speech -> sound


@dataclass(frozen=True)
class Trouble:
    ts: float
    kind: str
    what: str


@dataclass
class Warned:
    at: str
    msg: str
    new: bool
    count: int = 1


def read_jsonl(path: Path) -> tuple[list[Row], int]:
    """The rows, and how many lines were not one (a power cut leaves zeros)."""
    if not path.exists():
        return [], 0
    rows, broken = [], 0
    with path.open(encoding="utf-8", errors="replace") as lines:
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                row = None
            if isinstance(row, dict):
                rows.append(row)
            else:
                broken += 1
    return rows, broken


def moment(ts: float | str) -> datetime:
    """Local time: the metrics keep seconds, the log an ISO time in UTC."""
    if isinstance(ts, str):
        return datetime.fromisoformat(ts).astimezone()
    return datetime.fromtimestamp(ts).astimezone()


def day_of(ts: float | str) -> date:
    return moment(ts).date()


def _heard(row: Row) -> str:
    return str(row.get("text") or row.get("second_chance") or "")


def _failed(row: Row) -> list[str]:
    return [t for t in row.get("tools") or [] if t.rsplit(" ", 1)[-1] not in ("ok", "ask")]


def _trouble(row: Row, matcher: CommandMatcher) -> tuple[str, str] | None:
    """The first thing that went wrong in one row, the worst first."""
    text = _heard(row)
    outcome = row.get("outcome")
    if outcome == "error":
        return ERROR, text
    if failed := _failed(row):
        return FAILED if row.get("reply") else SILENT, f"{text} -> {'; '.join(failed)}"
    if row.get("intake") == "deaf_answer" or row.get("confirm") in LOST_ANSWERS:
        return LOST, f"{text} ({row.get('confirm') or row['intake']})"
    if text and (outcome in NOT_TAKEN or row.get("dropped")):
        found = matcher.match(text)
        why = row.get("noise") or row.get("rejected") or outcome
        return (
            (COMMAND, f"{text} = {found.command.id} ({why})")
            if found
            else (NOISE, f"{text} ({why})")
        )
    if text and row.get("stt_logprob", 0.0) < DOUBT_LOGPROB:
        return DOUBTED, f"{text} ({row['stt_logprob']})"
    return None


def troubles(rows: Sequence[Row], matcher: CommandMatcher) -> list[Trouble]:
    found = []
    last: Row | None = None
    for row in rows:
        if trouble := _trouble(row, matcher):
            found.append(Trouble(row["ts"], *trouble))
        text = _heard(row)
        if not text or row.get("confirm"):  # two "sì" in a row answer two questions
            continue
        if (
            last is not None
            and row["ts"] - last["ts"] <= AGAIN_S
            and fuzz.ratio(text.lower(), _heard(last).lower()) >= AGAIN_SCORE
        ):
            found.append(Trouble(row["ts"], AGAIN, text))
        last = row
    return found


def missed_wakes(rows: Iterable[Row]) -> list[str]:
    """The wakes missed without their words (only a-riposo.jsonl has them): hundreds a day, so
    how many for each reason and model, and between which scores."""
    scores: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        if row.get("outcome") != "near_miss" or _heard(row):
            continue
        why = row.get("rejected") or ("superseded" if row.get("superseded") else "senza motivo")
        scores.setdefault((why, str(row.get("wake_word"))), []).append(row.get("wake_score", 0.0))
    return [
        f"{why}, {model}: {len(found)} (punteggio {_it(min(found), 2)}-{_it(max(found), 2)})"
        for (why, model), found in sorted(scores.items(), key=lambda kv: -len(kv[1]))
    ]


def latency(rows: Iterable[Row]) -> dict[str, tuple[float, int]]:
    """Median from the end of speech to the first sound, and how many phrases, by path."""
    paths: dict[str, list[float]] = {name: [] for name in REFERENCE_MS}
    for row in rows:
        if row.get("audible_ms") is None:
            continue
        route = str(row.get("route"))
        if row.get("confirm") or route.startswith("confirm"):
            paths["conferma"].append(row["audible_ms"])
        elif route in ("local", "claude"):
            paths["locale" if route == "local" else "Claude"].append(row["audible_ms"])
    return {name: (statistics.median(ms), len(ms)) for name, ms in paths.items() if ms}


def warnings(logs: Iterable[Row], day: date) -> list[Warned]:
    """The day's warnings and errors, one for each kind: the numbers in them do not count."""
    before: set[str] = set()
    today: dict[str, Warned] = {}
    for line in logs:
        if line.get("level") not in ("WARNING", "ERROR", "CRITICAL"):
            continue
        when, msg = moment(line["ts"]), str(line.get("msg"))
        kind = re.sub(r"\d+", "#", msg)
        if when.date() < day:
            before.add(kind)
        elif when.date() == day:
            if kind in today:
                today[kind].count += 1
            else:
                today[kind] = Warned(f"{when:%H:%M:%S}", msg, new=True)
    for kind, warned in today.items():
        warned.new = kind not in before
    return list(today.values())


def spent(db: Path, day: date) -> tuple[float, int, int]:
    """Dollars, calls to Claude and credits of the voice."""
    if not db.exists():
        return 0.0, 0, 0
    with closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)) as con:
        cost, calls = con.execute(
            "SELECT COALESCE(SUM(cost), 0), COUNT(*) FROM calls WHERE day = ?", (day.isoformat(),)
        ).fetchone()
        (credits,) = con.execute(
            "SELECT COALESCE(SUM(credits), 0) FROM voice WHERE day = ?", (day.isoformat(),)
        ).fetchone()
    return cost, calls, credits


def _it(number: float, digits: int = 0) -> str:
    return f"{number:,.{digits}f}".translate(str.maketrans(",.", ".,"))


def report(root: Path, day: date) -> str:
    matcher = CommandMatcher(load_commands(PROJECT_ROOT / "config" / "commands.toml"))
    logs = root / "logs"
    read = {
        name: read_jsonl(logs / f"{name}.jsonl")
        for name in ("metrics", "a-riposo", "claudio.log", "supervisor.log")
    }
    rows, rest = (
        [r for r in read[name][0] if day_of(r["ts"]) == day] for name in ("metrics", "a-riposo")
    )
    requests = [r for r in rows if r.get("route")]
    cost, calls, credits = spent(root / "data" / "spend.db", day)
    out = [
        f"Uso di Claudio del {day:%d/%m/%Y}",
        f"Richieste {len(requests)}, Claude {calls} chiamate, {_it(cost, 3)} $, "
        f"voce {_it(credits)} crediti",
    ]
    for path, (median, n) in latency(rows).items():
        out.append(f"Latenza {path}: {_it(median)} ms ({n}), prima {_it(REFERENCE_MS[path])}")

    found = troubles(rows, matcher)
    for kind in (ERROR, SILENT, FAILED, COMMAND, LOST, AGAIN, DOUBTED, NOISE):
        if mine := [t for t in found if t.kind == kind]:
            out += ["", f"{kind} ({len(mine)})"]
            out += [f"  {moment(t.ts):%H:%M:%S}  {t.what}" for t in mine]
    if missed := missed_wakes(rows):
        count = sum(r.get("outcome") == "near_miss" and not _heard(r) for r in rows)
        out += [
            "",
            f"mancati risvegli, senza i modelli che lasciano solo l'audio ({count})",
            *(f"  {line}" for line in missed),
        ]
    if nameless := [(r, m) for r in rest if (m := matcher.match(r["text"]))]:
        out += ["", f"comandi detti a riposo senza il nome: è voluto ({len(nameless)})"]
        out += [f"  {moment(r['ts']):%H:%M:%S}  {r['text']} = {m.command.id}" for r, m in nameless]
    if warned := warnings([*read["claudio.log"][0], *read["supervisor.log"][0]], day):
        out += ["", f"avvisi ed errori nel log ({len(warned)} tipi)"]
        out += [
            f"  {w.at}  {'NUOVO ' if w.new else ''}{w.msg[:200]} (x{w.count})"
            for w in sorted(warned, key=lambda w: (not w.new, w.at))
        ]
    if broken := {name: n for name, (_, n) in read.items() if n}:
        out += ["", f"righe illeggibili saltate, in tutto il file: {broken}"]
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--day", type=date.fromisoformat, default=date.today())
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT, help="the folder with logs/")
    args = parser.parse_args(argv)
    if not (args.root / "logs").is_dir():
        parser.error(f"no logs/ in {args.root}")
    if isinstance(sys.stdout, TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    print(report(args.root, args.day))


if __name__ == "__main__":
    main()

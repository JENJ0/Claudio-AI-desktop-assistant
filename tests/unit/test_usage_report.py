"""usage_report.py: what went wrong in a day, read from made-up rows of the logs."""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import date, datetime
from pathlib import Path

import pytest

from claudio.config import PROJECT_ROOT
from claudio.router.matcher import CommandMatcher, load_commands

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import usage_report as ur

DAY = date(2026, 12, 23)


def at(clock: str) -> float:
    return datetime.fromisoformat(f"2026-12-23T{clock}").timestamp()


def row(clock: str = "10:00:00", **info) -> dict:
    return {"ts": at(clock), "outcome": "ok", "reply": "Ok.", **info}


@pytest.fixture(scope="module")
def matcher() -> CommandMatcher:
    return CommandMatcher(load_commands(PROJECT_ROOT / "config" / "commands.toml"))


def kinds(rows: list[dict], matcher: CommandMatcher) -> list[str]:
    return [t.kind for t in ur.troubles(rows, matcher)]


@pytest.mark.parametrize(
    ("info", "kind"),
    [
        ({"outcome": "noise", "text": "Chiudi la finestra."}, ur.COMMAND),
        ({"outcome": "near_miss", "second_chance": "Che ore sono?"}, ur.COMMAND),
        ({"outcome": "conversation_end", "dropped": True, "text": "Che ore sono?"}, ur.COMMAND),
        ({"outcome": "noise", "text": "Il treno parte domani"}, ur.NOISE),
        ({"text": "Sì.", "intake": "deaf_answer"}, ur.LOST),
        ({"text": "Boh.", "confirm": "unclear"}, ur.LOST),
        ({"text": "Premi invio", "tools": ["press_keys(enter) refused"]}, ur.FAILED),
        ({"text": "Premi invio", "tools": ["press_keys(enter) error"], "reply": ""}, ur.SILENT),
        ({"text": "Uno strano discorso", "route": "claude", "stt_logprob": -0.9}, ur.DOUBTED),
        ({"outcome": "error", "text": "Ciao"}, ur.ERROR),
    ],
)
def test_each_thing_gone_wrong_has_its_kind(matcher, info, kind) -> None:
    assert kinds([row(**info)], matcher) == [kind]


@pytest.mark.parametrize(
    "info",
    [
        {"text": "Che ore sono?", "route": "local", "stt_logprob": -0.1},
        {"text": "Chiudi", "tools": ["close_window(window=Blocco note) ask"]},
        {"text": "Sì.", "tools": ["press_keys(keys=a) refused)) ok"], "confirm": "yes"},
        {"outcome": "timeout", "reply": None},
        {"outcome": "near_miss", "rejected": "no_voice", "reply": None},
    ],
)
def test_what_went_well_is_not_reported(matcher, info) -> None:
    assert kinds([row(**info)], matcher) == []


def test_missed_wakes_without_their_words_are_counted_by_reason_and_model(matcher) -> None:
    """Hundreds a day: a line for each reason and model, not one each."""
    miss = {"outcome": "near_miss", "reply": None, "wake_word": "hey_claudio"}
    rows = [
        row(**miss, wake_score=0.31, rejected="no_name"),
        row(**miss, wake_score=0.152, rejected="no_name"),
        row(**miss, wake_score=0.2, rejected="no_voice"),
        row(**miss, wake_score=0.4, superseded=True),
        row(**miss, wake_score=0.5),
        row(**miss, wake_score=0.6, second_chance="Che ore sono?"),  # before v0.5.0: as ever
        row(text="Alza il volume", route="local", wake_word="hey_claudio", wake_score=0.9),
    ]
    assert ur.missed_wakes(rows) == [
        "no_name, hey_claudio: 2 (punteggio 0,15-0,31)",
        "no_voice, hey_claudio: 1 (punteggio 0,20-0,20)",
        "superseded, hey_claudio: 1 (punteggio 0,40-0,40)",
        "senza motivo, hey_claudio: 1 (punteggio 0,50-0,50)",
    ]
    assert kinds(rows, matcher) == [ur.COMMAND]


def test_a_request_said_again_within_a_minute_is_reported(matcher) -> None:
    first = row("10:00:00", text="Claudio, che tempo fa a Roma?", route="claude")
    again = row("10:00:40", text="Claudio, che tempo fa a Roma", route="claude")
    later = row("10:05:00", text="Claudio, che tempo fa a Roma?", route="claude")
    assert kinds([first, again, later], matcher) == [ur.AGAIN]


def test_two_yes_in_a_row_are_not_a_request_said_again(matcher) -> None:
    rows = [row(c, text="Sì.", route="claude", confirm="yes") for c in ("10:00:00", "10:00:20")]
    assert kinds(rows, matcher) == []


def test_the_latency_goes_by_path() -> None:
    rows = [
        row(route="local", audible_ms=700.0),
        row(route="local", audible_ms=900.0),
        row(route="claude", audible_ms=2500.0),
        row(route="claude", confirm="yes", audible_ms=2000.0),
        row(route="claude", audible_ms=None),
    ]
    assert ur.latency(rows) == {
        "locale": (800.0, 2),
        "conferma": (2000.0, 1),
        "Claude": (2500.0, 1),
    }


def test_a_warning_is_new_only_if_no_day_before_had_it() -> None:
    def line(day: int, msg: str, level: str = "WARNING") -> dict:
        return {"ts": f"2026-12-{day}T09:30:00.000+00:00", "level": level, "msg": msg}

    logs = [
        line(22, "riprovo tra 5 s"),
        line(23, "riprovo tra 9 s"),
        line(23, "riprovo tra 12 s"),
        line(23, "Conversazione rimasta dietro a VS Code"),
        line(23, "tutto bene", "INFO"),
        line(24, "domani"),
    ]
    first, second = ur.warnings(logs, DAY)
    assert (first.count, first.new) == (2, False)
    assert (second.count, second.new) == (1, True) and "dietro a VS Code" in second.msg


def test_the_day_is_the_local_one() -> None:
    late = datetime(2026, 12, 23, 0, 30).astimezone()  # still the 22nd in UTC, in Italy
    assert ur.day_of(late.timestamp()) == ur.day_of(late.isoformat()) == DAY


def test_a_broken_line_is_counted_and_skipped(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    path.write_text('{"a": 1}\n\x00\x00\n{"a": \n[1]\n{"a": 2}\n', encoding="utf-8")
    assert ur.read_jsonl(path) == ([{"a": 1}, {"a": 2}], 3)
    assert ur.read_jsonl(tmp_path / "missing.jsonl") == ([], 0)


def test_the_whole_report_reads_a_folder_and_writes_nothing(tmp_path: Path, capsys) -> None:
    (tmp_path / "logs").mkdir()
    (tmp_path / "data").mkdir()
    said = row("10:01:02", outcome="noise", text="Chiudi la finestra.", reply=None)
    miss = row("10:02:00", outcome="near_miss", wake_word="hey_claudio", wake_score=0.3, reply=None)
    lines = [json.dumps(r) + "\n" for r in (said, {**miss, "rejected": "no_name"})]
    (tmp_path / "logs" / "metrics.jsonl").write_text("".join(lines), encoding="utf-8")
    rest = {"ts": at("11:00:00"), "text": "Che ore sono?"}
    (tmp_path / "logs" / "a-riposo.jsonl").write_text(json.dumps(rest) + "\n", encoding="utf-8")
    db = sqlite3.connect(tmp_path / "data" / "spend.db")
    db.execute("CREATE TABLE calls (day TEXT, cost REAL)")
    db.execute("CREATE TABLE voice (day TEXT, characters INTEGER, credits INTEGER)")
    db.execute("INSERT INTO calls VALUES ('2026-12-23', 0.25), ('2026-12-22', 9)")
    db.commit()
    db.close()
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    ur.main(["--day", "2026-12-23", "--root", str(tmp_path)])
    out = capsys.readouterr().out
    assert "10:01:02" in out and "Chiudi la finestra." in out
    assert "11:00:00" in out and "0,250 $" in out
    assert "solo l'audio (1)" in out and "no_name, hey_claudio: 1" in out
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before

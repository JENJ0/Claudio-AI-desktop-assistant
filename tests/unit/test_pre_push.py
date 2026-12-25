"""Tests for tools/pre_push.py (the runner is fake: no real process is started)."""

import dataclasses
import sys
import types
from pathlib import Path

from claudio.config import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "tools"))

import pre_push


def runner_returning(codes: dict[str, int], calls: list[str]):
    def runner(command: list[str]) -> int:
        calls.append(command[0])
        return codes.get(command[0], 0)

    return runner


def test_steps_in_order() -> None:
    names = [step.name for step in pre_push.STEPS]
    assert names == [
        "ruff check",
        "ruff format",
        "mypy",
        "banco di prova",
        "vulnerabilità",
    ]
    assert [step.blocking for step in pre_push.STEPS] == [True] * 4 + [False]


def test_blocking_failure_stops_push() -> None:
    steps = [
        pre_push.Step("a", ["a"], True),
        pre_push.Step("b", ["b"], True),
        pre_push.Step("c", ["c"], True),
    ]
    calls: list[str] = []

    result = pre_push.run(steps, runner_returning({"b": 1}, calls))

    assert result == 1
    assert calls == ["a", "b"]


def test_vulnerability_step_never_blocks(capsys) -> None:
    for code in (1, 2):
        steps = [pre_push.Step("vulnerabilità", ["v"], False)]

        result = pre_push.run(steps, runner_returning({"v": code}, []))

        assert result == 0
        assert "avviso" in capsys.readouterr().out.lower()


def test_step_skipped_when_required_file_is_missing(tmp_path: Path, capsys) -> None:
    missing = tmp_path / "manifest.jsonl"
    steps = [pre_push.Step("banco di prova", ["b"], True, requires=missing)]
    calls: list[str] = []

    result = pre_push.run(steps, runner_returning({"b": 1}, calls))

    assert result == 0
    assert calls == []
    assert "saltato, manifest.jsonl non c'è" in capsys.readouterr().out


def test_failed_replay_gate_says_to_close_claudio(capsys) -> None:
    """Whisper loads on the GPU in the replay gate: with Claudio running it may have no VRAM."""
    gate = next(step for step in pre_push.STEPS if step.name == "banco di prova")
    # samples/ is outside Git: without this the step is skipped on a clean checkout (CI).
    gate = dataclasses.replace(gate, requires=None)
    result = pre_push.run([gate], lambda command: 1)

    out = capsys.readouterr().out
    assert result == 1
    assert "VRAM" in out and "chiudilo" in out


def test_a_failure_without_a_hint_prints_no_extra_line(capsys) -> None:
    pre_push.run([pre_push.Step("a", ["a"], True)], lambda command: 1)

    assert capsys.readouterr().out.strip().splitlines() == [
        "== a",
        "a: FALLITO (codice 1), push bloccato",
    ]


def test_the_hook_cannot_rewrite_the_lock_file() -> None:
    hook = (PROJECT_ROOT / ".githooks" / "pre-push").read_text(encoding="utf-8")
    assert "uv run --locked " in hook


def test_the_hook_passes_the_arguments_of_git() -> None:
    hook = (PROJECT_ROOT / ".githooks" / "pre-push").read_text(encoding="utf-8")
    commands = [line for line in hook.splitlines() if line and not line.startswith("#")]
    # The whole line: no "|| true" and no "</dev/null" after it.
    assert commands == ['exec uv run --locked python tools/pre_push.py "$@"']


def test_private_words_that_fail_start_no_other_step(monkeypatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(pre_push.private_words, "main", lambda *args: 1)
    monkeypatch.setattr(pre_push.subprocess, "call", lambda command, **kw: calls.append(command))

    assert pre_push.main() == 1
    assert calls == []


def test_the_check_of_the_words_gets_what_git_gives_the_hook(monkeypatch) -> None:
    given: list[tuple] = []
    codes = iter([1, 0])
    monkeypatch.setattr(sys, "argv", ["pre_push.py", "origin", "url"])
    stdin = types.SimpleNamespace(buffer=object())
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(
        pre_push.private_words, "main", lambda *args: given.append(args) or next(codes)
    )
    monkeypatch.setattr(pre_push, "run", lambda steps, runner: 7)

    assert pre_push.main() == 1
    assert pre_push.main() == 7
    assert given[0] == (["origin", "url"], pre_push.PROJECT_ROOT, stdin.buffer)


def test_by_hand_without_arguments_no_step_starts(monkeypatch, capsys) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(sys, "argv", ["pre_push.py"])
    monkeypatch.setattr(pre_push.subprocess, "call", lambda command, **kw: calls.append(command))
    monkeypatch.setattr(pre_push, "run", lambda steps, runner: calls.append(["run"]) or 0)

    assert pre_push.main() == 1
    assert calls == []
    assert "<riferimento>" in capsys.readouterr().out

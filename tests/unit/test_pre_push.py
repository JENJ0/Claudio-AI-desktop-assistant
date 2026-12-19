"""Tests for tools/pre_push.py (the runner is fake: no real process is started)."""

import sys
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
    assert names == ["ruff check", "ruff format", "mypy", "banco di prova", "vulnerabilità"]
    assert [step.blocking for step in pre_push.STEPS] == [True, True, True, True, False]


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
    assert "saltato" in capsys.readouterr().out

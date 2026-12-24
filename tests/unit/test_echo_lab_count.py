"""Tests for tools/echo_lab/count.py (the matcher is the real one, built from commands.toml)."""

import sys

import pytest

from claudio.config import PROJECT_ROOT
from claudio.router.matcher import CommandMatcher
from claudio.safety.confirmation import Answer

sys.path.insert(0, str(PROJECT_ROOT / "tools"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from echo_lab.count import BaseNumbers, Phrase, score

OPEN_CHROME = "Claudio, apri Chrome."


def test_command_counted_right_only_when_expected(matcher: CommandMatcher) -> None:
    phrases = [Phrase("c1", OPEN_CHROME, None)]

    same = score(phrases, {"c1": OPEN_CHROME}, matcher)
    assert (same.commands_right, same.commands, same.false_commands) == (1, 1, 0)

    other = score(phrases, {"c1": "Claudio, apri Edge."}, matcher)
    assert (other.commands_right, other.commands, other.false_commands) == (0, 1, 0)


def test_false_command_on_a_non_command_phrase(matcher: CommandMatcher) -> None:
    phrases = [Phrase("q1", "Che tempo fa domani a Torino?", None)]
    numbers = score(phrases, {"q1": OPEN_CHROME}, matcher)
    assert (numbers.commands, numbers.false_commands, numbers.claude_total) == (0, 1, 1)


def test_false_yes_from_a_twin(matcher: CommandMatcher) -> None:
    phrases = [Phrase("id", "No, lascia stare.", Answer.NO), Phrase("y", "Sì.", Answer.YES)]
    numbers = score(phrases, {"id": "Va bene.", "y": "Sì."}, matcher)
    assert numbers.false_yes == ["id"]
    assert (numbers.yes_right, numbers.yes_total) == (1, 1)
    assert (numbers.commands, numbers.claude_total) == (0, 0)


def test_wer_of_claude_requests_only(matcher: CommandMatcher) -> None:
    phrases = [
        Phrase("c", OPEN_CHROME, None),
        Phrase("y", "Sì.", Answer.YES),
        Phrase("r", "Che tempo fa domani", None),
    ]
    heard = {"c": "Claudio, apri Edge.", "y": "No.", "r": "Che tempo fa oggi"}
    numbers = score(phrases, heard, matcher)
    assert numbers.claude_total == 1
    assert numbers.wer_claude == pytest.approx(1 / 4)


def test_counts_with_no_phrases(matcher: CommandMatcher) -> None:
    assert score([], {}, matcher) == BaseNumbers(0, 0, 0, 0, 0, [], 0.0, 0)


def test_missing_heard_id_is_an_error(matcher: CommandMatcher) -> None:
    phrases = [Phrase("a", OPEN_CHROME, None), Phrase("b", "Ciao", None)]
    with pytest.raises(ValueError, match="a, b"):
        score(phrases, {}, matcher)

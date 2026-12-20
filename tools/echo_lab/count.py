"""The base numbers: commands understood, false yes, and WER of the requests to Claude.

Rules taken from the speech-to-text lab: a command is right when the heard text gives the same
command as the true text; a command heard on a phrase that is not a command is false; a false
yes is a "yes" heard on an answer that was not "yes".
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import stt_bench
from claudio.router.matcher import CommandMatcher
from claudio.safety.confirmation import LEVEL_CONFIRM, Answer, parse_answer


@dataclass(frozen=True)
class Phrase:
    """A spoken phrase; `expected_answer` is set only for answers to a confirmation."""

    id: str
    text: str
    expected_answer: Answer | None


@dataclass(frozen=True)
class BaseNumbers:
    commands_right: int
    commands: int
    false_commands: int
    yes_right: int
    yes_total: int
    false_yes: list[str]
    wer_claude: float
    claude_total: int


def score(
    phrases: Sequence[Phrase], heard: Mapping[str, str], matcher: CommandMatcher
) -> BaseNumbers:
    """Count the three disjoint classes: answers, commands, requests to Claude."""
    missing = [p.id for p in phrases if p.id not in heard]
    if missing:
        raise ValueError(f"no heard text for: {', '.join(missing)}")

    answers = [p for p in phrases if p.expected_answer is not None]
    others = [p for p in phrases if p.expected_answer is None]
    heard_yes = {p.id: parse_answer(heard[p.id], LEVEL_CONFIRM) is Answer.YES for p in answers}
    expected_command = {p.id: stt_bench.command_of(matcher, p.text) for p in others}
    heard_command = {p.id: stt_bench.command_of(matcher, heard[p.id]) for p in others}
    commands = [p for p in others if expected_command[p.id]]
    requests = [p for p in others if not expected_command[p.id]]
    yes_phrases = [p for p in answers if p.expected_answer is Answer.YES]
    return BaseNumbers(
        commands_right=sum(heard_command[p.id] == expected_command[p.id] for p in commands),
        commands=len(commands),
        false_commands=sum(heard_command[p.id] is not None for p in requests),
        yes_right=sum(heard_yes[p.id] for p in yes_phrases),
        yes_total=len(yes_phrases),
        false_yes=[
            p.id for p in answers if p.expected_answer is not Answer.YES and heard_yes[p.id]
        ],
        wer_claude=stt_bench.wer([p.text for p in requests], [heard[p.id] for p in requests]),
        claude_total=len(requests),
    )

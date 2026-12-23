"""A short phrase no command understands may be a command Whisper misheard: the headset's gate
clips the first consonants ("Scaniti." for "Spegniti.", "Chi ce l'ha fatta?" for "Chiudi la
chat.": the user's test of 30/10), and the closed list cannot help when the right words are not in
Whisper's beam. Here Whisper hears the phrase again with the commands as its prompt; the command
it proposes is kept only when the sound alone, with no prompt, finds it about as likely as the
first hearing or likelier. Local and free: ~0.2 s, only on those phrases.

The phrase the user says over Claudio's reply, once put back together, can go through the same
recovery: Assistant._recover_command()."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from claudio.config import RecoverySettings
from claudio.intake import Verdict, asked_or_done, words
from claudio.router.matcher import Command, CommandMatcher, Match
from claudio.router.normalizer import loses_not, normalize, only_wake_words
from claudio.system import ON
from claudio.wakeword.verifier import after_clipped_name

# Measure of 01/12: "Radio" and "Audio" in front of the second opinion's command; the wake
# keeps CLIPPED_MAX_EDITS (2).
RECOVERY_NAME_EDITS = 3
NAME = "Claudio"  # the command prompt starts the way the user does
# What the system commands do that changes nothing while Claudio is on, the only
# time the recovery runs: there "Accenditi." is what Whisper writes on
# unclear audio told about the commands (the 4 wrong proposals of 8 on the user's recordings,
# 30/10), never a request. They stay out of the prompt and are never proposed.
IDLE_WHEN_AWAKE = frozenset({ON})
_NAME_FIRST = re.compile(rf"^\W*(?:(?:ehi|hey|hei|ei)\W+)?{NAME}\b\W*", re.IGNORECASE)


@dataclass(frozen=True)
class Fit:
    """How likely Whisper finds a text on some audio with no prompt: the log-probability of
    its word pieces and of the end of the text, in all and per piece."""

    total: float
    mean: float


NO_FIT = Fit(float("-inf"), float("-inf"))  # nothing to score (silence, an empty text)


@dataclass(frozen=True)
class SecondHearing:
    """What Whisper heard when told about the commands, and how likely it finds any text on
    the same audio with no prompt (sharing the encoder pass of the transcription). Call `fit`
    from a worker thread: GPU work on the main thread crashes the exit (stt.transcriber.in_ram)."""

    text: str
    fit: Callable[[Sequence[str]], list[Fit]]


class Rescorer(Protocol):
    """What the recovery needs from Whisper (stt/transcriber.py)."""

    def listen_again(self, audio: np.ndarray, prompt: str) -> SecondHearing:
        """One more transcription, with `prompt` in place of the usual one."""
        ...


@dataclass(frozen=True)
class Recovered:
    """What the recovery made of a phrase: the command as Whisper wrote it ("Spegniti."), what
    to do with it and the figures for metrics.jsonl (recovery_*)."""

    text: str
    verdict: Verdict
    info: dict[str, Any] = field(default_factory=dict)


def without_name(text: str) -> str:
    """The request without the name in front ("Claudio Chiuditi." -> "Chiuditi."), written
    as Whisper wrote it: what "Hai detto: ...?" repeats."""
    rest = _NAME_FIRST.sub("", text, count=1)
    return rest if rest.strip() else text


def recoverable(command: Command) -> bool:
    """A command worth proposing while Claudio is on and awake. Never what closes the session:
    on noise Whisper copies its prompt. Nor "segna errore": it marks what was heard wrong."""
    if command.id in ("end_session", "mark_error"):
        return False
    return not (command.action == "system" and command.params.get("do") in IDLE_WHEN_AWAKE)


def command_prompt(commands: Sequence[Command]) -> str:
    """ "Claudio, Apri chrome. Apri la cartella download. ...": the first phrase of every
    command worth proposing, as if the user had said them one after the other."""
    firsts = [cmd.phrases[0] for cmd in commands if recoverable(cmd)]
    return f"{NAME}, " + " ".join(f"{p[:1].upper()}{p[1:]}." for p in firsts)


def judge(first: Fit, proposal: Fit, action: str, settings: RecoverySettings) -> Verdict:
    """ACT when the proposal sounds clearly likelier than the first hearing, ASK when about as
    likely, DROP when less likely or heard badly in itself. Switching Claudio off and
    closing it are always asked, "basta" never (intake.asked_or_done)."""
    if not (math.isfinite(first.total) and math.isfinite(proposal.total)):
        return Verdict.DROP  # one of the two could not be scored: nothing to compare
    gap = proposal.total - first.total
    if proposal.mean < settings.min_mean or gap < settings.ask_gap:
        return Verdict.DROP
    return asked_or_done(gap >= settings.act_gap, action)


class CommandRecovery:
    """Whisper's second opinion on a short phrase no command understands."""

    def __init__(
        self,
        whisper: Rescorer,
        matcher: CommandMatcher,
        commands: Sequence[Command],
        settings: RecoverySettings,
    ) -> None:
        self.whisper = whisper
        self.matcher = matcher
        self.settings = settings
        self._prompt = command_prompt(commands)
        # the first word of every command phrase ("chiudi", "calcolatrice"): it, and a word one
        # letter from it ("chiudo"), is never a clipped name
        self._phrase_openers = frozenset(
            w[0]
            for cmd in commands
            for p in cmd.phrases
            if (w := normalize(p, drop_fillers=False).split())
        )

    def wants(self, text: str) -> bool:
        """Worth a try: a short phrase (a question too) that no command understands."""
        return (
            self.settings.enabled
            # after a return on the processor (assistant/light_off.py): as at the start
            and getattr(self.whisper, "device", "cuda") == "cuda"
            and bool(text.strip())
            and not only_wake_words(text)
            and words(text) <= self.settings.max_words
            and self.matcher.match(text) is None
        )

    def __call__(self, audio: np.ndarray, text: str) -> Recovered | None:
        """None when the phrase is not worth a try. Whisper encodes the audio once, transcribes
        it with the commands' prompt and, when that is a command, scores both texts: call it
        from a worker thread, holding the lock of every Whisper use."""
        if not self.wants(text):
            return None
        heard = self.whisper.listen_again(audio, self._prompt)
        proposal = heard.text
        match = self._match(proposal)
        if (
            match is None
            or not recoverable(match.command)
            or (loses_not(text, proposal) and match.command.action != "stop")
        ):
            # Whisper heard no command worth proposing, even when told about them.
            return Recovered(proposal, Verdict.DROP, {"recovery": proposal})
        first, fit = heard.fit([text, proposal])
        verdict = judge(first, fit, match.command.action, self.settings)
        info = {
            "recovery": proposal,
            "recovery_command": match.command.id,
            "recovery_fit": [round(first.total, 2), round(fit.total, 2)],
            "recovery_mean": round(fit.mean, 2),
            "recovery_verdict": verdict.value,
        }
        return Recovered(self._said(proposal, match.command), verdict, info)

    def _match(self, proposal: str) -> Match | None:
        """The command of the whole proposal, else of the words after a clipped name."""
        if not proposal:
            return None
        match = self.matcher.match(proposal)
        if match is not None:
            return match
        for rest in self._after_names(proposal):
            match = self.matcher.match(rest) if rest else None
            if match is not None:
                return match
        return None

    def _after_names(self, proposal: str) -> list[str]:
        """The proposal without a clipped name in front (up to 3 edits from the name)."""
        bare = without_name(proposal)
        return [after_clipped_name(bare, RECOVERY_NAME_EDITS, self._phrase_openers)]

    def _said(self, proposal: str, command: Command) -> str:
        """The proposal as "Hai detto: ...?" repeats it: without the name in front, a clipped
        one too ("L'audio metti in pausa la musica." -> "metti in pausa la musica")."""
        for rest in self._after_names(proposal):
            match = self.matcher.match(rest) if rest else None
            if match is not None and match.command.id == command.id:
                return rest
        return without_name(proposal)

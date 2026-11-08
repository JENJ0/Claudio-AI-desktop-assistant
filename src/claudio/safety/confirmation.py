"""Safety levels and the spoken confirmation.

Level 1: runs at once (open, search, read). Level 2: CLAUDIO asks and a yes runs it (type,
close an app, move a file). Level 3: CLAUDIO reads a summary of what will happen and only an
explicit "confermo" / "confirm" runs it (delete, terminal, install, network).

Anything that is not a clear yes cancels: a TV in the background, a cough or a wrong word
never confirms an action. A level 2 yes also holds nothing else (_only_yes), and the
Assistant does not count an answer said far from the microphone (intake.py,
noise.answer_min_dbfs)."""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass

from claudio.config import DEFAULT_LANGUAGE
from claudio.router.matcher import Match
from claudio.router.normalizer import GREETINGS, is_wake_word, normalize, strip_wake_words

LEVEL_SAFE, LEVEL_CONFIRM, LEVEL_EXPLICIT = 1, 2, 3
LEVELS = (LEVEL_SAFE, LEVEL_CONFIRM, LEVEL_EXPLICIT)

ACTION_TTL_S = 60.0  # a question waits this long for its yes, Claude's and the router's alike

# Said when a command does not carry its own question (`confirm` in commands.toml).
ASK_LEVEL_2 = {"it": "Confermi?", "en": "Do you confirm?"}
ASK_LEVEL_3 = {
    "it": "Per procedere dì: confermo.",  # short (the user, 23/10): the summary comes before
    "en": "To go ahead, say: I confirm.",
}
CANCELLED = {"it": "Va bene, non lo faccio.", "en": "Okay, I won't do it."}
NOT_UNDERSTOOD = {"it": "Non ho capito: non lo faccio.", "en": "I didn't catch that: not doing it."}
# The one second chance of an answer not heard: `what` is the action, read out.
ASK_AGAIN = {
    "it": "Non ho capito. {what}: sì o no?",
    "en": "I didn't catch that. {what}: yes or no?",
}
ASK_AGAIN_EXPLICIT = {
    "it": "Non ho capito. {what}. Per procedere dì: confermo.",
    "en": "I didn't catch that. {what}. To go ahead, say: I confirm.",
}

# Normalised (lowercase, no accents or punctuation). A refusal anywhere, also in the name's
# lead-in, wins over a yes.
NO_WORDS = frozenset(
    {"no", "non", "annulla", "annullare", "ferma", "fermo", "basta", "stop", "niente", "mai"}
    | {"nope", "dont", "don", "cancel", "abort", "nevermind", "never", "negative", "wait"}
    | {"aspetta", "lascia", "lascialo", "ferme"}
)
YES_WORDS = frozenset(
    {"si", "sii", "certo", "certamente", "ok", "okay", "esatto", "procedi", "avanti", "fallo"}
    | {"confermo", "conferma", "confermato", "yes", "yeah", "yep", "sure", "confirm"}
    | {"confirmed", "proceed", "affirmative"}
)
# Level 3 accepts only the explicit words (a plain "sì" is too easy to say by accident).
EXPLICIT_WORDS = frozenset({"confermo", "conferma", "confirm", "confirmed"})
YES_PHRASES = ("va bene", "fai pure", "go ahead", "do it", "i confirm")
# All a level 2 yes may hold besides yes words, whole yes phrases and the name: "sì, grazie
# mille" is a yes, "si chiama Anna" has a yes word and says something else.
YES_COURTESY_PHRASES = (
    "grazie mille",
    "per favore",
    "per piacere",
    "per cortesia",
    "thank you very much",
    "thank you",
    "d accordo",
    "certo che si",
    "of course",
    "sure thing",
    "please do",
)
YES_COURTESY_WORDS = frozenset(
    {"grazie", "davvero", "pure", "gentilmente", "dai", "please", "thanks"}
    | {"ehm", "eh", "uhm", "um", "uh", "ah"}
    | {"vai", "perfetto", "giusto", "assolutamente", "adesso", "subito", "cosi", "usalo", "fine"}
)
# Words that may open a yes ("ma sì", "allora sì"); after it they start something else ("sì ma").
YES_OPENERS = frozenset({"ma", "allora"})
EXPLICIT_PHRASES = ("i confirm", "yes i confirm", "si confermo")
_PHRASES_LONGEST_FIRST = sorted((*YES_PHRASES, *YES_COURTESY_PHRASES), key=len, reverse=True)
_ALLOWED_PHRASES = re.compile(rf"\b(?:{'|'.join(_PHRASES_LONGEST_FIRST)})\b")


_QUESTION_MARKS = "?？⁇‽"  # normalize drops them all, so they are read on the raw text


def has_question_mark(text: str) -> bool:
    """A "?" anywhere: "Sì?!" asks, it does not answer."""
    return any(mark in text for mark in _QUESTION_MARKS)


def words_without_name(heard: list[str]) -> list[str]:
    """`strip_wake_words`, or, when it leaves nothing, what is not the name ("Sì, Claudio."
    is a yes). A greeting means a new call, not an answer: "Ok. Hey Claudio." is neither."""
    words = strip_wake_words(heard)
    if words or GREETINGS.intersection(heard):
        return words
    return [w for w in heard if not is_wake_word(w)]


class Answer(enum.Enum):
    YES = "yes"
    NO = "no"
    UNCLEAR = "unclear"


def parse_answer(text: str, level: int = LEVEL_CONFIRM) -> Answer:
    """What the person said to "do you confirm?". At level 3 only an explicit confirmation is a
    yes; an ordinary yes is unclear (the action is not run). At both levels a yes word is not
    enough: every word must be one a yes may hold."""
    heard = normalize(text, drop_fillers=False).split()
    if NO_WORDS.intersection(heard):  # before the name is stripped: "no Claudio" is a no
        return Answer.NO
    if has_question_mark(text) or _greeting_after_yes(heard):
        return Answer.UNCLEAR
    words = words_without_name(heard)
    if not words:
        return Answer.UNCLEAR
    joined = " ".join(words)
    if level >= LEVEL_EXPLICIT:
        explicit = EXPLICIT_WORDS.intersection(words) or any(p in joined for p in EXPLICIT_PHRASES)
        return Answer.YES if explicit and _only_yes(words) else Answer.UNCLEAR
    said_yes = YES_WORDS.intersection(words) or any(p in joined for p in YES_PHRASES)
    return Answer.YES if said_yes and _only_yes(words) else Answer.UNCLEAR


def _greeting_after_yes(heard: list[str]) -> bool:
    """A yes word, then a greeting ("Certo. Hey Claudio."): it is a new call, not an answer."""
    first = next((i for i, w in enumerate(heard) if w in GREETINGS), None)
    if first is None:
        return False
    before = " ".join(heard[:first])
    return bool(YES_WORDS.intersection(heard[:first])) or any(p in before for p in YES_PHRASES)


def _only_yes(words: list[str]) -> bool:
    """Nothing but a yes: drop an opener, take the whole phrases out (longest first, so "va
    bene, va bene" is both), then every word left must be one a yes may hold."""
    if words[0] in YES_OPENERS:
        words = words[1:]
    rest = _ALLOWED_PHRASES.sub(" ", " ".join(words))
    return all(w in YES_WORDS or w in YES_COURTESY_WORDS or is_wake_word(w) for w in rest.split())


@dataclass(frozen=True)
class Pending:
    """An action waiting for its yes."""

    match: Match
    language: str  # of the question: the answer is given in it
    asked: float  # the responder's clock when it was asked: ACTION_TTL_S from then
    asked_again: bool = False  # the answer was not heard once: the second question is the last
    heard: bool = True  # False: a phrase cut the question before its last sentence played
    said_unheard: bool = False  # the unheard question was already said again once

    @property
    def level(self) -> int:
        return self.match.command.level


def question(match: Match, language: str) -> str:
    """What CLAUDIO asks before running `match`: the command's own `confirm` text (for level 3,
    the summary of what will happen), else the generic one of its level."""
    cmd = match.command
    own = cmd.confirm_in(language)
    if own:
        return own
    generic = ASK_LEVEL_3 if cmd.level >= LEVEL_EXPLICIT else ASK_LEVEL_2
    return generic.get(language) or generic[DEFAULT_LANGUAGE]

"""Safety levels and the spoken confirmation.

Level 1: runs at once (open, search, read). Level 2: CLAUDIO asks and a yes runs it (type,
close an app, move a file). Level 3: CLAUDIO reads a summary of what will happen and only an
explicit "confermo" runs it (delete, terminal, install, network).

Anything that is not a clear yes cancels: a TV in the background, a cough or a wrong word
never confirms an action. A level 2 yes also holds nothing else (_only_yes), and the
Assistant does not count an answer said far from the microphone (intake.py, answer_close)."""

from __future__ import annotations

import enum
import re
from collections.abc import Sequence
from dataclasses import dataclass

from claudio.router.actions import Target
from claudio.router.matcher import Match
from claudio.router.normalizer import (
    GREETINGS,
    after_i_said,
    is_wake_word,
    normalize,
    strip_wake_words,
)
from claudio.safety.private_words import has_private_word

LEVEL_SAFE, LEVEL_CONFIRM, LEVEL_EXPLICIT = 1, 2, 3
LEVELS = (LEVEL_SAFE, LEVEL_CONFIRM, LEVEL_EXPLICIT)

ACTION_TTL_S = 60.0  # a question waits this long for its yes, Claude's and the router's alike

# Said when a command does not carry its own question (`confirm` in commands.toml).
ASK_LEVEL_2 = "Confermi?"
WINDOW_IN_FRONT = "la finestra in primo piano"  # `{window}` when no window was captured
# The answer word comes first (16/11): its echo ends before the answer window opens.
ASK_LEVEL_3 = "Dì confermo per procedere."  # short (23/10): the summary comes before
CANCELLED = "Non lo faccio."
NOT_UNDERSTOOD = CANCELLED  # the same words, chosen by the user (23/12)
# The one second chance of an answer not heard: `what` is the action, read out, with no
# closing punctuation of its own. No "sì o no" (16/11): the answer word no longer ends
# the question. The action alone (23/11): the words "Non ho capito" carried a no ("non", its
# echo cancelled twice on 21/11) and a local command ("ripeti"). Known limit, accepted: it
# ends with `what`, outside text (a window title); a last word that is a yes word ("Conferma",
# "OK") whose echo outlasts the deaf tail counts as a yes, the same margin as "Confermi?"
# (>= 224 ms in M).
ASK_AGAIN = "{what}?"
ASK_AGAIN_EXPLICIT = "{what}. Dì confermo per procedere."
# After a plain yes at level 3: he was heard, the word was the wrong one (22/12: four "sì" got the
# same question back, then "Non ho capito"). For its echo, as above.
ASK_FOR_THE_WORD = "{what}. Serve la parola confermo, per procedere."
NEEDS_THE_WORD = "Senza la parola confermo non lo faccio."  # nothing waits after it
# "Confermo" to a command never seen, as over a game in full screen: it is read first (chosen
# 22/12). For their echo, as above: no word of a no in them, and a yes word is never the last.
# What to say is a whole phrase (23/12): Whisper wrote "chat" alone wrong twice out of twice
# ("Cappato", "Matta"), "apri la chat" right six times out of six. Heard back, it only shows it.
SEE_FIRST = "Prima va letto: dì apri la chat."
HERE_IT_IS = "Eccolo. Dì confermo dopo averlo letto."

# Normalised (lowercase, no accents or punctuation). A refusal anywhere, also in the name's
# lead-in, wins over a yes.
NO_WORDS = frozenset(
    {"no", "non", "annulla", "annullare", "ferma", "fermo", "basta", "stop", "niente", "mai"}
    | {"aspetta", "lascia", "lascialo", "ferme"}
)
YES_WORDS = frozenset(
    {"si", "sii", "certo", "certamente", "ok", "okay", "esatto", "procedi", "avanti", "fallo"}
    | {"confermo", "conferma", "confermato"}
)
# Level 3 accepts only the explicit words (a plain "sì" is too easy to say by accident).
EXPLICIT_WORDS = frozenset({"confermo", "conferma"})
YES_PHRASES = ("va bene", "fai pure")
# All a level 2 yes may hold besides yes words, whole yes phrases and the name: "sì, grazie
# mille" is a yes, "si chiama Anna" has a yes word and says something else.
YES_COURTESY_PHRASES = (
    "grazie mille",
    "per favore",
    "per piacere",
    "per cortesia",
    "d accordo",
    "certo che si",
)
HESITATIONS = frozenset({"ehm", "eh", "uhm", "um", "uh", "ah"})
YES_COURTESY_WORDS = frozenset(
    {"grazie", "davvero", "pure", "gentilmente", "dai"}
    | HESITATIONS
    | {"vai", "perfetto", "giusto", "assolutamente", "adesso", "subito", "cosi", "usalo", "fine"}
)
# Words that may open a yes ("ma sì", "allora sì"); after it they start something else ("sì ma").
YES_OPENERS = frozenset({"ma", "allora"})
EXPLICIT_PHRASES = ("si confermo",)
# "Ok, grazie" and "va bene, grazie" are how the user closes the listening session (21 and 22/12):
# after "Confermi?" they are no answer, however they are said ("ah, ok, grazie mille Claudio"). A
# yes needs one more word.
_VA_BENE = re.compile(r"\bva bene\b")
CLOSING_WORDS = frozenset({"ok", "okay", "grazie", "mille"})
# What may stand around it: not the words that say to go on ("ok, vai, grazie" is a yes).
_AROUND_CLOSING = (YES_COURTESY_WORDS | YES_OPENERS) - CLOSING_WORDS
_AROUND_CLOSING -= {"vai", "usalo", "pure", "subito", "adesso"}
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
    enough: every word must be one a yes may hold. "Ho detto sì" is "sì", not at level 3."""
    if level < LEVEL_EXPLICIT:
        text = after_i_said(text) or text
    heard = normalize(text, drop_fillers=False).split()
    if NO_WORDS.intersection(heard):  # before the name is stripped: "no Claudio" is a no
        return Answer.NO
    if has_question_mark(text) or _greeting_after_yes(heard):
        return Answer.UNCLEAR
    words = words_without_name(heard)
    if not words:
        return Answer.UNCLEAR
    joined = " ".join(words)
    if _closes(words):
        return Answer.UNCLEAR
    if level >= LEVEL_EXPLICIT:
        explicit = EXPLICIT_WORDS.intersection(words) or any(p in joined for p in EXPLICIT_PHRASES)
        return Answer.YES if explicit and _only_yes(words) else Answer.UNCLEAR
    said_yes = YES_WORDS.intersection(words) or any(p in joined for p in YES_PHRASES)
    return Answer.YES if said_yes and _only_yes(words) else Answer.UNCLEAR


def begins_with_no(text: str) -> bool:
    """How a phrase without the name refuses an action once a silence has followed its question:
    a "no" further on may be anybody's (23/12: "È vero o no?", a voice far away). "Eh, no" and a
    short "ok, annulla" refuse too."""
    words = normalize(text, drop_fillers=False).split()
    first = next((w for w in words if w not in HESITATIONS), "")
    return first in NO_WORDS or (len(words) <= 3 and words[-1:] == ["annulla"])


def _ok_for_va_bene(words: list[str]) -> list[str]:
    return _VA_BENE.sub("ok", " ".join(words)).split()


def wrong_word(text: str, level: int) -> bool:
    """A plain yes to a question that only "confermo" answers."""
    return level >= LEVEL_EXPLICIT and parse_answer(text) is Answer.YES


def _closes(words: list[str]) -> bool:
    """`says_thanks` on the normalised words."""
    words = _ok_for_va_bene(words)
    said = {w for w in words if w not in _AROUND_CLOSING and not is_wake_word(w)}
    return "grazie" in said and said <= CLOSING_WORDS


def says_thanks(text: str) -> bool:
    """Only "grazie", "ok, grazie" or "va bene, grazie", with any opener, courtesy word or name."""
    return not has_question_mark(text) and _closes(normalize(text, drop_fillers=False).split())


def says_ok_grazie(text: str) -> bool:
    """ "Ok, grazie" (or "va bene, grazie") closes the listening session. The "ok" is required:
    Whisper makes up a lone "Grazie." or "Ok." on noise."""
    heard = _ok_for_va_bene(normalize(text, drop_fillers=False).split())
    return says_thanks(text) and not {"ok", "okay"}.isdisjoint(heard)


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
    asked: float  # the responder's clock when it was asked: ACTION_TTL_S from then
    asked_again: bool = False  # the answer was not heard once: the second question is the last
    wrong: bool = False  # ...or it was a plain yes at level 3: the second question says so
    heard: bool = True  # False: a phrase cut the question before its last sentence played
    said_unheard: bool = False  # the unheard question was already said again once
    target: Target | None = None  # the window the question named: the yes closes this one

    @property
    def level(self) -> int:
        return self.match.command.level


def question(match: Match, target: Target | None = None, private_words: Sequence[str] = ()) -> str:
    """What CLAUDIO asks before running `match`: the command's own `confirm` text (for level 3,
    the summary of what will happen), else the generic one of its level. `{window}` in it
    becomes the program of `target`, or "the window in front" when its title holds one of
    `private_words`: the question is read out, online too, and never says a private title."""
    cmd = match.command
    if cmd.confirm:
        named = target is not None and not has_private_word(target.title, private_words)
        return cmd.confirm.replace("{window}", target.name if target and named else WINDOW_IN_FRONT)
    return ASK_LEVEL_3 if cmd.level >= LEVEL_EXPLICIT else ASK_LEVEL_2

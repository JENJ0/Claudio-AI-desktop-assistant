"""What to do with a transcribed phrase: answer it, listen again, or drop it (and why).

The Assistant is the audio state machine; this module holds the rules that decide whether a
phrase is a request. They are pure (no audio, no asyncio): the Assistant runs Whisper when a
rule asks for it (the closed list, the name before the request) and calls decide().

Drops cost nothing: a false wake ends in silence, the TV in the conversation window or noise
heard as words ends with the low beep, and none of them reaches Claude."""

from __future__ import annotations

import enum
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from claudio.config import NoiseSettings
from claudio.protocols import Responder
from claudio.router.normalizer import (
    after_i_said,
    heard_wake_word,
    normalize,
    only_wake_words,
)
from claudio.safety.confirmation import Answer, begins_with_no, parse_answer, says_ok_grazie
from claudio.wakeword.verifier import unclear, wake_confirmed

CONVERSATION = "conversation"  # the wake_word of a phrase heard in the conversation window
# The wake_word of a request said over CLAUDIO's reply: close to the microphone and already
# heard as words by Whisper, so it is a request without the name.
BARGE_IN = "barge_in"
ANYWHERE = "anywhere"  # the wake_word of a phrase at rest in which Whisper found the name
FOLLOW_UP = "follow_up"  # the wake_word of the answer to CLAUDIO's own question ("Confermi?")
# An answer to Claudio's own question ("Confermi?", "quale delle due?") is a few words.
ANSWER_MAX_WORDS = 4


class Segment(NamedTuple):
    """Whisper's confidence in one segment of a transcription."""

    no_speech_prob: float
    avg_logprob: float


class Hearing(NamedTuple):
    """How sure Whisper was of a request that goes to Claude: Claude is told when it was
    unsure, with the other transcriptions it considered, to work out what the user said.
    `addressed`: said with the wake word or the name (or typed), not just heard in the
    conversation window or as an answer: the memory asks before keeping a rule then.
    `maybe_others`: it may be for somebody else in the room, and Claude may stay silent.
    `typed`: written in the chat, where nothing confirms what was asked aloud."""

    unsure: bool = False
    alternatives: tuple[str, ...] = ()
    addressed: bool = True
    maybe_others: bool = False
    typed: bool = False


def unsure(segments: Sequence[Segment], below_logprob: float) -> bool:
    """Whisper doubted at least one segment. On the user's recordings (25/10) the misheard
    requests scored -0.25..-1.1, the right ones -0.01..-0.17."""
    return any(s.avg_logprob < below_logprob for s in segments)


class Kind(enum.StrEnum):
    """The values are the outcomes written in metrics.jsonl."""

    ANSWER = "ok"
    RELISTEN = "relisten"  # only the wake word: the request is still to come
    EMPTY = "empty"  # nothing (or only the name) was heard
    FALSE_WAKE = "false_wake"  # woke on something that only starts like the name
    NOT_REQUEST = "conversation_end"  # the TV or someone else, in the conversation window
    NOISE = "noise"  # noise transcribed as words: not worth a call to Claude
    CONTINUE = "continue"  # left halfway ("apri Chrome e cerca..."): listen for the rest
    ASK = "ask"  # Claude guessed the request, not surely enough: "Hai detto «...»?"


@dataclass(frozen=True)
class Decision:
    kind: Kind
    text: str  # what the responder gets
    reason: str = ""  # why a phrase is dropped, or why its text was changed
    named: bool = False  # the wake audio held the name, though the transcript may not

    @property
    def dropped(self) -> bool:
        return self.kind not in (Kind.ANSWER, Kind.RELISTEN, Kind.CONTINUE, Kind.ASK)


# The drops a misheard command can hide in: a false wake, a phrase that did not look addressed
# to Claudio, noise Whisper was unsure of. Never the echo of Claudio's own voice, a voice far
# from the microphone ("quiet"), silence or Whisper's own prompt: not the user talking to Claudio.
GUESSED_DROPS = frozenset({Kind.FALSE_WAKE, Kind.NOT_REQUEST, Kind.NOISE})
# "others_talking": while a video plays its phrases are not worth a guess each.
NEVER_GUESSED = frozenset({"echo", "quiet", "prompt_copy", "too_much_voice", "others_talking"})


@dataclass(frozen=True)
class Doubt:
    """A phrase about to be dropped, with what is known about how it was said: Claude is
    asked whether it is a command Whisper misheard (brain/guess.py)."""

    text: str
    reason: str  # why it was about to be dropped (Decision.reason)
    alternatives: tuple[str, ...] = ()  # Whisper's other guesses (the closed list's n-best)
    wake_word: str = ""  # the wake word model, CONVERSATION or BARGE_IN
    wake_score: float = 0.0
    name_heard: bool = False  # the name, even misheard ("l'audio"), at the start
    close: bool | None = None  # loud, at the microphone (None: the level is not known)
    logprob: float | None = None  # Whisper's lowest segment confidence (None: not known)
    said_before: str = ""  # Claudio's reply just before (the conversation window)


@dataclass(frozen=True)
class Guess:
    """Claude's reading of a Doubt: what the user most likely said to Claudio ("" = nothing,
    it was the TV or noise), how likely, and the local command it is, if one."""

    said: str
    probability: float
    command: str = ""
    why: str = ""


class Verdict(enum.StrEnum):
    ACT = "act"  # sure enough: the guessed request is answered at once
    ASK = "ask"  # "Hai detto «...»?" first; a yes answers it
    DROP = "drop"  # dropped, as without the guess


@dataclass(frozen=True)
class Recovery:
    """What became of a Doubt: the verdict, the request to answer (or to ask about), the
    question to say for ASK ("Hai detto: ...?") and the figures for metrics.jsonl (guess,
    probability, time, cost)."""

    verdict: Verdict
    said: str = ""
    info: dict[str, Any] = field(default_factory=dict)
    question: str = ""


# The actions of the commands a recovered phrase is never done on alone, however sure:
# switching Claudio off or on, closing it (30/10: "spegniti" is always asked).
ALWAYS_ASKED = frozenset({"system"})
# ...and the ones never asked about: "Hai detto: basta?" keeps talking to someone who wants
# silence, and a wrong "basta" only ends the conversation (30/10: it stops at once).
NEVER_ASKED = frozenset({"stop"})


def asked_or_done(sure: bool, action: str) -> Verdict:
    """ASK or ACT for a recovered command worth answering: `sure` decides, except for the
    actions always asked (ALWAYS_ASKED) and never asked (NEVER_ASKED)."""
    if action in ALWAYS_ASKED:
        return Verdict.ASK
    return Verdict.ACT if sure or action in NEVER_ASKED else Verdict.ASK


def verdict(
    guess: Guess | None, doubt: Doubt, act_at: float, ask_at: float, action: str = ""
) -> Verdict:
    """What Claudio does with Claude's guess of a command with this `action`. A voice far
    from the microphone (the TV) is never acted on; below ask_at the phrase is dropped."""
    if guess is None or not guess.said.strip() or guess.probability < ask_at:
        return Verdict.DROP
    if doubt.close is False:
        return Verdict.DROP
    return asked_or_done(guess.probability >= act_at, action)


@dataclass(frozen=True)
class Heard:
    """What is known about a phrase besides its text."""

    # the wake word model, CONVERSATION, BARGE_IN, ANYWHERE, FOLLOW_UP or "typed"
    wake_word: str
    relistened: bool = False  # the request after a phrase that was only the wake word
    name_sure: bool = True  # the lone name passed the weakest-segment gate (set by the Assistant)
    second_chance: bool = False  # Whisper already heard the name in a near miss
    name_heard: bool = False  # Whisper heard the name in the wake word audio itself
    name_scored: bool = False  # woke on the forced score of the name: Whisper wrote no name
    speech_dbfs: float | None = None  # loudest 32 ms of speech; None: not measured
    segments: Sequence[Segment] = ()  # empty: Whisper's confidence is not known
    continued: bool = False  # already waited once for the rest of a phrase left halfway
    cut: bool = False  # ended at max_utterance_s: the voice went on
    deaf_voice_ms: int = 0  # voice the window heard while deaf, before an answer (0: none)
    # dB under the request that led to the question, both before the gain; None: not known
    below_request_db: float | None = None
    voice_ms: int | None = None  # Silero's voice in the phrase; None: not measured
    prompt: str = ""  # Whisper's prompt for this phrase, the names on the PC included
    over_question: bool = False  # it began over CLAUDIO's question: part of it may be its echo
    others_talking: bool = False  # in this session Claude has just met a phrase with silence


# Measured: copies of the prompt had 63-384 ms of voice for 5 words, said for real 928-1760 ms.
PROMPT_COPY_MS_PER_WORD = 120
# Far too much voice for the words: 811-2,566 ms each where Whisper invented them (02, 22 and
# 23/12, a video). The user's requests of five words or more: 561 at most, and one at 1,014 that
# Whisper was sure of.
SLOW_MS_PER_WORD = 700


def prompt_copy(text: str, heard: Heard) -> bool:
    """Whisper wrote a sentence of its own prompt on audio that says something else: near-silent
    (14/11: 0.8 s at -33 dBFS became "Ehi Claudio, che ore sono?") or 13 s of a video (22/12).
    The voice is too short, or too long, for those words; too long only in the session, where
    nobody was heard to call him. Nothing, or the name alone, is never
    one: it still waits for the request."""
    said = normalize(text, drop_fillers=False)
    sentences = {normalize(s, drop_fillers=False) for s in re.split(r"[.?!]", heard.prompt)}
    if not said or only_wake_words(text) or said not in sentences or heard.voice_ms is None:
        return False
    ms_per_word = heard.voice_ms / words(text)
    too_long = heard.wake_word == CONVERSATION and ms_per_word > SLOW_MS_PER_WORD
    return ms_per_word < PROMPT_COPY_MS_PER_WORD or too_long


# Whisper's no_speech_prob under this: somebody spoke. The noises written as words after a name
# (seven, 01-22/12) had 0.129 or more, a true request with digits 0.006 and one cut short
# ("Claudio, nomi...", 06/12) 0.035.
SURELY_SPEECH = 0.05


def surely_called(text: str, heard: Heard) -> bool:
    """Whisper heard the name and is sure that somebody spoke: its doubt is about the words
    ("Quanto fa 17x23?", 22/12), and Claude is told of it."""
    named = heard.name_heard or heard.second_chance or heard_wake_word(text)
    return named and all(s.no_speech_prob < SURELY_SPEECH for s in heard.segments)


def answer_close(heard: Heard, noise: NoiseSettings) -> bool:
    """Said close to the microphone: not far below the request of the same conversation, else
    (no request level) not under the fixed floor. Unmeasured counts as close."""
    if heard.below_request_db is not None:
        return heard.below_request_db <= noise.answer_below_request_db
    return heard.speech_dbfs is None or heard.speech_dbfs >= noise.answer_min_dbfs


@dataclass
class RequestFilter:
    """The rules, with their settings. The Assistant exposes the settings as its own
    attributes (tests and __main__ set them there)."""

    verify_wake: bool = False
    # None: Claude is off, the conversation window keeps only the local commands.
    claude_min_words: int | None = None
    only_addressed: bool = True
    closed_list_max_words: int = 0  # 0: no limit
    noise: NoiseSettings | None = None  # None: noise is never judged
    continue_incomplete: bool = False  # a phrase left halfway waits for its end

    # -- before decide(): is another Whisper pass worth it? --

    def wants_closed_list(self, text: str, responder: Responder) -> bool:
        """Ask Whisper for its n-best: not understood, short and not a question. Whisper
        writes the "?" only on questions, and those are for Claude (~100 ms saved)."""
        return (
            bool(text)
            and not only_wake_words(text)
            and not text.rstrip().endswith("?")
            and not responder.awaiting
            and not (self.closed_list_max_words and words(text) > self.closed_list_max_words)
            and not responder.understands(text)
        )

    # -- the decision --

    def decide(self, text: str, heard: Heard, responder: Responder) -> Decision:
        """A FALSE_WAKE may still be a request said after a pause: the Assistant lets Whisper
        listen to the wake word itself and, if the name is there, decides again with
        name_heard. While a question is open, a yes or no that carries the name ("No,
        Claudio.") is the answer, not the name alone."""
        if self._unnamed_after_silence(text, heard, responder):
            # It never confirms: a phrase that begins with a "no" cancels, another request is
            # answered, the rest is for others and the action keeps waiting.
            if begins_with_no(text) or (
                not prompt_copy(text, heard)
                and not self.noise_cause(text, heard)
                and not self._for_others(text, heard, responder)
                and not responder.confirms(text)
                and self.is_request(text, responder)
            ):
                return Decision(Kind.ANSWER, text)
            return Decision(Kind.NOT_REQUEST, text, "name_needed")
        if prompt_copy(text, heard):  # with a question waiting, Claudio asks it again
            if responder.awaiting and not responder.name_needed:
                return Decision(Kind.ANSWER, "", "prompt_copy")
            return Decision(Kind.NOISE, text, "prompt_copy")
        # An invented or far "Claudio" is not the name the action waits for: even as an unclear
        # answer it would count, and the next "sì" of the video would run the action.
        if (
            responder.name_needed
            and parse_answer(text) is not Answer.NO
            and (cause := self._not_from_here(text, heard))
        ):
            return Decision(Kind.NOISE, text, cause)
        if self._unnamed_answer(text, heard, responder):
            return Decision(Kind.FALSE_WAKE, text, "name_not_heard")
        if self._is_answer(text, responder):  # "No, Claudio." is a no, not the name alone
            return self._answer(text, heard)
        if heard.name_scored and not heard.relistened and unclear(text):  # the request is next
            return Decision(Kind.RELISTEN, text)
        # "Ok, grazie, Claudio." closes the session: only courtesies before the name, yet no call.
        only_name = only_wake_words(text) and not says_ok_grazie(text)
        if only_name and self._relistens(text, heard, responder):
            return Decision(Kind.RELISTEN, text)
        if only_name and self._false_wake(text, heard, responder):  # a lone "Ehi!"
            return Decision(Kind.FALSE_WAKE, text, "name_not_heard")
        if not text or only_name:
            return Decision(Kind.EMPTY, text)
        if self._false_wake(text, heard, responder):
            return Decision(Kind.FALSE_WAKE, text, "name_not_heard")
        if responder.awaiting:
            return self._answer(text, heard)
        if self._for_others(text, heard, responder):
            return Decision(Kind.NOT_REQUEST, text, "others_talking")
        # Whisper puts a full stop where the voice was cut; what makes it a request may follow.
        # No action waits here: the phrase heard whole has fewer figures to be judged by.
        may_wait = self.continue_incomplete and not heard.continued
        cut = may_wait and heard.cut
        in_session = heard.wake_word == CONVERSATION
        if in_session and not cut and not self.is_request(text, responder):
            return Decision(Kind.NOT_REQUEST, text, "not_a_request")
        if (cause := self.noise_cause(text, heard)) and not responder.understands(text):
            return Decision(Kind.NOISE, text, cause)
        if cut:
            return Decision(Kind.CONTINUE, text, "cut")
        if (
            may_wait
            and incomplete(text)
            and (normalize(text) in BEGINNINGS or not responder.understands(text))
        ):
            return Decision(Kind.CONTINUE, text, "incomplete")
        return Decision(Kind.ANSWER, text)

    @staticmethod
    def _unnamed_after_silence(text: str, heard: Heard, responder: Responder) -> bool:
        """The action needs the name and this phrase, heard while already listening (or after
        a lone greeting), does not carry it."""
        return (
            responder.name_needed
            and (heard.relistened or heard.wake_word in (CONVERSATION, BARGE_IN, FOLLOW_UP))
            and not (heard.name_heard or heard.second_chance or heard_wake_word(text))
        )

    @staticmethod
    def _for_others(text: str, heard: Heard, responder: Responder) -> bool:
        """Somebody else is talking in the room (22/12: Claude answered 10 phrases of a
        video out of 25): until the session ends only the name, or a command, is for him."""
        return (
            heard.others_talking
            and heard.wake_word == CONVERSATION
            and not heard.relistened
            and not heard_wake_word(text)
            and not responder.understands(text)
        )

    @staticmethod
    def _is_answer(text: str, responder: Responder) -> bool:
        return responder.awaiting and parse_answer(text) is not Answer.UNCLEAR

    @staticmethod
    def _relistens(text: str, heard: Heard, responder: Responder) -> bool:
        """Only the wake word: the request is still to come, listened for once. A lone greeting
        is not the name (18/11 21:54:05: hey_claudio 0.69 on "Ehi!", and the phrase after it
        went to Claude): it listens again only while a question is open. While CLAUDIO already
        listens (the conversation window, a barge-in) the name is a new call, every time it is
        said (19/11 15:56:54: "Claudio?" said again was an empty request)."""
        if heard.wake_word in (CONVERSATION, BARGE_IN) and heard_wake_word(text):
            return True
        return not heard.relistened and (heard_wake_word(text) or responder.awaiting)

    def is_request(self, text: str, responder: Responder) -> bool:
        """Heard in the conversation window: a command, or (with Claude) a phrase that sounds
        addressed to Claudio, short ones too when they say the name. The TV's "e poi gli ho
        detto di no" is not: it costs nothing."""
        if responder.understands(text):
            return True
        asked = responder.asked_question and not responder.name_needed
        if self.claude_min_words is not None and asked:
            return True  # Claude asked "da dove parti?": "Milano." is the answer
        if self.claude_min_words is None:
            return False
        if words(text) < self.claude_min_words:
            # "Allora scrivi." (23/10) and "Claudio QDT." (26/10): dropped, now answered.
            return short_request(text) or heard_wake_word(text)
        return not self.only_addressed or addressed_to_claudio(text)

    def noise_cause(self, text: str, heard: Heard) -> str:
        """ "quiet" (nobody near the microphone), "unsure" (a short phrase Whisper was unsure
        of from start to end), "too_much_voice" (a longer one, on audio that lasts far more
        than its words) or "" (speech). Without figures nothing is judged."""
        noise = self.noise
        if noise is None or not noise.enabled:
            return ""
        if heard.speech_dbfs is not None and heard.speech_dbfs < noise.min_speech_dbfs:
            return "quiet"
        unsure = bool(heard.segments) and all(
            s.no_speech_prob > noise.no_speech_prob or s.avg_logprob < noise.avg_logprob
            for s in heard.segments
        )
        if not unsure:
            return ""
        if words(text) <= noise.max_words:
            return "" if surely_called(text, heard) else "unsure"
        if heard.voice_ms is None:
            return ""
        # "123456" is one word, and takes two seconds: each digit counts too.
        said = words(text) + sum(c.isdigit() for c in text)
        return "too_much_voice" if heard.voice_ms / said > SLOW_MS_PER_WORD else ""

    def _not_from_here(self, text: str, heard: Heard) -> str:
        """Why a phrase cannot be the user's answer: made up, or said far away. "" if it can."""
        if self.noise_cause(text, heard) == "too_much_voice":
            return "too_much_voice"
        noise = self.noise
        judged = noise is not None and noise.enabled and not answer_close(heard, noise)
        return "quiet" if judged else ""

    def _answer(self, text: str, heard: Heard) -> Decision:
        """The answer to "Confermi?": one said far from the microphone (the TV's "sì"), one whose
        head was lost while deaf ("no, aspetta" heard from "aspetta") or a yes Whisper is unsure
        of is passed on as nothing, so the action is not run: Claudio asks once more. So is a "ho
        detto X" begun over the question: it may be "Hai detto: X?" heard back. A no is a
        no whatever was lost before it, but only the no: the rest may be half a request."""
        if heard.over_question and after_i_said(text) and parse_answer(text) is not Answer.NO:
            return Decision(Kind.ANSWER, "", "over_question")
        noise = self.noise
        if noise is None or not noise.enabled:
            return Decision(Kind.ANSWER, text)
        if (
            self.noise_cause(text, heard) == "too_much_voice"
            and parse_answer(text) is not Answer.NO
        ):
            return Decision(Kind.ANSWER, "", "too_much_voice")
        if not answer_close(heard, noise):
            return Decision(Kind.ANSWER, "", "quiet_answer")
        if heard.deaf_voice_ms >= noise.answer_deaf_voice_ms:
            if parse_answer(text) is Answer.NO:
                return Decision(Kind.ANSWER, "no")
            return Decision(Kind.ANSWER, "", "deaf_answer")
        weakest = min((s.avg_logprob for s in heard.segments), default=0.0)
        floor = noise.answer_min_logprob
        yes = parse_answer(text) is Answer.YES or bool(after_i_said(text))
        if floor is not None and weakest < floor and yes:
            return Decision(Kind.ANSWER, "", "unsure_yes")  # a no, even weak, is a no
        return Decision(Kind.ANSWER, text)

    def _unnamed_answer(self, text: str, heard: Heard, responder: Responder) -> bool:
        """A question waits for its yes (it outlives the silence), and a new wake detection
        brings a phrase without the name: noise woke the detector, and a "sì" from the TV
        must not run the action. The window right after the question needs no name."""
        return (
            self.verify_wake
            and responder.awaiting
            and heard.wake_word not in (CONVERSATION, BARGE_IN, FOLLOW_UP)
            and not (
                heard.name_heard or heard.second_chance or (heard.relistened and heard.name_sure)
            )
            and not heard_wake_word(text)
            and not wake_confirmed(text, False)
        )

    def _false_wake(self, text: str, heard: Heard, responder: Responder) -> bool:
        """Only a real wake word detection is judged: not the conversation window, not a
        yes/no answer, not a second chance (Whisper already heard the name), not the request
        after a lone wake word (the name was in the phrase before) and not a short answer to
        a question Claude just asked (26/10: "Confermo." said after the window had closed
        woke the detector and was thrown away)."""
        if (
            not self.verify_wake
            or heard.name_heard
            or heard.wake_word in (CONVERSATION, BARGE_IN)
            or responder.awaiting
            or heard.second_chance
            or heard.relistened
            or (responder.answer_expected and words(text) <= ANSWER_MAX_WORDS)
        ):
            return False
        return not wake_confirmed(text, responder.understands(text))


# Question words: alone they ask nothing, so a lone one is not a request.
QUESTION_STARTS = frozenset(
    [
        "perche",
        "come",
        "cosa",
        "chi",
        "dove",
        "quando",
        "quale",
        "quanto",
        "why",
        "how",
        "what",
        "who",
        "where",
        "when",
        "which",
    ]
)

# How a follow-up request to Claudio usually starts: a request verb or a question word.
REQUEST_STARTS = (
    frozenset(
        [
            "dimmi",
            "spiegami",
            "raccontami",
            "descrivimi",
            "dammi",
            "fammi",
            "consigliami",
            "suggeriscimi",
            "traduci",
            "calcola",
            "elenca",
            "riassumi",
            "continua",
            "aiutami",
            "scrivi",
            "scrivila",
            "scrivilo",
            "scrivimi",
            "apri",
            "aprila",
            "aprilo",
            "chiudi",
            "cerca",
            "trova",
            "leggi",
            "leggimi",
            # What he does on the PC (22/12: "Premi invio." was dropped twice).
            "premi",
            "digita",
            "incolla",
            "copia",
            "invia",
            "sposta",
            "esegui",
            "avvia",
            "lancia",
            "salva",
            "mostrami",
            "fallo",
            "procedi",
            "tell",
            "explain",
            "describe",
            "give",
            "show",
            "recommend",
            "suggest",
            "translate",
            "calculate",
            "list",
            "summarize",
            "continue",
            "help",
            "write",
            "open",
            "close",
            "find",
            "read",
            "look",
        ]
    )
    | QUESTION_STARTS
)


QUESTION_TAIL_CHARS = 60  # a "?" this close to the end of a reply asks something


def asks_something(reply: str) -> bool:
    """Claudio's reply asks the user something: a "?" at its end, maybe followed by a short
    sentence ("Che tema vuoi? Dimmelo e la scrivo.")."""
    return "?" in reply.rstrip()[-QUESTION_TAIL_CHARS:]


def addressed_to_claudio(text: str) -> bool:
    """A question (Whisper writes the "?"), a request verb at the start ("dimmi di più") or
    the name: worth asking Claude without the wake word."""
    tokens = normalize(text, drop_fillers=False).split()
    return (
        text.rstrip().endswith("?")
        or (bool(tokens) and tokens[0] in REQUEST_STARTS)
        or heard_wake_word(text)
    )


def short_request(text: str) -> bool:
    """A request verb after the fillers, even alone ("Scrivi."); a question word needs
    two words ("Come mai?", not "Cosa?")."""
    tokens = normalize(text, drop_fillers=True).split()
    return (
        bool(tokens)
        and tokens[0] in REQUEST_STARTS
        and (words(text) >= 2 or tokens[0] not in QUESTION_STARTS)
    )


def words(text: str) -> int:
    return len(normalize(text, drop_fillers=False).split())


# A phrase ending on one of these is not finished: "apri Chrome e cerca", "metti la".
DANGLING_WORDS = frozenset(
    {"e", "o", "oppure", "ma", "poi", "di", "del", "della", "dei", "delle", "a", "al", "alla"}
    | {"da", "dal", "dalla", "in", "nel", "nella", "con", "su", "sul", "sulla", "per", "tra"}
    | {"fra", "il", "lo", "la", "i", "gli", "le", "un", "uno", "una", "che", "cerca", "apri"}
    | {"scrivi", "digita", "metti", "chiama", "and", "or", "the", "to", "of", "for", "with"}
    | {"search", "open", "type"}
)
TRAILING_DOTS = ("...", "…")
# Commands that are also how a longer request starts: "Chiudi..." waits for what to close.
BEGINNINGS = frozenset({"chiudi"})


def incomplete(text: str) -> bool:
    """Whisper's "..." where the voice trailed off, or a last word that needs more after it:
    on 26/10 "Apri Chrome e cerca..." (twice) and "Dimmi..." were cut by a pause while the user
    thought of the words. A question ("?") is complete."""
    stripped = text.rstrip()
    if stripped.endswith(TRAILING_DOTS):
        return True
    if stripped.endswith("?"):
        return False
    tokens = normalize(text, drop_fillers=False).split()
    return len(tokens) >= 2 and tokens[-1] in DANGLING_WORDS


# Sounds Whisper writes for a cough, a breath or the TV ("Mm-hmm.", "Ehm"): not words.
INTERJECTIONS = frozenset(
    {"mm", "mmm", "mmh", "mh", "mhm", "hm", "hmm", "hmmm", "uh", "huh", "um", "uhm", "ehm"}
    | {"eh", "ah", "oh", "uhh", "ahh", "ohh"}
)


def content_words(text: str) -> int:
    """The words in `text` that are not interjections: "Mm-hmm." has none."""
    return sum(w not in INTERJECTIONS for w in normalize(text, drop_fillers=False).split())


# CLAUDIO's own voice heard again through the speakers, as Whisper writes it: rarely the same
# words ("dell'universo è in linea" -> "dell'università e
# lì", "il grande mistero" -> "che grande vista": logs of 26/10).
ECHO_SHARE = 0.6  # this share of the heard words sounds like words of the reply
ECHO_WORD = 75  # rapidfuzz ratio of a heard word to a reply word: the same word, misheard
ECHO_PHRASE = 77  # partial_ratio of three or more heard words to the reply: a piece of it
ECHO_MIN_CHARS = 4  # shorter words ("e", "il", "lì") are in every reply: they say nothing


def echo_of(text: str, reply: str) -> bool:
    """`text`, heard while the reply was spoken, is the reply itself coming back into the
    microphone: most of its words sound like the reply's, or it is a misheard piece of it.
    The name is the user talking to CLAUDIO, unless the reply says it too."""
    from rapidfuzz import fuzz

    heard = normalize(text, drop_fillers=False).split()
    said = normalize(reply, drop_fillers=False).split()
    if not heard or not said:
        return False
    if heard_wake_word(text) and not heard_wake_word(reply):
        return False
    vocabulary = set(said)
    long_words = [w for w in vocabulary if len(w) >= ECHO_MIN_CHARS]
    checked = [w for w in heard if len(w) >= ECHO_MIN_CHARS] or heard
    alike = sum(
        w in vocabulary or any(fuzz.ratio(w, r) >= ECHO_WORD for r in long_words) for w in checked
    )
    if alike / len(checked) >= ECHO_SHARE:
        return True
    return len(heard) >= 3 and fuzz.partial_ratio(" ".join(heard), " ".join(said)) >= ECHO_PHRASE

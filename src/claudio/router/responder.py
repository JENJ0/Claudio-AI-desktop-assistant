"""The responder: local commands first (free), then `fallback` (Claude, Phase 2) for what no
command understands."""

from __future__ import annotations

import contextlib
import logging
import sqlite3
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol

from claudio.config import (
    ERROR_REPLY,
    UNKNOWN_REPLY,
    GuessSettings,
)
from claudio.echo import WORD_SHARE, word_share
from claudio.intake import (
    NEVER_ASKED,
    Doubt,
    Guess,
    Hearing,
    Recovery,
    Verdict,
    asks_something,
    verdict,
)
from claudio.router.actions import NO_WINDOW, ActionRunner, Target
from claudio.router.matcher import Command, CommandMatcher, Match, Near
from claudio.router.normalizer import (
    after_i_said,
    after_wake_word,
    extract_number,
    heard_wake_word,
    is_wake_word,
    loses_not,
    normalize,
    said_in,
    strip_wake_words,
)
from claudio.safety.confirmation import (
    ACTION_TTL_S,
    ASK_AGAIN,
    ASK_AGAIN_EXPLICIT,
    ASK_FOR_THE_WORD,
    CANCELLED,
    HERE_IT_IS,
    LEVEL_CONFIRM,
    LEVEL_EXPLICIT,
    LEVEL_SAFE,
    NEEDS_THE_WORD,
    NO_WORDS,
    NOT_UNDERSTOOD,
    YES_WORDS,
    Answer,
    Pending,
    begins_with_no,
    has_question_mark,
    parse_answer,
    question,
    says_ok_grazie,
    wrong_word,
)
from claudio.system import HIDDEN, ON
from claudio.tts.sentence_splitter import joined_reply
from claudio.wakeword.verifier import after_clipped_name

if TYPE_CHECKING:
    from claudio.memory.voice import MemoryVoice

log = logging.getLogger(__name__)

END_SESSION = "end_session"  # the stop command that also closes the listening session
# The routes whose reply Claude is told about (not the memory, a guess, repeat or stop).
NOTED_ROUTES = frozenset({"local", "confirm", "confirmed", "refused"})
ALSO_AN_ANSWER = "close_panel"  # "chiudi" after a question of Claude's ("La chiudo?") is for him
ANSWER_WINDOW_S = 45.0  # then the question is old: a phrase without the name is not its answer


class Fallback(Protocol):
    """Asked with the request: Claude's reply, streamed. `confirmed`: the user already said yes."""

    def __call__(self, text: str, confirmed: bool = ...) -> AsyncGenerator[str, None]: ...


# Claude's guess of what the user said (brain/guess.py), given the closest commands.
GuessCall = Callable[[Doubt, Sequence[Near]], Awaitable[Guess | None]]

# Claude guessed the request without being sure: Claudio asks before answering it.
DID_YOU_SAY = "Hai detto: {text}?"
NOT_THAT = "Va bene, lascio stare."
ANOTHER_WINDOW = "Ora davanti c'è un'altra finestra: non chiudo niente."
MEMORY_ERROR = "Non riesco a usare la memoria in questo momento."


@dataclass(frozen=True)
class Proposal:
    """A guessed request waiting for the user's yes ("Hai detto: alza il volume?")."""

    text: str
    question: str  # as said: its echo is not an answer
    target: Target | None = None  # the window in front then: the yes is for that one


@dataclass(frozen=True)
class Asked:
    """The last question about an action. "Ho detto X" about the same one is its yes, also when
    the yes itself was lost and the question is over (22/12)."""

    match: Match | None  # the local command; None: an action of Claude's
    request: str  # what was asked for, as understood
    level: int
    at: float
    target: Target | None = None  # the window a local command was about
    name_needed: bool = False  # silence followed: from then on only with the name


class LocalResponder:
    def __init__(
        self,
        matcher: CommandMatcher,
        actions: ActionRunner,
        unknown_reply: str | None = None,
        error_reply: str | None = None,
        fallback: Fallback | None = None,
        fallback_info: Callable[[], dict[str, Any]] | None = None,
        on_prepare: Callable[[], None] | None = None,
        fallback_awaiting: Callable[[], bool] | None = None,
        fallback_question: Callable[[], tuple[str, int] | None] | None = None,
        fallback_cancel: Callable[[bool], None] | None = None,
        fallback_repeats: Callable[[str], bool] | None = None,
        fallback_stop: Callable[[], None] | None = None,
        fallback_note: Callable[[str, str], None] | None = None,
        fallback_cut: Callable[[Sequence[str], object | None], object | None] | None = None,
        fallback_dropped: Callable[[object | None], bool] | None = None,
        fallback_heard: Callable[[Hearing], None] | None = None,
        fallback_shown: Callable[[], None] | None = None,
        fallback_guess: GuessCall | None = None,
        fallback_guess_info: Callable[[], dict[str, Any]] | None = None,
        guess: GuessSettings | None = None,
        clock: Callable[[], float] = time.monotonic,
        memory: MemoryVoice | None = None,
        private_words: Sequence[str] = (),
    ) -> None:
        self.private_words = private_words  # a window with one of these is never named aloud
        self.matcher = matcher
        self.actions = actions
        self.unknown_reply = unknown_reply or UNKNOWN_REPLY
        self.error_reply = error_reply or ERROR_REPLY
        self.fallback = fallback  # None: "Questo non lo so ancora fare"
        self.fallback_info = fallback_info  # details of the last fallback call, for the metrics
        self.on_prepare = on_prepare  # a request is coming: get ready (Claude's connection)
        # Claude asked "Confermi?" before a PC action: the next phrase is its answer.
        self.fallback_awaiting = fallback_awaiting
        self.fallback_question = fallback_question  # that question as said, and its level
        self.fallback_cancel = fallback_cancel
        self.fallback_repeats = fallback_repeats  # the phrase says Claude's waiting command again
        self.fallback_stop = fallback_stop  # a new request cut Claude's reply: it no longer acts
        # A local command answered: Claude's history gets (request, reply), see NOTED_ROUTES.
        self.fallback_note = fallback_note
        self.fallback_cut = fallback_cut  # Claude's reply was cut: what was heard of it
        self.fallback_dropped = fallback_dropped  # that cut reply's action was stopped
        # "continua" has something to say again (set by the Assistant): else it goes to Claude.
        self.can_resume: Callable[[], bool] | None = None
        # "segna errore" copies the last phrase heard (set by the Assistant): False, there is none.
        self.mark_error: Callable[[], bool] | None = None
        self.claude_replied = False  # the reply being spoken came from Claude
        self.fallback_heard = fallback_heard  # how sure Whisper was, for Claude's next request
        self.fallback_shown = fallback_shown  # its command is shown again: a full minute to read
        # A phrase about to be dropped that sounds like a command: Claude guesses what the user
        # said (None: dropped as always). `guess` holds the thresholds.
        self.fallback_guess = fallback_guess
        self.fallback_guess_info = fallback_guess_info
        self.guess_settings = guess or GuessSettings()
        self._proposal: Proposal | None = None  # "Hai detto: ...?" waiting for its yes
        self.last_route: dict[str, Any] = {}
        self._pending: Pending | None = None  # a level 2-3 action waiting for its yes
        self._last_asked: Asked | None = None
        self._last_reply: str | None = None  # for "ripeti"
        self.clock = clock
        self._last_reply_at = -float("inf")
        # "ricordati che...", "dimentica...", "cosa ricordi di...": free text, understood
        # before any command (None: no long-term memory).
        self.memory = memory
        self._addressed = True  # the next request was said with the wake word (or typed)
        self._name_needed = False  # silence followed the question: see name_needed

    def prepare(self) -> None:
        """The user started speaking to Claudio: whatever the request needs can get ready now.
        Never raises: a slow or failed preparation only loses the head start."""
        system = self.actions.system
        if self.on_prepare is None or system.off:
            return
        try:
            self.on_prepare()
        except Exception:
            log.exception("Preparazione della risposta non riuscita")

    def understands(self, text: str, memory: bool = True) -> bool:
        """A local command matches `text`, or it is a memory request: no closed
        list or guess may turn "dimentica Anna" into another command, and it is a request also
        in the conversation window. memory=False: commands
        only (words said over a reply need the name to be a memory request). While CLAUDIO
        is off only "accenditi" counts: no other command nor memory request is answered."""
        match = self.matcher.match(text)
        if self.actions.system.off:
            return _turns_on(match)
        if says_ok_grazie(text):
            return True
        if memory and self.memory is not None and self.memory.understands(text):
            return True
        return match is not None or self.is_stop(text)  # also "basta, basta"

    def keeps_verb(self, heard: str, candidate: str) -> bool:
        """A closed list correction never loses a "non", unless it is a stop, nor changes the verb:
        the command `candidate` matches has its verb in `heard` ("chiudi chrome" never becomes
        "apri chrome"). A candidate no command matches (a memory request) passes, as before.
        While CLAUDIO is off the only candidate understood is "accenditi", which the closed list
        is there to find (30/10: "Grazie a te." was heard, "Dai, accenditi." was the second
        guess): it passes."""
        if self.actions.system.off:
            return True
        if loses_not(heard, candidate) and not self.is_stop(candidate):
            return False
        match = self.matcher.match(candidate)
        return match is None or self.matcher.verb_heard(heard, match.command)

    def is_stop(self, text: str) -> bool:
        """`text` is only "basta" / "stop", or a phrase to Claudio ending with
        it (the matcher's rule): said while CLAUDIO speaks, it interrupts. Repeated words count
        once ("basta, basta")."""
        return self._stop_match(text) is not None

    def closes_session(self, text: str) -> bool:
        """`text` closes the listening session, also when said over the reply: "ok, grazie", or
        a stop of the `end_session` command ("fermati"). Any other stop only interrupts there."""
        if says_ok_grazie(text):
            return True
        match = self._stop_match(text)
        return match is not None and match.command.id == END_SESSION

    def _stop_match(self, text: str) -> Match | None:
        words = normalize(text, drop_fillers=False).split()
        deduped = " ".join(w for i, w in enumerate(words) if i == 0 or w != words[i - 1])
        for candidate in {text, deduped}:
            match = self.matcher.match(candidate)
            if match is not None and match.command.action == "stop":
                return match
        return None

    def is_resume(self, text: str) -> bool:
        """`text` is "continua" / "riprendi" (exact phrases): said while CLAUDIO speaks, it asks
        to go on, with what is playing or with an older reply still waiting."""
        match = self.matcher.match(text)
        return match is not None and match.command.action == "resume"

    @property
    def awaiting(self) -> bool:
        """True after a confirmation question: the assistant listens again, no wake word."""
        return self.needs_voice or (self.memory is not None and self.memory.awaiting)

    @property
    def needs_voice(self) -> bool:
        """An action waits for a spoken yes (never given in the chat window). The memory's
        question ("Quale dimentico?") is not one: it can be answered by typing too."""
        return self._pending_open() or self._proposal is not None or self._fallback_waits()

    @property
    def yes_with_name(self) -> str:
        """What the action that waits wants to hear after the name, once the name is needed: for
        the bar, that says it. "" when the yes alone is enough, or nothing waits. A command never
        seen is read first: "apri la chat"."""
        if not self.name_needed:
            return ""
        if self._waiting_level() < LEVEL_EXPLICIT:
            return "sì"
        chat = self.actions.chat
        return "apri la chat" if chat is not None and chat.hides_command else "confermo"

    def _waiting_level(self) -> int:
        if self._pending is not None:
            return self._pending.level
        asked = None
        if self._proposal is None and self.fallback_question is not None:
            asked = self.fallback_question()
        return asked[1] if asked is not None else LEVEL_CONFIRM

    @property
    def name_needed(self) -> bool:
        """An action waits and its answer window went by in silence: from then on only a
        phrase said with the name confirms it (the TV's "sì" must not)."""
        return self._name_needed and self.needs_voice

    def name_said(self) -> None:
        """The name alone, surely heard: the answer may follow without it."""
        self._name_needed = False

    def confirms(self, text: str) -> bool:
        """`text`, said without the name, could be taken for the yes of the waiting action:
        a yes word first, a clear yes, a "no" that does not begin the phrase ("va bene, non c'è
        problema": as a request it would open the question again), or Claude's command said again
        (a local one is asked about again: _without_name). A stop never does, nor "ok, grazie"."""
        if begins_with_no(text) or says_ok_grazie(text) or self._stop_match(text) is not None:
            return False
        words = strip_wake_words(normalize(text, drop_fillers=False).split())
        if not words or words[0] in YES_WORDS or parse_answer(text) is not Answer.UNCLEAR:
            return True
        if self._pending is not None:
            return False
        repeats = self.fallback_repeats
        return self._said_again(text) or (repeats is not None and repeats(text))

    @property
    def question_waiting(self) -> tuple[str, int] | None:
        """The confirmation question an action waits on, as it was said, and its level: the
        router's, else Claude's. None: none ("Hai detto: ...?" and the memory's are not one)."""
        if self._pending_open():
            assert self._pending is not None
            return self._asked(self._pending), self._pending.level
        if self._fallback_waits() and self.fallback_question is not None:
            return self.fallback_question()
        return None

    def _note_asked(self, match: Match, target: Target | None) -> None:
        """A question about the local command `match` is being asked."""
        phrase, level = match.command.phrases[0], match.command.level
        self._last_asked = Asked(match, phrase, level, self.clock(), target)

    def _said_again(self, text: str) -> bool:
        """`text` is "ho detto X" and X is what the last question was about: a yes to it. Never at
        level 3, nor once the question is old."""
        asked, said = self._last_asked, after_i_said(text)
        if (
            asked is None
            or not said
            or has_question_mark(text)
            or asked.level >= LEVEL_EXPLICIT
            or self.clock() - asked.at >= ACTION_TTL_S
            or parse_answer(text) is Answer.NO
        ):
            return False
        match = self.matcher.match(said)
        if match is not None or asked.match is not None:
            return (
                match is not None and asked.match is not None and _same_command(match, asked.match)
            )
        # The very words: "ho detto scrivi a Marta" puts right a "scrivi a Marco".
        return _words(said) == _words(asked.request)

    def _yes_after_all(self, text: str, named: bool) -> bool:
        """`text` says again what a question now over was about, and nothing changed since: the
        same window, and the name when silence followed the question."""
        asked = self._last_asked
        if asked is None or not self._said_again(text):
            return False
        now = self.actions.target(asked.match) if asked.match is not None else None
        same = (now and now.handle) == (asked.target and asked.target.handle)
        return same and (not asked.name_needed or self._addressed or named or heard_wake_word(text))

    def _pending_open(self) -> bool:
        """A local question was asked less than ACTION_TTL_S ago: it still waits for its yes."""
        pending = self._pending  # once: Whisper's thread reads this too
        return pending is not None and self.clock() - pending.asked < ACTION_TTL_S

    def _asked(self, pending: Pending) -> str:
        """The question `pending` was last asked with."""
        if pending.asked_again:
            return self._ask_again(pending.match, pending.level, pending.wrong)
        return question(pending.match, pending.target, self.private_words)

    def _fallback_waits(self) -> bool:
        return (
            self.fallback is not None
            and self.fallback_awaiting is not None
            and self.fallback_awaiting()
        )

    @property
    def asked_question(self) -> bool:
        """Claude's last reply ended with a question, maybe followed by a short sentence
        ("Che tema vuoi? Dimmelo e la scrivo."): the next phrase is its answer."""
        return (
            self.last_route.get("route") == "claude"
            and self._last_reply is not None
            and asks_something(self._last_reply)
        )

    @property
    def answer_expected(self) -> bool:
        """The question was asked less than ANSWER_WINDOW_S ago (counted from the end of the
        reply's text): "Confermo." after the conversation window closed is still its answer."""
        return self.asked_question and self.clock() - self._last_reply_at <= ANSWER_WINDOW_S

    def heard(self, hearing: Hearing) -> None:
        """How sure Whisper was of the request about to be answered (Claude is told), and
        whether it was said to Claudio (the memory asks first when it was not)."""
        self._addressed = hearing.addressed
        if hearing.typed:  # "ho detto X" is a yes only aloud
            self._last_asked = None
        if self.fallback_heard is not None:
            self.fallback_heard(hearing)

    async def guess(self, doubt: Doubt) -> Recovery | None:
        """A phrase about to be dropped: when it, or one of Whisper's other guesses, sounds
        like a command ([guess] near_floor), Claude says which command the user most likely
        asked and how likely. ASK also arms the question ("Hai detto: ...?"): the next
        phrase is its answer. None when nothing sounds close (no call, no cost), when the
        voice was far from the microphone (never acted on: no call either), when Claude is
        not there or when Claudio is off (only "accenditi" is heard then, for free)."""
        settings = self.guess_settings
        system = self.actions.system
        if (
            self.fallback_guess is None
            or not settings.enabled
            or doubt.close is False
            or system.off
            or self.awaiting
        ):
            return None
        texts = [doubt.text, *doubt.alternatives]
        texts += [rest for t in texts if (rest := after_clipped_name(t))]  # "Audio, alsa..."
        near = self.matcher.nearest(texts, settings.candidates)
        if not near or near[0].score < settings.near_floor:
            return None
        guess = await self.fallback_guess(doubt, near)
        info: dict[str, Any] = dict(self.fallback_guess_info()) if self.fallback_guess_info else {}
        info["guess_near"] = f"{near[0].command.id} {near[0].score:.0f}"
        if guess is None:
            return Recovery(Verdict.DROP, "", info)
        command = self._guessed_command(guess)
        said = self._request_for(guess, command)
        # Only a command is recovered: any other phrase stays dropped, as before.
        action = self._action(command) if command is not None else ""
        result = (
            Verdict.DROP
            if command is None
            else verdict(guess, doubt, settings.act_at, settings.ask_at, action)
        )
        # A verb never heard, or a "non" lost, is asked, however sure Haiku is: "alza" must not
        # be made up.
        if (
            command is not None
            and result is Verdict.ACT
            and action not in NEVER_ASKED
            and (loses_not(doubt.text, said) or not self.matcher.verb_heard(doubt.text, command))
        ):
            result = Verdict.ASK
        info.update(guess=said, guess_p=round(guess.probability, 2), guess_verdict=result.value)
        log.info(
            "Frase incerta %r: forse %r (%d%%, %s) -> %s",
            doubt.text,
            said,
            round(guess.probability * 100),
            guess.why or "-",
            result.value,
            extra={"route": "guess"},
        )
        if result is Verdict.ASK:
            return Recovery(result, said, info, self.propose(said))
        return Recovery(result, said, info)

    def _action(self, command: Command) -> str:
        """The command's action as the verdict sees it. Right after Claude asked something a
        guessed "basta" is asked like any other command: "Pasta." may be the answer to "Che
        piatto vuoi?", and stopping would throw it away."""
        if self.answer_expected and command.action in NEVER_ASKED:
            return ""
        return command.action

    def _guessed_command(self, guess: Guess) -> Command | None:
        """The local command Claude named, or the one its words match ("" said: none)."""
        if guess.command:
            return self.matcher.command(guess.command)
        match = self.matcher.match(guess.said) if guess.said.strip() else None
        return match.command if match else None

    def _request_for(self, guess: Guess, command: Command | None) -> str:
        """What to answer: Claude's words, or (when they do not match the command it named,
        e.g. an exact-only one said differently) that command's own phrase, number kept."""
        said = guess.said.strip()
        if command is None:
            return said
        match = self.matcher.match(said)
        if match is not None and match.command.id == command.id:
            return said
        _, number = extract_number(normalize(said))
        # Claudio asks about it aloud, and his word is "chat", not "barra" (23/12).
        phrase = next((p for p in command.phrases if "chat" in p), command.phrases[0])
        return f"{phrase} {number}" if number is not None else phrase

    def propose(self, text: str) -> str:
        """Claude guessed `text` without being sure: Claudio asks first. The next phrase is
        the answer (awaiting): a yes answers `text` with no second "Confermi?" for a level 2
        command; "no, abbassa il volume" is a new request."""
        question = DID_YOU_SAY.format(text=quoted(text))
        self.claude_replied = False  # a reply of its own, which never goes through respond()
        match = self.matcher.match(text)
        target = self.actions.target(match) if match is not None else None
        self._proposal = Proposal(text, question, target)
        if match is not None:
            self._note_asked(match, target)
        self._name_needed = False  # just asked: an earlier silence is not about it
        self.last_route = {"route": "guess", "guess": text}
        log.info("Chiedo conferma della richiesta dedotta: %r", text, extra={"route": "guess"})
        return question

    def cancel_pending(
        self, silence: bool = False, cut: bool = False, takeover: bool = False
    ) -> None:
        """Nothing was said after the question (or it was not understood as speech). After
        mere `silence` a question (Claude's or the router's) stays armed until it expires, but
        from now on it needs the name (name_needed): the user may answer later with the wake word
        ("Hey Claudio, confermo"). `takeover`: a phrase was said over the reply and answers a
        question next: it stays (either kind)."""
        if silence:
            self._name_needed = True
            if self._last_asked is not None:
                self._last_asked = replace(self._last_asked, name_needed=True)
        if cut:
            self._last_asked = None
        if self._pending is not None and not silence and not takeover:
            log.info(
                "Conferma scaduta: %s non eseguito",
                self._pending.match.command.id,
                extra={"route": "confirm_timeout"},
            )
            self._pending = None
        if self._proposal is not None:
            log.info("Nessuna risposta: %r non eseguito", self._proposal.text)
            self._proposal = None
        if self.fallback_cancel is not None and not silence and not takeover:
            self.fallback_cancel(cut)
        if self.memory is not None:
            # "Quale dimentico?" without an answer, even after mere silence: nothing is
            # forgotten, and a phrase much later is never taken for the answer.
            self.memory.cancel()

    def reply_cut(self, played: Sequence[str], handle: object | None = None) -> object | None:
        """The reply was cut after `played`: Claude's history keeps that much of it. Only a reply
        of Claude's, or the one `handle` (from the first cut) names: None for any other. A
        question of the router's whose last sentence was not among `played` is marked unheard."""
        if handle is None and not self.claude_replied:
            self._disarm_unheard(played)
            return None
        if self.fallback_cut is None:
            return None
        return self.fallback_cut(played, handle)

    def _disarm_unheard(self, played: Sequence[str]) -> None:
        """Like Claude's question: it stays armed, and a yes or no has it said again."""
        pending = self._pending
        if pending is None or not pending.heard:
            return
        if not said_in(self._asked(pending), " ".join(played)):
            self._pending = replace(pending, heard=False)

    def action_dropped(self, handle: object | None) -> bool:
        """The reply `handle` names was cut with an action that never ran."""
        return self.fallback_dropped is not None and self.fallback_dropped(handle)

    def stop_acting(self) -> None:
        """A new request was said over the reply: Claude's stream goes on, for "Dicevo", but
        it runs nothing more and asks nothing."""
        if self.fallback_stop is not None:
            self.fallback_stop()

    async def respond(self, text: str, named: bool = False) -> AsyncIterator[str]:
        """Right after a confirmation question, `text` is its answer. The reply is kept for
        "ripeti". `named`: the wake audio held the name, though `text` does not."""
        parts: list[str] = []
        self.claude_replied = False
        quiet = self._quiet()
        async for chunk in self._respond(text, named=named):
            parts.append(chunk)
            yield chunk
        reply = joined_reply(parts)  # as said: a reply cut at the token limit has no fragment
        if reply and self.last_route.get("command") != "repeat":
            self._last_reply = reply
            self._last_reply_at = self.clock()
            if not quiet and not self._quiet():
                self._note_for_claude(text, reply)

    def _quiet(self) -> bool:
        system = self.actions.system
        return system.off

    def _note_for_claude(self, text: str, reply: str) -> None:
        """Claude's next request sees what a local command just answered, or it would not know
        it happened (and could answer "che ore sono?" differently, or repeat the action)."""
        if self.fallback_note is not None and self.last_route.get("route") in NOTED_ROUTES:
            self.fallback_note(text, reply)

    async def _respond(
        self, text: str, confirmed: bool = False, named: bool = False
    ) -> AsyncIterator[str]:
        """`confirmed`: the user already said yes to this very request ("Hai detto: chiudi la
        finestra?" "Sì"): a level 2 command runs without asking again."""
        answer = self._open_question(text, named)
        if answer is not None:
            async for chunk in answer:
                yield chunk
            return
        confirmed = confirmed or self._yes_after_all(text, named)
        self._last_asked = None  # answered here, or the talk moved on
        match = self.matcher.match(text) or self._stop_match(text)  # also "basta, basta"
        if match and match.command.action == "resume" and not self._has_rest():
            match = None  # nothing to say again: "continua" is a request like any other
        if match and match.command.id == ALSO_AN_ANSWER and self.answer_expected:
            match = None
        if self.actions.system.off and not _turns_on(match):
            self.last_route = {"route": "off"}
            log.info("Spento, ignoro: %r", HIDDEN, extra={"route": "off"})
            return  # off: not even a beep, only "accenditi" is answered
        addressed, self._addressed = self._addressed, True
        if says_ok_grazie(text):  # no command matches it, and it is never Claude's
            self.last_route = {"route": "local", "command": END_SESSION}
            return
        said = self._memory_reply(text, match, addressed)
        if said is not None:
            if said:
                yield said
            return
        if match is None and self.fallback is not None:
            log.info("Non è un comando, chiedo a Claude: %r", text, extra={"route": "claude"})
            async for chunk in self._ask_fallback(text, confirmed):
                yield chunk
            return
        if match is None:
            self.last_route = {"route": "unknown"}
            log.info("Richiesta non riconosciuta: %r", text, extra={"route": "unknown"})
            yield self.unknown_reply
            return
        async for chunk in self._run_command(match, confirmed):
            yield chunk

    def _has_rest(self) -> bool:
        return self.can_resume is not None and self.can_resume()

    def _open_question(self, text: str, named: bool = False) -> AsyncIterator[str] | None:
        """The answer to a question waiting for one, not started yet (None: no question). Off
        (the tray, with "Confermi?" still waiting), a question is over: "sì" runs nothing."""
        if self._quiet():
            self.cancel_pending()
            return None
        if self._pending is not None and not self._pending_open():
            log.info(
                "Domanda scaduta: %s non eseguito",
                self._pending.match.command.id,
                extra={"route": "confirm_timeout"},
            )
            self._pending = None  # the phrase is a normal request
        nameless = self.name_needed and not (self._addressed or named or heard_wake_word(text))
        match = self._asks_to_see(text)
        if match is not None and (not nameless or self._bar_alone(text)):
            self._name_needed = False
            return self._show_command(match)
        if nameless:
            return self._without_name(text)
        self._name_needed = False
        if self._pending is not None:
            return self._answer(text, named)
        if self._proposal is not None:
            return self._answer_proposal(text)
        if self._fallback_waits():
            if self._said_again(text):
                log.info("Richiesta ripetuta: vale come sì", extra={"route": "claude"})
                return self._ask_fallback(text, confirmed=True)
            if self._name_over_question(text, named):
                return self._cancel_by_name(text, "claude")
            if self._command_over_question(text):
                log.info("Comando locale sopra la domanda di Claude: %r", text)
                return self._cancel_by_name(text, "claude")
            # Anything else is the answer to Claude's "Confermi?": it goes to Claude.
            log.info("Risposta alla conferma di Claude: %r", text, extra={"route": "claude"})
            return self._ask_fallback(text)
        return None

    def _keep_in_front(self, text: str) -> None:
        """ "Chiudi la finestra" over Claude's question is about the window in front now: read
        before the cancel, which would bring the one of before back."""
        match = self.matcher.match(after_wake_word(text) if heard_wake_word(text) else text)
        if match is not None:
            self.actions.target(match)

    def _asks_to_see(self, text: str) -> Match | None:
        """The bar is asked for while a command waits for "confermo": it is to read it, also a
        second time, not a new request that would cancel it."""
        chat = self.actions.chat
        if chat is None or not self._fallback_waits() or not chat.holds_command:
            return None
        if parse_answer(text) is Answer.NO:  # "no, mostra la chat"
            return None
        said = after_wake_word(text) if heard_wake_word(text) else text
        match = self.matcher.match(said)
        if match is None:  # "la barra", else a "chiudi la barra" that has lost its verb
            words = normalize(said).split()
            match = self.matcher.match("barra") if words in (["la", "barra"], ["barra"]) else None
        if match is None or match.command.action not in ("bar", "chat"):
            return None
        return match if match.command.params["do"] in ("show", "open", "bigger") else None

    def _bar_alone(self, text: str) -> bool:
        """After a silence "barra" or "apri la chat" is enough, without the name (22 and
        23/12): showing a command runs nothing, and only "confermo" can then. Not "chat" alone,
        which a video says, nor for what a mere "sì" would run, like a web address. Any "apri":
        `_asks_to_see` has already found the chat in it, and Whisper writes "aprila chat"."""
        words = normalize(text, drop_fillers=False).split()
        asked = "barra" in words or any(word.startswith("apri") for word in words)
        return asked and self._waiting_level() >= LEVEL_EXPLICIT

    async def _show_command(self, match: Match) -> AsyncIterator[str]:
        assert self.actions.chat is not None
        log.info("Mostro il comando che aspetta «confermo»: %s", match.command.id)
        self.last_route = {"route": "local", "command": match.command.id}
        self.actions.chat.open()
        if self.fallback_shown is not None:
            self.fallback_shown()
        yield HERE_IT_IS

    def _without_name(self, text: str) -> AsyncIterator[str] | None:
        """A phrase without the name while the action needs it. It never confirms: a "no" at
        its start cancels, a would-be yes is ignored, the same command is asked about again, any
        other request cancels and is answered."""
        refusal = begins_with_no(text)
        if not refusal and self.confirms(text):
            self.last_route = {"route": "name_needed"}
            log.info("Senza il nome non confermo: l'azione resta in attesa")
            return _nothing()
        if self._pending is not None and not refusal:
            match = self.matcher.match(after_i_said(text) or text)
            if match is not None and _same_command(match, self._pending.match):
                # As a new request: about the window in front now (22/12: three times ignored).
                log.info("Ripetuto senza il nome: chiedo di nuovo (%s)", match.command.id)
                self._pending, self._name_needed = None, False
                return self._run_command(match, confirmed=False)
        what = self._pending.match.command.id if self._pending is not None else "claude"
        if not refusal:
            self._keep_in_front(text)
        self.cancel_pending()
        self._name_needed = False
        if refusal:
            self.last_route = {"route": "refused", "answer": Answer.NO.value}
            return _say(CANCELLED)
        return self._cancel_by_name(text, what)

    def _memory_reply(self, text: str, match: Match | None, addressed: bool) -> str | None:
        """What the memory says to `text`: None when it is not the memory's, "" when it was
        handled in silence (the echo of Claudio's own question). Closes the memory's open
        question when the phrase moved on, and records the route of its reply."""
        if self.memory is None:
            return None
        if _is_memory(match):
            self.memory.moved_on()  # "cosa ricordi?" instead of an answer: the question is over
            return None
        # Before a fuzzy command: "ricordati che la pausa pranzo è alle 13" is no "pausa".
        try:
            reply = self.memory.handle(text, addressed)
        except (sqlite3.Error, OSError):  # locked by another program, disk full...
            log.exception("Memoria non disponibile")
            self.last_route = {"route": "memory", "memory": "error", "error": True}
            return MEMORY_ERROR
        if reply is None:
            self.memory.moved_on()  # a command or Claude: "dimenticalo" is not about before
            return None
        self.last_route = {"route": "memory", "memory": reply.outcome}
        log.info("Memoria: %s", reply.outcome, extra={"route": "memory"})
        return reply.text

    async def _run_command(self, match: Match, confirmed: bool) -> AsyncIterator[str]:
        """The command `match`: run, or asked about first when its level needs a yes. "Chiudi la
        finestra" with Claudio's chat in front is "chiudi la chat"."""
        target = self.actions.target(match)
        if target is not None and target.ours:
            match, target = self.matcher.match("chiudi la chat") or match, None
        self.last_route = {
            "route": "local",
            "command": match.command.id,
            "score": round(match.score, 1),
        }
        if match.command.action == "repeat":
            async for chunk in self._repeat(match):
                yield chunk
            return
        if match.command.action == "stop":
            log.info("Basta: fine della conversazione", extra={"route": "local"})
            return  # nothing to say: the assistant beeps and stops listening
        if match.command.action == "mark_error":
            yield self._mark(match)
            return
        if match.command.action == "resume":
            log.info("Continua: ridico il testo mancante", extra={"route": "local"})
            return  # nothing to say here: the assistant says the rest, with "Dicevo"
        if match.command.level > LEVEL_SAFE and not (
            confirmed and match.command.level <= LEVEL_CONFIRM
        ):
            if target is None and match.command.action == "close_window":
                log.info("Niente da chiudere: nessuna finestra in primo piano")
                yield NO_WINDOW
                return
            self._pending = Pending(match, self.clock(), target=target)
            self._note_asked(match, target)
            self.last_route.update(route="confirm", level=match.command.level)
            log.info(
                "Conferma richiesta (livello %d): %s%s",
                match.command.level,
                match.command.id,
                f" «{target.title}»" if target else "",
                extra={"route": "confirm", "level": match.command.level},
            )
            yield question(match, target, self.private_words)
            return
        async for chunk in self._execute(match):
            yield chunk

    def _front_changed(self, proposal: Proposal) -> bool:
        """The guess is about the window in front and its question named none: another one is in
        front now, which the yes was never about."""
        match = self.matcher.match(proposal.text)
        if match is None or match.command.action != "close_window":
            return False
        now, then = self.actions.target(match), proposal.target
        return (now and now.handle) != (then and then.handle)

    async def _answer_proposal(self, text: str) -> AsyncIterator[str]:
        """The answer to "Hai detto: ...?". A yes (also "sì, grazie") answers the guessed
        request; "no" alone drops it; a phrase that is neither ("no, abbassa il volume", "apri
        Chrome", "sì, chiudi la porta") is what the user wants instead: a new request."""
        proposal, self._proposal = self._proposal, None
        assert proposal is not None
        words = strip_wake_words(normalize(text, drop_fillers=False).split())
        repeated = _yes_then_guess(text, words, proposal.text) or self._said_again(text)
        answer = Answer.YES if repeated else parse_answer(text)
        if answer is not Answer.UNCLEAR:
            self._last_asked = None
        if answer is Answer.UNCLEAR and word_share(text, proposal.question) >= WORD_SHARE:
            # The question's own echo ("...detto spegniti"), never a yes: the user says "sì".
            self.last_route = {"route": "guess_echo", "guess": proposal.text}
            log.info("La mia domanda nel microfono, non è una risposta: %r", text)
            return
        if answer is Answer.YES and self._front_changed(proposal):
            self.last_route = {"route": "guess_window_changed", "guess": proposal.text}
            log.info("Sì a %r, ma davanti c'è un'altra finestra: non chiudo", proposal.text)
            yield ANOTHER_WINDOW
            return
        if answer is Answer.YES:
            log.info("Sì: rispondo a %r", proposal.text, extra={"route": "guess"})
            async for chunk in self._respond(proposal.text, confirmed=True):
                yield chunk
            return
        rest = _after_no(words) if answer is Answer.NO else words
        if len(rest) >= 2 or (rest and answer is Answer.UNCLEAR):
            again = " ".join(rest) if answer is Answer.NO else text
            log.info("Non era %r: nuova richiesta %r", proposal.text, again)
            async for chunk in self._respond(again):
                yield chunk
            return
        self.last_route = {"route": "guess_refused", "guess": proposal.text}
        log.info("Richiesta dedotta rifiutata: %r", proposal.text, extra={"route": "guess"})
        yield NOT_THAT if answer is Answer.NO else NOT_UNDERSTOOD

    async def _ask_fallback(self, text: str, confirmed: bool = False) -> AsyncIterator[str]:
        """`confirmed`: the user already said yes to this, or `text` is his yes."""
        assert self.fallback is not None
        self.claude_replied = True
        self.last_route = {"route": "claude"}
        waited = self._fallback_waits()
        asked = self.fallback(text, confirmed=True) if confirmed else self.fallback(text)
        try:
            async with contextlib.aclosing(asked) as reply:
                async for chunk in reply:
                    yield chunk
        finally:
            if self.fallback_info is not None:
                self.last_route.update(self.fallback_info())
            self._note_claude_asked(text, waited, confirmed)

    def _note_claude_asked(self, text: str, waited: bool, confirmed: bool) -> None:
        """Claude answered `text`: is there a question of his that "ho detto X" may answer?
        `waited`: `text` was the answer to one."""
        asks = self.fallback_question() if self.fallback_question is not None else None
        if not waited:
            if asks is not None:
                request = after_i_said(text) or text
                self._last_asked = Asked(None, request, asks[1], self.clock())
            return
        level = self._last_asked.level if self._last_asked is not None else LEVEL_CONFIRM
        if confirmed or parse_answer(text, level) is not Answer.UNCLEAR:
            self._last_asked = None  # answered: a question after it is about something else
        elif asks is not None and self._last_asked is not None:
            self._last_asked = replace(self._last_asked, at=self.clock())  # asked once more

    def _mark(self, match: Match) -> str:
        try:
            marked = self.mark_error is not None and self.mark_error()
        except Exception:
            log.exception("Frase non segnata")
            self.last_route["error"] = True
            return self.error_reply
        return match.command.reply if marked else str(match.command.params.get("empty") or "")

    async def _repeat(self, match: Match) -> AsyncIterator[str]:
        if self._last_reply is None:
            yield str(match.command.params.get("empty") or "")
            return
        log.info("Ripeto: %r", self._last_reply, extra={"route": "local"})
        yield self._last_reply

    async def _answer(self, text: str, named: bool = False) -> AsyncIterator[str]:
        pending, self._pending = self._pending, None
        assert pending is not None
        match, level = pending.match, pending.level
        again = self._said_again(text)
        answer = Answer.YES if again else parse_answer(text, level)
        # level 2 on purpose: "Claudio, sì" at level 3 asks again
        if not again and self._name_over_question(text, named):
            async for chunk in self._cancel_by_name(text, match.command.id, pending):
                yield chunk
            return
        unheard = not pending.heard
        if unheard and not pending.said_unheard and answer is not Answer.UNCLEAR:
            # The voice never got to the question: it is said again, once.
            self._pending = replace(pending, heard=True, said_unheard=True, asked=self.clock())
            self._note_asked(match, pending.target)
            self.last_route = {
                "route": "confirm",
                "command": match.command.id,
                "level": level,
                "asked_unheard": True,
            }
            log.info("Domanda non sentita: la ripeto (%s)", match.command.id)
            yield question(match, pending.target, self.private_words)
            return
        if unheard and answer is Answer.YES:
            answer = Answer.UNCLEAR  # nobody heard the question, even said again: never a yes
        if answer is Answer.UNCLEAR and not pending.asked_again:
            wrong = wrong_word(text, level)
            now = self.clock()
            self._pending = replace(pending, asked_again=True, wrong=wrong, asked=now)
            self._note_asked(match, pending.target)
            self.last_route = {
                "route": "confirm",
                "command": match.command.id,
                "level": level,
                "asked_again": True,
            }
            log.info("Conferma non sentita: chiedo ancora (%s)", match.command.id)
            yield self._ask_again(match, level, wrong)
            return
        self.last_route = {
            "route": "confirmed" if answer is Answer.YES else "refused",
            "command": match.command.id,
            "level": level,
            "answer": answer.value,
        }
        if answer is not Answer.UNCLEAR:
            self._last_asked = None
        if answer is Answer.YES:
            log.info("Conferma data (livello %d): eseguo %s", level, match.command.id)
            async for chunk in self._execute(match, pending.target):
                yield chunk
            return
        if answer is Answer.NO:
            log.info("Conferma rifiutata (livello %d): %s non eseguito", level, match.command.id)
            yield CANCELLED
        else:
            log.info("Conferma non chiara (livello %d): %s non eseguito", level, match.command.id)
            yield NEEDS_THE_WORD if wrong_word(text, level) else NOT_UNDERSTOOD

    def _name_over_question(self, text: str, named: bool = False) -> bool:
        """Not a yes or no at level 2, with the name (in the words, or in the wake audio:
        `named`), and not Claude's waiting command said again: a new call, for either kind
        of question."""
        return (
            parse_answer(text) is Answer.UNCLEAR
            and (heard_wake_word(text) or named)
            and not (self.fallback_repeats is not None and self.fallback_repeats(text))
        )

    def _command_over_question(self, text: str) -> bool:
        """Not a yes or no, but exactly a local command (its phrase or its sound, score 100),
        and not Claude's waiting command said again: a new request, like the name ("che ore
        sono" over "Confermi?"). A near one ("che ora sono", 92) stays Claude's answer."""
        # Without fallback_cancel the wait never ends: _respond would come back here forever.
        if self.fallback_cancel is None or parse_answer(text) is not Answer.UNCLEAR:
            return False
        match = self.matcher.match(text)
        return (
            match is not None
            and match.score == 100.0
            and match.command.action != "repeat"  # "ripeti": Claude says its question again
            and (match.command.id != ALSO_AN_ANSWER or self._command_in_sight())
            # Nothing to resume: _respond would send "continua" to Claude anyway, as a new request.
            and not (match.command.action == "resume" and not self._has_rest())
            and not (self.fallback_repeats is not None and self.fallback_repeats(text))
        )

    def _command_in_sight(self) -> bool:
        """Claude's question is on the screen, with the exact command: "chiudi" is a no to it."""
        return self.actions.chat is not None and self.actions.chat.shows_command

    async def _cancel_by_name(
        self, text: str, what: str, waiting: Pending | None = None
    ) -> AsyncIterator[str]:
        """A new call, not an answer ("Claudio, che idea hai?", 05/11 17:20): the open question
        (Claude's or the router's) is cancelled and the words after the name are answered as a
        request of their own, router first. Nothing after the name: only the cancel. The same
        command said again with the name: no cancel, only the question again (`waiting`)."""
        # The name only in the wake audio, not in the words: the whole phrase is the request. So
        # is "ok, grazie, Claudio": nothing follows the name.
        whole = not heard_wake_word(text) or says_ok_grazie(text)
        rest = text if whole else after_wake_word(text)
        again = self.matcher.match(rest) if rest else None
        if waiting is not None and again is not None and _same_command(again, waiting.match):
            self._pending = replace(waiting, asked=self.clock(), heard=True)
            self.last_route = {
                "route": "confirm",
                "command": what,
                "level": waiting.level,
                "asked_again_by_name": True,
            }
            log.info("Il nome sopra la domanda: stesso comando, chiedo di nuovo (%s)", what)
            yield question(waiting.match, waiting.target, self.private_words)
            return
        log.info("Il nome sopra la domanda: %s annullato", what)
        if what == "claude" and self.fallback_cancel is not None:
            self._keep_in_front(text)
            self.fallback_cancel(False)  # the brain notes the calls as not run
        self.last_route = {"route": "refused", "answer": "name"}
        if what != "claude":
            self.last_route["command"] = what
        cancelled = CANCELLED
        claude_next = self.fallback is not None and again is None
        if what != "claude" and rest and claude_next and self.fallback_note is not None:
            self.fallback_note(text, cancelled)  # Claude answers next: its history must say so
        # "Chiudi la finestra" over Claude's question: only the question about the one in front.
        if what != "claude" or again is None or again.command.action != "close_window":
            yield cancelled
            if rest:
                yield " "
        if rest:
            async for chunk in self._respond(rest):
                yield chunk
            self.last_route["cancelled_by_name"] = True  # the new request's route replaced it

    def _ask_again(self, match: Match, level: int, wrong: bool = False) -> str:
        """The second question: the command's own phrase as a question ("Chiudi la
        finestra?"), or at level 3 followed by "Dì confermo per procedere.". `wrong`: after a
        plain yes there."""
        phrases = match.command.phrases
        what = phrases[0][:1].upper() + phrases[0][1:]
        explicit = ASK_FOR_THE_WORD if wrong else ASK_AGAIN_EXPLICIT
        return (explicit if level >= LEVEL_EXPLICIT else ASK_AGAIN).format(what=what)

    async def _execute(self, match: Match, target: Target | None = None) -> AsyncIterator[str]:
        try:
            reply = self.actions.execute(match, target)
        except Exception:
            log.exception("Errore eseguendo %s", match.command.id)
            self.last_route["error"] = True
            yield self.error_reply
            return
        if reply:
            yield reply


async def _nothing() -> AsyncIterator[str]:
    return
    yield


async def _say(reply: str) -> AsyncIterator[str]:
    yield reply


def _yes_then_guess(text: str, words: list[str], guess: str) -> bool:
    """A yes word and exactly the guessed request ("sì, chiudi la finestra"): the answer to
    "Hai detto: chiudi la finestra?", not the question heard back."""
    same = words[1:] == normalize(guess, drop_fillers=False).split()
    return bool(words) and words[0] in YES_WORDS and same and not has_question_mark(text)


def _after_no(words: list[str]) -> list[str]:
    """What follows a refusal: "no, abbassa il volume" is a new request. "non spegnerti adesso"
    refuses what it names: taking the "non" out would run it."""
    rest = words[1:] if words and words[0] == "no" else []
    return [] if NO_WORDS.intersection(rest) else rest


def quoted(text: str) -> str:
    """A request repeated inside Claudio's question: no final stop, first letter in lower
    case ("Spegniti." -> "spegniti") unless the word is an acronym ("PC")."""
    text = text.strip().rstrip(".?!")
    return text[:1].lower() + text[1:] if text[1:2].islower() else text


def _words(request: str) -> list[str]:
    """What a request asks for, without courtesies nor the name."""
    return [w for w in normalize(request).split() if not is_wake_word(w)]


def _same_command(a: Match, b: Match) -> bool:
    return a.command.id == b.command.id and a.number == b.number


def _is_system(match: Match | None) -> bool:
    return match is not None and match.command.action == "system"


def _is_memory(match: Match | None) -> bool:
    """A memory command of commands.toml ("dimentica tutto"): the router runs it."""
    return match is not None and match.command.action == "memory"


def _turns_on(match: Match | None) -> bool:
    """ "Accenditi": the one command heard while CLAUDIO is off."""
    return _is_system(match) and match is not None and match.command.params.get("do") == ON

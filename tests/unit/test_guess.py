"""A phrase about to be dropped that sounds like a command. Claude guesses which command
the user asked ("Spenditi." in the conversation window, "Audio Bust." after a reply) and
Claudio acts on it, asks "Hai detto: ...?" first, or drops it as before."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from types import SimpleNamespace
from typing import Any

import pytest

from claudio.app import Assistant
from claudio.brain.guess import SCHEMA, Guesser, catalog, describe, parse
from claudio.config import ClaudeSettings, GuessSettings
from claudio.cost.pricing import Pricing, Usage, load_pricing
from claudio.intake import (
    CONVERSATION,
    Decision,
    Doubt,
    Guess,
    Heard,
    Kind,
    Recovery,
    Verdict,
    verdict,
)
from claudio.metrics import Interaction
from claudio.router.actions import MEDIA_KEYS, ActionRunner, Target
from claudio.router.matcher import Command, CommandMatcher, Near, load_commands
from claudio.router.responder import ANOTHER_WINDOW, LocalResponder
from claudio.wakeword.verifier import after_clipped_name
from tests.conftest import COMMANDS_FILE
from tests.unit.test_actions import Recorder
from tests.unit.test_conversation import build as build_conversation
from tests.unit.test_conversation import talk
from tests.unit.test_cost import PRICES, tracker
from tests.unit.test_safety import NOT_A_YES


@pytest.fixture(scope="module")
def pricing() -> Pricing:
    return load_pricing(PRICES)


# --- how close a phrase is to the commands --------------------------------------------


def test_nearest_lists_the_closest_commands_best_first(matcher: CommandMatcher) -> None:
    near = matcher.nearest(["Prossima."])
    assert near[0].command.id == "media_next"
    assert [n.score for n in near] == sorted((n.score for n in near), reverse=True)
    assert len({n.command.id for n in near}) == len(near)  # one entry per command


def test_nearest_counts_exact_only_commands(matcher: CommandMatcher) -> None:
    # "spegniti" never matches fuzzily (exact = true), but it is what was said.
    assert matcher.match("Spenditi.") is None
    near = matcher.nearest(["Spenditi."])
    assert near[0].command.id == "off" and near[0].score >= 85
    assert near[0].phrase == "spegniti"  # as written in commands.toml, for Claude


def test_nearest_keeps_the_best_of_all_hearings(matcher: CommandMatcher) -> None:
    alone = matcher.nearest(["Pasta."])
    both = matcher.nearest(["Pasta.", "Basta."])
    assert both[0].command.id == "stop" and both[0].score >= alone[0].score


def test_nearest_limit_and_nothing_heard(matcher: CommandMatcher) -> None:
    assert len(matcher.nearest(["apri"], limit=2)) == 2
    assert matcher.nearest([""]) == []


def test_command_by_id(matcher: CommandMatcher) -> None:
    cmd = matcher.command("volume_up")
    assert cmd is not None and cmd.id == "volume_up"
    assert matcher.command("no_such_command") is None


@pytest.mark.parametrize(
    ("text", "rest"),
    [
        ("Audio, alsa il volu", "alsa il volu"),
        ("Ehi l'audio basta", "basta"),
        ("Alza il volume", ""),
    ],
)
def test_words_after_a_clipped_name(text: str, rest: str) -> None:
    assert after_clipped_name(text) == rest


# --- the verdict ------------------------------------------------------------------------


DOUBT = Doubt("Spenditi.", "not_a_request", close=True)


@pytest.mark.parametrize(
    ("guess", "doubt", "action", "expected"),
    [
        (None, DOUBT, "", Verdict.DROP),
        (Guess("", 0.95), DOUBT, "", Verdict.DROP),  # Claude: not for Claudio
        (Guess("alza", 0.4), DOUBT, "media_key", Verdict.DROP),
        (Guess("alza", 0.6), DOUBT, "media_key", Verdict.ASK),
        (Guess("alza", 0.8), DOUBT, "media_key", Verdict.ACT),
        (Guess("alza", 0.95), Doubt("x", "unsure", close=False), "media_key", Verdict.DROP),
        # 30/10: "basta" from 50 % stops at once, never "Hai detto: basta?"...
        (Guess("basta", 0.4), DOUBT, "stop", Verdict.DROP),
        (Guess("basta", 0.6), DOUBT, "stop", Verdict.ACT),
        (Guess("basta", 0.95), Doubt("x", "unsure", close=False), "stop", Verdict.DROP),
        # ...and "spegniti" is always asked, however sure: never off on a guess alone.
        (Guess("spegniti", 0.99), DOUBT, "system", Verdict.ASK),
        (Guess("chiuditi", 0.99), DOUBT, "system", Verdict.ASK),
    ],
)
def test_verdict(guess: Guess | None, doubt: Doubt, action: str, expected: Verdict) -> None:
    assert verdict(guess, doubt, 0.8, 0.5, action) is expected


def test_ask_cannot_be_above_act() -> None:
    with pytest.raises(ValueError):
        GuessSettings(act_at=0.5, ask_at=0.7)


# --- what Claude is told and what it answers ---------------------------------------------


def test_catalog_has_every_command_with_a_few_phrases(matcher: CommandMatcher) -> None:
    commands = _commands(matcher)
    text = catalog(commands)
    assert text.count("\n") + 1 == len(commands) - 1  # but "segna errore": the router's alone
    assert "- volume_up: alza il volume / " in text
    assert "- off: spegniti / spengiti / spegniti pure" in text
    assert "puoi spegnerti" not in text  # three phrases each: the prompt stays short


def test_describe_tells_how_the_phrase_was_heard(matcher: CommandMatcher) -> None:
    doubt = Doubt(
        "Audio Bust.",
        "not_a_request",
        alternatives=("Audio basta.",),
        wake_word=CONVERSATION,
        name_heard=True,
        close=True,
        logprob=-0.9,
        said_before="C'era una volta un robot " * 20,
    )
    text = describe(doubt, matcher.nearest(["Audio Bust.", "basta"]))
    assert text.startswith('Heard: "Audio Bust."')
    assert 'Other hearings: "Audio basta."' in text
    assert "did not look addressed to Claudio" in text
    assert "conversation window" in text and "close to the microphone" in text
    assert "very unsure" in text
    assert "Name at the start: yes." in text
    assert "Claudio's reply just before:" in text and text.count("robot") < 20  # cut
    assert "Closest commands: stop" in text


def test_describe_after_a_wake_word(matcher: CommandMatcher) -> None:
    doubt = Doubt("Prossima.", "name_not_heard", wake_word="hey_claudio", wake_score=0.93)
    text = describe(doubt, matcher.nearest(["Prossima."]))
    assert 'after the wake word "hey_claudio" (score 0.93)' in text
    assert "the name was not in the phrase" in text
    assert "reply just before" not in text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            '{"why": "x", "command": "stop", "said": "basta", "probability": 0.9}',
            Guess("basta", 0.9, "stop", "x"),
        ),
        (
            '{"why": "", "command": "stop", "said": " basta ", "probability": 3}',
            Guess("basta", 1.0, "stop", ""),
        ),
        (
            '{"why": "", "command": "spegni_tutto", "said": "x", "probability": 0.7}',
            Guess("x", 0.7, "", ""),  # not one of Claudio's commands
        ),
        ('{"why": "cut', None),  # cut by max_tokens
        ('{"command": "stop"}', None),
    ],
)
def test_parse(raw: str, expected: Guess | None, matcher: CommandMatcher) -> None:
    assert parse(raw, {c.id for c in _commands(matcher)}) == expected


# --- the call ---------------------------------------------------------------------------


class GuessClient:
    """`client.messages.create`, as anthropic.AsyncAnthropic."""

    def __init__(
        self,
        answer: dict[str, Any] | None = None,
        stop: str = "end_turn",
        error: Exception | None = None,
        delay: float = 0.0,
    ) -> None:
        self.answer = answer or {"why": "", "command": "stop", "said": "basta", "probability": 0.9}
        self.stop = stop
        self.error = error
        self.delay = delay
        self.calls: list[dict[str, Any]] = []
        self.messages = self

    async def create(self, **params: Any) -> Any:
        self.calls.append(params)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=json.dumps(self.answer))],
            usage={"input_tokens": 1000, "output_tokens": 40},
            stop_reason=self.stop,
        )


def guesser(
    pricing: Pricing, matcher: CommandMatcher, client: Any, budget: float = 1.0, **settings: Any
) -> Guesser:
    return Guesser(
        client,
        tracker(pricing, budget),
        ClaudeSettings(),
        GuessSettings(**settings),
        _commands(matcher),
    )


async def test_one_short_call_counted_by_the_spending_counter(
    pricing: Pricing, matcher: CommandMatcher
) -> None:
    client = GuessClient()
    g = guesser(pricing, matcher, client)
    guess = await g(DOUBT, matcher.nearest(["Spenditi."]))
    assert guess == Guess("basta", 0.9, "stop", "")
    params = client.calls[0]
    assert params["model"] == GuessSettings().model == "claude-haiku-5-5"  # not the main model
    assert params["max_tokens"] == GuessSettings().max_tokens
    assert params["thinking"] == {"type": "disabled"}
    assert params["output_config"]["format"] == {"type": "json_schema", "schema": SCHEMA}
    assert "- off: spegniti" in params["system"]
    assert params["messages"][0]["content"].startswith('Heard: "Spenditi."')
    assert g.last_call["guess_in"] == 1000 and g.last_call["guess_out"] == 40
    assert g.last_call["guess_cost"] == pytest.approx(0.0001 + 0.00002)
    assert g.tracker.calls_today() == 1


async def test_the_system_prompt_is_the_same_at_every_call(
    pricing: Pricing, matcher: CommandMatcher
) -> None:
    client = GuessClient()
    g = guesser(pricing, matcher, client)
    await g(DOUBT, matcher.nearest(["Spenditi."]))
    await g(Doubt("Prossima.", "unsure"), matcher.nearest(["Prossima."]))
    assert client.calls[0]["system"] == client.calls[1]["system"]


async def test_no_key_and_spent_budget_cost_nothing(
    pricing: Pricing, matcher: CommandMatcher
) -> None:
    assert await guesser(pricing, matcher, None)(DOUBT, []) is None
    client = GuessClient()
    g = guesser(pricing, matcher, client, budget=0.001)
    g.tracker.record(g.model, Usage(input_tokens=100_000), "5m")  # 0.01 $: all spent
    assert await g(DOUBT, []) is None
    assert client.calls == []


@pytest.mark.parametrize(
    ("client", "error"),
    [
        (GuessClient(delay=1.0), "timeout"),
        (GuessClient(error=ConnectionError("down")), "ConnectionError"),
    ],
)
async def test_no_answer_drops_the_phrase(
    pricing: Pricing, matcher: CommandMatcher, client: GuessClient, error: str
) -> None:
    g = guesser(pricing, matcher, client, timeout_s=0.05)
    assert await g(DOUBT, []) is None
    assert g.last_call == {"guess_error": error}


async def test_refusal_is_no_guess(pricing: Pricing, matcher: CommandMatcher) -> None:
    g = guesser(pricing, matcher, GuessClient(stop="refusal"))
    assert await g(DOUBT, []) is None
    assert g.tracker.calls_today() == 1  # paid all the same


# --- the responder: act, ask or drop -------------------------------------------------------


class FakeGuesser:
    def __init__(self, guess: Guess | None) -> None:
        self.guess = guess
        self.calls: list[tuple[Doubt, list[Near]]] = []

    async def __call__(self, doubt: Doubt, near: Sequence[Near]) -> Guess | None:
        self.calls.append((doubt, list(near)))
        return self.guess


def responder(
    matcher: CommandMatcher, guess: Guess | None, rec: Recorder | None = None, **settings: Any
) -> tuple[LocalResponder, FakeGuesser, Recorder]:
    rec = rec or Recorder()
    fake = FakeGuesser(guess)
    r = LocalResponder(
        matcher,
        ActionRunner(rec.ctx()),
        fallback_guess=fake,
        fallback_guess_info=lambda: {"guess_ms": 400},
        guess=GuessSettings(**settings),
    )
    return r, fake, rec


async def say(r: LocalResponder, text: str) -> str:
    return "".join([c async for c in r.respond(text)])


async def test_nothing_close_to_a_command_costs_nothing(matcher: CommandMatcher) -> None:
    r, fake, _ = responder(matcher, Guess("basta", 0.9, "stop"))
    assert await r.guess(Doubt("Grazie a tutti.", "unsure")) is None
    assert fake.calls == []


async def test_sure_guess_is_answered(matcher: CommandMatcher) -> None:
    r, fake, rec = responder(matcher, Guess("canzone successiva", 0.9, "media_next", "song"))
    recovery = await r.guess(Doubt("Prossima.", "not_a_request", close=True))
    assert recovery is not None and recovery.verdict is Verdict.ACT
    assert recovery.said == "canzone successiva" and not r.awaiting
    assert recovery.info["guess_p"] == 0.9 and recovery.info["guess_ms"] == 400
    assert recovery.info["guess_near"].startswith("media_next ")
    assert fake.calls[0][1][0].command.id == "media_next"
    await say(r, recovery.said)
    assert rec.keys == [MEDIA_KEYS["next_track"]]


async def test_the_words_after_a_clipped_name_are_compared(matcher: CommandMatcher) -> None:
    r, fake, _ = responder(matcher, Guess("alza il volume", 0.9, "volume_up"))
    recovery = await r.guess(Doubt("Audio, alsa il volu", "name_not_heard"))
    assert recovery is not None and recovery.verdict is Verdict.ACT
    assert any(n.command.id == "volume_up" for n in fake.calls[0][1])


@pytest.mark.parametrize(
    ("command", "asked"),
    [
        ("expand_bar", "espandi la chat"),
        ("hide_bar", "togli la chat"),
        ("show_bar", "rimetti la chat"),
        ("bigger_bar", "ingrandisci la chat"),
        ("open_chat", "apri la chat"),
    ],
)
async def test_a_guess_is_asked_about_as_the_chat(
    matcher: CommandMatcher, command: str, asked: str
) -> None:
    """23/12: "barra" is never Claudio's word; a yes still runs that very command."""
    r, _, _ = responder(matcher, Guess("la cosa di sopra", 0.6, command))
    recovery = await r.guess(Doubt("Fila a barra.", "not_a_request", close=True))
    assert recovery is not None and recovery.question == f"Hai detto: {asked}?"
    found = matcher.match(recovery.said)
    assert found is not None and found.command.id == command


async def test_switching_off_is_always_asked(matcher: CommandMatcher) -> None:
    r, _, _ = responder(matcher, Guess("spegniti", 0.99, "off"))
    recovery = await r.guess(Doubt("Spenditi.", "not_a_request", close=True))
    assert recovery is not None and recovery.verdict is Verdict.ASK
    assert recovery.question == "Hai detto: spegniti?"
    assert r.awaiting and not r.actions.system.off
    assert await say(r, "sì") == "Mi spengo. Per riaccendermi di' Claudio, accenditi."
    assert r.actions.system.off and not r.awaiting


@pytest.mark.parametrize(("said", "command"), [("spegniti", "off"), ("chiuditi", "shutdown")])
async def test_switching_off_or_closing_is_asked_however_sure(
    matcher: CommandMatcher, said: str, command: str
) -> None:
    r, _, _ = responder(matcher, Guess(said, 0.99, command))
    recovery = await r.guess(Doubt("Spenditi.", "not_a_request", close=True))
    assert recovery is not None and recovery.verdict is Verdict.ASK
    assert recovery.question == f"Hai detto: {said}?" and r.awaiting


async def test_a_guessed_basta_stops_without_asking(matcher: CommandMatcher) -> None:
    # 30/10: between ask_at and act_at a "basta" is done, never "Hai detto: basta?".
    r, _, _ = responder(matcher, Guess("basta", 0.6, "stop"))
    recovery = await r.guess(Doubt("Pasta.", "not_a_request", close=True))
    assert recovery is not None and recovery.verdict is Verdict.ACT
    assert recovery.said == "basta" and not r.awaiting


async def test_a_guessed_basta_without_its_word_still_stops(matcher: CommandMatcher) -> None:
    r, _, _ = responder(matcher, Guess("basta", 0.9, "stop"), near_floor=0)
    found = await r.guess(Doubt("Posta.", "not_a_request", close=True))
    assert found is not None and found.verdict is Verdict.ACT and not r.awaiting


async def test_a_guessed_basta_after_claudes_question_is_asked(
    matcher: CommandMatcher, monkeypatch: pytest.MonkeyPatch
) -> None:
    # "Posta." may be the answer to Claude's question: stopping would throw it away.
    r, _, _ = responder(matcher, Guess("basta", 0.9, "stop"), near_floor=0)
    monkeypatch.setattr(type(r), "answer_expected", property(lambda self: True))
    found = await r.guess(Doubt("Posta.", "not_a_request", close=True))
    assert found is not None and found.verdict is Verdict.ASK


async def test_a_sure_guess_without_its_verb_is_asked(matcher: CommandMatcher) -> None:
    r, _, rec = responder(matcher, Guess("alza il volume", 0.9, "volume_up"), near_floor=30)
    recovery = await r.guess(Doubt("L'audio.", "not_a_request", close=True))
    assert recovery is not None and recovery.verdict is Verdict.ASK
    assert recovery.question == "Hai detto: alza il volume?" and r.awaiting
    assert not rec.keys


async def test_a_sure_guess_with_its_verb_still_acts(matcher: CommandMatcher) -> None:
    r, _, _ = responder(matcher, Guess("alza il volume", 0.9, "volume_up"), near_floor=30)
    recovery = await r.guess(Doubt("Alsa il volume.", "not_a_request", close=True))
    assert recovery is not None and recovery.verdict is Verdict.ACT and not r.awaiting


async def test_no_drops_the_guess(matcher: CommandMatcher) -> None:
    r, _, _ = responder(matcher, Guess("spegniti", 0.99, "off"))
    await r.guess(Doubt("Spenditi.", "not_a_request"))
    assert await say(r, "no") == "Va bene, lascio stare."
    assert not r.actions.system.off and not r.awaiting
    assert r.last_route["route"] == "guess_refused"


async def test_no_and_another_request_answers_that(matcher: CommandMatcher) -> None:
    r, _, rec = responder(matcher, Guess("spegniti", 0.99, "off"))
    await r.guess(Doubt("Spenditi.", "not_a_request"))
    await say(r, "no, alza il volume")
    assert not r.actions.system.off
    assert rec.keys and set(rec.keys) == {MEDIA_KEYS["volume_up"]}


@pytest.mark.parametrize(
    "said",
    [
        "non spegnerti adesso",
        "non spegnerti",
        "no non spegnerti",
        "va bene ma non adesso",
        "no basta",
    ],
)
async def test_a_refusal_does_not_run_what_it_refuses(matcher: CommandMatcher, said: str) -> None:
    """ "non spegnerti adesso" with the "non" taken out was the request "spegnerti adesso"."""
    r, _, _ = responder(matcher, Guess("spegniti", 0.99, "off"))
    await r.guess(Doubt("Spenditi.", "not_a_request"))
    assert await say(r, said) == "Va bene, lascio stare."
    assert not r.actions.system.off and not r.awaiting
    assert r.last_route["route"] == "guess_refused"


async def test_no_and_lower_the_volume_is_still_a_new_request(matcher: CommandMatcher) -> None:
    r, _, rec = responder(matcher, Guess("spegniti", 0.99, "off"))
    await r.guess(Doubt("Spenditi.", "not_a_request"))
    await say(r, "no, abbassa il volume")
    assert not r.actions.system.off
    assert rec.keys and set(rec.keys) == {MEDIA_KEYS["volume_down"]}


async def test_a_refusal_of_closing_the_window_presses_nothing(matcher: CommandMatcher) -> None:
    r, _, rec = responder(matcher, Guess("chiudi la finestra", 0.6, "close_window"))
    await r.guess(Doubt("Chiudi la fenestra.", "not_a_request"))
    assert await say(r, "non chiudere la finestra") == "Va bene, lascio stare."
    assert rec.closed == []


async def test_the_questions_own_echo_is_no_answer(matcher: CommandMatcher) -> None:
    r, _, _ = responder(matcher, Guess("spegniti", 0.99, "off"))
    await r.guess(Doubt("Spenditi.", "not_a_request"))
    assert await say(r, "detto spegniti") == ""
    assert not r.actions.system.off and not r.awaiting
    assert r.last_route["route"] == "guess_echo"


async def test_unsure_guess_asks_and_a_yes_needs_no_second_question(
    matcher: CommandMatcher,
) -> None:
    r, _, rec = responder(matcher, Guess("chiudi la finestra", 0.6, "close_window"))
    recovery = await r.guess(Doubt("Chiudi la fenestra.", "not_a_request"))
    assert recovery is not None and recovery.verdict is Verdict.ASK
    assert await say(r, "sì, grazie") == "Fatto."  # no "Confermi?" after "Hai detto"
    assert rec.closed == [7]


async def test_a_confirmed_guess_closes_only_the_window_it_was_asked_about(
    matcher: CommandMatcher,
) -> None:
    """ "Hai detto: chiudi la finestra?" names no window: the yes is for the one in front then,
    not for one that came in front since (the user's choice, 25/12)."""
    r, _, rec = responder(matcher, Guess("chiudi la finestra", 0.6, "close_window"))
    await r.guess(Doubt("Chiudi la fenestra.", "not_a_request"))
    rec.front = Target(9, "Nuova scheda - Google Chrome")
    assert await say(r, "sì, grazie") == ANOTHER_WINDOW
    assert rec.closed == [] and r.last_route["route"] == "guess_window_changed"
    assert await say(r, "sì") != "Fatto." and rec.closed == []  # the question is over


async def test_a_guess_asked_with_no_window_closes_none_that_opens_later(
    matcher: CommandMatcher,
) -> None:
    rec = Recorder()
    rec.front = None
    r, _, _ = responder(matcher, None, rec)
    r.propose("chiudi la finestra")
    rec.front = Target(9, "Nuova scheda - Google Chrome")
    assert await say(r, "sì") == ANOTHER_WINDOW
    assert rec.closed == []


async def test_a_yes_with_more_words_after_it_answers_the_guess(matcher: CommandMatcher) -> None:
    r, _, rec = responder(matcher, None)
    r.propose("chiudi la finestra")
    assert await say(r, "sì, grazie mille davvero") == "Fatto."
    assert rec.closed == [7]


@pytest.mark.parametrize("guessed", ["spegniti", "chiudi la finestra"])
@pytest.mark.parametrize("said", NOT_A_YES)
async def test_a_phrase_that_is_not_only_a_yes_does_not_answer_the_guess(
    matcher: CommandMatcher, guessed: str, said: str
) -> None:
    r, _, rec = responder(matcher, None)
    r.propose(guessed)
    await say(r, said)
    assert not r.actions.system.off and 7 not in rec.closed


@pytest.mark.parametrize("said", ["si chiama Anna", "sì ma dopo", "ok ci penso", "certo ci penso"])
async def test_a_phrase_that_is_not_only_a_yes_is_a_new_request(
    matcher: CommandMatcher, said: str
) -> None:
    """The same path as any request: Claude hears it, word for word."""
    asked: list[str] = []

    async def claude(text: str) -> AsyncIterator[str]:
        asked.append(text)
        yield "Ok."

    r = LocalResponder(matcher, ActionRunner(Recorder().ctx()), fallback=claude)
    r.propose("spegniti")
    assert await say(r, said) == "Ok."
    assert not r.actions.system.off
    assert asked == [said] and r.last_route["route"] == "claude"


async def test_a_yes_that_repeats_the_guess_answers_it(matcher: CommandMatcher) -> None:
    """Not the question's echo: "sì, chiudi la finestra" at "Hai detto: chiudi la finestra?"."""
    r, _, rec = responder(matcher, None)
    r.propose("chiudi la finestra")
    assert await say(r, "sì, chiudi la finestra") == "Fatto."
    assert rec.closed == [7]


@pytest.mark.parametrize("said", ["No, Claudio.", "Non Claudio.", "Mai Claudio."])
async def test_a_refusal_with_the_name_refuses_the_guess(
    matcher: CommandMatcher, said: str
) -> None:
    r, _, rec = responder(matcher, None)
    r.propose("spegniti")
    assert await say(r, said) != ""
    assert not r.actions.system.off and rec.closed == []
    assert r.last_route["route"] == "guess_refused"


async def test_a_question_mark_after_the_yes_does_not_run_the_guess(
    matcher: CommandMatcher,
) -> None:
    r, _, rec = responder(matcher, None)
    r.propose("chiudi la finestra")
    await say(r, "Sì? Chiudi la finestra.")
    assert rec.closed == []


async def test_a_yes_that_repeats_switching_off_switches_off(matcher: CommandMatcher) -> None:
    r, _, _ = responder(matcher, None)
    r.propose("spegniti")
    await say(r, "sì, spegniti")
    assert r.actions.system.off


async def test_the_guess_repeated_without_a_yes_is_still_the_echo(matcher: CommandMatcher) -> None:
    r, _, rec = responder(matcher, None)
    r.propose("chiudi la finestra")
    assert await say(r, "chiudi la finestra") == ""
    assert rec.closed == [] and r.last_route["route"] == "guess_echo"


async def test_a_yes_and_another_request_is_a_new_request(matcher: CommandMatcher) -> None:
    asked: list[str] = []

    async def claude(text: str) -> AsyncIterator[str]:
        asked.append(text)
        yield "Ok."

    rec = Recorder()
    r = LocalResponder(matcher, ActionRunner(rec.ctx()), fallback=claude)
    r.propose("chiudi la finestra")
    assert await say(r, "sì, chiudi la porta") == "Ok."
    assert rec.closed == [] and asked == ["sì, chiudi la porta"]


async def test_a_yes_to_a_guessed_level_3_command_still_needs_its_confermo() -> None:
    level_3 = Command(id="delete", phrases=("cancella tutto",), action="close_window", level=3)
    r, _, rec = responder(CommandMatcher([level_3]), None)
    r.propose("cancella tutto")
    assert "confermo" in await say(r, "sì")
    assert rec.closed == [] and r.awaiting and r.last_route["route"] == "confirm"
    await say(r, "confermo")
    assert rec.closed == [7]


async def test_sure_level_2_command_still_asks_its_own_question(matcher: CommandMatcher) -> None:
    r, _, rec = responder(matcher, Guess("chiudi la finestra", 0.9, "close_window"))
    recovery = await r.guess(Doubt("Chiudi la fenestra.", "not_a_request"))
    assert recovery is not None and recovery.verdict is Verdict.ACT
    assert (await say(r, recovery.said)).endswith("Confermi?")
    assert rec.closed == []


async def test_silence_after_the_question_does_nothing(matcher: CommandMatcher) -> None:
    r, _, _ = responder(matcher, Guess("spegniti", 0.99, "off"))
    await r.guess(Doubt("Spenditi.", "not_a_request"))
    r.cancel_pending(silence=True)
    assert not r.awaiting and not r.actions.system.off


async def test_a_silence_before_the_question_does_not_ask_for_the_name(
    matcher: CommandMatcher,
) -> None:
    r, _, _ = responder(matcher, Guess("spegniti", 0.99, "off"))
    r.cancel_pending(silence=True)  # an earlier wake with nothing said after it
    await r.guess(Doubt("Spenditi.", "not_a_request"))
    assert r.awaiting and not r.name_needed


@pytest.mark.parametrize(
    "guess",
    [
        None,  # no answer from Claude
        Guess("", 0.0),  # not for Claudio
        Guess("che tempo fa", 0.9),  # a request, but not one of the commands
        Guess("basta", 0.3, "stop"),
    ],
)
async def test_dropped_as_before(matcher: CommandMatcher, guess: Guess | None) -> None:
    r, fake, _ = responder(matcher, guess)
    recovery = await r.guess(Doubt("Pasta.", "unsure"))
    assert recovery is not None and recovery.verdict is Verdict.DROP
    assert len(fake.calls) == 1 and not r.awaiting


async def test_claudes_words_become_the_commands_own(matcher: CommandMatcher) -> None:
    # Claude named off but wrote words no command matches: its first phrase is used.
    r, _, _ = responder(matcher, Guess("spegni il programma", 0.95, "off"))
    recovery = await r.guess(Doubt("Spenditi.", "not_a_request"))
    assert recovery is not None and recovery.said == "spegniti"


async def test_the_number_said_is_kept(matcher: CommandMatcher) -> None:
    r, _, rec = responder(matcher, Guess("alza volume di 5", 0.9, "volume_up"))
    recovery = await r.guess(Doubt("Alsa il volu di 5", "unsure"))
    assert recovery is not None
    await say(r, recovery.said)
    assert rec.keys == [MEDIA_KEYS["volume_up"]] * 5


@pytest.mark.parametrize(
    ("doubt", "settings"),
    [
        (Doubt("Spenditi.", "not_a_request", close=False), {}),  # far: the TV
        (Doubt("Spenditi.", "not_a_request"), {"enabled": False}),
        (Doubt("Spenditi.", "not_a_request"), {"near_floor": 95}),
    ],
)
async def test_no_call(matcher: CommandMatcher, doubt: Doubt, settings: dict[str, Any]) -> None:
    r, fake, _ = responder(matcher, Guess("spegniti", 0.99, "off"), **settings)
    assert await r.guess(doubt) is None
    assert fake.calls == []


async def test_no_guess_while_a_question_waits(matcher: CommandMatcher) -> None:
    r, fake, _ = responder(matcher, Guess("spegniti", 0.99, "off"))
    await say(r, "chiudi la finestra")  # "Confermi?"
    assert await r.guess(Doubt("Spenditi.", "not_a_request")) is None
    assert fake.calls == []


async def test_no_guess_while_off(matcher: CommandMatcher) -> None:
    # Off ("spegniti") nothing goes to Claude: a misheard "accenditi" is not guessed either.
    r, fake, _ = responder(matcher, Guess("accenditi", 0.99, "on"))
    r.actions.system.off = True
    assert await r.guess(Doubt("A cendi ti.", "not_a_request")) is None
    assert fake.calls == []


# --- the assistant ----------------------------------------------------------------------


def guessing(r: LocalResponder, assistant: Assistant, guess: Guess | None) -> FakeGuesser:
    fake = FakeGuesser(guess)
    r.fallback_guess = fake
    assistant.guess = r.guess
    return fake


async def test_a_misheard_command_in_the_window_is_done(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    assistant, speaker, rec, r = build_conversation(
        fake_vad, vad_settings, matcher, ["che ore sono", "Prossima."]
    )
    fake = guessing(r, assistant, Guess("canzone successiva", 0.9, "media_next"))
    await talk(assistant, make_frames, speaker, requests=2)
    assert rec.keys == [MEDIA_KEYS["next_track"]]
    assert [row["outcome"] for row in assistant.history][:2] == ["ok", "ok"]
    row = assistant.history[1]
    assert row["guessed_from"] == "Prossima." and row["guess_verdict"] == "act"
    doubt = fake.calls[0][0]
    assert doubt.wake_word == CONVERSATION and doubt.reason == "not_a_request"
    assert doubt.said_before.startswith("Sono le")  # the reply before


async def test_an_unsure_guess_is_asked_then_done_on_yes(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    assistant, speaker, _, r = build_conversation(
        fake_vad, vad_settings, matcher, ["che ore sono", "Spenditi.", "sì"]
    )
    guessing(r, assistant, Guess("spegniti", 0.95, "off"))
    await talk(assistant, make_frames, speaker, requests=3)
    assert speaker.spoken[1:] == [
        "Hai detto: spegniti?",
        "Mi spengo. Per riaccendermi di' Claudio, accenditi.",
    ]
    assert [row["outcome"] for row in assistant.history][:3] == ["ok", "ask", "ok"]
    assert r.actions.system.off


async def test_an_ask_row_keeps_the_route_of_its_question(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    # propose() writes last_route while the request is decided: the row must carry it.
    assistant, speaker, _, r = build_conversation(
        fake_vad, vad_settings, matcher, ["che ore sono", "Spenditi."]
    )
    guessing(r, assistant, Guess("spegniti", 0.95, "off"))
    await talk(assistant, make_frames, speaker, requests=2)
    row = assistant.history[1]
    assert row["outcome"] == "ask" and row["route"] == "guess" and row["guess"] == "spegniti"


async def test_a_guessed_basta_ends_the_conversation_at_once(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    assistant, speaker, _, r = build_conversation(
        fake_vad, vad_settings, matcher, ["che ore sono", "Pasta."]
    )
    guessing(r, assistant, Guess("basta", 0.6, "stop"))
    await talk(assistant, make_frames, speaker, requests=2)
    assert speaker.spoken[1:] == [""]  # "basta" says nothing: no "Hai detto: basta?"
    assert [row["outcome"] for row in assistant.history] == ["ok", "stopped"]
    assert assistant.history[1]["guess_verdict"] == "act"
    assert speaker.beeps[-1] == "cancel"


async def test_a_wrong_guess_is_dropped_as_before(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    assistant, speaker, rec, r = build_conversation(
        fake_vad, vad_settings, matcher, ["che ore sono", "Prossima."]
    )
    guessing(r, assistant, Guess("", 0.1))
    await talk(assistant, make_frames, speaker, requests=2)
    assert rec.keys == [] and len(speaker.spoken) == 1
    assert [row["outcome"] for row in assistant.history] == ["ok", "conversation_end"]
    assert assistant.history[1]["guess_verdict"] == "drop"


async def test_a_failing_guess_drops_the_phrase(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    assistant, speaker, _, _ = build_conversation(
        fake_vad, vad_settings, matcher, ["che ore sono", "Prossima."]
    )

    async def broken(doubt: Doubt) -> Recovery | None:
        raise RuntimeError("boom")

    assistant.guess = broken
    await talk(assistant, make_frames, speaker, requests=2)
    assert [row["outcome"] for row in assistant.history] == ["ok", "conversation_end"]


@pytest.mark.parametrize(
    "decision",
    [
        Decision(Kind.NOT_REQUEST, "Basta.", "echo"),  # Claudio's own voice
        Decision(Kind.NOISE, "Basta.", "quiet"),  # nobody at the microphone
        Decision(Kind.EMPTY, ""),
    ],
)
async def test_own_voice_and_silence_are_never_guessed(
    fake_vad, vad_settings, matcher, decision: Decision
) -> None:
    assistant, _, _, r = build_conversation(fake_vad, vad_settings, matcher, [])
    fake = guessing(r, assistant, Guess("basta", 0.99, "stop"))
    inter = Interaction(clock=assistant.clock)
    assert await assistant._recover(decision, Heard(CONVERSATION), inter) is None
    assert fake.calls == []


def _commands(matcher: CommandMatcher) -> list[Command]:
    return load_commands(COMMANDS_FILE)


async def test_a_sure_guess_that_loses_a_not_is_asked(matcher: CommandMatcher) -> None:
    r, _, _ = responder(matcher, Guess("alza il volume", 0.9, "volume_up"))
    recovery = await r.guess(Doubt("Non alzare il volume.", "not_a_request", close=True))
    assert recovery is not None and recovery.verdict is Verdict.ASK


@pytest.mark.parametrize(
    ("heard", "candidate"),
    [
        ("Non aprire la cartella download.", "Apri la cartella download."),
        ("Non ricordarti che Anna è a Roma.", "Ricordati che Anna è a Roma."),
    ],
)
def test_the_closed_list_never_loses_a_not(
    matcher: CommandMatcher, heard: str, candidate: str
) -> None:
    r, _, _ = responder(matcher, None)
    assert not r.keeps_verb(heard, candidate) and r.keeps_verb(candidate, candidate)


def test_the_closed_list_still_finds_a_stop(matcher: CommandMatcher) -> None:
    r, _, _ = responder(matcher, None)
    assert r.keeps_verb("Claudio, non basta.", "Claudio, no, basta.")

"""A local "Confermi?" survives silence like Claude's, local commands are in Claude's history,
and a typed message never answers a question asked by voice (Task 9a)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from claudio.app import TYPED_CANCELS_QUESTION, Assistant
from claudio.audio.vad import Endpointer
from claudio.brain.claude import ACTION_TTL_S as CLAUDE_TTL_S
from claudio.brain.claude import ACTIONS_NOTE, LOCAL_NOTE, ClaudeBrain
from claudio.config import ClaudeSettings
from claudio.cost.pricing import Pricing, load_pricing
from claudio.memory.store import MemoryStore
from claudio.memory.voice import MemoryVoice
from claudio.router.actions import NO_WINDOW, ActionRunner, Target
from claudio.router.matcher import CommandMatcher
from claudio.router.responder import LocalResponder
from claudio.safety.confirmation import (
    ACTION_TTL_S,
    ASK_AGAIN,
    ASK_AGAIN_EXPLICIT,
    ASK_FOR_THE_WORD,
    NEEDS_THE_WORD,
)
from tests.unit.test_actions import Recorder
from tests.unit.test_app import AudioClock, FakeSpeaker, FakeStt, FakeWake
from tests.unit.test_claude_brain import FakeClient, Monotonic
from tests.unit.test_cost import PRICES, tracker


@pytest.fixture(scope="module")
def pricing() -> Pricing:
    return load_pricing(PRICES)


def local(matcher: CommandMatcher, rec: Recorder, clock: Monotonic, **hooks: Any) -> LocalResponder:
    return LocalResponder(matcher, ActionRunner(rec.ctx()), clock=clock, **hooks)


async def say(r: LocalResponder, text: str) -> str:
    return "".join([c async for c in r.respond(text)])


# --- the question names the window and the yes closes that one -------------------------


async def test_the_close_question_names_the_program(matcher: CommandMatcher) -> None:
    rec = Recorder()
    r = local(matcher, rec, Monotonic())
    assert await say(r, "chiudi la finestra") == "Chiudo Blocco note. Confermi?"
    assert await say(r, "sì") == "Fatto."
    assert rec.closed == [7]


async def test_the_yes_closes_the_window_of_the_question_not_the_one_in_front_now(
    matcher: CommandMatcher,
) -> None:
    rec = Recorder()
    r = local(matcher, rec, Monotonic())
    await say(r, "chiudi la finestra")
    rec.front = Target(9, "Nuova scheda - Google Chrome")
    await say(r, "sì")
    assert rec.closed == [7]


async def test_no_window_in_front_means_no_question(matcher: CommandMatcher) -> None:
    rec = Recorder()
    rec.front = None
    r = local(matcher, rec, Monotonic())
    assert await say(r, "chiudi la finestra") == NO_WINDOW
    assert not r.awaiting and rec.closed == []


async def test_a_window_closed_by_hand_meanwhile_is_said(matcher: CommandMatcher) -> None:
    rec = Recorder()
    rec.close = lambda handle: False  # type: ignore[method-assign]
    r = local(matcher, rec, Monotonic())
    await say(r, "chiudi la finestra")
    assert await say(r, "sì") == "La finestra non c'è più."


async def test_the_question_asked_again_by_name_keeps_the_first_window(
    matcher: CommandMatcher,
) -> None:
    rec = Recorder()
    r = local(matcher, rec, Monotonic())
    await say(r, "chiudi la finestra")
    rec.front = Target(9, "Nuova scheda - Google Chrome")
    assert await say(r, "Claudio, chiudi la finestra") == "Chiudo Blocco note. Confermi?"
    await say(r, "sì")
    assert rec.closed == [7]


# --- rule 1: the question waits, like Claude's ------------------------------------------


def test_one_window_for_both_kinds_of_question() -> None:
    assert ACTION_TTL_S == CLAUDE_TTL_S == 60.0


async def test_the_confirmation_holds_at_59_seconds(matcher: CommandMatcher) -> None:
    rec, clock = Recorder(), Monotonic()
    r = local(matcher, rec, clock)
    await say(r, "chiudi la finestra")
    clock.t += 59
    assert r.awaiting
    assert await say(r, "Claudio, confermo") == "Fatto."
    assert rec.closed == [7]


async def test_the_confirmation_is_over_at_61_seconds(matcher: CommandMatcher) -> None:
    rec, clock = Recorder(), Monotonic()
    r = local(matcher, rec, clock)
    await say(r, "chiudi la finestra")
    clock.t += 61
    assert not r.awaiting and not r.needs_voice
    assert await say(r, "Claudio, confermo") == "Questo non lo so ancora fare."  # a normal request
    assert rec.closed == [] and r.last_route["route"] == "unknown"


async def test_silence_leaves_the_question_waiting_and_a_no_refuses(
    matcher: CommandMatcher,
) -> None:
    rec, clock = Recorder(), Monotonic()
    r = local(matcher, rec, clock)
    await say(r, "chiudi la finestra")
    r.cancel_pending(silence=True)
    assert r.awaiting
    assert await say(r, "Claudio, no") == "Va bene, non lo faccio."
    assert rec.closed == [] and r.last_route["route"] == "refused"


async def test_cancel_without_silence_still_clears_the_question(matcher: CommandMatcher) -> None:
    r = local(matcher, Recorder(), Monotonic())
    await say(r, "chiudi la finestra")
    r.cancel_pending()
    assert not r.awaiting


# --- rule 2: local commands in Claude's history -----------------------------------------


def brain(pricing: Pricing, client: FakeClient, clock: Monotonic) -> ClaudeBrain:
    return ClaudeBrain(client, tracker(pricing, 1.0), ClaudeSettings(tell_time=False), clock=clock)


def wired(
    matcher: CommandMatcher, b: ClaudeBrain, clock: Monotonic, **extra: Any
) -> LocalResponder:
    return local(
        matcher,
        Recorder(),
        clock,
        fallback=b.ask,
        fallback_info=lambda: b.last_call,
        fallback_note=b.note_local,
        **extra,
    )


async def test_claude_is_told_what_a_local_command_answered(
    matcher: CommandMatcher, pricing: Pricing
) -> None:
    client, clock = FakeClient(["Dante."]), Monotonic()
    r = wired(matcher, brain(pricing, client, clock), clock)
    time_said = await say(r, "che ore sono")
    await say(r, "chi ha scritto la Divina Commedia")
    assert client.calls[0]["messages"] == [
        {"role": "user", "content": "che ore sono"},
        {"role": "assistant", "content": f"{time_said} {LOCAL_NOTE}"},
        {"role": "user", "content": "chi ha scritto la Divina Commedia"},
    ]


async def test_the_confirmation_turns_are_noted_too(
    matcher: CommandMatcher, pricing: Pricing
) -> None:
    b = brain(pricing, FakeClient(), clock := Monotonic())
    r = wired(matcher, b, clock)
    asked = await say(r, "chiudi la finestra")
    done = await say(r, "sì")
    assert list(b._history) == [
        ("chiudi la finestra", f"{asked} {LOCAL_NOTE}"),
        ("sì", f"{done} {LOCAL_NOTE}"),
    ]
    await say(r, "chiudi la finestra")
    refused = await say(r, "no")
    assert list(b._history)[-1] == ("no", f"{refused} {LOCAL_NOTE}")


async def test_nothing_is_written_while_off(matcher: CommandMatcher, pricing: Pricing) -> None:
    b = brain(pricing, FakeClient(), clock := Monotonic())
    r = wired(matcher, b, clock)
    r.actions.system.apply("off")
    await say(r, "che ore sono")
    assert list(b._history) == []


async def test_nothing_is_written_for_repeat_stop_or_a_memory_reply(
    matcher: CommandMatcher, pricing: Pricing, tmp_path: Path
) -> None:
    b = brain(pricing, FakeClient(), clock := Monotonic())
    voice = MemoryVoice(MemoryStore(tmp_path / "memory.db"))
    r = wired(matcher, b, clock, memory=voice)
    await say(r, "ricordati che il gatto si chiama Leo")
    assert r.last_route["route"] == "memory"
    await say(r, "ripeti")
    await say(r, "basta")
    assert list(b._history) == []


async def test_a_local_turn_is_never_read_as_outside_text(
    matcher: CommandMatcher, pricing: Pricing
) -> None:
    b = brain(pricing, FakeClient(), clock := Monotonic())
    r = wired(matcher, b, clock)
    before = b._read_outside()
    await say(r, "che ore sono")
    assert ACTIONS_NOTE not in LOCAL_NOTE
    assert b._read_outside() is before is False


def test_note_local_prunes_like_the_other_turns(pricing: Pricing) -> None:
    clock = Monotonic()
    b = ClaudeBrain(
        FakeClient(),
        tracker(pricing, 1.0),
        ClaudeSettings(tell_time=False, history_turns=2),
        clock=clock,
    )
    for n in range(3):
        b.note_local(f"q{n}", f"a{n}")
    assert list(b._history) == [("q1", f"a1 {LOCAL_NOTE}"), ("q2", f"a2 {LOCAL_NOTE}")]
    assert b._last_turn == clock.t


# --- rule 7: a typed message never answers a spoken question -----------------------------


def typed_assistant(fake_vad: Any, vad_settings: Any, r: LocalResponder) -> Assistant:
    return Assistant(
        FakeWake({3}),
        Endpointer(fake_vad, vad_settings),
        FakeStt([]),
        r,
        FakeSpeaker(),
        clock=AudioClock(),
        system=r.actions.system,
    )


async def test_a_typed_yes_never_confirms_a_local_question(
    fake_vad: Any, vad_settings: Any, matcher: CommandMatcher
) -> None:
    rec = Recorder()
    r = local(matcher, rec, Monotonic())
    assistant = typed_assistant(fake_vad, vad_settings, r)
    await say(r, "chiudi la finestra")  # armed by voice
    reply = await assistant.handle_typed("sì")
    assert reply.startswith(TYPED_CANCELS_QUESTION)
    assert rec.closed == [] and not r.awaiting


@pytest.mark.parametrize("waits", [True, False], ids=["still waiting", "lost just now"])
async def test_a_typed_i_said_it_never_confirms_a_spoken_question(
    fake_vad: Any, vad_settings: Any, matcher: CommandMatcher, waits: bool
) -> None:
    """ "Ho detto X" is a yes to the question about X, but only aloud."""
    rec = Recorder()
    r = local(matcher, rec, Monotonic())
    assistant = typed_assistant(fake_vad, vad_settings, r)
    assistant.on_heard = r.heard  # as in __main__
    await say(r, "chiudi la finestra")
    if not waits:
        r.cancel_pending()
    await assistant.handle_typed("ho detto chiudi la finestra")
    assert rec.closed == []


async def test_i_said_it_is_no_yes_to_a_question_that_was_only_written(
    fake_vad: Any, vad_settings: Any, matcher: CommandMatcher
) -> None:
    """Written, "chiudi la finestra" is told to be asked aloud: then "Confermi?" comes first."""
    rec = Recorder()
    r = local(matcher, rec, Monotonic())
    assistant = typed_assistant(fake_vad, vad_settings, r)
    assistant.on_heard = r.heard
    await assistant.handle_typed("chiudi la finestra")
    await say(r, "ho detto chiudi la finestra")
    assert rec.closed == [] and r.awaiting


async def test_a_typed_yes_never_confirms_claudes_question(
    fake_vad: Any, vad_settings: Any, matcher: CommandMatcher
) -> None:
    armed = [True]
    events: list[str] = []

    async def claude(text: str) -> AsyncIterator[str]:
        events.append(f"ask {text}")
        yield "Ok."

    def cancel(cut: bool) -> None:
        events.append("cancel")
        armed.clear()

    r = local(
        matcher,
        Recorder(),
        Monotonic(),
        fallback=claude,
        fallback_awaiting=lambda: bool(armed),
        fallback_cancel=cancel,
    )
    assistant = typed_assistant(fake_vad, vad_settings, r)
    reply = await assistant.handle_typed("sì")
    assert reply.startswith(TYPED_CANCELS_QUESTION)
    assert events == ["cancel", "ask sì"]  # the question is gone before the text is a request


# --- fix round 1 -----------------------------------------------------------------------------


async def test_switching_off_ends_every_question(
    fake_vad: Any, vad_settings: Any, matcher: CommandMatcher
) -> None:
    rec = Recorder()
    r = local(matcher, rec, Monotonic())
    typed_assistant(fake_vad, vad_settings, r)  # subscribes to the system changes
    await say(r, "chiudi la finestra")
    r.cancel_pending(silence=True)
    r.actions.system.apply("off")
    r.actions.system.apply("on")
    assert not r.awaiting
    assert await say(r, "Claudio, sì") == "Questo non lo so ancora fare."
    assert rec.closed == []


async def test_switching_off_ends_claudes_question_and_the_proposal_too(
    fake_vad: Any, vad_settings: Any, matcher: CommandMatcher
) -> None:
    armed = [True]
    r = local(
        matcher,
        Recorder(),
        Monotonic(),
        fallback_awaiting=lambda: bool(armed),
        fallback_cancel=lambda cut: armed.clear(),
    )
    typed_assistant(fake_vad, vad_settings, r)
    r.propose("alza il volume")
    r.actions.system.apply("off")
    assert not armed and not r.awaiting


async def test_a_local_command_does_not_revive_an_old_history(
    matcher: CommandMatcher, pricing: Pricing
) -> None:
    client, clock = FakeClient(["Ok."]), Monotonic()
    b = brain(pricing, client, clock)
    r = wired(matcher, b, clock)
    await say(r, "chi ha scritto la Divina Commedia")
    clock.t += ClaudeSettings().history_reset_s + 1
    await say(r, "che ore sono")
    assert [q for q, _ in b._history] == ["che ore sono"]


async def test_the_system_commands_leave_nothing_in_claudes_history(
    matcher: CommandMatcher, pricing: Pricing
) -> None:
    b = brain(pricing, FakeClient(), clock := Monotonic())
    r = wired(matcher, b, clock)
    for said in ("spegniti", "accenditi"):
        await say(r, said)
        assert list(b._history) == [], said


# --- Task 3: an answer not heard is asked once more; the name cancels --------------------

CLOSE_AGAIN = ASK_AGAIN.format(what="Chiudi la finestra")
WIPE_AGAIN = ASK_AGAIN_EXPLICIT.format(what="Dimentica tutto")


@pytest.mark.parametrize("blank", ["", "boh, forse"])
async def test_a_blank_or_unclear_answer_asks_once_more_then_cancels(
    matcher: CommandMatcher, blank: str
) -> None:
    rec = Recorder()
    r = local(matcher, rec, Monotonic())
    await say(r, "chiudi la finestra")
    assert await say(r, blank) == CLOSE_AGAIN
    assert r.awaiting and r.last_route.get("asked_again") is True
    assert await say(r, blank) == "Non ho capito: non lo faccio."
    assert not r.awaiting and rec.closed == []


async def test_the_scene_of_17_16_09_asks_once_then_cancels(matcher: CommandMatcher) -> None:
    rec = Recorder()
    r = local(matcher, rec, Monotonic())
    await say(r, "chiudi la finestra")
    assert await say(r, "Si apre il blocco note.") == CLOSE_AGAIN
    assert await say(r, "Si apre il blocco note.") == "Non ho capito: non lo faccio."
    assert rec.closed == []


async def test_after_the_second_question_a_yes_runs_and_a_no_cancels(
    matcher: CommandMatcher,
) -> None:
    rec = Recorder()
    r = local(matcher, rec, Monotonic())
    await say(r, "chiudi la finestra")
    await say(r, "")
    assert await say(r, "sì") == "Fatto."
    await say(r, "chiudi la finestra")
    await say(r, "")
    assert await say(r, "no") == "Va bene, non lo faccio."
    assert rec.closed == [7] and not r.awaiting


async def test_the_second_question_waits_a_full_ttl(matcher: CommandMatcher) -> None:
    clock = Monotonic()
    r = local(matcher, Recorder(), clock)
    await say(r, "chiudi la finestra")
    clock.t += 50
    await say(r, "")
    clock.t += 59
    assert r.awaiting  # 109 s after the first question, 59 after the second
    clock.t += 2
    assert not r.awaiting


async def test_level_3_asks_again_with_the_explicit_words(matcher: CommandMatcher) -> None:
    r = local(matcher, Recorder(), Monotonic())
    await say(r, "dimentica tutto")
    assert await say(r, "") == WIPE_AGAIN


async def test_a_clear_confermo_still_runs_after_a_second_question(
    matcher: CommandMatcher,
) -> None:
    rec = Recorder()
    r = local(matcher, rec, Monotonic())
    await say(r, "chiudi la finestra")
    await say(r, "")
    assert await say(r, "Claudio, confermo") == "Fatto."


async def test_the_name_over_an_open_question_cancels_it_and_answers_the_request(
    matcher: CommandMatcher,
) -> None:
    rec = Recorder()
    r = local(matcher, rec, Monotonic())
    await say(r, "chiudi la finestra")
    reply = await say(r, "Claudio, che ore sono")
    assert reply.startswith("Va bene, non lo faccio. ") and len(reply) > 30
    assert r.last_route["command"] == "tell_time" and not r.awaiting
    assert rec.closed == []


async def test_the_name_cancels_the_second_question_too(matcher: CommandMatcher) -> None:
    r = local(matcher, Recorder(), Monotonic())
    await say(r, "chiudi la finestra")
    await say(r, "")
    reply = await say(r, "Claudio, che ore sono")
    assert reply.startswith("Va bene, non lo faccio. ") and not r.awaiting


async def test_the_name_with_nothing_after_it_only_cancels(matcher: CommandMatcher) -> None:
    rec = Recorder()
    r = local(matcher, rec, Monotonic())
    await say(r, "chiudi la finestra")
    assert await say(r, "Certo. Hey Claudio.") == "Va bene, non lo faccio."
    assert not r.awaiting and rec.closed == []


async def test_hey_claudio_si_is_still_a_yes(matcher: CommandMatcher) -> None:
    rec = Recorder()
    r = local(matcher, rec, Monotonic())
    await say(r, "chiudi la finestra")
    assert await say(r, "Hey Claudio, sì.") == "Fatto."
    assert rec.closed == [7]


async def test_the_scene_of_17_20_17_cancels_and_answers_in_one_stream(
    matcher: CommandMatcher, pricing: Pricing
) -> None:
    client, clock = FakeClient(["Ho un'idea."]), Monotonic()
    r = wired(matcher, brain(pricing, client, clock), clock)
    await say(r, "chiudi la finestra")
    assert await say(r, "Claudio, che idea hai?") == "Va bene, non lo faccio. Ho un'idea."
    assert "che idea hai?" in client.calls[0]["messages"][-1]["content"]


# --- Cleanup: the name rule fires only on a phrase unclear at level 2 ---------------------


async def test_claudio_si_at_level_3_asks_again_instead_of_cancelling(
    matcher: CommandMatcher,
) -> None:
    r = local(matcher, Recorder(), Monotonic())
    await say(r, "dimentica tutto")
    second = ASK_FOR_THE_WORD.format(what="Dimentica tutto")
    assert await say(r, "Claudio, sì") == second
    assert r.question_waiting == (second, 3)  # as it was said: a "confermo" over it answers it
    assert r.awaiting and r.last_route.get("asked_again") is True
    assert await say(r, "sì") == NEEDS_THE_WORD
    assert not r.awaiting


async def test_the_row_keeps_the_name_cancel_when_words_follow(matcher: CommandMatcher) -> None:
    r = local(matcher, Recorder(), Monotonic())
    await say(r, "chiudi la finestra")
    await say(r, "Claudio, che ore sono")
    assert r.last_route["command"] == "tell_time" and r.last_route["cancelled_by_name"] is True


async def test_the_question_said_again_unheard_names_the_same_window(
    matcher: CommandMatcher,
) -> None:
    rec = Recorder()
    r = local(matcher, rec, Monotonic())
    await say(r, "chiudi la finestra")
    r.reply_cut([])  # nothing of the question was played
    rec.front = Target(9, "Nuova scheda - Google Chrome")
    assert await say(r, "sì") == "Chiudo Blocco note. Confermi?"  # said again, same window
    assert rec.closed == []
    assert await say(r, "sì") == "Fatto."
    assert rec.closed == [7]


# --- the closed list never changes the verb ------------------------------------


def test_a_correction_never_swaps_the_verb(matcher: CommandMatcher) -> None:
    r = local(matcher, Recorder(), Monotonic())
    assert not r.keeps_verb("Claudio, chiudi il blocco note.", "Claudio, apri il blocco note.")
    assert r.keeps_verb("Claudio, a prick roam", "apri chrome")
    # No command matches the candidate (a memory request or Claude's): no verb to keep.
    assert matcher.match("raccontami una barzelletta") is None
    assert r.keeps_verb("Claudio, chiudi chrome", "raccontami una barzelletta")

"""Safety levels: the question, the answer, and the assistant listening for it."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest

from claudio.app import Assistant, State
from claudio.audio.vad import Endpointer
from claudio.router.actions import ActionRunner, Target
from claudio.router.matcher import Command, CommandMatcher, Match, load_commands
from claudio.router.responder import LocalResponder
from claudio.safety.confirmation import (
    ASK_AGAIN,
    ASK_AGAIN_EXPLICIT,
    ASK_FOR_THE_WORD,
    ASK_LEVEL_2,
    ASK_LEVEL_3,
    LEVEL_CONFIRM,
    LEVEL_EXPLICIT,
    Answer,
    parse_answer,
    question,
)
from tests.unit.test_actions import Recorder
from tests.unit.test_app import AudioClock, FakeSpeaker, FakeStt, FakeWake

# A yes word, and words that say something else: each of these must leave the action alone.
NOT_A_YES = [
    "si chiama Anna",
    "sì ma dopo",
    "sì ma poi è andato via",
    "si mica tanto",
    "certo neanche per sogno",
    "si nemmeno per idea",
    "sì ma più tardi",
    "certo magari domani",
    "sì lo faccio io",
    "si forse",
    "certo ci penso",
    "si vede",
    "si fa tardi",
    "sì apri chrome",
    "ok più tardi",
    "ok ci penso",
    "ok forse domani",
    "ok apri chrome",
    "ok che ore sono",
    "certo che non voglio dimenticarlo",
    "va bene ma non adesso",
    "si va",
    "ok senti",
    "ok scusa",
    "ok quindi adesso",
    "fallo tu",
    "fallo io",
    "fallo tu domani",
    "fai pure e apri chrome",
    "fallo dopo",
    "per favore apri chrome",
    "Sì, ma...",  # "ma" and "allora" open a yes ("ma sì"), they never follow it
    "Va bene, ma",
    "Certo, ma",
    "Ok, ma...",
    "Ok, allora...",
    "sì, allora",
    "sì ma dai",
    "sì ma grazie",
    "ma sì ma sì",
]


@pytest.mark.parametrize(
    "text",
    [
        "Sì.",
        "si",
        "Sì, certo",
        "va bene",
        "ok",
        "Okay!",
        "procedi",
        "Hey Claudio, sì",
    ],
)
def test_yes(text: str) -> None:
    assert parse_answer(text) is Answer.YES


@pytest.mark.parametrize(
    "text",
    [
        "sì",
        "sì sì",
        "sì, grazie",
        "sì, grazie mille",
        "sì, grazie mille davvero",
        "sì, va bene",
        "sì, va bene, grazie mille",
        "sì, per favore",
        "sì, per favore, grazie mille",
        "sì, procedi pure per favore",
        "va bene",
        "fai pure",
        "certo",
        "certo, grazie",
        "ok",
        "sì fallo",
        "ma sì",
        "ma certo",
        "dai sì",
        "allora sì",
        "ehm sì",
        "sì sì sì",
        "sì, grazie mille, Clodio",  # as Whisper may spell it
        "sì, va bene, va bene",
        "sì vai",
        "ok vai",
        "sì, usalo",
        "sì perfetto",
        "sì giusto",
        "certo che sì",
        "assolutamente sì",
        "sì d'accordo",
        "sì adesso",
        "va bene così",
        "okay fine",
    ],
)
def test_a_yes_may_hold_only_yes_words_courtesy_hesitations_and_the_name(text: str) -> None:
    assert parse_answer(text) is Answer.YES


@pytest.mark.parametrize("text", NOT_A_YES)
def test_a_yes_word_among_other_words_is_not_a_yes(text: str) -> None:
    assert parse_answer(text) is not Answer.YES


@pytest.mark.parametrize("text", ["grazie mille", "per favore", "allora", "scusa"])
def test_courtesy_without_a_yes_word_is_not_a_yes(text: str) -> None:
    assert parse_answer(text) is Answer.UNCLEAR


@pytest.mark.parametrize(
    "text",
    [
        "No.",
        "no grazie",
        "annulla",
        "Non farlo",
        "lascia stare",
        "stop",
        "sì, anzi no",
        "no Claudio, va bene",  # the name after the "no" is stripped with it: no still wins
        "no Claudio sì",
        "no Claudio",
        "non Claudio, ok",
    ],
)
def test_no_wins(text: str) -> None:
    assert parse_answer(text) is Answer.NO


@pytest.mark.parametrize("text", ["Sì?", "Va bene?", "Certo?", "Ah sì? Davvero?", "ok ?"])
def test_a_question_is_not_a_yes(text: str) -> None:
    assert parse_answer(text) is Answer.UNCLEAR


@pytest.mark.parametrize(
    "text", ["Sì?!", "Sì?.", "Sì?...", "Sì? Grazie.", "Va bene? Grazie.", "Ok? Sì."]
)
def test_a_question_mark_anywhere_is_not_a_yes(text: str) -> None:
    assert parse_answer(text) is Answer.UNCLEAR


@pytest.mark.parametrize("text", ["Sì, Claudio.", "Ok Claudio.", "Claudio, sì.", "Claudio, ok."])
def test_a_yes_with_the_name_is_a_yes(text: str) -> None:
    assert parse_answer(text) is Answer.YES


@pytest.mark.parametrize("text", ["Claudio.", "Hey Claudio.", "Allora Claudio.", "E Claudio."])
def test_the_name_alone_is_unclear(text: str) -> None:
    assert parse_answer(text) is Answer.UNCLEAR


@pytest.mark.parametrize("text", ["Sì？", "Ok Claudio？", "Sì⁇", "Sì‽"])
def test_every_question_mark_asks(text: str) -> None:
    assert parse_answer(text) is Answer.UNCLEAR


@pytest.mark.parametrize(
    "text", ["Ok. Hey Claudio.", "Sì. Hey Claudio.", "Hey, sì, Claudio.", "Ehi sì Claudio"]
)
def test_a_greeting_is_a_new_call_not_a_yes(text: str) -> None:
    assert parse_answer(text) is Answer.UNCLEAR


@pytest.mark.parametrize("text", ["Sì, Claudia.", "E Claudio, sì."])
def test_the_fallback_still_reads_a_yes(text: str) -> None:
    assert parse_answer(text) is Answer.YES


def test_the_fallback_runs_only_when_nothing_is_left() -> None:
    # Fails safe: the part after the name has no yes word, the second question covers it.
    assert parse_answer("Sì, Claudio, grazie.") is Answer.UNCLEAR


def test_level_3_wants_the_explicit_word_also_with_the_name() -> None:
    assert parse_answer("Sì, Claudio.", 3) is Answer.UNCLEAR
    assert parse_answer("Ok Claudio.", 3) is Answer.UNCLEAR
    assert parse_answer("Claudio, confermo.", 3) is Answer.YES


def test_a_question_is_not_an_explicit_confirmation() -> None:
    assert parse_answer("confermo?", 3) is Answer.UNCLEAR


def test_a_refusal_in_a_question_is_still_a_no() -> None:
    assert parse_answer("no?") is Answer.NO
    assert parse_answer("No? Sì.") is Answer.NO


@pytest.mark.parametrize("text", ["", "apri chrome", "boh", "Claudio", "che ore sono"])
def test_anything_else_is_unclear(text: str) -> None:
    assert parse_answer(text) is Answer.UNCLEAR


@pytest.mark.parametrize(
    "text",
    [
        "confermo",
        "Sì, confermo.",
        "sì confermo",
        "confermo grazie",
        "ok confermo",
        "conferma",
    ],
)
def test_level_3_needs_an_explicit_confirmation(text: str) -> None:
    assert parse_answer(text, 3) is Answer.YES


@pytest.mark.parametrize("text", ["ti confermo che ci vediamo domani", "confermo che è vero"])
def test_level_3_confirmation_holds_nothing_else(text: str) -> None:
    assert parse_answer(text, 3) is Answer.UNCLEAR


def test_level_3_si_alone_and_a_refused_confirmation() -> None:
    assert parse_answer("si", 3) is Answer.UNCLEAR
    assert parse_answer("non confermo", 3) is Answer.NO


@pytest.mark.parametrize("text", ["sì", "ok", "yes", "va bene", "go ahead"])
def test_level_3_does_not_take_a_plain_yes(text: str) -> None:
    assert parse_answer(text, 3) is Answer.UNCLEAR


def test_level_3_refusal() -> None:
    assert parse_answer("non confermo", 3) is Answer.NO


def test_question_falls_back_to_the_level(tmp_path: Path) -> None:
    plain2 = Command(id="x", phrases=("x",), action="close_window", level=2)
    plain3 = Command(id="y", phrases=("y",), action="close_window", level=3)
    assert question(Match(plain2, 100)) == "Confermi?"
    assert "confermo" in question(Match(plain3, 100))
    own = Command(id="z", phrases=("z",), action="x", level=2, confirm="Sicuro?")
    assert question(Match(own, 100)) == "Sicuro?"


def test_question_never_says_a_private_title() -> None:
    close = Command(
        id="c", phrases=("c",), action="close_window", level=2, confirm="Chiudo {window}."
    )
    words = ["credentials", "keepass"]
    secret = question(Match(close, 100), Target(1, "credentials"), words)
    assert "la finestra in primo piano" in secret and "credentials" not in secret
    shown = question(Match(close, 100), Target(1, "Senza nome - Blocco note"), words)
    assert shown == "Chiudo Blocco note."


def test_the_users_answers_stay_after_english_goes() -> None:
    """Words the user says in Italian that look English keep their meaning."""
    assert parse_answer("ok") is Answer.YES and parse_answer("confermo") is Answer.YES
    assert parse_answer("stop") is Answer.NO and parse_answer("lascia stare") is Answer.NO


def test_invalid_level_is_refused(tmp_path: Path) -> None:
    bad = tmp_path / "c.toml"
    bad.write_text(
        '[[command]]\nid = "a"\nphrases = ["a"]\naction = "close_window"\nlevel = 4\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"livello|level"):
        load_commands(bad)


def test_shipped_close_window_is_level_2(matcher: CommandMatcher) -> None:
    match = matcher.match("chiudi la finestra")
    assert match is not None and match.command.level == 2


def responder(matcher: CommandMatcher, rec: Recorder) -> LocalResponder:
    return LocalResponder(matcher, ActionRunner(rec.ctx()))


async def say(r: LocalResponder, text: str) -> str:
    return "".join([c async for c in r.respond(text)])


async def test_level_2_asks_then_runs_on_yes(matcher: CommandMatcher) -> None:
    rec = Recorder()
    r = responder(matcher, rec)
    assert await say(r, "chiudi la finestra") == "Chiudo Blocco note. Confermi?"
    assert r.awaiting and rec.closed == []
    assert r.last_route["route"] == "confirm"
    assert await say(r, "sì") == "Fatto."
    assert rec.closed == [7]
    assert not r.awaiting and r.last_route["route"] == "confirmed"


async def test_level_2_refused_or_unclear_does_nothing(matcher: CommandMatcher) -> None:
    rec = Recorder()
    r = responder(matcher, rec)
    await say(r, "chiudi la finestra")
    assert await say(r, "no") == "Va bene, non lo faccio."
    await say(r, "chiudi la finestra")
    assert await say(r, "apri chrome") == ASK_AGAIN.format(what="Chiudi la finestra")
    assert await say(r, "apri chrome") == "Non ho capito: non lo faccio."  # the second time
    assert rec.closed == [] and rec.ran == []  # Chrome was not opened either
    assert r.last_route["answer"] == "unclear"


@pytest.mark.parametrize("said", NOT_A_YES)
async def test_a_phrase_that_is_not_only_a_yes_does_not_run_the_command(
    matcher: CommandMatcher, said: str
) -> None:
    rec = Recorder()
    r = responder(matcher, rec)
    await say(r, "chiudi la finestra")
    await say(r, said)
    assert rec.closed == []
    if r.awaiting:  # unclear: asked once more, then cancelled (a refusal cancels at once)
        await say(r, said)
    assert rec.closed == [] and not r.awaiting


async def test_cancel_pending(matcher: CommandMatcher) -> None:
    rec = Recorder()
    r = responder(matcher, rec)
    await say(r, "chiudi la finestra")
    r.cancel_pending()
    assert not r.awaiting
    assert await say(r, "sì") == "Questo non lo so ancora fare."  # a later "sì" runs nothing
    assert rec.closed == []


async def test_off_never_asks(matcher: CommandMatcher) -> None:
    rec = Recorder()
    r = responder(matcher, rec)
    r.actions.system.apply("off")
    assert await say(r, "chiudi la finestra") == ""
    assert not r.awaiting


# The whole loop: question, then the answer heard without the wake word.


def build(fake_vad, vad_settings, matcher: CommandMatcher, texts: list[str]):
    rec = Recorder()
    speaker = FakeSpeaker()
    r = responder(matcher, rec)
    wake = FakeWake({3})
    assistant = Assistant(
        wake, Endpointer(fake_vad, vad_settings), FakeStt(texts), r, speaker, clock=AudioClock()
    )
    return assistant, speaker, rec, r


async def feed(assistant: Assistant, speaker: FakeSpeaker, make_frames, answer: bool) -> None:
    """The request after a wake word, then (if `answer`) the answer once the question is
    spoken, then enough silence for everything to finish (or time out)."""
    clock = assistant.clock
    assert isinstance(clock, AudioClock)
    silence = np.zeros(1280, dtype=np.int16)

    async def gen():
        for f in make_frames("silence", 240) + make_frames("speech", 800):
            clock.t += 0.08
            yield f
            await asyncio.sleep(0)
        for _ in range(200):  # until the question has been asked
            listening = assistant.state is State.LISTENING and not assistant.own_sound.playing
            if speaker.spoken and listening:
                break
            clock.t += 0.08
            yield silence
            await asyncio.sleep(0.001)
        if answer:
            for f in make_frames("speech", 480):
                clock.t += 0.08
                yield f
                await asyncio.sleep(0)
        for _ in range(60):  # 4.8 s: the answer's reply, or the 3 s timeout
            clock.t += 0.08
            yield silence
            await asyncio.sleep(0.001)

    await assistant.run(gen())


async def test_the_answer_needs_no_wake_word(fake_vad, vad_settings, make_frames, matcher) -> None:
    assistant, speaker, rec, _ = build(
        fake_vad, vad_settings, matcher, ["chiudi la finestra", "sì"]
    )
    await feed(assistant, speaker, make_frames, answer=True)
    assert speaker.spoken == ["Chiudo Blocco note. Confermi?", "Fatto."]
    assert speaker.beeps == ["wake", "wake"]  # the second beep: "I'm listening for the answer"
    assert rec.closed == [7]
    rows = assistant.history
    assert [r["route"] for r in rows] == ["confirm", "confirmed"]
    assert rows[1]["wake_word"] == "follow_up"
    assert assistant.state is State.IDLE


async def test_silence_after_the_question_leaves_it_waiting_and_nothing_runs(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    assistant, speaker, rec, r = build(fake_vad, vad_settings, matcher, ["chiudi la finestra"])
    await feed(assistant, speaker, make_frames, answer=False)
    assert speaker.beeps == ["wake", "wake", "cancel"]
    assert rec.closed == [] and r.awaiting  # the question waits (ACTION_TTL_S), run by nothing
    assert [row["outcome"] for row in assistant.history] == ["ok", "timeout"]
    assert assistant.state is State.IDLE


# --- Task 3: a greeting after a yes word is a new call, not a yes ------------------------


@pytest.mark.parametrize(
    "said", ["Certo. Hey Claudio.", "Procedi. Hey Claudio.", "Ok, ehi Claudio"]
)
def test_a_greeting_after_a_yes_word_is_unclear(said: str) -> None:
    assert parse_answer(said) is Answer.UNCLEAR


def test_a_greeting_before_the_yes_is_still_a_yes() -> None:
    assert parse_answer("Hey Claudio, sì.") is Answer.YES
    assert parse_answer("Hey Claudio, confermo.", 3) is Answer.YES
    assert parse_answer("Confermo. Hey Claudio.", 3) is Answer.UNCLEAR


def test_the_second_question_has_its_words() -> None:
    assert ASK_AGAIN.format(what="Chiudo Chrome") == "Chiudo Chrome?"
    assert ASK_AGAIN_EXPLICIT.format(what="Cancello tutto") == (
        "Cancello tutto. Dì confermo per procedere."
    )


@pytest.mark.parametrize(
    ("question", "level"),
    [
        (ASK_LEVEL_2, LEVEL_CONFIRM),
        (ASK_LEVEL_3, LEVEL_EXPLICIT),
        (ASK_AGAIN.format(what="Xyz"), LEVEL_CONFIRM),
        (ASK_AGAIN_EXPLICIT.format(what="Xyz"), LEVEL_EXPLICIT),
        (ASK_FOR_THE_WORD.format(what="Xyz"), LEVEL_EXPLICIT),
    ],
)
def test_a_question_heard_back_whole_is_never_its_own_answer(question: str, level: int) -> None:
    """21/11 01:50:16: the echo of "Non ho capito ..." was a no ("non"). The fixed words of
    every question are neither a yes nor a no, with or without the "?" Whisper may drop."""
    assert parse_answer(question, level) is Answer.UNCLEAR
    assert parse_answer(question.rstrip("?"), level) is Answer.UNCLEAR


def test_the_second_question_is_no_local_command(matcher: CommandMatcher) -> None:
    """ "non ho capito" is a phrase of "ripeti" (commands.toml): heard back, the old second
    question asked for a repeat."""
    assert matcher.match(ASK_AGAIN.format(what="Xyz")) is None
    assert matcher.match(ASK_AGAIN_EXPLICIT.format(what="Xyz")) is None
    assert matcher.match(ASK_FOR_THE_WORD.format(what="Xyz")) is None


CLOSING_WORDS = [
    "ok, grazie",
    "Ok. Grazie.",
    "okay grazie",
    "ok grazie mille",
    "ok grazie Claudio",
    "Ok, grazie mille, Claudio.",
    "Ah, ok, grazie.",
    "Ok dai, grazie.",
    "Ok ok grazie",
    "Allora ok, grazie.",
    "Ok, grazie davvero.",
    "Va bene, grazie.",
    "Va bene, grazie mille.",
    "Ok, va bene, grazie.",
]


@pytest.mark.parametrize("text", [*CLOSING_WORDS, "Claudio, ok grazie"])
@pytest.mark.parametrize("level", [2, 3])
def test_a_closing_thanks_is_not_a_yes(text: str, level: int) -> None:
    """The user ends the listening session with these words: they must not run an action."""
    assert parse_answer(text, level) is Answer.UNCLEAR


@pytest.mark.parametrize(
    "text", ["ok", "sì, grazie", "va bene", "ok, procedi, grazie", "ok, vai, grazie"]
)
def test_a_yes_with_thanks_stays_a_yes(text: str) -> None:
    assert parse_answer(text) is Answer.YES

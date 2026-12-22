"""One question per action (the user, 22/12): "ho detto X" is the yes to the question about X, and a
yes already given is not asked for again."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from claudio.config import NoiseSettings
from claudio.intake import FOLLOW_UP, Heard, RequestFilter, Segment
from claudio.router.actions import Target
from claudio.router.matcher import CommandMatcher
from claudio.router.normalizer import after_i_said
from claudio.router.responder import LocalResponder
from claudio.safety.confirmation import ACTION_TTL_S, Answer, parse_answer
from tests.unit.test_actions import Recorder
from tests.unit.test_safety import responder, say

CLOSE = "chiudi la finestra"
AGAIN = "Ho detto chiudi la finestra."
ASKED = "Chiudo Blocco note. Confermi?"


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("Ho detto chiuditi.", "chiuditi"),
        ("Ho detto: chiuditi!", "chiuditi"),
        ("Ti ho detto di chiudere la finestra", "chiudere la finestra"),
        ("Ehi Claudio, ho detto chiuditi.", "chiuditi"),
        ("Ho detto che ore sono?", "che ore sono?"),
        ("Ho detto a Claudio di aprire Chrome.", ""),  # a story, not a request
        ("Ho detto alla mamma di chiudere la finestra", ""),
        ("Domani piove. Claudio, ho detto chiuditi.", ""),  # not how the phrase begins
        ("Hai detto chiuditi", ""),  # the question's echo
        ("E poi gli ho detto chiuditi", ""),
        ("Cosa ti ho detto", ""),
        ("Ho detto", ""),
    ],
)
def test_what_is_said_again(text: str, said: str) -> None:
    assert after_i_said(text) == said


class Room:
    """The router with a Claude that only listens."""

    def __init__(self, matcher: CommandMatcher) -> None:
        self.rec = Recorder()
        self.r: LocalResponder = responder(matcher, self.rec)
        self.now = 1000.0
        self.r.clock = lambda: self.now
        self.claude: list[str] = []

        async def claude(text: str) -> AsyncIterator[str]:
            self.claude.append(text)
            yield "(Claude)"

        self.r.fallback = claude  # type: ignore[assignment]

    async def say(self, text: str) -> str:
        return await say(self.r, text)


@pytest.fixture
def room(matcher: CommandMatcher) -> Room:
    return Room(matcher)


async def test_i_said_it_after_a_lost_yes_runs_it_at_once(room: Room) -> None:
    """22/12 15:21: the "sì" to "Hai detto: chiuditi?" was lost, and "Ho detto chiuditi" went to
    Claude, who asked again."""
    assert room.r.propose(CLOSE) == "Hai detto: chiudi la finestra?"
    assert await room.say("") == "Non ho capito: non lo faccio."  # what a lost answer is
    room.r.cancel_pending()  # as at the end of every request

    assert await room.say(AGAIN) == "Fatto."

    assert room.rec.closed == [7] and room.claude == []


async def test_i_said_it_to_hai_detto_is_a_yes(room: Room) -> None:
    room.r.propose(CLOSE)

    assert await room.say(AGAIN) == "Fatto."

    assert room.rec.closed == [7]


async def test_hai_detto_heard_back_is_no_yes(room: Room) -> None:
    room.r.propose(CLOSE)

    await room.say("Hai detto chiudi la finestra")

    assert room.rec.closed == [] and room.r.last_route["route"] == "guess_echo"


@pytest.mark.parametrize("text", [AGAIN, "Claudio, ho detto chiudi la finestra."])
async def test_i_said_it_over_confermi_is_a_yes(room: Room, text: str) -> None:
    assert await room.say(CLOSE) == ASKED

    assert await room.say(text) == "Fatto."

    assert room.rec.closed == [7]


async def test_i_said_it_over_confermi_closes_the_window_of_the_question(room: Room) -> None:
    await room.say(CLOSE)
    room.rec.front = Target(8, "Spotify")

    await room.say(AGAIN)

    assert room.rec.closed == [7]


async def test_i_said_yes_is_a_yes_while_the_question_waits(room: Room) -> None:
    await room.say(CLOSE)

    assert await room.say("Ho detto sì.") == "Fatto."

    assert room.rec.closed == [7]


async def test_i_said_something_else_is_a_new_request(room: Room) -> None:
    room.r.propose("alza il volume di 10")
    await room.say("")

    assert await room.say(AGAIN) == ASKED  # its first question

    assert room.rec.closed == [] and room.rec.keys == []


async def test_i_said_another_number_is_no_yes(room: Room) -> None:
    room.r.propose("alza il volume di 10")

    assert room.r.confirms("Ho detto alza il volume di 10")
    assert not room.r.confirms("Ho detto alza il volume di 3")


async def test_i_said_it_after_a_no_asks_again(room: Room) -> None:
    room.r.propose(CLOSE)
    await room.say("No.")

    assert await room.say(AGAIN) == ASKED

    assert room.rec.closed == []


async def test_a_no_with_the_same_words_after_it_asks(room: Room) -> None:
    room.r.propose(CLOSE)

    assert await room.say("No, ho detto chiudi la finestra.") == ASKED

    assert room.rec.closed == []


async def test_a_no_to_confermi_is_not_undone(room: Room) -> None:
    await room.say(CLOSE)
    await room.say("No.")

    assert await room.say(AGAIN) == ASKED

    assert room.rec.closed == []


async def test_i_said_it_after_something_else_asks_again(room: Room) -> None:
    room.r.propose(CLOSE)
    await room.say("")
    await room.say("che ore sono")

    assert await room.say(AGAIN) == ASKED


async def test_i_said_it_after_sixty_seconds_asks_again(room: Room) -> None:
    room.r.propose(CLOSE)
    await room.say("")
    room.now += ACTION_TTL_S

    assert await room.say(AGAIN) == ASKED


async def test_i_said_it_after_basta_asks_again(room: Room) -> None:
    room.r.propose(CLOSE)
    room.r.cancel_pending(cut=True)  # "basta" over the question

    assert await room.say(AGAIN) == ASKED


async def test_i_said_it_when_another_window_is_in_front_asks_again(room: Room) -> None:
    room.r.propose(CLOSE)
    await room.say("")
    room.rec.front = Target(8, "Spotify")

    assert await room.say(AGAIN) == "Chiudo Spotify. Confermi?"

    assert room.rec.closed == []


async def test_i_said_it_after_a_silence_needs_the_name(room: Room) -> None:
    room.r.propose(CLOSE)
    room.r.cancel_pending(silence=True)
    room.r._addressed = False  # said in the session, without the name

    assert await room.say(AGAIN) == ASKED
    assert room.rec.closed == []

    room.r.propose(CLOSE)
    room.r.cancel_pending(silence=True)
    room.r._addressed = False
    assert await room.say("Claudio, ho detto chiudi la finestra") == "Fatto."


async def test_i_said_it_never_confirms_level_three(room: Room) -> None:
    await room.say("dimentica tutto")
    asked = room.r.question_waiting
    assert asked is not None and asked[1] == 3

    await room.say("Ho detto dimentica tutto")
    assert room.r.question_waiting is not None  # asked again
    await room.say("Ho detto confermo")
    assert room.r.last_route["route"] != "confirmed"


async def test_i_said_it_is_done_once(room: Room) -> None:
    room.r.propose(CLOSE)
    await room.say(AGAIN)

    assert await room.say(AGAIN) == ASKED  # a second window is a second question

    assert room.rec.closed == [7]


async def test_i_said_it_as_a_question_is_no_yes(room: Room) -> None:
    await room.say(CLOSE)

    await room.say("Ho detto chiudi la finestra?")

    assert room.rec.closed == []


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("Ho detto sì.", Answer.YES),
        ("Ti ho detto di sì!", Answer.YES),
        ("Ho detto no.", Answer.NO),
        ("Ho detto a Claudio sì, confermo.", Answer.UNCLEAR),
        ("Gli ho detto sì.", Answer.UNCLEAR),
    ],
)
def test_the_answer_said_again(text: str, answer: Answer) -> None:
    assert parse_answer(text) is answer


def test_an_unsure_i_said_it_is_asked_again(room: Room) -> None:
    """A "sì" Whisper doubts is passed on as nothing: so is what counts as one."""
    intake = RequestFilter(noise=NoiseSettings(answer_min_logprob=-0.75))
    room.r.propose(CLOSE)
    heard = Heard(FOLLOW_UP, segments=(Segment(0.0, -0.9),), speech_dbfs=-20.0)

    decision = intake.decide(AGAIN, heard, room.r)

    assert (decision.text, decision.reason) == ("", "unsure_yes")

"""The two hooks of the on-screen presence: what was heard and the open answer window."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from claudio.app import Assistant, State
from claudio.assistant.core import Core
from claudio.presence.follow import follow
from tests.unit.test_app import FakeResponder, FakeStt, build, run_frames
from tests.unit.test_conversation import build as build_conversation
from tests.unit.test_conversation import talk
from tests.unit.test_extended_bar import Stand


class AskingResponder(FakeResponder):
    """The first `questions` requests ask "Confermi?", the next one answers."""

    def __init__(self, questions: int = 1) -> None:
        super().__init__()
        self.questions = questions

    async def respond(self, text: str, named: bool = False) -> AsyncIterator[str]:
        self.seen.append(text)
        self.awaiting = len(self.seen) <= self.questions
        self.last_route = {"route": "local", "command": "close"}
        yield "Confermi?" if self.awaiting else "Fatto."


def request_frames(make_frames):
    return make_frames("silence", 640) + make_frames("speech", 1000) + make_frames("silence", 800)


def one_request(fake_vad, vad_settings, text: str = "che ore sono"):
    assistant, _, speaker, responder = build(fake_vad, vad_settings, FakeStt(text), {3})
    return assistant, speaker, responder


def asking_assistant(fake_vad, vad_settings):
    assistant, _, speaker, _ = build(fake_vad, vad_settings, FakeStt(["chiudi", "sì"]), {3})
    responder = AskingResponder()
    assistant.responder = responder
    return assistant, speaker, responder


def broken(value: object) -> None:
    raise RuntimeError("the window is gone")


async def test_whisper_knows_which_phrase_is_the_answer(
    fake_vad, vad_settings, make_frames
) -> None:
    """The yes has its own prompt: the request before it and the one after do not."""
    assistant, _, responder = asking_assistant(fake_vad, vad_settings)
    waits = assistant.transcriber.awaits_answer
    assert not waits()
    [_ async for _ in responder.respond("chiudi")]
    assert waits()
    [_ async for _ in responder.respond("sì")]
    assert not waits()


async def test_heard_listener_gets_the_request_text(fake_vad, vad_settings, make_frames) -> None:
    assistant, _, _ = one_request(fake_vad, vad_settings)
    heard: list[str] = []
    assistant.subscribe_heard(heard.append)

    await run_frames(assistant, request_frames(make_frames))

    assert heard == ["che ore sono"]


async def test_heard_listener_is_silent_while_off(fake_vad, vad_settings, make_frames) -> None:
    assistant, _, responder = one_request(fake_vad, vad_settings)
    heard: list[str] = []
    assistant.subscribe_heard(heard.append)
    assistant.system.off = True

    await run_frames(assistant, request_frames(make_frames))

    assert responder.seen == ["che ore sono"]  # the router gets it, for "accenditi" only
    assert heard == []


async def test_heard_listener_is_silent_for_a_line_for_others(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    assistant, speaker, _, _ = build_conversation(
        fake_vad, vad_settings, matcher, ["che ore sono", "e poi gli ho detto di no"]
    )
    heard: list[str] = []
    assistant.subscribe_heard(heard.append)

    await talk(assistant, make_frames, speaker, requests=2)

    assert [r["outcome"] for r in assistant.history] == ["ok", "conversation_end"]
    assert heard == ["che ore sono"]


@pytest.mark.parametrize(
    ("said", "closed", "off", "times"),
    [
        (["che ore sono", "Claudio."], False, False, 1),
        (["che ore sono"], False, False, 0),  # it listens again after the reply
        (["che ore sono", "Claudio."], True, False, 0),  # a closed conversation stays closed
        (["che ore sono", "Ehi."], False, False, 0),  # a greeting is not the name
        (["Claudio."], False, True, 0),
    ],
    ids=["name alone", "after a reply", "closed", "greeting", "off"],
)
async def test_the_name_alone_brings_the_conversation_in_front_once(
    fake_vad,
    vad_settings,
    make_frames,
    matcher,
    said: list[str],
    closed: bool,
    off: bool,
    times: int,
) -> None:
    assistant, speaker, _, _ = build_conversation(fake_vad, vad_settings, matcher, said)
    stand = Stand().opened()
    stand.graphics.says(covered=True)
    if closed:
        stand.bar.close()
    follow(stand.graphics, assistant, assistant.system, speaker, stand.bar)  # type: ignore[arg-type]
    assistant.system.off = off
    stand.graphics.sent.clear()

    await talk(assistant, make_frames, speaker, requests=len(said))

    sizes = [m for m in stand.graphics.sent if m["do"] == "size"]
    assert sizes == [{"do": "size", "size": "big", "again": True}] * times


async def test_heard_listener_is_silent_for_a_typed_message(fake_vad, vad_settings) -> None:
    assistant, _, responder = one_request(fake_vad, vad_settings)
    heard: list[str] = []
    assistant.subscribe_heard(heard.append)

    await assistant.handle_typed("che ore sono")

    assert responder.seen == ["che ore sono"]
    assert heard == []


async def test_a_failing_heard_listener_does_not_stop_claudio(
    fake_vad, vad_settings, make_frames
) -> None:
    assistant, speaker, _ = one_request(fake_vad, vad_settings, "apri chrome")
    heard: list[str] = []
    assistant.subscribe_heard(broken)
    assistant.subscribe_heard(heard.append)

    await run_frames(assistant, request_frames(make_frames))

    assert heard == ["apri chrome"]
    assert speaker.spoken == ["Apro Chrome."]
    assert assistant.history[-1]["outcome"] == "ok"


async def test_asking_goes_true_then_false_around_confirmi(
    fake_vad, vad_settings, make_frames
) -> None:
    assistant, speaker, _ = asking_assistant(fake_vad, vad_settings)
    asking: list[bool] = []
    assistant.subscribe_asking(asking.append)

    await talk(assistant, make_frames, speaker, requests=2)

    assert speaker.spoken == ["Confermi?", "Fatto."]
    assert asking == [True, False]


async def test_asking_goes_false_when_the_answer_never_comes(
    fake_vad, vad_settings, make_frames
) -> None:
    assistant, speaker, _ = asking_assistant(fake_vad, vad_settings)
    asking: list[bool] = []
    assistant.subscribe_asking(asking.append)

    await talk(assistant, make_frames, speaker, requests=1, tail_frames=200)

    assert assistant.history[-1]["outcome"] == "timeout"
    assert asking == [True, False]


async def test_a_failing_asking_listener_does_not_stop_claudio(
    fake_vad, vad_settings, make_frames
) -> None:
    assistant, speaker, responder = asking_assistant(fake_vad, vad_settings)
    asking: list[bool] = []
    assistant.subscribe_asking(broken)
    assistant.subscribe_asking(asking.append)

    await talk(assistant, make_frames, speaker, requests=2)

    assert responder.seen == ["chiudi", "sì"]
    assert speaker.spoken == ["Confermi?", "Fatto."]
    assert asking == [True, False]


async def test_asking_is_false_before_the_answer_reaches_the_router(
    fake_vad, vad_settings, make_frames
) -> None:
    assistant, speaker, responder = asking_assistant(fake_vad, vad_settings)
    asking: list[bool] = []
    seen_by_router: dict[str, list[bool]] = {}
    respond = responder.respond

    def recording(text: str, named: bool = False) -> AsyncIterator[str]:
        seen_by_router[text] = list(asking)
        return respond(text, named)

    responder.respond = recording
    assistant.subscribe_asking(asking.append)

    await talk(assistant, make_frames, speaker, requests=2)

    assert seen_by_router["sì"] == [True, False]


async def test_asking_repeats_when_the_question_is_asked_again(
    fake_vad, vad_settings, make_frames
) -> None:
    assistant, _, speaker, _ = build(
        fake_vad, vad_settings, FakeStt(["chiudi", "come?", "sì"]), {3}
    )
    responder = AskingResponder(questions=2)
    assistant.responder = responder
    asking: list[bool] = []
    assistant.subscribe_asking(asking.append)

    await talk(assistant, make_frames, speaker, requests=3)

    assert speaker.spoken == ["Confermi?", "Confermi?", "Fatto."]
    assert asking == [True, False, True, False]


async def test_asking_is_silent_for_the_conversation_window(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    assistant, speaker, _, _ = build_conversation(
        fake_vad, vad_settings, matcher, ["che ore sono", "canzone successiva"]
    )
    asking: list[bool] = []
    assistant.subscribe_asking(asking.append)

    await talk(assistant, make_frames, speaker, requests=2)

    assert len(assistant.history) >= 2  # the second request came through the window
    assert asking == []


async def answer_in_two_goes(assistant, stt, make_frames) -> None:
    """A request, then two phrases, each said once CLAUDIO listens again. Unlike `talk` it
    does not wait for a beep: listening again in the answer window has none."""
    clock = assistant.clock
    silence = make_frames("silence", 80)[0]

    async def gen():
        for n in range(3):
            for _ in range(200 if n else 0):
                if (
                    len(stt.heard) == n
                    and assistant.state is State.LISTENING
                    and not assistant.own_sound.playing
                ):
                    break
                clock.t += 0.08
                yield silence
                await asyncio.sleep(0.001)
            for f in make_frames("silence", 0 if n else 240) + make_frames("speech", 640):
                clock.t += 0.08
                yield f
                await asyncio.sleep(0)
        for _ in range(40):
            clock.t += 0.08
            yield silence
            await asyncio.sleep(0.001)

    await assistant.run(gen())


@pytest.mark.parametrize(
    ("second", "note"), [("Claudio.", "relisten"), ("Apri Chrome e cerca...", "continued_from")]
)
async def test_asking_comes_back_when_the_answer_window_listens_again(
    fake_vad, vad_settings, make_frames, second: str, note: str
) -> None:
    stt = FakeStt(["chiudi", second, "sì"])
    assistant, _, speaker, _ = build(fake_vad, vad_settings, stt, {3})
    responder = AskingResponder()
    assistant.responder = responder
    assistant.continue_s = 5.0
    assistant.intake.continue_incomplete = True
    asking: list[bool] = []
    assistant.subscribe_asking(asking.append)
    if note == "continued_from":
        # A halfway phrase counts as the answer while the question is open: it is left
        # halfway only when the question expires with the window still listening.
        assistant.subscribe_asking(lambda is_open: setattr(responder, "awaiting", False))
        responder.understands = lambda text, memory=True: False  # as for Claude

    await answer_in_two_goes(assistant, stt, make_frames)

    assert assistant.history[-1][note] == second  # the path under test was really taken
    assert responder.seen == ["chiudi", "sì"]
    assert speaker.spoken == ["Confermi?", "Fatto."]  # the action runs once
    assert asking == [True, False, True, False]


def test_no_two_parts_of_the_assistant_define_the_same_name() -> None:
    """One would hide the other in silence, and mypy does not see it: on 22/12 a new "forget the
    rest" (the time CLAUDIO rests) took the place of the old one (the rest of a cut reply)."""
    parts = [part for part in Assistant.__mro__[1:-1] if part is not Core]
    names = [name for part in parts for name in vars(part) if not name.endswith("__")]
    assert len(names) > 100 and sorted(names) == sorted(set(names))

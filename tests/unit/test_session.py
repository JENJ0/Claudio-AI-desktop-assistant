"""The listening session: after a reply CLAUDIO listens for window_s, a request starts it
again, a line said to others neither ends it nor moves its end."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import replace

import numpy as np
import pytest

from claudio.__main__ import free_to_switch
from claudio.app import Assistant, State
from claudio.assistant.kinds import TYPED_CANCELS_QUESTION
from claudio.intake import Hearing, NoiseSettings, Segment
from claudio.metrics import Interaction
from claudio.router.actions import Target
from claudio.safety.confirmation import Answer, parse_answer
from claudio.system import OFF, SHUTDOWN
from tests.unit.test_actions import Recorder
from tests.unit.test_app import FakeSpeaker
from tests.unit.test_conversation import LongSpeaker, barge, build, responder, speak_over

WINDOW_S = 2.0
TV = "e poi gli ho detto di no"


class Room:
    """What the microphone hears, one 80 ms frame at a time, moving the assistant's clock."""

    def __init__(self, assistant: Assistant, make_frames) -> None:
        self.assistant = assistant
        self.make_frames = make_frames
        self.rows_at: list[float] = []  # when each metrics row was closed
        self.rec: Recorder  # what the commands did

    @property
    def now(self) -> float:
        return self.assistant.clock()

    async def quiet(self, done: Callable[[], bool], limit: int = 200):
        """Silence until `done`. In vain after `limit` frames and 5 s: some fakes take real time
        (LongSpeaker, 1 s), and how long a frame takes changes with Windows' timer."""
        turns, deadline = 0, time.monotonic() + 5
        while not done():
            turns += 1
            if turns > limit and time.monotonic() > deadline:
                raise AssertionError("the room waited in vain")
            yield self.make_frames("silence", 80)[0]

    async def rows(self, n: int):
        """Silence until `n` requests are over."""
        async for f in self.quiet(lambda: len(self.assistant.history) >= n):
            yield f

    async def until(self, t: float):
        async for f in self.quiet(lambda: self.now >= t):
            yield f

    async def say(self):
        for f in self.make_frames("speech", 640):
            yield f

    async def first_request(self):
        for f in self.make_frames("silence", 240):
            yield f
        async for f in self.say():
            yield f
        async for f in self.rows(1):
            yield f

    async def run(self, *script) -> None:
        clock = self.assistant.clock

        async def gen() -> AsyncIterator[np.ndarray]:
            for part in script:
                async for frame in part() if callable(part) else part:
                    clock.t += 0.08
                    yield frame
                    await asyncio.sleep(0.001)
                    while len(self.rows_at) < len(self.assistant.history):
                        self.rows_at.append(clock.t)

        await self.assistant.run(gen())


def setup(fake_vad, vad_settings, make_frames, matcher, texts: list[str], **kwargs):
    kwargs.setdefault("window_s", WINDOW_S)
    assistant, speaker, rec, responder = build(fake_vad, vad_settings, matcher, texts, **kwargs)
    room = Room(assistant, make_frames)
    room.rec = rec
    return room, assistant, speaker, responder


def outcomes(assistant: Assistant) -> list[str]:
    return [row["outcome"] for row in assistant.history]


def then_say(room: Room, after_s: float, row: int):
    """`after_s` after row number `row` closed, one phrase, then silence until its row."""

    async def part():
        async for f in room.until(room.rows_at[row - 1] + after_s):
            yield f
        async for f in room.say():
            yield f
        async for f in room.rows(row + 1):
            yield f

    return part


async def test_the_session_lasts_its_window_after_the_reply(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    room, assistant, speaker, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono"]
    )

    await room.run(room.first_request(), room.rows(2))

    assert outcomes(assistant) == ["ok", "timeout"]
    assert WINDOW_S <= room.rows_at[1] - room.rows_at[0] <= WINDOW_S + 0.2
    assert speaker.beeps == ["wake", "cancel"] and assistant.state is State.IDLE


@pytest.mark.parametrize(
    ("said", "beeps"),
    [
        ("che ore sono", ["wake"]),
        ("canzone successiva", ["wake"]),  # done without a word: the song is heard
        ("chiudi la finestra", ["wake", "wake"]),  # "Confermi?" waits for a yes
    ],
)
async def test_only_a_question_to_confirm_beeps_to_listen_again(
    fake_vad, vad_settings, make_frames, matcher, said: str, beeps: list[str]
) -> None:
    """22/12: after a reply the bar says that CLAUDIO listens, a beep each time is noise."""
    room, assistant, speaker, _ = setup(fake_vad, vad_settings, make_frames, matcher, [said])
    seen: list[tuple] = []

    async def note():
        await asyncio.sleep(0.01)  # a beep is a task
        seen.append((assistant.state, list(speaker.beeps)))
        return
        yield

    await room.run(room.first_request(), note)

    assert seen == [(State.LISTENING, beeps)]


class QueuedSpeaker(FakeSpeaker):
    """The speakers still play for 0.6 s after each sound: CLAUDIO is deaf meanwhile."""

    def queued_s(self) -> float:
        return 0.6


async def test_the_deaf_frames_do_not_move_the_session_end(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    room, _, _, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono"], speaker=QueuedSpeaker()
    )

    await room.run(room.first_request(), room.rows(2))

    assert WINDOW_S <= room.rows_at[1] - room.rows_at[0] <= WINDOW_S + 0.2


async def test_a_line_for_others_in_the_session_makes_no_sound(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    room, assistant, speaker, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono", TV]
    )
    beeps: list[str] = []

    async def note():
        beeps.extend(speaker.beeps)
        return
        yield

    await room.run(room.first_request(), then_say(room, 0.4, 1), note, room.rows(3))

    assert outcomes(assistant) == ["ok", "conversation_end", "timeout"]
    assert beeps == ["wake"]  # nothing for the TV's line
    assert speaker.beeps == ["wake", "cancel"]  # the end of the session is heard


async def test_a_line_for_others_keeps_the_session(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    room, assistant, speaker, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono", TV, "ripeti"]
    )

    await room.run(room.first_request(), then_say(room, 0.4, 1), then_say(room, 0.2, 2))

    assert outcomes(assistant)[:3] == ["ok", "conversation_end", "ok"]
    assert speaker.spoken == ["Sono le 14 e 5.", "Sono le 14 e 5."]  # no answer to the TV


async def test_a_line_for_others_does_not_restart_the_session(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    room, assistant, _, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono", TV], window_s=4.0
    )

    await room.run(room.first_request(), then_say(room, 1.0, 1), room.rows(3))

    assert outcomes(assistant) == ["ok", "conversation_end", "timeout"]
    assert room.rows_at[2] - room.rows_at[0] <= 4.2  # not the drop's time plus 4 s


async def test_a_request_restarts_the_session(fake_vad, vad_settings, make_frames, matcher) -> None:
    room, assistant, _, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono", "ripeti"]
    )

    await room.run(room.first_request(), then_say(room, 1.0, 1), room.rows(3))

    assert outcomes(assistant) == ["ok", "ok", "timeout"]
    assert WINDOW_S <= room.rows_at[2] - room.rows_at[1] <= WINDOW_S + 0.2


async def test_grazie_alone_does_not_close_the_session(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    room, assistant, speaker, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono", "Grazie.", "ripeti"]
    )

    await room.run(room.first_request(), then_say(room, 0.4, 1), then_say(room, 0.2, 2))

    assert outcomes(assistant)[1] != "ok"
    assert outcomes(assistant)[2] == "ok"
    assert speaker.spoken == ["Sono le 14 e 5.", "Sono le 14 e 5."]


class SlowStt:
    """FakeStt whose transcription number `slow` (from 0) waits until `go`."""

    def __init__(self, texts: list[str], slow: int = 1) -> None:
        from tests.unit.test_app import FakeStt

        self.stt = FakeStt(texts)
        self.slow = slow
        self.go = threading.Event()

    def transcribe(self, audio: np.ndarray) -> str:
        if len(self.stt.heard) == self.slow:
            assert self.go.wait(5)
        return self.stt.transcribe(audio)


@pytest.mark.parametrize("listens_over", [False, True])
async def test_a_request_begun_while_a_line_for_others_is_judged_is_heard(
    fake_vad, vad_settings, make_frames, matcher, listens_over: bool
) -> None:
    stt = SlowStt(["che ore sono", TV, "ripeti"])
    room, assistant, speaker, _ = setup(
        fake_vad,
        vad_settings,
        make_frames,
        matcher,
        [],
        stt=stt,
        window_s=8.0,
        barge_in=barge(vad_settings, []) if listens_over else None,
    )

    async def over_the_judging():
        async for f in room.until(room.now + 0.4):
            yield f
        async for f in room.say():
            yield f
        async for f in room.quiet(lambda: assistant.state is State.TRANSCRIBING):
            yield f
        async for f in room.say():  # begun while Whisper still works on the TV's line
            yield f
        stt.go.set()
        async for f in room.rows(3):
            yield f

    await room.run(room.first_request(), over_the_judging)

    assert outcomes(assistant)[:3] == ["ok", "conversation_end", "ok"]
    assert speaker.spoken == ["Sono le 14 e 5.", "Sono le 14 e 5."]


async def test_the_name_alone_gives_the_whole_session_from_there(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    room, assistant, speaker, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["Claudio."], window_s=5.0
    )
    told: list[float] = []
    assistant.subscribe_session(told.append)
    named_at: list[float] = []

    async def script():
        for f in make_frames("silence", 240):
            yield f
        async for f in room.say():
            yield f
        async for f in room.quiet(lambda: bool(told)):
            yield f
        named_at.append(room.now)
        async for f in room.rows(1):
            yield f

    await room.run(script)

    assert outcomes(assistant) == ["timeout"]
    assert 4.8 <= room.rows_at[0] - named_at[0] <= 5.2  # not the 3 s of a wake word alone
    assert told == [5.0, 0.0] and speaker.beeps[-1] == "cancel"


async def test_a_dropped_answer_beeps_and_the_session_goes_on(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    """Noise in the answer window cancels the pending action, and the user must hear it: the
    session goes on to its end, as after a silence."""
    room, assistant, speaker, responder = setup(
        fake_vad,
        vad_settings,
        make_frames,
        matcher,
        ["chiudi la finestra", "", "che ore sono"],
        window_s=10.0,
    )
    told: list[float] = []
    assistant.subscribe_session(told.append)
    seen: list[tuple] = []

    async def note():
        seen.append((list(told), responder.awaiting, assistant.state))
        return
        yield

    await room.run(
        room.first_request(), then_say(room, 0.2, 1), note, then_say(room, 0.4, 2), room.rows(3)
    )

    assert outcomes(assistant)[:3] == ["ok", "empty", "ok"] and room.rec.closed == []
    assert seen == [([10.0], False, State.LISTENING)]  # no restart at the noise
    assert speaker.beeps == ["wake", "wake", "cancel"]


async def test_a_dropped_answer_with_the_session_off_goes_back_to_rest(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    room, assistant, speaker, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["chiudi la finestra", ""], window_s=0.0
    )

    await room.run(room.first_request(), then_say(room, 0.2, 1))

    assert outcomes(assistant) == ["ok", "empty"]
    assert speaker.beeps[-1] == "cancel" and assistant.state is State.IDLE


async def test_session_listener_gets_the_window_at_each_start(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    room, assistant, _, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono", "ripeti"]
    )
    told: list[float] = []
    assistant.subscribe_session(told.append)
    seen: list[list[float]] = []

    async def note():
        seen.append(list(told))
        return
        yield

    await room.run(room.first_request(), note, then_say(room, 0.4, 1), note)

    assert seen == [[WINDOW_S], [WINDOW_S, WINDOW_S]]


async def test_session_listener_gets_zero_when_the_session_ends(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    room, assistant, _, _ = setup(fake_vad, vad_settings, make_frames, matcher, ["che ore sono"])
    told: list[float] = []
    assistant.subscribe_session(told.append)

    await room.run(room.first_request(), room.rows(2))

    assert told == [WINDOW_S, 0.0]


async def test_session_listener_gets_zero_once_when_turned_off(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    room, assistant, _, _ = setup(fake_vad, vad_settings, make_frames, matcher, ["che ore sono"])
    told: list[float] = []
    assistant.subscribe_session(told.append)

    async def off():
        assistant.system.apply(OFF)  # as from the tray
        assert told == [WINDOW_S, 0.0]
        return
        yield

    await room.run(room.first_request(), off, room.rows(2))

    assert told == [WINDOW_S, 0.0]


async def test_session_listener_is_silent_for_a_line_for_others(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    room, assistant, _, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono", TV]
    )
    told: list[float] = []
    assistant.subscribe_session(told.append)
    seen: list[float] = []

    async def note():
        seen.extend(told)
        return
        yield

    await room.run(room.first_request(), then_say(room, 0.4, 1), note)

    assert seen == [WINDOW_S]


async def test_a_failing_session_listener_does_not_stop_claudio(
    fake_vad, vad_settings, make_frames, matcher, caplog: pytest.LogCaptureFixture
) -> None:
    room, assistant, _, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono", "ripeti"]
    )

    def broken(seconds: float) -> None:
        raise RuntimeError("the window is gone")

    assistant.subscribe_session(broken)

    await room.run(room.first_request(), then_say(room, 0.4, 1), room.rows(3))

    assert outcomes(assistant) == ["ok", "ok", "timeout"]
    assert "the window is gone" in caplog.text


async def test_a_request_over_the_reply_starts_the_session(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    speaker = LongSpeaker()
    assistant, _, _, _ = build(
        fake_vad,
        vad_settings,
        matcher,
        ["che ore sono", "che giorno è oggi"],
        window_s=WINDOW_S,
        speaker=speaker,
        barge_in=barge(vad_settings, ["che giorno è oggi"], resume_min_chars=0),
    )
    told: list[float] = []
    states: list[tuple[int, State]] = []
    assistant.subscribe_session(told.append)
    assistant.subscribe(lambda state: states.append((len(told), state)))

    await speak_over(assistant, make_frames, speaker)

    assert outcomes(assistant)[:2] == ["interrupted", "ok"]
    takeover = [n for n, state in states if state is State.LISTENING][1]
    assert takeover == 1  # told as the request over the reply is taken


# --- confirmations after the silence: only with the name ------------------------------

CLOSE_REPLY = "Fatto."
NO_COMMAND = "chiudi quello"
KINDS = ["router", "claude"]


class FakeAction:
    """Claude's side of a confirmation: an action armed by the first request, run by a yes."""

    def __init__(self, responder) -> None:
        self.waiting = False
        self.ran = 0
        responder.fallback = self.reply
        responder.fallback_awaiting = lambda: self.waiting
        responder.fallback_cancel = self.cancel

    def cancel(self, cut: bool) -> None:
        self.waiting = False

    async def reply(self, text: str) -> AsyncIterator[str]:
        if self.waiting and parse_answer(text) is Answer.YES:
            self.waiting = False
            self.ran += 1
            yield CLOSE_REPLY
        elif self.waiting or "chiudi" in text:  # an unclear answer: asked again
            self.waiting = True
            yield "Confermi?"
        else:
            yield "Non so."


def asking(fake_vad, vad_settings, make_frames, matcher, kind: str, texts: list[str], **kwargs):
    """A session whose first request leaves a question of `kind` waiting. Returns the room,
    the assistant and how many times the action ran."""
    first = {"router": "chiudi la finestra"}  # the others match no command
    kwargs.setdefault("window_s", 30.0)
    room, assistant, _, responder = setup(
        fake_vad,
        vad_settings,
        make_frames,
        matcher,
        [first.get(kind, NO_COMMAND), *texts],
        **kwargs,
    )
    assistant.on_heard = responder.heard  # as in __main__
    closed = room.rec.closed  # what WM_CLOSE got
    if kind == "claude":
        action = FakeAction(responder)
        return room, assistant, lambda: action.ran
    if kind == "proposal":
        original = responder.respond

        async def propose_first(text: str, named: bool = False) -> AsyncIterator[str]:
            if text == NO_COMMAND:
                yield responder.propose("chiudi la finestra")
                return
            async for chunk in original(text, named=named):
                yield chunk

        responder.respond = propose_first
    return room, assistant, lambda: len(closed)


@pytest.mark.parametrize("kind", KINDS)
async def test_silence_after_confirmi_keeps_the_session(
    fake_vad, vad_settings, make_frames, matcher, kind: str
) -> None:
    room, assistant, ran = asking(
        fake_vad, vad_settings, make_frames, matcher, kind, ["che ore sono"]
    )
    told: list[float] = []
    assistant.subscribe_session(told.append)
    seen: list[list[float]] = []

    async def note():
        seen.append(list(told))
        assert assistant.state is State.LISTENING
        return
        yield

    await room.run(room.first_request(), room.rows(2), note, then_say(room, 0.4, 2))

    assert outcomes(assistant)[:3] == ["ok", "timeout", "ok"]
    assert seen == [[30.0]] and ran() == 0  # no restart, nothing told at the silence


async def test_a_voice_before_the_question_is_not_heard_again_after_the_silence(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    """Someone talks while Whisper works on the request that Claudio then asks about."""
    room, assistant, _, _ = setup(fake_vad, vad_settings, make_frames, matcher, [], window_s=6.0)
    stt = SlowStt(["chiudi la finestra", "no"], slow=0)
    assistant.transcriber = stt

    async def talked_over():
        for f in make_frames("silence", 240):
            yield f
        async for f in room.say():
            yield f
        async for f in room.quiet(lambda: assistant.state is State.TRANSCRIBING):
            yield f
        async for f in room.say():
            yield f
        stt.go.set()

    await room.run(talked_over, room.rows(3))

    assert outcomes(assistant) == ["ok", "timeout", "timeout"]
    assert len(stt.stt.heard) == 1


@pytest.mark.parametrize("phrase", ["sì", "confermo", "ok, vai", "sì, chiudi la finestra"])
@pytest.mark.parametrize("kind", KINDS)
async def test_a_yes_without_the_name_after_the_silence_runs_nothing(
    fake_vad, vad_settings, make_frames, matcher, kind: str, phrase: str
) -> None:
    room, assistant, ran = asking(
        fake_vad, vad_settings, make_frames, matcher, kind, [phrase, phrase]
    )

    await room.run(
        room.first_request(), room.rows(2), then_say(room, 0.4, 2), then_say(room, 0.4, 3)
    )

    assert ran() == 0
    assert outcomes(assistant)[2:4] == ["conversation_end", "conversation_end"]
    assert assistant.responder.needs_voice  # still waiting for the name


@pytest.mark.parametrize("kind", KINDS)
async def test_the_name_and_yes_after_the_silence_runs_it_once(
    fake_vad, vad_settings, make_frames, matcher, kind: str
) -> None:
    room, _, ran = asking(
        fake_vad, vad_settings, make_frames, matcher, kind, ["sì", "Claudio, confermo", "sì"]
    )

    await room.run(
        room.first_request(),
        room.rows(2),
        then_say(room, 0.4, 2),
        then_say(room, 0.4, 3),
        then_say(room, 0.4, 4),
    )

    assert ran() == 1


async def test_the_silence_drops_a_guessed_request(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    """ "Hai detto: ...?" is Claudio's guess, not a request of the user's: it never waits."""
    room, assistant, ran = asking(
        fake_vad, vad_settings, make_frames, matcher, "proposal", ["Claudio, confermo"]
    )
    waiting: list[bool] = []

    async def note():
        waiting.append(assistant.responder.awaiting)
        return
        yield

    await room.run(room.first_request(), note, room.rows(2), note, then_say(room, 0.4, 2))

    assert waiting == [True, False] and ran() == 0


@pytest.mark.parametrize("kind", KINDS)
async def test_a_doubtful_yes_with_the_name_is_asked_again(
    fake_vad, vad_settings, make_frames, matcher, kind: str
) -> None:
    """A yes Whisper is unsure of reaches the responder as "": the name said with it still
    counts, so the question is asked once more instead of being dropped in silence."""
    room, assistant, ran = asking(
        fake_vad, vad_settings, make_frames, matcher, kind, ["Claudio, confermo", "sì"]
    )
    noise = NoiseSettings(enabled=True, answer_min_logprob=-0.5)
    assistant.intake = replace(assistant.intake, noise=noise)
    logprob = {"now": -0.2}
    assistant.stt_segments = lambda: [Segment(0.05, logprob["now"])]
    waiting: list[bool] = []

    async def doubtful():
        logprob["now"] = -0.7
        return
        yield

    async def sure():
        logprob["now"] = -0.2
        waiting.append(assistant.responder.needs_voice and not assistant.responder.name_needed)
        return
        yield

    await room.run(
        room.first_request(),
        room.rows(2),
        doubtful,
        then_say(room, 0.4, 2),
        sure,
        then_say(room, 0.4, 3),
    )

    assert waiting == [True] and ran() == 1


@pytest.mark.parametrize("in_session", [False, True])
@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("kind", KINDS)
async def test_the_name_alone_with_a_waiting_action_listens_for_the_short_time(
    fake_vad, vad_settings, make_frames, matcher, kind: str, late: bool, in_session: bool
) -> None:
    room, assistant, ran = asking(
        fake_vad,
        vad_settings,
        make_frames,
        matcher,
        kind,
        ["Claudio.", "sì"],
        window_s=30.0 if in_session else 2.0,
    )
    short_s = vad_settings.no_speech_timeout_s

    async def name_then_yes():
        if not in_session:  # the session is over: the name wakes Claudio from rest
            async for f in room.until(room.rows_at[1] + 3.0):
                yield f
            assistant.wake.fire_on.add(assistant.wake.calls + 1)
        async for f in room.say():
            yield f
        async for f in room.quiet(lambda: assistant.responder.name_needed is False):
            yield f
        named = room.now
        if late:
            async for f in room.rows(3):
                yield f
            assert short_s - 0.2 <= room.now - named <= short_s + 1.0
        async for f in room.until(room.now + 0.4):
            yield f
        if late and not in_session:  # at rest only a wake hears it: noise woke the detector
            assistant.intake = replace(assistant.intake, verify_wake=True)  # as shipped
            assistant.wake.fire_on.add(assistant.wake.calls + 1)
        async for f in room.say():
            yield f
        async for f in room.rows(4 if late else 3):
            yield f

    await room.run(room.first_request(), room.rows(2), name_then_yes)

    assert ran() == (0 if late else 1)


@pytest.mark.parametrize("phrase", ["no", "chiudi"])  # "chiudi" is also a command (the wide bar)
@pytest.mark.parametrize("kind", KINDS)
async def test_a_no_without_the_name_after_the_silence_cancels_it(
    fake_vad, vad_settings, make_frames, matcher, kind: str, phrase: str
) -> None:
    room, assistant, ran = asking(
        fake_vad, vad_settings, make_frames, matcher, kind, [phrase, "Claudio, confermo"]
    )

    await room.run(
        room.first_request(), room.rows(2), then_say(room, 0.4, 2), then_say(room, 0.4, 3)
    )

    assert ran() == 0 and not assistant.responder.needs_voice


@pytest.mark.parametrize("kind", KINDS)
async def test_a_no_inside_a_phrase_after_the_silence_cancels_nothing(
    fake_vad, vad_settings, make_frames, matcher, kind: str
) -> None:
    """23/12 20:33:52: "È vero o no?", said by others. The action still wants name and yes."""
    room, assistant, ran = asking(
        fake_vad, vad_settings, make_frames, matcher, kind, ["È vero o no?", "sì", "Claudio, sì"]
    )
    assistant.intake.claude_min_words, assistant.intake.only_addressed = 3, False  # as shipped
    before: list[int] = []

    async def note():
        before.append(ran())
        assert assistant.responder.needs_voice and assistant.responder.name_needed
        return
        yield

    await room.run(
        room.first_request(),
        room.rows(2),
        then_say(room, 0.4, 2),
        note,
        then_say(room, 0.4, 3),
        note,
        then_say(room, 0.4, 4),
    )

    assert before == [0, 0] and ran() == 1


@pytest.mark.parametrize(
    "yes",
    [
        "Sì, non c'è problema.",
        "Procedi, non aspettare.",
        "Va bene, non c'è problema.",
        "Ma sì, perché no?",
        "Perfetto, non fermarti.",
        "Perché no?",
    ],
)
@pytest.mark.parametrize("kind", KINDS)
async def test_a_yes_with_a_no_inside_does_not_open_the_question_again(
    fake_vad, vad_settings, make_frames, matcher, kind: str, yes: str
) -> None:
    """Answered as another request, Claude could ask the same again: then a mere "sì" runs it."""
    room, assistant, ran = asking(
        fake_vad, vad_settings, make_frames, matcher, kind, [yes, "sì", "Claudio, sì"]
    )
    assistant.intake.claude_min_words, assistant.intake.only_addressed = 1, False
    before: list[int] = []

    async def note():
        before.append(ran())
        assert assistant.responder.needs_voice and assistant.responder.name_needed
        return
        yield

    await room.run(
        room.first_request(),
        room.rows(2),
        then_say(room, 0.4, 2),
        note,
        then_say(room, 0.4, 3),
        note,
        then_say(room, 0.4, 4),
    )

    assert before == [0, 0] and ran() == 1


@pytest.mark.parametrize("refused", ["Chiudi la finestra, no.", "Chiudi la finestra? No."])
async def test_the_command_said_again_with_a_no_is_not_asked_again(matcher, refused: str) -> None:
    rec = Recorder()
    r = responder(matcher, rec)

    async def say(text: str, addressed: bool = False) -> str:
        r.heard(Hearing(addressed=addressed))
        return "".join([chunk async for chunk in r.respond(text)])

    await say("chiudi la finestra", True)
    r.cancel_pending(silence=True)
    assert await say(refused) == ""
    assert await say("sì") == ""
    assert rec.closed == [] and r.name_needed


@pytest.mark.parametrize("refused", ["Chiudi la finestra, no.", "Dai, chiudi la finestra, no."])
async def test_a_command_with_a_no_opens_no_question_over_the_one_of_claude(
    fake_vad, vad_settings, make_frames, matcher, refused: str
) -> None:
    """The router asked to close another window, and a "sì" without the name closed it."""
    room, assistant, ran = asking(
        fake_vad, vad_settings, make_frames, matcher, "claude", [refused, "sì"]
    )
    assistant.intake.claude_min_words, assistant.intake.only_addressed = 3, False  # as shipped

    await room.run(
        room.first_request(), room.rows(2), then_say(room, 0.4, 2), then_say(room, 0.4, 3)
    )

    assert room.rec.closed == [] and ran() == 0 and assistant.responder.name_needed


async def test_a_stop_after_the_silence_still_cancels(matcher) -> None:
    rec = Recorder()
    r = responder(matcher, rec)

    async def say(text: str, addressed: bool = False) -> None:
        r.heard(Hearing(addressed=addressed))
        async for _ in r.respond(text):
            pass

    await say("chiudi la finestra", True)
    r.cancel_pending(silence=True)
    assert r.understands("adesso basta") and not r.confirms("adesso basta")
    await say("adesso basta")
    assert rec.closed == [] and not r.awaiting


@pytest.mark.parametrize("kind", KINDS)
async def test_after_the_name_alone_a_yes_may_still_be_taken_back(
    fake_vad, vad_settings, make_frames, matcher, kind: str
) -> None:
    """ "Claudio." "Sì" [0.6 s] "anzi no": the pause after the "sì" ran the action."""
    texts = ["Claudio.", "sì, anzi no"]
    room, assistant, ran = asking(fake_vad, vad_settings, make_frames, matcher, kind, texts)

    async def yes_then_no():
        async for f in room.quiet(lambda: assistant.responder.name_needed is False):
            yield f
        for f in make_frames("silence", 400):
            yield f
        async for f in room.say():
            yield f
        for f in make_frames("silence", 640):
            yield f
        assert assistant.state is State.LISTENING  # the phrase is not over
        async for f in room.say():
            yield f
        async for f in room.rows(3):
            yield f

    async def name():
        async for f in room.until(room.rows_at[1] + 0.4):
            yield f
        async for f in room.say():
            yield f

    await room.run(room.first_request(), room.rows(2), name, yes_then_no)

    assert ran() == 0


@pytest.mark.parametrize("kind", KINDS)
async def test_another_request_without_the_name_drops_the_waiting_action(
    fake_vad, vad_settings, make_frames, matcher, kind: str
) -> None:
    room, assistant, ran = asking(
        fake_vad, vad_settings, make_frames, matcher, kind, ["che ore sono", "sì"]
    )

    await room.run(
        room.first_request(), room.rows(2), then_say(room, 0.4, 2), then_say(room, 0.4, 3)
    )

    assert ran() == 0 and not assistant.responder.needs_voice


@pytest.mark.parametrize("again", ["Chiudi la finestra.", "Ho detto chiudi la finestra."])
async def test_the_command_said_again_after_the_silence_is_asked_about_again(
    fake_vad, vad_settings, make_frames, matcher, again: str
) -> None:
    """22/12 21:49: «Chiudi la finestra» was ignored three times in silence, while the question
    about another window waited for the name. Said again it never closes anything: it asks."""
    room, assistant, ran = asking(
        fake_vad, vad_settings, make_frames, matcher, "router", [again, "sì"]
    )
    assistant.intake.claude_min_words, assistant.intake.only_addressed = 3, False  # as shipped
    before_the_yes: list[int] = []

    async def then_yes():
        before_the_yes.append(ran())
        async for f in then_say(room, 0.1, 3)():
            yield f

    await room.run(room.first_request(), room.rows(2), then_say(room, 0.4, 2), then_yes)

    assert assistant.history[2]["reply"] == "Chiudo Blocco note. Confermi?"
    assert (before_the_yes, ran()) == ([0], 1)


@pytest.mark.parametrize("again", ["chiudi la finestra", "Ho detto chiudi la finestra."])
async def test_the_command_said_again_names_the_window_in_front_now(matcher, again: str) -> None:
    rec = Recorder()
    r = responder(matcher, rec)

    async def say(text: str, addressed: bool = False) -> str:
        r.heard(Hearing(addressed=addressed))
        return "".join([chunk async for chunk in r.respond(text)])

    await say("chiudi la finestra", True)
    r.cancel_pending(silence=True)
    rec.front = Target(8, "Spotify")

    assert await say(again) == "Chiudo Spotify. Confermi?"
    assert rec.closed == [] and r.needs_voice and not r.name_needed
    assert await say("sì") == "Fatto."
    assert rec.closed == [8]


@pytest.mark.parametrize("phrase", ["sì", "confermo"])
async def test_the_responder_itself_never_confirms_without_the_name(matcher, phrase: str) -> None:
    """The last check before the action, whatever the listening let through."""
    rec = Recorder()
    r = responder(matcher, rec)

    async def say(text: str, addressed: bool) -> None:
        r.heard(Hearing(addressed=addressed))
        async for _ in r.respond(text):
            pass

    await say("chiudi la finestra", True)
    r.cancel_pending(silence=True)
    await say(phrase, False)

    assert rec.closed == [] and r.needs_voice and r.name_needed


# --- what was waiting for rest ----------------------------------------------------------


async def meanwhile(room: Room, task: asyncio.Task):
    """Silence until `task` is done, then its result is checked."""
    async for f in room.quiet(task.done, limit=50):
        yield f
    await task


async def test_a_typed_message_is_answered_at_once_in_the_session(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    room, assistant, speaker, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono"], window_s=30.0
    )
    told: list[float] = []
    assistant.subscribe_session(told.append)
    seen: list[tuple] = []

    async def typed():
        before = room.now
        task = asyncio.create_task(assistant.handle_typed("che ore sono"))
        async for f in meanwhile(room, task):
            yield f
        seen.append((room.now - before < 1.0, task.result(), assistant.state, list(told)))
        seen.append(tuple(speaker.beeps))

    await room.run(room.first_request(), typed)

    assert seen == [(True, "Sono le 14 e 5.", State.LISTENING, [30.0]), ("wake",)]


@pytest.mark.parametrize("text", ["confermo", "Claudio, confermo", "chiudi"])
@pytest.mark.parametrize("kind", KINDS)
async def test_what_is_typed_after_the_silence_never_runs_the_action(
    fake_vad, vad_settings, make_frames, matcher, kind: str, text: str
) -> None:
    """The wide bar shows the command with a box to write in: only the voice confirms it."""
    room, assistant, ran = asking(
        fake_vad, vad_settings, make_frames, matcher, kind, ["Claudio, confermo"]
    )

    async def typed():
        assert assistant.responder.name_needed and assistant.free
        async for f in meanwhile(room, asyncio.create_task(assistant.handle_typed(text))):
            yield f
        assert assistant.state is State.LISTENING and not assistant.responder.needs_voice

    await room.run(room.first_request(), room.rows(2), typed, then_say(room, 0.4, 3))

    assert ran() == 0 and assistant.history[2]["reply"].startswith(TYPED_CANCELS_QUESTION)


async def test_a_typed_message_does_not_move_the_session_end(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    room, assistant, speaker, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono"]
    )
    told: list[float] = []
    assistant.subscribe_session(told.append)

    async def typed():
        async for f in room.until(room.rows_at[0] + 1.0):
            yield f
        async for f in meanwhile(room, asyncio.create_task(assistant.handle_typed("che ore sono"))):
            yield f

    await room.run(room.first_request(), typed, room.rows(3))

    assert outcomes(assistant) == ["ok", "ok", "timeout"]  # no row for the listening set aside
    assert WINDOW_S <= room.rows_at[2] - room.rows_at[0] <= WINDOW_S + 0.2
    assert told == [WINDOW_S, 0.0] and speaker.beeps == ["wake", "cancel"]


async def test_a_typed_message_that_fails_gives_the_session_back(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    room, assistant, _, responder = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono"], window_s=30.0
    )

    async def broken(text: str, named: bool = False) -> AsyncIterator[str]:
        raise RuntimeError("no network")
        yield

    async def typed():
        responder.respond = broken
        await asyncio.wait_for(assistant.handle_typed("ciao"), 2)
        assert assistant.state is State.LISTENING
        return
        yield

    await room.run(room.first_request(), typed)

    assert outcomes(assistant)[:2] == ["ok", "error"]


async def test_a_typed_message_waits_while_someone_speaks(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    room, assistant, _, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono", "ripeti"], window_s=30.0
    )

    async def over_a_phrase():
        frames = make_frames("speech", 640)
        for f in frames[:5]:
            yield f
        assert assistant.state is State.LISTENING and not assistant.free
        task = asyncio.create_task(assistant.handle_typed("che ore sono"))
        for f in frames[5:]:
            yield f
            assert not task.done()
        async for f in room.rows(3):
            yield f
        await task

    await room.run(room.first_request(), over_a_phrase)

    assert [row["wake_word"] == "typed" for row in assistant.history] == [False, False, True]


async def test_an_announcement_is_said_at_once_in_the_session(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    room, assistant, speaker, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono"], window_s=30.0
    )
    told: list[float] = []
    assistant.subscribe_session(told.append)
    seen: list[tuple] = []

    async def announced():
        before = room.now
        async for f in meanwhile(room, asyncio.create_task(assistant.announce("Pronto."))):
            yield f
        seen.append((room.now - before < 1.0, assistant.state, list(told), len(assistant.history)))
        seen.append(tuple(speaker.beeps))

    await room.run(room.first_request(), announced)

    assert speaker.spoken[-1] == "Pronto."
    assert seen == [(True, State.LISTENING, [30.0], 1), ("wake",)]


@pytest.mark.parametrize("kind", KINDS)
async def test_an_announcement_keeps_a_waiting_action_and_its_need_for_the_name(
    fake_vad, vad_settings, make_frames, matcher, kind: str
) -> None:
    room, assistant, ran = asking(
        fake_vad, vad_settings, make_frames, matcher, kind, ["sì", "Claudio, confermo"]
    )
    waiting: list[tuple] = []

    async def announced():
        await asyncio.wait_for(assistant.announce("Pronto."), 2)
        waiting.append((assistant.responder.needs_voice, assistant.responder.name_needed))
        return
        yield

    async def note():
        waiting.append(ran())
        return
        yield

    await room.run(
        room.first_request(),
        room.rows(2),
        announced,
        then_say(room, 0.4, 2),
        note,
        then_say(room, 0.4, 3),
    )

    assert waiting == [(True, True), 0] and ran() == 1


async def test_the_session_that_expires_under_an_announcement_closes(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    room, assistant, speaker, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono"]
    )
    told: list[float] = []
    assistant.subscribe_session(told.append)
    seen: list[tuple] = []

    async def long_announcement():
        assistant.clock.t += WINDOW_S + 1.0  # as long as the sentence lasts
        await asyncio.wait_for(assistant.announce("Pronto."), 2)
        await asyncio.sleep(0.01)  # the beep is a task
        seen.append((assistant.state, list(told), speaker.beeps[-1], len(assistant.history)))
        return
        yield

    await room.run(room.first_request(), long_announcement)

    assert seen == [(State.IDLE, [WINDOW_S, 0.0], "cancel", 1)]


async def test_an_announcement_waits_after_the_name_alone(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    room, assistant, speaker, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono", "Claudio."], window_s=5.0
    )
    told: list[float] = []
    assistant.subscribe_session(told.append)

    async def named():
        async for f in room.say():
            yield f
        async for f in room.quiet(lambda: len(told) == 2):
            yield f
        task = asyncio.create_task(assistant.announce("Pronto."))
        for f in make_frames("silence", 800):
            yield f
        assert not task.done() and "Pronto." not in speaker.spoken
        async for f in room.rows(2):
            yield f
        await task

    await room.run(room.first_request(), named)

    assert speaker.spoken[-1] == "Pronto."


@pytest.mark.parametrize("what", [SHUTDOWN, OFF])
async def test_exit_or_off_from_the_tray_closes_an_open_session_at_once(
    fake_vad, vad_settings, make_frames, matcher, what: str
) -> None:
    room, assistant, speaker, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono"], window_s=30.0
    )
    told: list[float] = []
    assistant.subscribe_session(told.append)
    seen: list[tuple] = []

    async def from_the_tray():
        assistant.system.apply(what)  # no frame needed: the microphone may be gone
        state = assistant.state
        await asyncio.sleep(0.01)
        seen.append((state, list(told), list(speaker.beeps)))
        return
        yield

    await room.run(room.first_request(), from_the_tray)

    assert seen == [(State.IDLE, [30.0, 0.0], ["wake"])]


async def test_exit_while_someone_speaks_hears_the_phrase_first(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    room, assistant, _, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono", "ripeti"], window_s=30.0
    )

    async def over_a_phrase():
        frames = make_frames("speech", 640)
        for f in frames[:5]:
            yield f
        assistant.system.apply(SHUTDOWN)
        assert assistant.state is State.LISTENING
        for f in frames[5:]:
            yield f
        async for f in room.rows(2):
            yield f

    await room.run(room.first_request(), over_a_phrase)

    assert outcomes(assistant) == ["ok", "ok"]


@pytest.mark.parametrize("what", [SHUTDOWN, OFF])
async def test_exit_or_off_at_a_noise_closes_the_session(
    fake_vad, vad_settings, make_frames, matcher, what: str
) -> None:
    """A cough as the tray is clicked: no phrase comes of it, nothing more is waited for."""
    room, assistant, _, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono"], window_s=30.0
    )

    async def cough():
        for f in make_frames("silence", 400):
            yield f
        short = make_frames("silence", 80)[0].copy()
        short[-640:] = make_frames("speech", 80)[0][-640:]  # 40 ms: too short for a phrase
        yield short
        assert assistant.endpointer.speech_run_s > 0
        assistant.system.apply(what)
        for f in make_frames("silence", 160):
            yield f
        assert assistant.state is State.IDLE  # not the 30 s of the session

    await room.run(room.first_request(), cough)

    assert outcomes(assistant) == ["ok", "timeout"]  # no phrase was heard


async def test_exit_after_the_name_alone_closes_the_session(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    room, assistant, _, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono", "Claudio."], window_s=30.0
    )
    told: list[float] = []
    assistant.subscribe_session(told.append)

    async def named_then_exit():
        async for f in room.say():
            yield f
        async for f in room.quiet(lambda: len(told) == 2):
            yield f
        assistant.system.apply(SHUTDOWN)
        assert assistant.state is State.IDLE

    await room.run(room.first_request(), named_then_exit)

    assert told == [30.0, 30.0, 0.0]


class Level:
    def __init__(self) -> None:
        self.microphone, self.gain_db = "webcam", 6.0

    def observe(self, stats) -> None:
        pass


async def test_the_microphone_can_change_in_the_session(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    room, assistant, _, _ = setup(
        fake_vad,
        vad_settings,
        make_frames,
        matcher,
        ["che ore sono", "chiudi la finestra"],
        window_s=30.0,
    )
    assistant.level = level = Level()
    free = free_to_switch(assistant)
    seen: list[object] = []

    async def switch():
        seen.append(free())
        level.microphone, level.gain_db = "headset", 12.0
        async for f in room.say():
            yield f
        async for f in room.rows(2):
            yield f
        seen.append((assistant._heard_on, assistant._heard_gain))
        seen.append(free())  # "Confermi?": the answer is expected

    await room.run(room.first_request(), switch)

    assert seen == [True, ("headset", 12.0), False]


# --- what closes the session -------------------------------------------------------------


@pytest.mark.parametrize(
    "phrase",
    [
        "Ok, grazie.",
        "Ah, okay, grazie mille Claudio.",
        "Ok, grazie, Claudio.",
        "Va bene, grazie.",
        "Claudio, ok grazie.",
        "Abbiamo finito.",
        "Ho finito.",
        "Fermati.",
        "Claudio, fermati.",
        "Basta, basta.",
        "Zitto.",
        "Spegniti.",
    ],
)
async def test_the_stop_words_that_close(
    fake_vad, vad_settings, make_frames, matcher, phrase: str
) -> None:
    """Said when Claudio is silent, each of them closes the session, and none is Claude's."""
    room, assistant, _, responder = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono", phrase]
    )
    asked: list[str] = []

    async def claude(text: str) -> AsyncIterator[str]:
        asked.append(text)
        yield "Prego."

    responder.fallback = claude
    told: list[float] = []
    assistant.subscribe_session(told.append)

    await room.run(room.first_request(), then_say(room, 0.4, 1))

    assert told == [WINDOW_S, 0.0] and assistant.state is State.IDLE and asked == []


@pytest.mark.parametrize("phrase", ["Ok, grazie.", "Abbiamo finito.", "Ho finito."])
async def test_a_closing_phrase_beeps_low_and_rests(
    fake_vad, vad_settings, make_frames, matcher, phrase: str
) -> None:
    room, assistant, speaker, responder = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono", phrase]
    )

    await room.run(room.first_request(), then_say(room, 0.4, 1))

    assert outcomes(assistant) == ["ok", "stopped"]
    assert speaker.beeps == ["wake", "cancel"]
    assert responder.last_route["command"] == "end_session"


@pytest.mark.parametrize("phrase", ["Grazie.", "Grazie a tutti.", "Ok.", "Ok, grazie?"])
async def test_grazie_or_ok_alone_never_closes(
    fake_vad, vad_settings, make_frames, matcher, phrase: str
) -> None:
    room, assistant, _, responder = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono", phrase]
    )
    told: list[float] = []
    assistant.subscribe_session(told.append)
    seen: list[list[float]] = []

    async def note():
        seen.append(list(told))
        return
        yield

    await room.run(room.first_request(), then_say(room, 0.4, 1), note)

    assert not responder.closes_session(phrase)
    assert 0.0 not in seen[0]


async def test_no_correction_makes_a_closing_phrase(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    """Whisper invents "Grazie." on noise: its closed list never turns it into "Ok, grazie."."""
    room, assistant, _, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono", "Grazie."]
    )
    assistant.closed_list = lambda audio: ["Grazie.", "Ok, grazie.", "Abbiamo finito."]
    told: list[float] = []
    assistant.subscribe_session(told.append)
    seen: list[list[float]] = []

    async def note():
        seen.append(list(told))
        return
        yield

    await room.run(room.first_request(), then_say(room, 0.4, 1), note)

    assert seen == [[WINDOW_S]] and outcomes(assistant)[1] == "conversation_end"


class SecondLongSpeaker(LongSpeaker):
    """The long sentence is the second reply's: the one of a request said in the session."""

    replies = 0

    async def speak(self, text_stream, on_first_audio=None) -> None:
        self.replies += 1
        await super().speak(text_stream, on_first_audio)

    async def _during_sentence(self) -> None:
        if self.replies == 2:
            await super()._during_sentence()


@pytest.mark.parametrize(
    ("said", "closes"),
    [
        ("Fermati.", True),
        ("Claudio, fermati.", True),
        ("Ho finito.", True),
        ("Abbiamo finito.", True),
        ("sono le quattordici fermati", True),  # written together with the reply's echo
        ("Ok, grazie.", True),
        ("Ok, grazie, Claudio.", True),
        ("Grazie.", False),
        ("Grazie mille.", False),
        ("Grazie Claudio, grazie.", False),
        ("Basta!", False),
        ("Basta, basta.", False),
        ("Stop.", False),
        ("Zitto.", False),
        ("Silenzio.", False),
        ("sono le quattordici basta", False),
    ],
)
async def test_a_stop_word_over_the_reply(
    fake_vad, vad_settings, make_frames, matcher, said: str, closes: bool
) -> None:
    """Every stop word interrupts; only some close the session, the others start it again."""
    speaker = SecondLongSpeaker()
    room, assistant, _, _ = setup(
        fake_vad,
        vad_settings,
        make_frames,
        matcher,
        ["che ore sono", "che ore sono"],
        speaker=speaker,
        barge_in=barge(vad_settings, [said]),
    )
    told: list[float] = []
    assistant.subscribe_session(told.append)
    seen: list[tuple] = []

    async def over_the_reply():
        async for f in room.until(room.rows_at[0] + 0.4):
            yield f
        async for f in room.say():
            yield f
        async for f in room.quiet(lambda: assistant.state is State.SPEAKING):
            yield f
        async for f in room.say():
            yield f
        async for f in room.rows(2):
            yield f
        await asyncio.sleep(0.01)  # the beep is a task
        seen.append((list(told), assistant.state, list(speaker.beeps)))

    await room.run(room.first_request(), over_the_reply)

    assert speaker.cut and outcomes(assistant)[1] == "interrupted"
    if closes:
        assert seen == [([WINDOW_S, 0.0], State.IDLE, ["wake", "cancel"])]
    else:
        assert seen == [([WINDOW_S, WINDOW_S], State.LISTENING, ["wake"])]


ROME = "Roma fu fondata nel 753 avanti Cristo."


@pytest.mark.parametrize(
    ("said", "reply", "dbfs", "state", "stops"),
    [
        pytest.param("Grazie.", ROME, -20.0, State.SPEAKING, True, id="over the reply"),
        pytest.param("Grazie mille.", ROME, -20.0, State.SPEAKING, True, id="two words"),
        pytest.param("Grazie Claudio, grazie.", ROME, -20.0, State.SPEAKING, True, id="the name"),
        pytest.param("Grazie.", ROME, -28.0, State.SPEAKING, False, id="no louder than the echo"),
        pytest.param("Grazie.", "Grazie a te.", -20.0, State.SPEAKING, False, id="the reply's own"),
        pytest.param("Grazie.", ROME, -20.0, State.RESPONDING, False, id="Claude still thinks"),
        pytest.param("Grazie?", ROME, -20.0, State.SPEAKING, False, id="a question"),
        pytest.param("Grazie a te.", ROME, -20.0, State.SPEAKING, False, id="something else"),
    ],
)
async def test_grazie_stops_only_a_reply_being_spoken(
    fake_vad,
    vad_settings,
    make_frames,
    matcher,
    said: str,
    reply: str,
    dbfs: float,
    state: State,
    stops: bool,
) -> None:
    """Whisper makes up a lone "Grazie." on noise (10 of 21 rejected calls, 22/12): it counts only
    where the user asked for it, over the reply (22/12), said louder than the reply's echo."""
    _, assistant, _, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, [], barge_in=barge(vad_settings, [])
    )
    assistant.barge_in.needs_name = True
    assistant._interaction = Interaction(clock=assistant.clock)
    assistant._reply_parts = [reply]
    assistant._echo_dbfs = -30.0
    assistant._set_state(state)

    assistant._judge_barge_in(said, np.zeros(1600, dtype=np.float32), dbfs)

    assert assistant._interrupted is stops
    assert assistant._takeover is None


async def test_grazie_over_a_question_leaves_its_action_waiting(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    _, assistant, _, responder = setup(
        fake_vad, vad_settings, make_frames, matcher, [], barge_in=barge(vad_settings, [])
    )
    async for _ in responder.respond("chiudi la finestra"):
        pass
    assert responder.awaiting
    assistant._interaction = Interaction(clock=assistant.clock)
    assistant._set_state(State.SPEAKING)

    assistant._judge_barge_in("Grazie.", np.zeros(1600, dtype=np.float32), -20.0)

    assert not assistant._interrupted and responder.awaiting


@pytest.mark.parametrize(("said", "closes"), [("Basta.", False), ("Fermati.", True)])
async def test_basta_before_the_first_word_keeps_listening(
    fake_vad, vad_settings, make_frames, matcher, said: str, closes: bool
) -> None:
    speaker = LongSpeaker()
    room, assistant, _, responder = setup(
        fake_vad,
        vad_settings,
        make_frames,
        matcher,
        ["che ore sono", "ripeti"],
        speaker=speaker,
        barge_in=barge(vad_settings, [said]),
    )
    go = asyncio.Event()
    original = responder.respond

    async def slow(text: str, named: bool = False) -> AsyncIterator[str]:
        if text == "ripeti":
            await go.wait()
        async for chunk in original(text, named=named):
            yield chunk

    responder.respond = slow
    told: list[float] = []
    assistant.subscribe_session(told.append)
    seen: list[tuple] = []

    async def over_the_thinking():
        async for f in room.until(room.rows_at[0] + 0.4):
            yield f
        async for f in room.say():
            yield f
        async for f in room.quiet(lambda: assistant.state is State.RESPONDING):
            yield f
        async for f in room.say():
            yield f
        async for f in room.quiet(lambda: speaker.cut):
            yield f
        go.set()
        async for f in room.rows(2):
            yield f
        await asyncio.sleep(0.01)  # the beep is a task
        seen.append((list(told), assistant.state, list(speaker.beeps)))

    await room.run(room.first_request(), over_the_thinking)

    assert outcomes(assistant)[1] == "stopped"
    if closes:
        assert seen == [([WINDOW_S, 0.0], State.IDLE, ["wake", "cancel"])]
    else:
        assert seen == [([WINDOW_S, WINDOW_S], State.LISTENING, ["wake"])]


@pytest.mark.parametrize("kind", KINDS)
async def test_ok_grazie_at_confirmi_is_asked_again_and_keeps_the_session(
    fake_vad, vad_settings, make_frames, matcher, kind: str
) -> None:
    room, assistant, ran = asking(
        fake_vad, vad_settings, make_frames, matcher, kind, ["Ok, grazie.", "sì"]
    )
    told: list[float] = []
    assistant.subscribe_session(told.append)
    seen: list[tuple] = []

    async def note():
        seen.append((ran(), assistant.responder.needs_voice, 0.0 in told))
        return
        yield

    await room.run(room.first_request(), then_say(room, 0.4, 1), note, then_say(room, 0.4, 2))

    assert seen == [(0, True, False)] and ran() == 1


@pytest.mark.parametrize("phrase", ["Ok, grazie, Claudio.", "Claudio, ok grazie."])
@pytest.mark.parametrize("kind", KINDS)
async def test_ok_grazie_with_the_name_at_confirmi_cancels_and_closes(
    fake_vad, vad_settings, make_frames, matcher, kind: str, phrase: str
) -> None:
    """The name over a question is a new call: the action goes, and what was said is done."""
    room, assistant, ran = asking(fake_vad, vad_settings, make_frames, matcher, kind, [phrase])
    told: list[float] = []
    assistant.subscribe_session(told.append)

    await room.run(room.first_request(), then_say(room, 0.4, 1))

    assert ran() == 0 and not assistant.responder.needs_voice
    assert told[-1] == 0.0 and assistant.state is State.IDLE


@pytest.mark.parametrize("phrase", ["Ok, grazie.", "Abbiamo finito."])
@pytest.mark.parametrize("kind", KINDS)
async def test_ok_grazie_after_the_silence_cancels_the_action_and_closes(
    fake_vad, vad_settings, make_frames, matcher, kind: str, phrase: str
) -> None:
    room, assistant, ran = asking(
        fake_vad, vad_settings, make_frames, matcher, kind, [phrase, "Claudio, confermo"]
    )
    told: list[float] = []
    assistant.subscribe_session(told.append)
    seen: list[tuple] = []

    async def wake_again():
        seen.append((assistant.state, told[-1], assistant.responder.needs_voice))
        assistant.wake.fire_on.add(assistant.wake.calls + 1)
        return
        yield

    await room.run(
        room.first_request(),
        room.rows(2),
        then_say(room, 0.4, 2),
        wake_again,
        then_say(room, 0.4, 3),
    )

    assert seen == [(State.IDLE, 0.0, False)] and ran() == 0


@pytest.mark.parametrize("kind", KINDS)
async def test_basta_over_the_question_cancels_it_and_keeps_listening(
    fake_vad, vad_settings, make_frames, matcher, kind: str
) -> None:
    speaker = LongSpeaker()
    room, assistant, ran = asking(
        fake_vad,
        vad_settings,
        make_frames,
        matcher,
        kind,
        ["sì"],
        speaker=speaker,
        barge_in=barge(vad_settings, ["Basta."]),
    )
    seen: list[tuple] = []

    async def over_the_question():
        for f in make_frames("silence", 240):
            yield f
        async for f in room.say():
            yield f
        async for f in room.quiet(lambda: assistant.state is State.SPEAKING):
            yield f
        async for f in room.say():
            yield f
        async for f in room.rows(1):
            yield f
        seen.append((assistant.state, assistant.responder.awaiting))

    await room.run(over_the_question, then_say(room, 0.4, 1))

    assert speaker.cut and seen == [(State.LISTENING, False)] and ran() == 0

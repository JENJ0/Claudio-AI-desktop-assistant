"""CLAUDIO never hears itself (IT-0, 29/10): while one of its own sounds plays and for its
tail (what the speakers still had queued, then the room) nothing listens, whatever made the
sound (a reply, a beep, "Sono pronto") and whichever window opens after it."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping

import numpy as np
import pytest

from claudio.app import Assistant, State
from claudio.audio.own_sound import OwnSound
from claudio.audio.vad import Endpointer
from claudio.config import NoiseSettings
from claudio.intake import BARGE_IN, Decision, Kind
from claudio.metrics import Interaction
from claudio.router.matcher import Command, CommandMatcher
from tests.unit.test_actions import Recorder
from tests.unit.test_app import AudioClock, FakeResponder, FakeSpeaker, FakeStt, FakeWake
from tests.unit.test_safety import responder

FRAME = 1280  # 80 ms at 16 kHz
SILENCE = np.zeros(FRAME, dtype=np.int16)


def tone(amplitude: int, hz: float) -> np.ndarray:
    t = np.arange(FRAME) / 16000
    return (np.sin(2 * np.pi * hz * t) * amplitude).astype(np.int16)


ECHO = tone(6000, 440.0)  # CLAUDIO's own sound coming back from the speakers
VOICE = tone(16000, 220.0)  # the user at the microphone
ECHO_PEAK = 0.3  # float audio below this is the echo, above it the user


# --- the gate ----------------------------------------------------------------------------


def test_deaf_while_a_sound_plays_and_for_its_tail() -> None:
    own = OwnSound(16000, tail_ms=400)
    own.started()
    assert own.playing and own.in_frame(FRAME)
    own.ended(queued_s=0.16)  # the speakers still had 160 ms of it
    heard = [own.in_frame(FRAME) for _ in range(8)]
    assert heard == [True] * 7 + [False]  # 160 + 400 ms = 7 frames, then the room is clear


def test_the_tail_runs_while_the_next_sound_plays() -> None:
    own = OwnSound(16000, tail_ms=400)
    own.started()
    own.ended()  # the reply: 400 ms of tail
    own.started()  # the conversation window's beep, right after it
    assert all(own.in_frame(FRAME) for _ in range(3))
    own.ended()  # the beep's own 400 ms: longer than what is left of the reply's
    assert [own.in_frame(FRAME) for _ in range(6)] == [True] * 5 + [False]


def test_two_sounds_at_once_keep_it_deaf_until_both_ended() -> None:
    own = OwnSound(16000)
    own.started()
    own.started()
    own.ended()
    assert own.in_frame(FRAME)
    own.ended()
    assert not own.in_frame(FRAME)  # no tail configured: only while playing


# --- the player: how long its sound is still coming out ------------------------------------


class Stream:
    latency = 0.05  # what PortAudio reports for the device

    def __init__(self, **kwargs) -> None: ...

    def start(self) -> None: ...

    def write(self, data: np.ndarray) -> None: ...


def test_the_player_knows_how_long_its_sound_still_lasts(monkeypatch) -> None:
    import sounddevice as sd

    import claudio.audio.player as player_module

    monkeypatch.setattr(sd, "OutputStream", Stream)
    monkeypatch.setattr(player_module, "describe_device", lambda index, kind: "Odyssey")
    monkeypatch.setattr(player_module, "stream_settings", lambda index: None)
    now = [100.0]
    p = player_module.AudioPlayer(10000, device=0, clock=lambda: now[0])
    p.start()  # reads the device latency
    assert p.queued_s() == 0.0  # nothing played yet
    p.write(np.zeros(3000, np.int16))  # 0.3 s handed over at once
    assert p.queued_s() == pytest.approx(0.35)
    now[0] += 0.2
    assert p.queued_s() == pytest.approx(0.15)
    now[0] += 1.0
    assert p.queued_s() == 0.0
    p.write(np.zeros(1000, np.int16))  # after a pause it plays from now on
    assert p.queued_s() == pytest.approx(0.15)


# --- the assistant ----------------------------------------------------------------------


class EarWake(FakeWake):
    """Fires on call `fire_on` (the user's wake word) and on any loud frame after it: what the
    "claudio" model did with CLAUDIO's own beep (28/10, 0.6-0.8)."""

    def __init__(self, fire_on: set[int]) -> None:
        super().__init__(fire_on)
        self.loud = 0

    def process(self, frame: np.ndarray) -> tuple[str, float] | None:
        self.calls += 1
        if self.calls in self.fire_on:
            return ("hey_claudio", 0.9)
        if int(np.abs(frame.astype(np.int32)).max()) > 1000:
            self.loud += 1
            return ("claudio", 0.7)
        return None


class EchoStt:
    """Whisper: the user's phrases in order; CLAUDIO's echo becomes `echo` (what Whisper wrote
    for the end of a reply)."""

    def __init__(self, texts: list[str], echo: str) -> None:
        self.texts, self.echo = iter(texts), echo
        self.heard: list[str] = []
        self.samples: list[int] = []  # how much audio each phrase had

    def transcribe(self, audio: np.ndarray) -> str:
        text = self.echo if float(np.abs(audio).max()) < ECHO_PEAK else next(self.texts, "")
        self.heard.append(text)
        self.samples.append(len(audio))
        return text


def assistant_for(
    vad, vad_settings, matcher: CommandMatcher, stt: EchoStt, wake: FakeWake, **kwargs
) -> tuple[Assistant, FakeSpeaker, Recorder]:
    rec = Recorder()
    speaker = FakeSpeaker()
    speaker.queued = 0.16  # every sound still had 160 ms to come out when write() returned
    r = responder(matcher, rec)
    assistant = Assistant(
        wake,
        Endpointer(vad, vad_settings),
        stt,
        r,
        speaker,
        clock=AudioClock(),
        system=r.actions.system,
        echo_tail_ms=400,  # with the 160 ms: 7 frames after every sound
        **kwargs,
    )
    return assistant, speaker, rec


async def play(assistant: Assistant, steps: AsyncIterator[np.ndarray]) -> None:
    clock = assistant.clock
    assert isinstance(clock, AudioClock)

    async def gen() -> AsyncIterator[np.ndarray]:
        async for frame in steps:
            clock.t += 0.08
            yield frame
            for _ in range(3):
                await asyncio.sleep(0.001)  # Whisper and the reply run meanwhile

    await assistant.run(gen())


async def until(assistant: Assistant, done, limit: int = 200) -> AsyncIterator[np.ndarray]:
    """Silence until `done()`."""
    for _ in range(limit):
        if done():
            return
        yield SILENCE
        await asyncio.sleep(0.001)
    raise AssertionError("never happened")


def several(frame: np.ndarray, n: int) -> list[np.ndarray]:
    return [frame] * n


def asked(assistant: Assistant, speaker: FakeSpeaker) -> bool:
    """CLAUDIO has asked its question and listens for the answer."""
    return (
        assistant.state is State.LISTENING
        and bool(speaker.spoken)
        and not assistant.own_sound.playing  # beep over; its echo tail may still deafen
    )


LEVEL_3 = Command(id="delete", phrases=("cancella tutto",), action="close_window", level=3)


async def test_claudio_never_confirms_its_own_question(fake_vad, vad_settings) -> None:
    """Level 3 ends with "Per procedere dì: confermo.": the window for the answer opened at
    once, and the end of the question coming out of the speakers was its own "confermo"."""
    stt = EchoStt(["cancella tutto"], echo="Confermo.")
    assistant, speaker, rec = assistant_for(
        fake_vad, vad_settings, CommandMatcher([LEVEL_3]), stt, FakeWake({3})
    )

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(VOICE, 10):
            yield f
        async for f in until(assistant, lambda: asked(assistant, speaker)):
            yield f
        for f in several(ECHO, 6) + several(SILENCE, 60):  # the question's end, then nothing
            yield f

    await play(assistant, steps())
    assert "confermo" in speaker.spoken[0]
    assert rec.closed == []  # nothing ran
    assert "Confermo." not in stt.heard  # the echo never reached Whisper
    assert [row["outcome"] for row in assistant.history] == ["ok", "timeout"]


async def test_the_answer_after_the_tail_is_heard(fake_vad, vad_settings, matcher) -> None:
    """The question's own end is ignored, the user's yes right after it counts: no answer is
    lost to the deafness ("Confermi?" heard back used to cancel the action)."""
    stt = EchoStt(["chiudi la finestra", "sì"], echo="Confermi?")
    assistant, speaker, rec = assistant_for(fake_vad, vad_settings, matcher, stt, FakeWake({3}))

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(VOICE, 10):
            yield f
        async for f in until(assistant, lambda: asked(assistant, speaker)):
            yield f
        # The question's end, a pause long enough to close a phrase, then the user's "sì".
        for f in several(ECHO, 6) + several(SILENCE, 6) + several(VOICE, 5) + several(SILENCE, 30):
            yield f

    await play(assistant, steps())
    assert speaker.spoken == ["Chiudo Blocco note. Confermi?", "Fatto."]
    assert rec.closed == [7]
    assert stt.heard == ["chiudi la finestra", "sì"]


@pytest.mark.parametrize(("deaf_ms", "runs"), [(480, False), (60, True)])
async def test_a_yes_with_voice_lost_while_deaf_runs_nothing(
    fake_vad, vad_settings, matcher, deaf_ms: int, runs: bool
) -> None:
    """Task 3: "va bene" with the head of a longer phrase lost in the deaf start ("no, aspetta"
    heard from the middle) is not a yes; a little voice there is only the echo."""
    stt = EchoStt(["chiudi la finestra", "va bene"], echo="Confermi?")
    assistant, speaker, rec = assistant_for(
        fake_vad, vad_settings, matcher, stt, FakeWake({3}), voice_meter=lambda audio: deaf_ms
    )
    assistant.intake.noise = NoiseSettings()

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(VOICE, 10):
            yield f
        async for f in until(assistant, lambda: asked(assistant, speaker)):
            yield f
        for f in several(ECHO, 6) + several(SILENCE, 6) + several(VOICE, 5) + several(SILENCE, 30):
            yield f

    await play(assistant, steps())
    assert stt.heard == ["chiudi la finestra", "va bene"]
    assert (rec.closed == [7]) is runs
    if not runs:
        assert assistant.history[1]["intake"] == "deaf_answer"
        assert speaker.spoken[1] == "Non ho capito. Chiudi la finestra: sì o no?"
        assert assistant.history[1]["asked_again"] is True
        assert assistant.history[1]["deaf_speech_ms"] == deaf_ms


class MovingGain:
    """A level control whose gain changes when it observes a request (as AutoGain does)."""

    microphone = "mic"

    def __init__(self, gain_db: float, after_observe: float) -> None:
        self.gain_db, self._after = gain_db, after_observe

    def observe(self, stats: Mapping[str, float]) -> None:
        self.gain_db = self._after


async def test_a_far_answer_twice_never_becomes_the_reference(fake_vad, vad_settings, matcher):
    """The TV says "sì" 17.5 dB under the request, Claudio asks again, the TV says it again:
    the second one is still judged against the request, never against the first TV "sì"."""
    assistant, speaker, rec = assistant_for(
        fake_vad,
        vad_settings,
        matcher,
        FakeStt(["chiudi la finestra", "sì", "sì"]),
        FakeWake({3}),
    )
    assistant.intake.noise = NoiseSettings()

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(tone(30000, 220.0), 10):
            yield f
        async for f in until(assistant, lambda: asked(assistant, speaker)):
            yield f
        for f in several(ECHO, 6) + several(SILENCE, 8) + several(tone(4000, 220.0), 5):
            yield f
        async for f in until(
            assistant, lambda: len(speaker.spoken) >= 2 and asked(assistant, speaker)
        ):
            yield f
        for f in several(ECHO, 6) + several(SILENCE, 8) + several(tone(4000, 220.0), 5):
            yield f
        for f in several(SILENCE, 30):
            yield f

    await play(assistant, steps())
    rows = list(assistant.history)
    assert rec.closed == []
    assert [rows[1]["intake"], rows[2]["intake"]] == ["quiet_answer", "quiet_answer"]


def test_a_question_raised_by_a_barge_in_has_no_reference(
    fake_vad, vad_settings, matcher, monkeypatch
) -> None:
    assistant, _, _ = assistant_for(fake_vad, vad_settings, matcher, FakeStt("x"), FakeWake(set()))
    monkeypatch.setattr(type(assistant.responder), "awaiting", property(lambda self: True))
    assert assistant._request_level is None
    assert assistant._below_request(-40.0) is None  # answer_close then uses the fixed floor


async def test_a_barge_in_request_clears_the_previous_reference(
    fake_vad, vad_settings, matcher, monkeypatch
) -> None:
    assistant, _, _ = assistant_for(fake_vad, vad_settings, matcher, FakeStt("x"), FakeWake(set()))

    async def phrase(*args, **kwargs) -> Decision:
        return Decision(Kind.ANSWER, "x")

    monkeypatch.setattr(assistant, "_decide_phrase", phrase)
    assistant._request_level = ("mic", -10.0)
    inter = Interaction(clock=assistant.clock)
    inter.info["wake_word"] = BARGE_IN
    await assistant._decide(np.zeros(FRAME, np.float32), "x", inter, [])
    assert assistant._request_level is None


async def answer_after_loud_request(
    fake_vad,
    vad_settings,
    matcher,
    answer: np.ndarray,
    *,
    other_microphone: bool = False,
    level: MovingGain | None = None,
) -> tuple[Assistant, Recorder]:
    """A loud "chiudi la finestra", then "sì" said as `answer` after the question."""
    assistant, speaker, rec = assistant_for(
        fake_vad,
        vad_settings,
        matcher,
        FakeStt(["chiudi la finestra", "sì"]),
        FakeWake({3}),
        level=level,
    )
    assistant.intake.noise = NoiseSettings()

    if other_microphone:  # the microphone changes once the request is decided
        assistant._microphone = (  # type: ignore[method-assign]
            lambda: "mic" if assistant._request_level is None else "another microphone"
        )

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(tone(30000, 220.0), 10):
            yield f
        async for f in until(assistant, lambda: asked(assistant, speaker)):
            yield f
        for f in several(ECHO, 6) + several(SILENCE, 8) + several(answer, 5) + several(SILENCE, 30):
            yield f

    await play(assistant, steps())
    return assistant, rec


async def test_an_answer_far_below_the_request_runs_nothing(
    fake_vad, vad_settings, matcher
) -> None:
    assistant, rec = await answer_after_loud_request(
        fake_vad,
        vad_settings,
        matcher,
        tone(4000, 220.0),  # 17.5 dB under the request
    )
    assert rec.closed == []
    assert assistant.history[1]["intake"] == "quiet_answer"
    assert assistant.history[1]["below_request_db"] == pytest.approx(17.5, abs=0.2)


async def test_an_answer_close_to_the_request_runs(fake_vad, vad_settings, matcher) -> None:
    _, rec = await answer_after_loud_request(
        fake_vad,
        vad_settings,
        matcher,
        tone(16000, 220.0),  # 5.5 dB under the request
    )
    assert rec.closed == [7]


async def test_the_levels_are_compared_before_the_gain_they_were_captured_at(
    fake_vad, vad_settings, matcher
) -> None:
    """The gain moves to +6 dB when the request ends: the answer is captured at +6, so the
    same 17.5 dB on the boosted signal is 23.5 dB before the gain (and a non-answer has none)."""
    level = MovingGain(0.0, 6.0)
    assistant, rec = await answer_after_loud_request(
        fake_vad, vad_settings, matcher, tone(4000, 220.0), level=level
    )
    assert "below_request_db" not in assistant.history[0]
    assert assistant.history[1]["below_request_db"] == pytest.approx(23.5, abs=0.2)
    assert rec.closed == []


def test_a_takeover_keeps_the_gain_it_was_captured_at(fake_vad, vad_settings, matcher) -> None:
    level = MovingGain(0.0, -6.0)
    assistant, _, _ = assistant_for(
        fake_vad, vad_settings, matcher, FakeStt("sì"), FakeWake(set()), level=level
    )
    assistant._interaction = Interaction(clock=assistant.clock)
    assistant._take_over(np.zeros(FRAME, dtype=np.float32), "sì", rest=[])
    level.observe({})  # the interrupted turn ends: the gain falls to -6 dB
    assistant._listen_to_takeover()
    assert assistant._heard_gain == 0.0 and assistant._heard_on == "mic"


@pytest.mark.parametrize(
    ("kind", "info", "stored"),
    [
        (Kind.ANSWER, {}, True),
        (Kind.ASK, {}, True),  # a recovered command asked about first
        (Kind.NOT_REQUEST, {}, False),  # the window echo
        (Kind.NOISE, {}, False),
        (Kind.ANSWER, {"wake_word": BARGE_IN}, False),
    ],
)
def test_only_a_request_has_a_level(
    fake_vad, vad_settings, matcher, kind: Kind, info: dict, stored: bool, monkeypatch
) -> None:
    assistant, _, _ = assistant_for(fake_vad, vad_settings, matcher, FakeStt("x"), FakeWake(set()))
    monkeypatch.setattr(Endpointer, "started", property(lambda self: True))
    assistant.endpointer.stats = lambda: {"speech_dbfs": -20.0}  # type: ignore[method-assign]
    assistant._heard_gain = 5.0  # captured at +5 dB: the stored level is before that gain
    level = assistant._level_of_request(Decision(kind, "x"), info)
    assert level == ((None, -25.0) if stored else None)


def test_a_takeover_answer_is_judged_at_the_gain_it_was_captured_at(
    fake_vad, vad_settings, matcher, monkeypatch
) -> None:
    """The gain fell to -6 dB after the phrase was captured at 0 dB: 6 dB under, not 0."""
    level = MovingGain(-6.0, -6.0)
    assistant, _, _ = assistant_for(
        fake_vad, vad_settings, matcher, FakeStt("sì"), FakeWake(set()), level=level
    )
    monkeypatch.setattr(type(assistant.responder), "awaiting", property(lambda self: True))
    assistant._request_level = ("mic", -10.0)
    assistant._heard_on, assistant._heard_gain = "mic", 0.0
    assert assistant._below_request(-16.0) == pytest.approx(6.0)


async def test_a_window_echo_after_a_reply_clears_the_reference(
    fake_vad, vad_settings, matcher
) -> None:
    """The echo is decided with no question waiting: it replaces the request's level with
    None, it never becomes the reference (and the request's level does not outlive it)."""
    stt = EchoStt(["apri chrome", "Apro Chrome."], echo="")
    assistant, speaker, _ = assistant_for(
        fake_vad, vad_settings, matcher, stt, FakeWake({3}), conversation_s=3.0
    )

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(VOICE, 10):
            yield f
        async for f in until(assistant, lambda: bool(speaker.spoken)):
            yield f
        for f in several(VOICE, 15) + several(SILENCE, 30):  # from the reply's last words
            yield f

    await play(assistant, steps())
    assert [row["outcome"] for row in assistant.history][:2] == ["ok", "conversation_end"]
    assert assistant._request_level is None


async def test_a_microphone_change_falls_back_to_the_fixed_floor(
    fake_vad, vad_settings, matcher
) -> None:
    assistant, rec = await answer_after_loud_request(
        fake_vad, vad_settings, matcher, tone(4000, 220.0), other_microphone=True
    )
    assert rec.closed == [7]  # 17.5 dB under, but about -21 dBFS: above the fixed -35
    assert "below_request_db" not in assistant.history[1]


async def test_the_low_beep_after_a_dropped_phrase_does_not_wake_claudio(
    fake_vad, vad_settings, matcher
) -> None:
    """28/10: the beep that ends a conversation woke the "claudio" model. It is also played
    when a phrase in the window is not a request: the wake word heard that one in full."""
    stt = EchoStt(["che ore sono", "e poi gli ho detto di no"], echo="")
    wake = EarWake({3})
    assistant, speaker, _ = assistant_for(
        fake_vad, vad_settings, matcher, stt, wake, conversation_s=3.0
    )

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(VOICE, 10):
            yield f
        async for f in until(assistant, lambda: len(assistant.history) == 1):
            yield f
        for f in several(SILENCE, 10) + several(VOICE, 10):  # the TV, in the window
            yield f
        async for f in until(assistant, lambda: len(assistant.history) == 2):
            yield f
        for f in several(ECHO, 6) + several(SILENCE, 20):  # the low beep, from the speakers
            yield f

    await play(assistant, steps())
    assert [row["outcome"] for row in assistant.history] == ["ok", "conversation_end"]
    assert speaker.beeps == ["wake", "wake", "cancel"]
    assert wake.loud == 0  # the wake word never heard the beep


async def test_the_wake_word_does_not_hear_sono_pronto(fake_vad, vad_settings, matcher) -> None:
    wake = EarWake(set())
    assistant, _, _ = assistant_for(fake_vad, vad_settings, matcher, EchoStt([], ""), wake)
    await assistant.announce("Sono pronto.")

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(ECHO, 7) + several(SILENCE, 3):
            yield f

    await play(assistant, steps())
    assert wake.loud == 0 and wake.calls == 3  # only the frames after the tail


async def test_the_second_chance_never_hears_claudio(fake_vad, vad_settings) -> None:
    """A near miss right after a reply: Whisper gets the last 2.5 s, which held the end of the
    reply. If that said the name ("Sono Claudio"), CLAUDIO woke itself."""
    heard: list[np.ndarray] = []

    def second_chance(audio: np.ndarray) -> str:
        heard.append(audio)
        return ""

    wake = FakeWake(set(), miss_on={1})
    speaker = FakeSpeaker()
    assistant = Assistant(
        wake,
        Endpointer(fake_vad, vad_settings),
        EchoStt([], ""),
        FakeResponder(),
        speaker,
        clock=AudioClock(),
        second_chance=second_chance,
        echo_tail_ms=400,
    )
    assistant.own_sound.started()  # the reply
    for _ in range(3):
        await assistant.handle_frame(ECHO)
    assistant.own_sound.ended()
    for _ in range(5):  # its tail
        await assistant.handle_frame(ECHO)
    assert wake.calls == 0
    await assistant.handle_frame(SILENCE)  # the wake word listens again: a near miss
    await assistant.wait_idle()
    assert wake.calls == 1 and wake.resets == 1  # it started clean
    assert len(heard) == 1 and float(np.abs(heard[0]).max()) == 0.0  # no echo in it


async def test_a_request_said_over_the_wake_beep_is_heard_whole(fake_vad, vad_settings) -> None:
    """After a wake word the user may already be talking ("Claudio che ore sono" in one breath):
    the beep's deafness is only for the windows that open after CLAUDIO spoke."""
    stt = EchoStt(["che ore sono"], echo="")
    speaker = FakeSpeaker()
    speaker.queued = 0.5
    wake = FakeWake({3})
    assistant = Assistant(
        wake,
        Endpointer(fake_vad, vad_settings),
        stt,
        FakeResponder(),
        speaker,
        clock=AudioClock(),
        echo_tail_ms=400,
    )

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(VOICE, 10) + several(SILENCE, 30):
            yield f

    await play(assistant, steps())
    assert stt.heard == ["che ore sono"]
    assert stt.samples[0] >= 10 * FRAME  # all of it, beep or no beep


async def test_a_sound_whose_length_is_unknown_never_leaves_claudio_deaf(
    fake_vad, vad_settings
) -> None:
    class Unplugged(FakeSpeaker):
        def queued_s(self) -> float:
            raise RuntimeError("device gone")

    wake = FakeWake(set())
    assistant = Assistant(
        wake,
        Endpointer(fake_vad, vad_settings),
        EchoStt([], ""),
        FakeResponder(),
        Unplugged(),
        clock=AudioClock(),
        echo_tail_ms=400,
    )
    await assistant.announce("Sono pronto.")
    for _ in range(6):
        await assistant.handle_frame(SILENCE)
    assert wake.calls == 1  # 400 ms of tail, then it listens again


async def test_a_phrase_said_once_the_room_is_quiet_is_never_the_echo(
    fake_vad, vad_settings, matcher
) -> None:
    """28/10: "apri la chat" after "Chiudo la chat." shared most of its words with the reply
    and was dropped as CLAUDIO's own voice. Said a second into the window, it cannot be."""
    stt = EchoStt(["chiudi la chat", "apri la chat"], echo="")
    assistant, speaker, _ = assistant_for(
        fake_vad, vad_settings, matcher, stt, FakeWake({3}), conversation_s=3.0
    )

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(VOICE, 10):
            yield f
        async for f in until(assistant, lambda: len(assistant.history) == 1):
            yield f
        for f in several(SILENCE, 20) + several(VOICE, 8) + several(SILENCE, 30):
            yield f

    await play(assistant, steps())
    rows = list(assistant.history)
    assert [row["outcome"] for row in rows][:2] == ["ok", "ok"]
    assert [row["command"] for row in rows][:2] == ["close_chat", "open_chat"]
    assert len(speaker.spoken) >= 2 and rows[1]["listened_ms"] > 300


async def test_a_long_phrase_said_over_the_end_of_the_reply_is_never_the_echo(
    fake_vad, vad_settings, matcher
) -> None:
    """29/10 01:30: the user started "non si dice sono sempre ragione..." over the end of the
    reply and went on for 3 s; heard at once, with the reply's words, it was dropped as its
    echo. What is left of the echo once the window listens is a word or two, not seconds."""
    stt = EchoStt(["chiudi la chat", "apri la chat"], echo="")
    assistant, speaker, _ = assistant_for(
        fake_vad, vad_settings, matcher, stt, FakeWake({3}), conversation_s=3.0
    )

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(VOICE, 10):
            yield f
        async for f in until(assistant, lambda: bool(speaker.spoken)):
            yield f
        for f in several(VOICE, 25) + several(SILENCE, 30):  # from the reply's last words
            yield f

    await play(assistant, steps())
    rows = list(assistant.history)
    assert [row["command"] for row in rows][:2] == ["close_chat", "open_chat"]
    assert rows[1]["listened_ms"] <= 300 and rows[1]["voice_ms"] > 1000


async def test_the_replys_end_written_as_a_command_is_still_its_echo(
    fake_vad, vad_settings, matcher
) -> None:
    """The window opened with "Apro Chrome." still in the room and Whisper wrote words a command
    understands: the request filter keeps them, the echo check does not (Chrome would open
    again, on Claudio's own voice)."""
    stt = EchoStt(["apri chrome", "Apro Chrome."], echo="")
    assistant, speaker, rec = assistant_for(
        fake_vad, vad_settings, matcher, stt, FakeWake({3}), conversation_s=3.0
    )
    assert assistant.responder.understands("Apro Chrome.")

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(VOICE, 10):
            yield f
        async for f in until(assistant, lambda: bool(speaker.spoken)):
            yield f
        for f in several(VOICE, 15) + several(SILENCE, 30):  # from the reply's last words
            yield f

    await play(assistant, steps())
    rows = list(assistant.history)
    assert [row["outcome"] for row in rows][:2] == ["ok", "conversation_end"]
    assert rows[1]["listened_ms"] <= 300 and rows[1]["voice_ms"] <= 1000
    assert speaker.spoken == ["Apro Chrome."] and len(rec.ran) == 1


def test_starts_in_counts_what_is_queued_and_the_device(monkeypatch) -> None:
    import sounddevice as sd

    import claudio.audio.player as player_module

    monkeypatch.setattr(sd, "OutputStream", Stream)
    monkeypatch.setattr(player_module, "describe_device", lambda index, kind: "Odyssey")
    monkeypatch.setattr(player_module, "stream_settings", lambda index: None)
    now = [100.0]
    p = player_module.AudioPlayer(10000, device=0, clock=lambda: now[0])
    p.start()
    assert p.starts_in_s() == pytest.approx(0.05)  # only the device delay
    p.write(np.zeros(3000, np.int16))
    assert p.starts_in_s() == pytest.approx(0.35)  # 0.3 s queued, then the device
    now[0] += 1.0
    assert p.starts_in_s() == pytest.approx(0.05)


# --- the answer window's own, shorter tail (G5 T2) ------------------------------------------


def test_the_answer_window_has_a_shorter_tail() -> None:
    own = OwnSound(16000, tail_ms=400, answer_tail_ms=200)
    own.started()
    assert own.in_frame(FRAME) and own.own_for_answer  # while it plays
    own.ended(queued_s=0.16)
    heard, answer = [], []
    for _ in range(8):
        heard.append(own.in_frame(FRAME))
        answer.append(own.own_for_answer)
    assert heard == [True] * 7 + [False]  # unchanged
    assert answer == [True] * 5 + [False] * 3  # 160 + 200 ms


def test_an_answer_tail_longer_than_the_tail_is_the_tail() -> None:
    for own in (OwnSound(16000, 400, 600), OwnSound(16000, 400)):
        own.started()
        own.ended(queued_s=0.16)
        for _ in range(9):
            assert own.in_frame(FRAME) is own.own_for_answer


@pytest.mark.parametrize(("answer_tail_ms", "runs"), [(400, False), (200, True)])
async def test_a_quick_yes_is_heard_whole_with_the_short_answer_tail(
    fake_vad, vad_settings, matcher, answer_tail_ms: int, runs: bool
) -> None:
    """A "sì" said over the end of the question: with the long tail its head is lost (a
    deaf answer, asked again); with the short one it is heard whole and runs."""
    stt = EchoStt(["chiudi la finestra", "sì"], echo="Confermi?")
    assistant, speaker, rec = assistant_for(
        fake_vad,
        vad_settings,
        matcher,
        stt,
        FakeWake({3}),
        answer_echo_tail_ms=answer_tail_ms,
        voice_meter=lambda audio: (
            80
            * sum(
                float(np.abs(audio[i : i + FRAME]).max()) > 0.3 for i in range(0, len(audio), FRAME)
            )
        ),
    )
    assistant.intake.noise = NoiseSettings()

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(VOICE, 10):
            yield f
        async for f in until(assistant, lambda: asked(assistant, speaker)):
            yield f
        for f in several(SILENCE, 4) + several(VOICE, 5) + several(SILENCE, 30):
            yield f

    await play(assistant, steps())
    assert (rec.closed == [7]) is runs
    if not runs:
        assert assistant.history[1]["intake"] == "deaf_answer"


async def test_claudio_never_confirms_its_own_question_with_the_short_answer_tail(
    fake_vad, vad_settings
) -> None:
    """The echo of the question now reaches Whisper, but it is far under the request: no yes."""
    stt = EchoStt(["cancella tutto"], echo="Confermo.")
    assistant, speaker, rec = assistant_for(
        fake_vad,
        vad_settings,
        CommandMatcher([LEVEL_3]),
        stt,
        FakeWake({3}),
        answer_echo_tail_ms=200,
    )
    assistant.intake.noise = NoiseSettings()

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(tone(30000, 220.0), 10):
            yield f
        async for f in until(assistant, lambda: asked(assistant, speaker)):
            yield f
        for f in several(tone(4000, 440.0), 10) + several(SILENCE, 60):
            yield f

    await play(assistant, steps())
    assert rec.closed == []
    assert "Confermo." in stt.heard  # the shorter tail lets the echo through
    assert assistant.history[1]["intake"] == "quiet_answer"


async def test_the_conversation_window_keeps_the_long_tail(fake_vad, vad_settings, matcher) -> None:
    """Only the answer window is shortened: in the conversation window the echo that falls
    after the answer tail but inside the long one never reaches Whisper."""
    stt = EchoStt(["apri chrome"], echo="Apro Chrome.")
    assistant, speaker, _ = assistant_for(
        fake_vad,
        vad_settings,
        matcher,
        stt,
        FakeWake({3}),
        conversation_s=3.0,
        answer_echo_tail_ms=200,
    )

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(VOICE, 10):
            yield f
        async for f in until(assistant, lambda: asked(assistant, speaker)):
            yield f
        for f in several(ECHO, 7) + several(SILENCE, 30):  # the whole long tail, then nothing
            yield f

    await play(assistant, steps())
    assert "Apro Chrome." not in stt.heard


def test_the_answer_tail_follows_the_current_tail() -> None:
    own = OwnSound(16000)
    own.tail_ms = 400  # set after construction, as a test or a caller may
    own.started()
    own.ended(queued_s=0.16)
    for _ in range(9):
        assert own.in_frame(FRAME) is own.own_for_answer
    own = OwnSound(16000, tail_ms=400, answer_tail_ms=200)
    own.tail_ms = 300  # the answer tail is derived from the tail at the end of the sound
    own.answer_tail_ms = 500  # longer than the tail: it is the tail
    own.started()
    own.ended(queued_s=0.16)
    for _ in range(9):
        assert own.in_frame(FRAME) is own.own_for_answer


async def test_a_late_echo_never_glues_to_a_quick_yes_with_the_shipped_setting(
    fake_vad, vad_settings
) -> None:
    """With a shorter answer tail the question's late echo enters the pre-roll and "Confermo"
    is glued in front of the user's "sì": the shipped tail keeps it out of Whisper."""
    from claudio.config import load_settings

    class GlueStt:
        def __init__(self) -> None:
            self.heard: list[str] = []
            self.texts = iter(["cancella tutto"])

        def transcribe(self, audio: np.ndarray) -> str:
            peaks = [float(np.abs(audio[i : i + FRAME]).max()) for i in range(0, len(audio), FRAME)]
            echoes = any(0.05 < p < ECHO_PEAK for p in peaks)  # echo level, not silence
            voiced = any(p >= ECHO_PEAK for p in peaks)
            if echoes and voiced:
                text = "Confermo, sì"  # the echo glued in front of the yes
            elif echoes:
                text = "Confermo"
            else:
                text = next(self.texts, "sì")
            self.heard.append(text)
            return text

    stt = GlueStt()
    assistant, speaker, rec = assistant_for(
        fake_vad,
        vad_settings,
        CommandMatcher([LEVEL_3]),
        stt,  # type: ignore[arg-type]
        FakeWake({3}),
        answer_echo_tail_ms=load_settings().conversation.answer_echo_tail_ms,
    )
    assistant.intake.noise = NoiseSettings()

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(VOICE, 10):
            yield f
        async for f in until(assistant, lambda: asked(assistant, speaker)):
            yield f
        for f in several(ECHO, 6) + several(VOICE, 5) + several(SILENCE, 30):
            yield f

    await play(assistant, steps())
    assert rec.closed == []
    assert not any("Confermo" in text for text in stt.heard)

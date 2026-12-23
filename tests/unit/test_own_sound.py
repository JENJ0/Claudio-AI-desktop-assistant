"""CLAUDIO never hears itself (IT-0, 29/10): while one of its own sounds plays and for its
tail (what the speakers still had queued, then the room) nothing listens, whatever made the
sound (a reply, a beep, "Sono pronto") and whichever window opens after it."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable, Mapping
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from claudio.app import DEAF_FRAMES, Assistant, BargeIn, State
from claudio.audio.devices import microphone_key
from claudio.audio.level import AutoGain
from claudio.audio.own_sound import OwnSound
from claudio.audio.recorder import UtteranceRecorder
from claudio.audio.vad import Endpointer
from claudio.audio.watch import loudest_dbfs
from claudio.config import ConversationSettings, NoiseSettings, VadSettings
from claudio.intake import BARGE_IN, CONVERSATION, FOLLOW_UP, Decision, Kind
from claudio.metrics import Interaction
from claudio.router.matcher import Command, CommandMatcher
from claudio.safety.confirmation import ASK_AGAIN
from claudio.stt.recovery import NO_FIT, SecondHearing
from claudio.tts.speaker import StreamingSpeaker
from tests.conftest import FakeVad
from tests.unit.test_actions import Recorder
from tests.unit.test_app import (
    AudioClock,
    FakeResponder,
    FakeSpeaker,
    FakeStt,
    FakeWake,
    NotingSink,
)
from tests.unit.test_safety import responder, say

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
    own.started()  # the answer window's beep, right after it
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

    def stop(self) -> None: ...

    def close(self) -> None: ...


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
    vad,
    vad_settings,
    matcher: CommandMatcher,
    stt: EchoStt,
    wake: FakeWake,
    speaker: FakeSpeaker | None = None,
    **kwargs,
) -> tuple[Assistant, FakeSpeaker, Recorder]:
    rec = Recorder()
    speaker = speaker or FakeSpeaker()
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
    """Level 3 says "confermo" (its last word until 16/11): the window for the answer opened at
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
        assert speaker.spoken[1] == ASK_AGAIN.format(what="Chiudi la finestra")
        assert assistant.history[1]["asked_again"] is True
        assert assistant.history[1]["deaf_speech_ms"] == deaf_ms


# --- the deaf start kept beside the request's WAV (D, task 5) ----------------------------


def answer_on_disk(
    fake_vad, vad_settings, matcher, disk: Path
) -> tuple[Assistant, FakeSpeaker, Recorder]:
    """the user says "chiudi la finestra", then "sì" to "Confermi?": WAVs and notes in `disk`."""
    stt = EchoStt(["chiudi la finestra", "sì"], echo="Confermi?")
    sink = UtteranceRecorder(disk)
    return assistant_for(fake_vad, vad_settings, matcher, stt, FakeWake({3}), audio_sink=sink)


def the_answer(assistant: Assistant, speaker: FakeSpeaker, then=lambda: None):
    """The request, the question, `then()` as the answer window opens, its echo, the "sì"."""

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(VOICE, 10):
            yield f
        async for f in until(assistant, lambda: asked(assistant, speaker)):
            yield f
        then()
        for f in several(ECHO, 6) + several(SILENCE, 6) + several(VOICE, 5) + several(SILENCE, 30):
            yield f

    return steps()


def note_of(disk: Path, wav: str) -> dict:
    return json.loads((disk / wav).with_suffix(".json").read_text(encoding="utf-8"))


async def test_the_deaf_start_of_an_answer_is_saved_beside_its_wav(
    fake_vad, vad_settings, matcher, tmp_path: Path
) -> None:
    """What the answer window did not listen to (here the question's echo) lies beside the
    answer's WAV as <name>.deaf.wav, and the WAV's note says how long it is."""
    assistant, speaker, rec = answer_on_disk(fake_vad, vad_settings, matcher, tmp_path)
    await play(assistant, the_answer(assistant, speaker))
    assert rec.closed == [7]  # the "sì" ran
    request, answer = assistant.history
    assert answer["wake_word"] == FOLLOW_UP
    deaf_file = tmp_path / answer["audio_file"].replace(".wav", ".deaf.wav")
    assert [p.name for p in tmp_path.glob("*.deaf.wav")] == [deaf_file.name]
    deaf, sr = sf.read(deaf_file, dtype="float32")
    assert 0 < len(deaf) <= DEAF_FRAMES * FRAME and len(deaf) % FRAME == 0
    assert 0.1 < float(np.abs(deaf).max()) < ECHO_PEAK  # the echo, not silence
    assert note_of(tmp_path, answer["audio_file"])["deaf_ms"] == round(len(deaf) * 1000 / sr)
    assert "deaf_ms" not in note_of(tmp_path, request["audio_file"])  # the wake word's: none


async def test_while_off_the_deaf_start_is_not_saved(
    fake_vad, vad_settings, matcher, tmp_path: Path
) -> None:
    """Case 5: turned off from the tray as the answer window opens. The phrase in it was heard
    while off: neither its WAV nor its deaf start stays."""
    assistant, speaker, rec = answer_on_disk(fake_vad, vad_settings, matcher, tmp_path)
    await play(assistant, the_answer(assistant, speaker, lambda: assistant.system.apply("off")))
    assert rec.closed == []
    request, answer = assistant.history
    assert answer["wake_word"] == FOLLOW_UP and "audio_file" not in answer
    assert [p.name for p in tmp_path.glob("*.wav")] == [request["audio_file"]]


class DeafSink(NotingSink):
    """NotingSink that also keeps the deaf starts, like UtteranceRecorder."""

    def __init__(self, deaf_error: bool = False) -> None:
        super().__init__()
        self.deaf_error, self.deaf = deaf_error, []

    def save_deaf(self, name: str, audio: np.ndarray) -> None:
        if self.deaf_error:
            raise OSError("disk full")
        self.deaf.append((name, len(audio)))


def finish_after_deaf(
    fake_vad, vad_settings, matcher, sink: DeafSink, wake_word: str, deaf_frames: int
) -> Assistant:
    """A phrase ends after `deaf_frames` frames its window did not listen to. Every real window
    has some (its own beep): none is only reached from here."""
    assistant, _, _ = assistant_for(
        fake_vad, vad_settings, matcher, EchoStt([], echo=""), FakeWake(set()), audio_sink=sink
    )
    assistant._interaction = Interaction(clock=assistant.clock, info={"wake_word": wake_word})
    assistant._deaf.extend(several(ECHO, deaf_frames))
    assistant._finish("ok")
    return assistant


@pytest.mark.parametrize(
    ("wake_word", "deaf_frames", "saved"),
    [
        (FOLLOW_UP, 3, True),
        (CONVERSATION, 3, True),
        (FOLLOW_UP, 0, False),  # no deaf frames: nothing to save
        ("hey_claudio", 3, False),  # not a window's phrase
    ],
)
def test_only_a_windows_phrase_with_deaf_frames_saves_a_deaf_start(
    fake_vad, vad_settings, matcher, wake_word: str, deaf_frames: int, saved: bool
) -> None:
    sink = DeafSink()
    finish_after_deaf(fake_vad, vad_settings, matcher, sink, wake_word, deaf_frames)
    assert sink.deaf == ([("ok.wav", 3 * FRAME)] if saved else [])
    ((name, meta),) = sink.notes
    assert name == "ok.wav" and meta.get("deaf_ms") == (240 if saved else None)


def test_a_deaf_start_that_cannot_be_written_keeps_the_request(
    fake_vad, vad_settings, matcher, caplog
) -> None:
    sink = DeafSink(deaf_error=True)
    with caplog.at_level("ERROR"):
        assistant = finish_after_deaf(fake_vad, vad_settings, matcher, sink, FOLLOW_UP, 3)
    assert assistant.history[-1]["audio_file"] == "ok.wav"
    assert sink.notes == [("ok.wav", {"whisper_prompt": "", "gain_db": 0.0})]  # no deaf_ms
    assert "Impossibile salvare l'audio sordo" in caplog.text


class MovingGain:
    """A level control whose gain changes when it observes a request (as AutoGain does)."""

    def __init__(self, gain_db: float, after_observe: float, microphone: str = "mic") -> None:
        self.gain_db, self._after, self.microphone = gain_db, after_observe, microphone

    def observe(self, stats: Mapping[str, float]) -> None:
        self.gain_db = self._after


def named_gain(microphone: str | None, gain_db: float) -> MovingGain | None:
    """AutoGain naming the microphone in use, its gain held at `gain_db`. None: no automatic
    gain, so the microphone has no name."""
    return None if microphone is None else MovingGain(gain_db, gain_db, microphone)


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


async def test_the_low_beep_that_ends_the_session_does_not_wake_claudio(
    fake_vad, vad_settings, matcher
) -> None:
    """28/10: the beep that ends a conversation woke the "claudio" model. A phrase that is not
    a request has none: the session goes on until its end."""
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
        async for f in until(assistant, lambda: len(assistant.history) == 3):
            yield f
        for f in several(ECHO, 6) + several(SILENCE, 20):  # the low beep, from the speakers
            yield f

    await play(assistant, steps())
    assert [row["outcome"] for row in assistant.history] == ["ok", "conversation_end", "timeout"]
    assert speaker.beeps == ["wake", "cancel"]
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

    def second_chance(audio: np.ndarray) -> SecondHearing:
        heard.append(audio)
        return SecondHearing("", lambda texts: [NO_FIT] * len(texts))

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


class OneAfterTheOther(FakeSpeaker):
    """Sounds share the speakers' queue: a beep comes out after the 160 ms left of the reply."""

    async def speak(self, text_stream, on_first_audio=None) -> None:
        self.queued = 0.16
        await super().speak(text_stream, on_first_audio)

    async def beep(self, kind: str = "wake") -> None:
        await super().beep(kind)
        self.queued = 0.28


async def test_the_session_listens_one_tail_after_the_reply(
    fake_vad, vad_settings, matcher
) -> None:
    """With no beep after the reply its own end counts, and one tail is enough for it: on the
    monitor it is heard up to 226 ms after the 160 still queued and echoes for 100 ms at most
    (prova M, 16/11), so until 486 ms; the session listens from 560."""
    stt = EchoStt(["che ore sono", "ripeti"], echo="Sono le 14.")
    assistant, speaker, _ = assistant_for(
        fake_vad,
        vad_settings,
        matcher,
        stt,
        FakeWake({3}),
        speaker=OneAfterTheOther(),
        conversation_s=3.0,
    )
    deaf: list[bool] = []

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(VOICE, 10):
            yield f
        async for f in until(assistant, lambda: asked(assistant, speaker)):
            yield f
        for f in several(ECHO, 7) + several(SILENCE, 3):
            yield f
            deaf.append(assistant.own_sound.own_for_answer)  # the same tail: none of its own
        for f in several(VOICE, 5) + several(SILENCE, 60):
            yield f

    await play(assistant, steps())
    assert deaf == [True] * 7 + [False] * 3
    assert stt.heard == ["che ore sono", "ripeti"]  # never the reply's end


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


class GlueStt:
    """Whisper on the answer to "Dì confermo per procedere.": the question's echo (echo
    level, not silence) heard with the user's voice is glued in front of it."""

    def __init__(self) -> None:
        self.heard: list[str] = []
        self.texts = iter(["cancella tutto"])
        self.loudest_not_voice: list[float] = []  # per phrase: what came besides the user

    def transcribe(self, audio: np.ndarray) -> str:
        peaks = [float(np.abs(audio[i : i + FRAME]).max()) for i in range(0, len(audio), FRAME)]
        self.loudest_not_voice.append(max((p for p in peaks if p < ECHO_PEAK), default=0.0))
        echoes = any(0.05 < p < ECHO_PEAK for p in peaks)
        voiced = any(p >= ECHO_PEAK for p in peaks)
        if echoes and voiced:
            text = "Confermo, sì"  # the echo glued in front of the yes
        elif echoes:
            text = "Confermo"
        else:
            text = next(self.texts, "sì")
        self.heard.append(text)
        return text


@pytest.mark.parametrize(
    "answer_tail_ms",
    [
        400,
        pytest.param(
            200,
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="known limit: an echo longer than its tail (Windows effects on) "
                "confirms level 3; guard: Task 4",
            ),
        ),
    ],
)
async def test_an_echo_longer_than_the_answer_tail_never_glues_to_a_quick_yes(
    fake_vad, vad_settings, answer_tail_ms: int
) -> None:
    """Why the answer window has a tail: an echo that outlasts it (480 ms after the hand-over
    here) enters the pre-roll, "Confermo" is glued in front of the user's "sì" and confirms the
    level 3 action. 400 covers it; 200 does not (the known limit above). An output never
    measured gets the monitor's tail, not the headset's 0."""
    stt = GlueStt()
    assistant, speaker, rec = assistant_for(
        fake_vad,
        vad_settings,
        CommandMatcher([LEVEL_3]),
        stt,  # type: ignore[arg-type]
        FakeWake({3}),
        answer_echo_tail_ms=answer_tail_ms,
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
    assert not any("Confermo" in text for text in stt.heard)
    assert rec.closed == []


# --- the answer tail by output (G5 D T2: prova M, 16/11) --------------------------------------

MONITOR = "Odyssey G80SD (NVIDIA High Definition Audio) (Windows WASAPI)"
HEADSET = "Altoparlanti (Wireless Stereo Headset) (Windows WASAPI)"  # the PULSE 3D
# The real names (logs of 21 and 23/11, data/audio_level.json): the microphones as AutoGain gets
# them (microphone_key: the first 31 characters), the headset's output whole.
HEADSET_MIC = "Microfono (2- Wireless Stereo H"
WEBCAM_MIC = "Microfono (Logi C270 HD WebCam)"
HEADSET_OUT = "Altoparlanti (2- Wireless Stereo Headset)"
BEEP = tone(1200, 880.0)  # the "wake" beep as the microphone hears it: no word in it
BEEP_TAIL = tone(300, 880.0)  # its echo, weaker


def shipped_answer_tails() -> dict[str, object]:
    """The answer window's tails as claudio.toml ships them."""
    from claudio.config import load_settings

    c = load_settings().conversation
    return {
        "answer_echo_tail_ms": c.answer_echo_tail_ms,
        "answer_echo_tail_by_output": c.answer_echo_tail_by_output,
    }


async def answer_window(assistant: Assistant, deaf: list[bool]) -> AsyncIterator[np.ndarray]:
    """Eight silent frames of the answer window, noting for each whether it was deaf."""
    for _ in range(8):
        yield SILENCE
        deaf.append(assistant.own_sound.own_for_answer)


def test_the_speaker_names_the_output_the_player_really_plays_on(monkeypatch) -> None:
    """Windows' default output as it moves; while the new default cannot be opened (plugged in
    after start-up) the sound stays on the old one, and so does the name."""
    import sounddevice as sd

    import claudio.audio.player as player_module

    indexes = {"Odyssey G80SD": 1, "Wireless Stereo Headset": 2}
    monkeypatch.setattr(sd, "OutputStream", Stream)
    monkeypatch.setattr(player_module, "stream_settings", lambda index: None)
    monkeypatch.setattr(player_module, "match_endpoint", lambda name, kind: indexes.get(name))
    monkeypatch.setattr(player_module, "pick_output", lambda device, name: indexes[name])
    monkeypatch.setattr(
        player_module, "describe_device", lambda index, kind: {1: MONITOR, 2: HEADSET}[index]
    )
    default = ["Odyssey G80SD"]
    player = player_module.AudioPlayer(16000, windows_default=lambda: default[0])
    speaker = StreamingSpeaker(object(), player)
    assert speaker.output_name == ""  # nothing opened yet: an unknown output
    played = []
    for name in ("Odyssey G80SD", "Wireless Stereo Headset", "Cuffie Bluetooth"):
        default[0] = name
        player.write(np.zeros(160, np.int16))
        played.append(speaker.output_name)
    assert played == [MONITOR, HEADSET, HEADSET]


@pytest.mark.parametrize("broken", ["raises", "None"])
async def test_an_output_whose_name_cannot_be_read_never_leaves_claudio_deaf(
    fake_vad, vad_settings, broken: str
) -> None:
    """The sound still ends, with the tail of an output never measured."""

    class Nameless(FakeSpeaker):
        @property
        def output_name(self) -> str:
            if broken == "None":
                return None  # type: ignore[return-value]
            raise RuntimeError("device gone")

        @output_name.setter
        def output_name(self, value: str) -> None: ...

    wake = FakeWake(set())
    assistant = Assistant(
        wake,
        Endpointer(fake_vad, vad_settings),
        EchoStt([], ""),
        FakeResponder(),
        Nameless(),
        clock=AudioClock(),
        echo_tail_ms=400,
        answer_echo_tail_ms=200,
        answer_echo_tail_by_output={"Wireless Stereo Headset": 0},
    )
    await assistant.announce("Sono pronto.")
    for _ in range(6):
        await assistant.handle_frame(SILENCE)
    assert wake.calls == 1  # 400 ms of tail, then it listens again
    assert assistant.own_sound.answer_ms == 200


def window_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("Finestra della risposta")
    ]


@pytest.mark.parametrize(
    ("output", "tail_ms", "deaf"),
    [
        (MONITOR, 200, 5),  # the 160 ms still queued, then 200
        (HEADSET, 0, 2),  # no echo reaches the headset's microphone
        (HEADSET.lower(), 0, 2),  # however Windows writes the name
        ("Cuffie (JBL Tune 760NC) (Windows WASAPI)", 200, 5),  # never measured: as the monitor
        ("Altoparlanti (Wireless Stereo H (MME)", 200, 5),  # MME cuts it at 31: the safe side
    ],
)
async def test_the_answer_tail_is_the_one_of_the_output_the_question_played_on(
    fake_vad, vad_settings, matcher, caplog, output: str, tail_ms: int, deaf: int
) -> None:
    caplog.set_level(logging.INFO, logger="claudio")
    stt = EchoStt(["chiudi la finestra"], echo="Confermi?")
    assistant, speaker, _ = assistant_for(
        fake_vad, vad_settings, matcher, stt, FakeWake({3}), **shipped_answer_tails()
    )
    speaker.output_name = output
    heard: list[bool] = []

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(VOICE, 10):
            yield f
        async for f in until(assistant, lambda: asked(assistant, speaker)):
            yield f
        async for f in answer_window(assistant, heard):
            yield f

    await play(assistant, steps())
    assert heard == [True] * deaf + [False] * (8 - deaf)
    assert window_lines(caplog) == [f"Finestra della risposta: uscita {output}, coda {tail_ms} ms"]


async def test_the_answer_tail_follows_a_change_of_output_between_two_questions(
    fake_vad, vad_settings, matcher, caplog
) -> None:
    """Windows moves the output to the headset while CLAUDIO waits for the answer: the
    question asked again plays there, and its window has the headset's tail."""
    caplog.set_level(logging.INFO, logger="claudio")
    assistant, speaker, rec = assistant_for(
        fake_vad,
        vad_settings,
        matcher,
        FakeStt(["chiudi la finestra", "sì"]),
        FakeWake({3}),
        **shipped_answer_tails(),
    )
    assistant.intake.noise = NoiseSettings()
    speaker.output_name = MONITOR
    first: list[bool] = []
    second: list[bool] = []

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(tone(30000, 220.0), 10):
            yield f
        async for f in until(assistant, lambda: asked(assistant, speaker)):
            yield f
        async for f in answer_window(assistant, first):
            yield f
        speaker.output_name = HEADSET
        for f in several(tone(4000, 220.0), 5):  # the TV's "sì": asked again
            yield f
        async for f in until(
            assistant, lambda: len(speaker.spoken) >= 2 and asked(assistant, speaker)
        ):
            yield f
        async for f in answer_window(assistant, second):
            yield f

    await play(assistant, steps())
    assert first == [True] * 5 + [False] * 3
    assert second == [True] * 2 + [False] * 6
    assert rec.closed == []
    assert window_lines(caplog) == [
        f"Finestra della risposta: uscita {MONITOR}, coda 200 ms",
        f"Finestra della risposta: uscita {HEADSET}, coda 0 ms",
    ]


async def test_only_the_beep_s_echo_reaches_the_answer_window_on_the_monitor(
    fake_vad, vad_settings
) -> None:
    """Prova M (16/11), monitor, level 3, the slowest sound measured (226 ms after queued_s):
    the question's last word ends 324 ms before the window listens (230 ms of silence closing
    the cached phrase + 120 ms "wake" beep + 200 - 226) and its echo, 100 ms at most, 224 ms
    before. With the shipped tail the word, its echo and the beep fall in the deaf part: only
    the beep's weaker echo reaches the window, and a quick "sì" to the level 3 question (then
    ending with "confermo") is never heard as "Confermo, sì". The 230 ms are M's measure of that
    old phrase ("Per procedere dì: confermo."); the new one ("Dì confermo per procedere.") was
    never measured."""
    stt = GlueStt()
    assistant, speaker, rec = assistant_for(
        fake_vad,
        vad_settings,
        CommandMatcher([LEVEL_3]),
        stt,  # type: ignore[arg-type]
        FakeWake({3}),
        **shipped_answer_tails(),
    )
    assistant.intake.noise = NoiseSettings()
    speaker.output_name = MONITOR
    # 80 ms frames from the beep's hand-over, and whether the window must still be deaf (it
    # listens from 360 ms: 160 still queued + 200): the word's end and its echo (to 136 ms), a
    # pause, the beep as the microphone hears it (266-386 ms), then its echo (to 486 ms).
    room = [ECHO, ECHO, SILENCE, BEEP, BEEP, BEEP_TAIL, BEEP_TAIL]
    must_be_deaf = [True] * 5 + [False] * 2
    deaf: list[bool] = []

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(VOICE, 10):
            yield f
        async for f in until(assistant, lambda: asked(assistant, speaker)):
            yield f
        for f in room:
            yield f
            deaf.append(assistant.own_sound.own_for_answer)
        for f in several(VOICE, 5) + several(SILENCE, 30):
            yield f

    await play(assistant, steps())
    assert deaf == must_be_deaf
    assert stt.heard == ["cancella tutto", "sì"]  # the yes heard whole, nothing glued to it
    beep_echo = float(np.abs(BEEP_TAIL).max()) / 32768
    assert stt.loudest_not_voice[-1] <= beep_echo + 1e-6  # nothing louder came with the yes
    assert rec.closed == []  # a level 3 action wants "confermo"


# --- the reply's echo, measured while it plays (G5 D2, T5) ------------------------------


def at_dbfs(dbfs: float, n: int = 1) -> list[np.ndarray]:
    """`n` frames of a sine at `dbfs` RMS (whole periods in a 32 ms window: an exact level).
    Under -23 dBFS FakeVad hears no voice in it."""
    t = np.arange(FRAME) / 16000
    wave = np.sqrt(2) * 10 ** (dbfs / 20) * 32768 * np.sin(2 * np.pi * 1000.0 * t)
    return [np.round(wave).astype(np.int16)] * n


def barge_listener() -> BargeIn:
    """The listener over the reply as __main__.build_barge_in makes it with the shipped
    [conversation]: START after 256 ms of voice, 250 ms of pre-roll before it, the microphone and
    output pairs whose echo prova M measured. Whisper writes nothing."""
    needed_ms = ConversationSettings().barge_in_min_speech_ms
    settings = VadSettings(
        threshold=0.6,
        min_speech_ms=needed_ms,
        end_silence_ms=300,
        long_end_silence_ms=0,
        pre_roll_ms=needed_ms + 250,
        max_utterance_s=1.45,
    )
    measured = tuple(ConversationSettings().answer_over_echo_pairs)
    return BargeIn(
        Endpointer(FakeVad(), settings), lambda audio: "", answer_over_echo_pairs=measured
    )


def speaking(
    fake_vad,
    vad_settings,
    matcher: CommandMatcher,
    microphone: str | None = HEADSET_MIC,
    **kwargs,
) -> Assistant:
    """CLAUDIO with a reply that has just started to sound, the listener over it on, heard by
    `microphone` (None: no automatic gain)."""
    assistant, _, _ = assistant_for(
        fake_vad,
        vad_settings,
        matcher,
        EchoStt([], echo=""),
        FakeWake(set()),
        barge_in=barge_listener(),
        level=named_gain(microphone, kwargs.get("input_gain_db", 0.0)),
        **kwargs,
    )
    assistant._reset_barge_listener()  # as _on_first_audio does
    assistant._set_state(State.SPEAKING)
    return assistant


async def hear(assistant: Assistant, frames: list[np.ndarray]) -> None:
    for frame in frames:
        await assistant.handle_frame(frame)


def floor(assistant: Assistant) -> float | None:
    assert assistant.reply_echo is not None
    return assistant.reply_echo.floor()


class HeldSpeaker(FakeSpeaker):
    """A reply plays until the test has fed what the microphone heard meanwhile (`go`)."""

    def __init__(self) -> None:
        super().__init__()
        self.go = asyncio.Event()

    async def _during_sentence(self) -> None:
        await self.go.wait()


async def test_the_questions_echo_on_the_monitor_sets_the_floor(fake_vad, vad_settings) -> None:
    """The question plays on the monitor, its echo at -44 dBFS with +6 dB of gain: -50 before
    it. At the handover the floor is the echo + answer_over_echo_db (10), over
    barge_in_min_dbfs (-42); the request said before the question sounded is not its echo."""
    speaker = HeldSpeaker()
    assistant, _, rec = assistant_for(
        fake_vad,
        vad_settings,
        CommandMatcher([LEVEL_3]),
        EchoStt(["cancella tutto"], echo=""),
        FakeWake({3}),
        speaker=speaker,
        barge_in=barge_listener(),
        input_gain_db=6.0,
    )
    floors: list[float | None] = []

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(VOICE, 10):
            yield f
        async for f in until(assistant, lambda: assistant.state is State.SPEAKING):
            yield f
        for f in at_dbfs(-44.0, 10):
            yield f
        speaker.go.set()
        async for f in until(assistant, lambda: asked(assistant, speaker)):
            yield f
        floors.append(floor(assistant))
        for f in several(SILENCE, 30):
            yield f

    await play(assistant, steps())
    assert floors == [pytest.approx(-40.0, abs=0.1)]
    assert rec.closed == []


async def test_the_start_of_users_voice_never_raises_the_echo(
    fake_vad, vad_settings, matcher
) -> None:
    """Caso 13: the echo at -50 dBFS, the user's soft first sound at -40 (no voice yet for the
    VAD), then his voice. Its barge-in START comes after 300 ms of voice and the 550 ms before it
    are its pre-roll, not the echo, nor is the phrase while it goes on. Once Whisper heard it
    (nothing written) it is left alone: I2 counts its loudest 32 ms then."""
    assistant = speaking(fake_vad, vad_settings, matcher)
    assert assistant.barge_in is not None

    await hear(assistant, [*at_dbfs(-50.0, 10), *at_dbfs(-40.0), *several(VOICE, 6)])
    started, during = assistant.barge_in.endpointer.started, floor(assistant)
    await hear(assistant, several(SILENCE, 10))  # the phrase ends and Whisper hears it
    await assistant.wait_idle()

    assert started
    assert during == pytest.approx(-40.0, abs=0.1)  # -50 + 10, never -40 + 10
    assert floor(assistant) == pytest.approx(0.7, abs=0.1)  # the voice, -9.3, + 10


async def test_a_reply_too_short_to_measure_has_no_floor(fake_vad, vad_settings, matcher) -> None:
    """Ruling 6: 320 ms played, under REPLY_ECHO_MIN_MS (400): no floor. At 400 ms there is one,
    and the frames under a voice begun without its START (240 ms: START wants 300) count for how
    long the reply played; their levels, with the voice's 550 ms of pre-roll, are not the echo
    (Ruling 3): none is left, the floor is barge_in_min_dbfs."""
    assistant = speaking(fake_vad, vad_settings, matcher)

    await hear(assistant, [*at_dbfs(-50.0, 2), *several(VOICE, 2)])
    short = floor(assistant)
    await hear(assistant, several(VOICE, 1))

    assert short is None
    assert floor(assistant) == -42.0


async def test_the_reply_under_a_phrase_with_its_start_counts_for_how_long_it_played(
    fake_vad, vad_settings, matcher
) -> None:
    """Ruling 6 under a phrase (E9): the user talks as the reply starts, his START after 300 ms.
    The 640 ms the reply played all count, the 400 ms under the phrase too: there is a floor,
    barge_in_min_dbfs (the phrase and its pre-roll are not the echo)."""
    assistant = speaking(fake_vad, vad_settings, matcher)
    assert assistant.barge_in is not None

    await hear(assistant, several(VOICE, 8))

    assert assistant.barge_in.endpointer.started
    assert floor(assistant) == -42.0


async def test_the_kept_frames_stop_once_the_window_is_over(
    fake_vad, vad_settings, matcher
) -> None:
    """K8: the answer window hears its kept frames before its first frame; once its phrase or
    the window is over among them (here at once: the window times out), the rest is heard by
    no window."""
    assistant, _, _ = assistant_for(
        fake_vad, vad_settings, matcher, EchoStt([], echo=""), FakeWake(set())
    )
    assistant._listen_for_answer()
    assistant.endpointer.reset(timeout_s=0.0)  # over at its first window
    assistant._deaf_voice_kept = lambda inter: several(SILENCE, 3)  # type: ignore[method-assign]
    heard: list[np.ndarray] = []
    hear_one = assistant._hear

    def counted(frame: np.ndarray) -> None:
        heard.append(frame)
        hear_one(frame)

    assistant._hear = counted  # type: ignore[method-assign]
    assistant._on_listen(SILENCE)
    await assistant.wait_idle()

    assert assistant.state is State.IDLE
    assert len(heard) == 1


async def test_the_levels_still_waiting_at_the_handover_are_the_echo(
    fake_vad, vad_settings, matcher
) -> None:
    """Ruling 3: with no voice begun when the question is handed over, the last frames' levels
    (still within the pre-roll a START would drop) count too."""
    assistant = speaking(fake_vad, vad_settings, matcher)

    await hear(assistant, [*at_dbfs(-50.0, 10), *at_dbfs(-30.0)])  # -30: no voice for FakeVad

    assert floor(assistant) == pytest.approx(-20.0, abs=0.1)


async def test_a_phrase_judged_the_replys_echo_raises_the_floor(
    fake_vad, vad_settings, matcher
) -> None:
    """Whisper writes the reply's own words for a phrase heard over it: its level, before the
    gain, is the echo too. So is a phrase left alone for any other reason (I2: «boh», words
    not for CLAUDIO). A «basta», taken, leaves the floor alone."""
    assistant = speaking(fake_vad, vad_settings, matcher, input_gain_db=6.0)
    assistant._reply_parts = ["Chiudo il Blocco note. Confermi?"]
    phrase = np.zeros(16000, dtype=np.float32)

    await hear(assistant, at_dbfs(-54.0, 6))  # the echo, -60 before the gain
    measured = floor(assistant)
    assistant._judge_barge_in("boh", phrase, -30.0)  # -36 before the gain
    other = floor(assistant)
    assistant._judge_barge_in("Confermi?", phrase, -18.0)  # -24 before the gain
    echo = floor(assistant)
    assistant._judge_barge_in("basta", phrase, -6.0)

    assert measured == -42.0
    assert other == pytest.approx(-26.0)
    assert echo == pytest.approx(-14.0)
    assert floor(assistant) == pytest.approx(-14.0)


async def test_each_reply_measures_its_own_echo_only_while_it_sounds(
    fake_vad, vad_settings, matcher
) -> None:
    """Nothing is measured while Whisper and Claude work, before the reply sounds; each reply
    starts the measure over when its first sound plays: a loud reply before the question does
    not raise the question's floor."""
    assistant = speaking(fake_vad, vad_settings, matcher)
    assistant._listen_while_thinking()
    assistant._set_state(State.RESPONDING)

    await hear(assistant, at_dbfs(-26.0, 10))  # the room while Claude thinks
    thinking = floor(assistant)
    assistant._set_state(State.SPEAKING)
    await hear(assistant, at_dbfs(-26.0, 10))  # a loud reply's echo
    loud = floor(assistant)

    async def question() -> AsyncIterator[str]:
        yield "Confermi?"

    await assistant._speak_reply(question(), Interaction(clock=assistant.clock), lambda: None)
    started = floor(assistant)
    await hear(assistant, at_dbfs(-50.0, 5))

    assert (thinking, started) == (None, None)
    assert loud == pytest.approx(-16.0, abs=0.1)
    assert floor(assistant) == pytest.approx(-40.0, abs=0.1)


# --- the answer window keeps the voice over the echo (G5 D2, T6) ----------------------------

GAIN_DB = 20.0  # FakeVad hears a voice only over about -23 dBFS: the levels below are before it
ECHO_DBFS = -50.0  # the question's echo, before the gain: the floor is -40 (+10, over -42)
VOICE_DBFS = -30.0  # the user, before the gain (prova S: -22 to -46)
PROFILE_21_20_01 = [-89.0, -34.0, -33.0, -46.0, -30.0, -33.0]  # «Confermo.», all of it deaf


def raw(dbfs: float, n: int = 1) -> list[np.ndarray]:
    """`n` frames at `dbfs` before the gain, as the boosted microphone gives them."""
    return at_dbfs(dbfs + GAIN_DB, n)


def levels_of(audio: np.ndarray) -> list[float]:
    """Each 80 ms frame's loudest 32 ms before the gain (float audio, as Whisper gets it)."""
    frames = np.round(audio * 32768).astype(np.int16)
    return [loudest_dbfs(frames[i : i + FRAME]) - GAIN_DB for i in range(0, len(frames), FRAME)]


def voiced(audio: np.ndarray) -> list[int]:
    """The levels of the frames that are not silence, rounded."""
    return [round(level) for level in levels_of(audio) if level > -100]


def voice_by_level(audio: np.ndarray) -> int:
    """Silero's stand-in: 80 ms of voice for each frame at or over -46 dBFS before the gain
    (the softest voice of prova S), none for the echo."""
    return 80 * sum(level >= -46.0 for level in levels_of(audio))


class HeardStt(EchoStt):
    """EchoStt that also keeps each phrase's audio."""

    def __init__(self, texts: list[str]) -> None:
        super().__init__(texts, echo="Confermi?")
        self.audio: list[np.ndarray] = []

    def transcribe(self, audio: np.ndarray) -> str:
        self.audio.append(audio)
        return super().transcribe(audio)


def answering(
    fake_vad,
    vad_settings,
    matcher,
    stt: EchoStt,
    deaf_frames: int,
    output: str = MONITOR,
    microphone: str | None = HEADSET_MIC,
    **kwargs,
) -> tuple[Assistant, HeldSpeaker, Recorder]:
    """the user asks "chiudi la finestra" into `microphone` (None: no automatic gain) boosted by
    GAIN_DB; the question comes out of `output` (the monitor: with the headset's microphone,
    a pair prova M measured), the listener over the reply measures its echo, and the answer
    window is deaf for `deaf_frames` frames (160 ms still queued + its tail, at most 7)."""
    speaker = HeldSpeaker()
    speaker.output_name = output
    kwargs.setdefault("barge_in", barge_listener())
    assistant, _, rec = assistant_for(
        fake_vad,
        vad_settings,
        matcher,
        stt,
        FakeWake({3}),
        speaker=speaker,
        level=named_gain(microphone, GAIN_DB),
        input_gain_db=GAIN_DB,
        voice_meter=voice_by_level,
        answer_echo_tail_ms=80 * deaf_frames - 160,
        **kwargs,
    )
    assistant.intake.noise = NoiseSettings()
    return assistant, speaker, rec


async def the_question_then(
    assistant: Assistant,
    speaker: HeldSpeaker,
    deaf: list[np.ndarray],
    heard: list[np.ndarray],
    seen: list[bool],
    played: int = 10,
    at_deaf: Mapping[int, Callable[[], object]] | None = None,
    question: list[np.ndarray] | None = None,
) -> AsyncIterator[np.ndarray]:
    """The request; the question plays for `played` frames with its echo at ECHO_DBFS (or
    while the microphone hears `question`); then the answer window: `deaf`, then `heard`.
    `seen`: whether each deaf frame and the first one heard were deaf. `at_deaf`: what to do
    before the deaf frame of that index."""
    for f in several(SILENCE, 3) + several(VOICE, 10):
        yield f
    async for f in until(assistant, lambda: assistant.state is State.SPEAKING):
        yield f
    for f in raw(ECHO_DBFS, played) if question is None else question:
        yield f
    speaker.go.set()
    async for f in until(assistant, lambda: asked(assistant, speaker)):
        yield f
    for i, f in enumerate([*deaf, *heard]):
        if at_deaf and i in at_deaf:
            at_deaf[i]()
        yield f
        if i <= len(deaf):
            seen.append(assistant.own_sound.own_for_answer)


async def test_the_echo_in_the_deaf_start_stays_out_and_the_voice_is_kept(
    fake_vad, vad_settings, matcher
) -> None:
    """Caso 6: the deaf start holds the question's echo at the level measured while it played,
    then the user's "sì" begins. Only the voice goes to Whisper, with the rest heard after it; the
    echo before it is not voice lost, and the yes runs (before T6: its head lost, deaf_answer)."""
    stt = HeardStt(["chiudi la finestra", "sì"])
    deaf = [*raw(ECHO_DBFS, 3), *raw(VOICE_DBFS, 4)]
    assistant, speaker, rec = answering(fake_vad, vad_settings, matcher, stt, len(deaf))
    seen: list[bool] = []

    heard = [*raw(VOICE_DBFS, 2), *several(SILENCE, 30)]
    await play(assistant, the_question_then(assistant, speaker, deaf, heard, seen))

    assert seen == [True] * len(deaf) + [False]
    assert rec.closed == [7]
    assert stt.heard == ["chiudi la finestra", "sì"]
    assert voiced(stt.audio[1]) == [-30] * 6  # the 4 kept and the 2 heard, no echo
    answer = assistant.history[1]
    assert (answer["deaf_kept_ms"], answer["deaf_floor_dbfs"]) == (320, -40.0)


async def test_the_hole_inside_the_word_of_21_20_01_keeps_it_whole(
    fake_vad, vad_settings, matcher, caplog
) -> None:
    """Caso 7: the «Confermo.» of 16/11 21:20:01 was all in the deaf start, with 80 ms at -46
    inside the word. The bridge keeps all of it, not only its last 160 ms."""
    stt = HeardStt(["chiudi la finestra", "Confermo."])
    deaf = [frame for level in PROFILE_21_20_01 for frame in raw(level)]
    assistant, speaker, rec = answering(fake_vad, vad_settings, matcher, stt, len(deaf))
    seen: list[bool] = []

    with caplog.at_level(logging.INFO, logger="claudio.app"):
        steps = the_question_then(assistant, speaker, deaf, several(SILENCE, 30), seen)
        await play(assistant, steps)

    assert seen == [True] * len(deaf) + [False]
    assert voiced(stt.audio[1]) == [-34, -33, -46, -30, -33]
    assert rec.closed == [7]
    assert assistant.history[1]["deaf_kept_ms"] == 400
    assert "Tengo la frase cominciata mentre non ascoltavo (400 ms, sopra -40 dBFS)" in caplog.text


async def test_a_yes_ended_while_deaf_runs(fake_vad, vad_settings, matcher, tmp_path) -> None:
    """The whole «sì» fell in the deaf start, the echo of the beep after it: heard from its
    kept frames, it runs. The .deaf.wav stays all the deaf audio; its note says what was
    kept and over which floor."""
    stt = HeardStt(["chiudi la finestra", "sì"])
    deaf = [*raw(ECHO_DBFS), *raw(VOICE_DBFS, 3), *raw(ECHO_DBFS, 3)]
    sink = UtteranceRecorder(tmp_path)
    assistant, speaker, rec = answering(
        fake_vad, vad_settings, matcher, stt, len(deaf), audio_sink=sink
    )
    seen: list[bool] = []

    await play(assistant, the_question_then(assistant, speaker, deaf, several(SILENCE, 30), seen))

    assert seen == [True] * len(deaf) + [False]
    assert stt.heard == ["chiudi la finestra", "sì"]
    assert voiced(stt.audio[1]) == [-30] * 3
    assert rec.closed == [7]
    answer = assistant.history[1]
    assert (answer["deaf_kept_ms"], answer["deaf_floor_dbfs"]) == (240, -40.0)
    note = note_of(tmp_path, answer["audio_file"])
    assert (note["deaf_kept_ms"], note["deaf_floor_dbfs"]) == (240, -40.0)
    deaf_wav, _ = sf.read(tmp_path / answer["audio_file"].replace(".wav", ".deaf.wav"))
    assert voiced(deaf_wav.astype(np.float32))[-7:] == [-50, -30, -30, -30, -50, -50, -50]


async def test_a_non_under_the_floor_is_lost_and_never_a_yes(
    fake_vad, vad_settings, matcher
) -> None:
    """Caso 8: «non confermo» with the «non» under the floor (-45, over the echo): only
    «confermo» is kept, the «non» stays lost voice and the answer is deaf_answer, asked again."""
    stt = HeardStt(["chiudi la finestra", "Confermo."])
    deaf = [*raw(ECHO_DBFS), *raw(-45.0, 2), *raw(VOICE_DBFS, 4)]
    assistant, speaker, rec = answering(fake_vad, vad_settings, matcher, stt, len(deaf))
    seen: list[bool] = []

    heard = [*raw(VOICE_DBFS), *several(SILENCE, 30)]
    await play(assistant, the_question_then(assistant, speaker, deaf, heard, seen))

    assert seen == [True] * len(deaf) + [False]
    assert voiced(stt.audio[1]) == [-30] * 5
    assert rec.closed == []
    answer = assistant.history[1]
    assert (answer["intake"], answer["deaf_kept_ms"]) == ("deaf_answer", 320)
    assert speaker.spoken[1] == ASK_AGAIN.format(what="Chiudi la finestra")


async def test_a_no_after_a_lost_voice_refuses_at_once(fake_vad, vad_settings, matcher) -> None:
    """21/12 13:43:35, on the webcam: the first "no" was lost in the deaf start, and the one said
    again, clear, was asked for once more."""
    stt = HeardStt(["chiudi la finestra", "No."])
    deaf = [*raw(ECHO_DBFS), *raw(-45.0, 4)]
    assistant, speaker, rec = answering(fake_vad, vad_settings, matcher, stt, len(deaf))

    heard = [*several(SILENCE, 10), *raw(VOICE_DBFS, 4), *several(SILENCE, 30)]
    await play(assistant, the_question_then(assistant, speaker, deaf, heard, []))

    assert rec.closed == []
    answer = assistant.history[1]
    assert answer["deaf_speech_ms"] >= 100  # voice was lost
    assert (answer["route"], answer.get("asked_again")) == ("refused", None)
    assert ASK_AGAIN.format(what="Chiudi la finestra") not in speaker.spoken


@pytest.mark.parametrize(
    ("after", "closed", "intake"),
    [
        pytest.param(raw(-45.0, 3), [], "deaf_answer", id="a no under the floor after it"),
        pytest.param(raw(ECHO_DBFS, 3), [7], None, id="only the echo after it"),
    ],
)
async def test_a_voice_after_the_kept_yes_is_lost_and_never_a_yes(
    fake_vad, vad_settings, matcher, after: list[np.ndarray], closed: list[int], intake: str | None
) -> None:
    """I3 (G5 D2 final review, «il no conta»): a «sì» over the floor then a «no» at -45, under it,
    both in the deaf start: only the «sì» is kept, the «no» after it is voice lost too and the
    answer is deaf_answer, asked again. With only the echo after the «sì» it runs."""
    stt = HeardStt(["chiudi la finestra", "sì"])
    deaf = [*raw(ECHO_DBFS), *raw(VOICE_DBFS, 3), *after]
    assistant, speaker, rec = answering(fake_vad, vad_settings, matcher, stt, len(deaf))
    seen: list[bool] = []

    await play(assistant, the_question_then(assistant, speaker, deaf, several(SILENCE, 30), seen))

    assert seen == [True] * len(deaf) + [False]
    assert voiced(stt.audio[1]) == [-30] * 3
    assert rec.closed == closed
    answer = assistant.history[1]
    assert (answer.get("intake"), answer["deaf_kept_ms"]) == (intake, 240)


@pytest.mark.parametrize(
    ("options", "played"),
    [
        pytest.param({"barge_in": None}, 10, id="no listener over the reply"),
        pytest.param({}, 0, id="a question too short to measure"),
    ],
)
async def test_without_the_echo_measured_nothing_deaf_is_kept(
    fake_vad, vad_settings, matcher, options, played: int
) -> None:
    """Caso 6: no floor (no barge-in, or the question played under REPLY_ECHO_MIN_MS): the
    deaf start keeps nothing, as before T6: a «sì» ended in it is lost."""
    stt = HeardStt(["chiudi la finestra", "sì"])
    deaf = [*raw(ECHO_DBFS), *raw(VOICE_DBFS, 3), *raw(ECHO_DBFS, 3)]
    assistant, speaker, rec = answering(fake_vad, vad_settings, matcher, stt, len(deaf), **options)
    seen: list[bool] = []
    floors: list[float | None] = []

    def at_window() -> None:
        floors.append(None if assistant.reply_echo is None else assistant.reply_echo.floor())

    steps = the_question_then(
        assistant, speaker, deaf, several(SILENCE, 50), seen, played, {0: at_window}
    )
    await play(assistant, steps)

    assert floors == [None]
    assert seen == [True] * len(deaf) + [False]
    assert stt.heard == ["chiudi la finestra"]
    assert rec.closed == []
    assert "deaf_kept_ms" not in assistant.history[1]


@pytest.mark.parametrize(
    ("microphone", "output", "kept"),
    [
        (HEADSET_MIC, MONITOR, True),
        (HEADSET_MIC, HEADSET_OUT, True),
        ("MICROFONO (2- WIRELESS STEREO H", "odyssey g80sd (nvidia)", True),
        ("Microfono (Wireless Stereo Head", MONITOR, True),  # the dongle in its other port
        (WEBCAM_MIC, MONITOR, False),  # the user's usual pair without the headset: never measured
        (WEBCAM_MIC, HEADSET_OUT, False),
        (HEADSET_MIC, "Altoparlanti (Bluetooth)", False),
        (HEADSET_MIC, "", False),  # the output's name could not be read
        (None, MONITOR, False),  # no automatic gain: the microphone has no name
        ("", MONITOR, False),
    ],
)
async def test_the_deaf_voice_is_kept_only_on_a_pair_with_a_measured_echo(
    fake_vad, vad_settings, matcher, microphone: str | None, output: str, kept: bool
) -> None:
    """Ruling 17 and D4 (23/11): on a microphone and output pair whose echo prova M never
    measured the floor proves nothing (its echo may be louder): the deaf start keeps nothing,
    as before G5 D2, though the echo was measured while the question played. The microphone is
    the one AutoGain follows, the output the one the question came out of, both read by part
    of their name in any case."""
    stt = HeardStt(["chiudi la finestra", "sì"])
    deaf = [*raw(ECHO_DBFS), *raw(VOICE_DBFS, 3), *raw(ECHO_DBFS, 3)]
    assistant, speaker, rec = answering(
        fake_vad, vad_settings, matcher, stt, len(deaf), output, microphone
    )
    seen: list[bool] = []

    await play(assistant, the_question_then(assistant, speaker, deaf, several(SILENCE, 50), seen))

    assert seen == [True] * len(deaf) + [False]
    assert rec.closed == ([7] if kept else [])
    assert ("deaf_kept_ms" in assistant.history[1]) is kept


@pytest.mark.parametrize(
    ("at_question", "at_window", "kept"),
    [
        pytest.param(1, 1, True, id="cancelled all along"),
        pytest.param(None, None, False, id="never cancelled"),
        pytest.param(1, 2, False, id="AEC3 started again after the question"),
        pytest.param(1, None, False, id="lost after the question"),
        pytest.param(None, 1, False, id="back only after the question"),
    ],
)
async def test_the_webcam_keeps_an_early_answer_only_while_its_echo_is_cancelled(
    fake_vad, vad_settings, matcher, at_question: int | None, at_window: int | None, kept: bool
) -> None:
    """21/12 10:57:34: the user's "sì" fell in the deaf start and the one said again was dropped.
    With AEC3 at work the webcam's echo is as low as the headset's; without it (off, or the
    loopback lost) the pair is as before. An AEC3 begun after the question lets the echo pass
    until it adapts, over a floor measured with the echo taken out: not a measured pair."""
    stt = HeardStt(["chiudi la finestra", "sì"])
    deaf = [*raw(ECHO_DBFS), *raw(VOICE_DBFS, 3), *raw(ECHO_DBFS, 3)]
    assistant, speaker, rec = answering(
        fake_vad, vad_settings, matcher, stt, len(deaf), MONITOR, WEBCAM_MIC
    )
    assert assistant.barge_in is not None
    run = {"now": at_question}
    assistant.barge_in.cancelled_pairs = (("C270", "Odyssey G80SD"),)
    assistant.barge_in.cancel_run = lambda: run["now"]

    steps = the_question_then(
        assistant,
        speaker,
        deaf,
        several(SILENCE, 50),
        [],
        at_deaf={0: lambda: run.update(now=at_window)},
    )
    await play(assistant, steps)

    assert rec.closed == ([7] if kept else [])
    assert ("deaf_kept_ms" in assistant.history[1]) is kept


TAIL_DBFS = -36.0  # [echo] tail_level_by_pair, as shipped


def webcam_cancelled(assistant: Assistant) -> None:
    """The webcam with the monitor, as shipped, with AEC3 at work since the reply began."""
    pair = ("C270", "Odyssey G80SD")
    assert assistant.barge_in is not None
    assistant.barge_in.cancelled_pairs = (pair,)
    assistant.barge_in.cancelled_echo_level_by_pair = ((*pair, -30.0),)
    assistant.barge_in.cancelled_tail_level_by_pair = ((*pair, TAIL_DBFS),)
    assistant.barge_in.cancel_run = lambda: 1


@pytest.mark.parametrize(
    ("deaf", "kept_ms", "closed", "intake"),
    [
        pytest.param([-50, -50, -49, -48, -32, -33], 160, [7], None, id="21:53:52, Conferma."),
        pytest.param([-50, -48, -49, -50, -38, -26], 80, [7], None, id="21:53:56, Sì."),
        pytest.param([-50, -44, -44, -30, -32, -25], 240, [], "deaf_answer", id="a quiet no"),
    ],
)
async def test_a_loud_voice_over_the_question_does_not_deafen_him_to_its_answer(
    fake_vad, vad_settings, matcher, deaf: list[float], kept_ms: int, closed, intake
) -> None:
    """22/12 21:53: the user's own voice over the question (-13 dBFS) was measured as its echo, the
    floor went to -2.7 and five answers begun at once were thrown away. Once the question is over
    AEC3 leaves -42 at most: his voice (-21 to -33) is told from that."""
    stt = HeardStt(["chiudi la finestra", "sì"])
    frames = [f for level in deaf for f in raw(level)]
    assistant, speaker, rec = answering(
        fake_vad, vad_settings, matcher, stt, len(frames), MONITOR, WEBCAM_MIC
    )
    assert assistant.reply_echo is not None
    webcam_cancelled(assistant)
    his_voice = assistant.reply_echo.echo_phrase

    heard = [*raw(VOICE_DBFS, 3), *several(SILENCE, 30)]
    steps = the_question_then(
        assistant, speaker, frames, heard, [], at_deaf={0: lambda: his_voice(-13.0)}
    )
    await play(assistant, steps)

    answer = assistant.history[1]
    assert (answer["deaf_kept_ms"], answer["deaf_floor_dbfs"]) == (kept_ms, TAIL_DBFS)
    assert (rec.closed, answer.get("intake")) == (closed, intake)


async def test_an_echo_quieter_than_the_tail_level_keeps_its_own_floor(
    fake_vad, vad_settings, matcher
) -> None:
    """The level after the reply only lowers the floor: over an echo of -50, -38 is a voice."""
    stt = HeardStt(["chiudi la finestra", "sì"])
    frames = [*raw(ECHO_DBFS, 2), *raw(-38.0, 3)]
    assistant, speaker, _ = answering(
        fake_vad, vad_settings, matcher, stt, len(frames), MONITOR, WEBCAM_MIC
    )
    webcam_cancelled(assistant)

    heard = [*raw(VOICE_DBFS, 3), *several(SILENCE, 30)]
    await play(assistant, the_question_then(assistant, speaker, frames, heard, []))

    answer = assistant.history[1]
    assert (answer["deaf_kept_ms"], answer["deaf_floor_dbfs"]) == (240, -40.0)


@pytest.mark.parametrize(
    ("over", "kept"),
    [
        pytest.param(-34.0, False, id="what AEC3 leaves of the question"),
        pytest.param(-24.0, True, id="the user"),
    ],
)
async def test_what_was_heard_while_the_question_played_must_beat_its_echo(
    fake_vad, vad_settings, matcher, over: float, kept: bool
) -> None:
    """The level after the reply is not for a voice begun over it: there AEC3 leaves up to -30,
    and the question's own «Confermi?», still going at its end, was heard as an answer."""
    stt = EchoStt(["chiudi la finestra", "Conferma."], echo="Conferma.")  # whatever is heard
    deaf = [*raw(over, 2), *several(SILENCE, 5)]
    assistant, speaker, rec = answering(
        fake_vad, vad_settings, matcher, stt, len(deaf), MONITOR, WEBCAM_MIC
    )
    webcam_cancelled(assistant)
    assistant.voice_meter = lambda audio: 80 * sum(v >= -43.0 for v in levels_of(audio))

    question = [*raw(-43.5, 10), *raw(over, 10)]
    steps = the_question_then(assistant, speaker, deaf, several(SILENCE, 40), [], question=question)
    await play(assistant, steps)

    assert rec.closed == ([7] if kept else [])


async def test_in_the_headset_a_loud_voice_over_the_question_does_not_deafen_him(
    fake_vad, vad_settings, matcher
) -> None:
    """Nothing of the reply comes back there: any voice at the microphone is the user's."""
    stt = HeardStt(["chiudi la finestra", "sì"])
    frames = [*raw(-38.0), *raw(-26.0)]  # what was still queued: there is no tail to wait for
    assistant, speaker, rec = answering(
        fake_vad, vad_settings, matcher, stt, len(frames), HEADSET_OUT
    )
    assert assistant.reply_echo is not None
    his_voice = assistant.reply_echo.echo_phrase

    heard = [*raw(VOICE_DBFS, 3), *several(SILENCE, 30)]
    steps = the_question_then(
        assistant, speaker, frames, heard, [], at_deaf={0: lambda: his_voice(-13.0)}
    )
    await play(assistant, steps)

    answer = assistant.history[1]
    assert (answer["deaf_kept_ms"], answer["deaf_floor_dbfs"]) == (160, -42.0)
    assert rec.closed == [7]


@pytest.mark.parametrize(
    ("output", "microphone", "tail"), [(MONITOR, WEBCAM_MIC, 5), (HEADSET_OUT, HEADSET_MIC, 0)]
)
async def test_a_voice_over_the_question_after_a_louder_one_is_still_heard(
    fake_vad, vad_settings, matcher, output, microphone, tail
) -> None:
    """His own loud voice, taken for the echo, is no measure of it for a phrase begun over the
    question either: on the monitor the echo's known level counts, in the headset there is none."""
    stt = EchoStt(["chiudi la finestra", "Conferma."], echo="Conferma.")
    deaf = [*raw(-24.0, 2), *several(SILENCE, tail)]
    assistant, speaker, rec = answering(
        fake_vad, vad_settings, matcher, stt, len(deaf), output, microphone
    )
    webcam_cancelled(assistant)
    assistant.voice_meter = lambda audio: 80 * sum(v >= -43.0 for v in levels_of(audio))
    assert assistant.reply_echo is not None
    his_voice = assistant.reply_echo.echo_phrase

    question = [*raw(-43.5, 10), *raw(-24.0, 10)]
    steps = the_question_then(
        assistant,
        speaker,
        deaf,
        several(SILENCE, 40),
        [],
        question=question,
        at_deaf={0: lambda: his_voice(-2.7)},
    )
    await play(assistant, steps)

    assert rec.closed == [7]


async def test_without_the_cancellation_the_floor_stays_the_echo_measured(
    fake_vad, vad_settings, matcher
) -> None:
    """The level after the reply holds only with the echo taken out, as it was measured."""
    stt = HeardStt(["chiudi la finestra", "sì"])
    frames = [*raw(ECHO_DBFS), *raw(-32.0, 3)]
    assistant, speaker, rec = answering(fake_vad, vad_settings, matcher, stt, len(frames))
    assert assistant.barge_in is not None and assistant.reply_echo is not None
    pair = ("Wireless Stereo", "Odyssey G80SD", TAIL_DBFS)
    assistant.barge_in.cancelled_tail_level_by_pair = (pair,)
    loud = assistant.reply_echo.echo_phrase

    heard = [*several(SILENCE, 10), *raw(VOICE_DBFS, 4), *several(SILENCE, 30)]
    steps = the_question_then(
        assistant, speaker, frames, heard, [], at_deaf={0: lambda: loud(-20.0)}
    )
    await play(assistant, steps)

    assert rec.closed == []
    assert assistant.history[1]["deaf_floor_dbfs"] == -10.0


async def test_on_the_webcam_nothing_said_over_the_question_is_its_answer(
    fake_vad, vad_settings, matcher
) -> None:
    """21/11 01:50:16 (M2): the echo of the second question, begun on the sentence before
    it, was taken as a "no" at a floor of -42. The pair was never measured."""
    assistant = speaking(fake_vad, vad_settings, matcher, microphone=WEBCAM_MIC)
    assistant.speaker.output_name = MONITOR
    await hear(assistant, at_dbfs(ECHO_DBFS, 6))  # 480 ms of the question's echo: floor -40
    await say(assistant.responder, "chiudi la finestra")  # its question waits for the answer
    piece = "Confermi?"  # the question's own sentence
    level = assistant.level
    assert isinstance(level, MovingGain)

    assert assistant._answer_floor(MONITOR) is None
    assert assistant._answers_question("no", VOICE_DBFS, piece) is False
    level.microphone = HEADSET_MIC  # a pair prova M measured: the rule still holds there
    assert assistant._answers_question("no", VOICE_DBFS, piece) is True


async def test_on_the_webcam_a_phrase_going_at_the_questions_end_is_not_voice_lost(
    fake_vad, vad_settings, matcher
) -> None:
    """23/11 11:37:58 (M4): the echo still going when "Confermi?" ended (800 ms) counted as
    voice lost, and the answer said 2.8 s later was a deaf_answer."""
    stt = HeardStt(["chiudi la finestra", "sì"])
    deaf = several(SILENCE, 7)
    assistant, speaker, rec = answering(
        fake_vad, vad_settings, matcher, stt, len(deaf), microphone=WEBCAM_MIC
    )
    # The echo grows into a voice for the listener, under the floor (-40), going at the end.
    question = [*raw(ECHO_DBFS, 10), *raw(-41.0, 10)]
    heard = [*raw(VOICE_DBFS, 5), *several(SILENCE, 30)]

    steps = the_question_then(assistant, speaker, deaf, heard, [], question=question)
    await play(assistant, steps)

    assert rec.closed == [7]
    assert assistant.history[1].get("intake") != "deaf_answer"
    assert assistant._going_lost_ms == 0


async def test_a_microphone_changed_before_the_answer_window_keeps_no_deaf_voice(
    fake_vad, vad_settings, matcher
) -> None:
    """The headset goes mute after the question and the capture moves to the webcam: the
    answer window's pair was never measured."""
    stt = HeardStt(["chiudi la finestra", "sì"])
    deaf = [*raw(ECHO_DBFS), *raw(VOICE_DBFS, 3), *raw(ECHO_DBFS, 3)]
    assistant, speaker, rec = answering(fake_vad, vad_settings, matcher, stt, len(deaf))
    level = assistant.level
    assert isinstance(level, MovingGain)

    def to_the_webcam() -> None:
        level.microphone = WEBCAM_MIC

    steps = the_question_then(
        assistant, speaker, deaf, several(SILENCE, 50), [], at_deaf={0: to_the_webcam}
    )
    await play(assistant, steps)

    assert rec.closed == []
    assert "deaf_kept_ms" not in assistant.history[1]


# --- the session keeps a phrase said in the reply's tail (22/12) ------------------------------


async def said_in_the_tail(
    fake_vad, vad_settings, matcher, text: str, deaf, heard=(), **pair
) -> tuple[Assistant, HeardStt]:
    """A reply, then the session: `deaf` while it is still deaf, `heard` once it listens,
    silence. The webcam's echo is cancelled, as shipped."""
    stt = HeardStt(["apri chrome", text])
    assistant, speaker, _ = answering(
        fake_vad, vad_settings, matcher, stt, len(deaf), conversation_s=3.0, **pair
    )
    assert assistant.barge_in is not None
    assistant.barge_in.cancelled_pairs = (("C270", "Odyssey G80SD"),)
    assistant.barge_in.cancel_run = lambda: 1
    assistant.barge_in.echo_level_by_pair = (("C270", "Odyssey G80SD", -24.0),)
    seen: list[bool] = []
    after = [*heard, *several(SILENCE, 50)]
    await play(assistant, the_question_then(assistant, speaker, deaf, after, seen))
    assert seen == [True] * len(deaf) + [False]
    return assistant, stt


async def test_a_phrase_said_whole_in_the_replys_tail_is_heard(
    fake_vad, vad_settings, matcher
) -> None:
    deaf = [*raw(ECHO_DBFS), *raw(VOICE_DBFS, 3), *raw(ECHO_DBFS, 3)]

    assistant, stt = await said_in_the_tail(fake_vad, vad_settings, matcher, "che ore sono", deaf)

    assert stt.heard == ["apri chrome", "che ore sono"]
    assert voiced(stt.audio[1])[:4] == [-30, -30, -30, -50]  # not the echo before it
    row = assistant.history[1]
    assert (row["wake_word"], row["outcome"]) == (CONVERSATION, "ok")
    assert (row["deaf_kept_ms"], row["deaf_floor_dbfs"]) == (480, -40.0)


async def test_the_claudio_stop_of_15_07_09_is_heard_whole_and_once(
    fake_vad, vad_settings, matcher
) -> None:
    """22/12, webcam and monitor: said from 0.1 to 0.64 s after the reply, -23 dBFS before the
    gain. _join_deaf alone does not take it: there it wants 3 dB over the -24 of an echo that
    was measured before AEC3."""
    assistant, stt = await said_in_the_tail(
        fake_vad,
        vad_settings,
        matcher,
        "Claudio, stop.",
        [*raw(ECHO_DBFS), *raw(-23.0, 6)],
        heard=raw(-23.0),
        output=MONITOR,
        microphone=WEBCAM_MIC,
    )

    assert stt.heard == ["apri chrome", "Claudio, stop."]
    assert voiced(stt.audio[1]) == [-23] * 7
    assert assistant.history[1]["outcome"] == "stopped" and assistant.state is State.IDLE


async def test_a_phrase_with_a_pause_in_the_replys_tail_keeps_its_first_word(
    fake_vad, vad_settings, matcher
) -> None:
    deaf = [*raw(VOICE_DBFS, 2), *raw(ECHO_DBFS, 3), *raw(VOICE_DBFS, 2)]

    _, stt = await said_in_the_tail(fake_vad, vad_settings, matcher, "apri chrome", deaf)

    assert voiced(stt.audio[1]) == [-30, -30, -50, -50, -50, -30, -30]


@pytest.mark.parametrize(
    ("voice", "output"),
    [
        pytest.param(-41.0, MONITOR, id="under 10 dB over the echo"),
        pytest.param(VOICE_DBFS, "Altoparlanti (Bluetooth)", id="an echo never measured"),
    ],
)
async def test_what_may_be_the_echo_in_the_replys_tail_stays_lost(
    fake_vad, vad_settings, matcher, voice: float, output: str
) -> None:
    deaf = [*raw(ECHO_DBFS), *raw(voice, 3), *raw(ECHO_DBFS, 3)]

    _, stt = await said_in_the_tail(
        fake_vad, vad_settings, matcher, "che ore sono", deaf, output=output
    )

    assert stt.heard == ["apri chrome"]


@pytest.mark.parametrize(("before", "runs"), [(ECHO_DBFS, True), (-45.0, False)])
async def test_a_yes_in_the_sessions_deaf_start_needs_all_its_words(
    fake_vad, vad_settings, matcher, before: float, runs: bool
) -> None:
    """After the silence at "Confermi?" the action waits for the name. "Claudio, confermo" said
    over the low beep runs it; with a voice before it too weak to keep ("non"?), it does not."""
    stt = HeardStt(["chiudi la finestra", "Claudio, confermo."])
    assistant, speaker, rec = answering(
        fake_vad, vad_settings, matcher, stt, 7, conversation_s=20.0
    )

    async def steps() -> AsyncIterator[np.ndarray]:
        async for f in the_question_then(assistant, speaker, [], [], []):
            yield f
        silence_over = lambda: len(assistant.history) == 2 and asked(assistant, speaker)  # noqa: E731
        async for f in until(assistant, silence_over):
            yield f
        for f in [*raw(before, 2), *raw(VOICE_DBFS, 5), *several(SILENCE, 30)]:
            yield f

    await play(assistant, steps())

    assert assistant.history[2]["deaf_kept_ms"] == 400
    assert rec.closed == ([7] if runs else [])


# --- a voice over the reply too short for Whisper leaves a line (22/12) -----------------------


def short_voices(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("Voce breve")]


async def test_a_voice_too_short_over_the_reply_leaves_its_length_and_level(
    fake_vad, vad_settings, matcher, caplog
) -> None:
    """22/12: a «stop» said over the reply never reached Whisper, and nothing told it."""
    assistant = speaking(fake_vad, vad_settings, matcher, input_gain_db=GAIN_DB)

    with caplog.at_level(logging.INFO, logger="claudio.app"):
        # 320 ms before it: the voice begins with a window of the VAD
        await hear(assistant, [*raw(ECHO_DBFS, 4), *raw(VOICE_DBFS, 2), *raw(ECHO_DBFS, 8)])
        await hear(assistant, [*raw(-35.0, 1), *raw(ECHO_DBFS, 8)])

    first, second = short_voices(caplog)
    assert (
        "160 ms" in first
        and "-10 dBFS (-30 prima del guadagno)" in first
        and "ne servono 256" in first
    )
    assert "-15 dBFS (-35 prima del guadagno)" in second  # its own level, not the loudest so far


@pytest.mark.parametrize(("voice_ms", "heard"), [(256, True), (224, False)])
async def test_a_voice_as_short_as_a_stop_over_the_reply_reaches_whisper(
    fake_vad, vad_settings, matcher, voice_ms: int, heard: bool
) -> None:
    """the user's card of 22/12: on the tapes of 21/12 a lone «stop» lasts 8 or 9 windows of the
    VAD, and at 300 ms (10) CLAUDIO heard 5 of 11."""
    assistant = speaking(fake_vad, vad_settings, matcher, input_gain_db=GAIN_DB)
    assert assistant.barge_in is not None
    clips: list[int] = []
    assistant.barge_in.transcribe = lambda audio: clips.append(len(audio)) or ""
    voice = np.concatenate(raw(VOICE_DBFS, 4))[: voice_ms * 16]
    audio = np.concatenate([*raw(ECHO_DBFS, 4), voice, *raw(ECHO_DBFS, 10)])

    await hear(assistant, [audio[i : i + FRAME] for i in range(0, len(audio) - FRAME, FRAME)])
    await assistant.wait_idle()

    assert bool(clips) is heard


@pytest.mark.parametrize(
    ("state", "frames"),
    [
        pytest.param(State.SPEAKING, 5, id="long enough for Whisper"),
        pytest.param(State.RESPONDING, 2, id="nothing plays yet"),
    ],
)
async def test_only_a_short_voice_over_the_reply_leaves_that_line(
    fake_vad, vad_settings, matcher, caplog, state: State, frames: int
) -> None:
    assistant = speaking(fake_vad, vad_settings, matcher, input_gain_db=GAIN_DB)
    assistant._listen_while_thinking()
    assistant._set_state(state)

    with caplog.at_level(logging.INFO, logger="claudio.app"):
        await hear(assistant, [*raw(VOICE_DBFS, frames), *raw(ECHO_DBFS, 8)])
        await assistant.wait_idle()

    assert short_voices(caplog) == []


# --- in the headset a voice taken for the echo is not the echo's level (G5 D4, Task 2) -----

PLAYING = "Ecco il Blocco note in primo piano."  # 23/11 11:48:27, headset + headset
OVER_IT = "Chiudi il blocco note."  # the user's request, said over it: taken for the echo


def saying_it(
    fake_vad, vad_settings, matcher, microphone: str | None, output: str, reply: str = PLAYING
) -> Assistant:
    """CLAUDIO saying `reply` out of `output`, heard by `microphone`, with the answer tails as
    claudio.toml ships them: 0 ms on the headset, 200 on any other output."""
    assistant = speaking(
        fake_vad,
        vad_settings,
        matcher,
        microphone=microphone,
        answer_echo_tail_ms=200,
        answer_echo_tail_by_output={"Wireless Stereo Headset": 0},
    )
    assistant.speaker.output_name = output
    assistant.speaker.played.append(reply)
    assistant._reply_parts = [reply]
    return assistant


@pytest.mark.parametrize(
    ("microphone", "output"),
    [(HEADSET_MIC, HEADSET_OUT), (HEADSET_MIC, MONITOR), (WEBCAM_MIC, MONITOR)],
)
async def test_the_replys_own_command_heard_back_is_its_echo_on_every_pair(
    fake_vad, vad_settings, matcher, microphone: str, output: str
) -> None:
    """With the headset round the neck its echo may reach the microphone: "Apro Chrome." and
    "Alzo il volume." are level-1 commands, and only the text check stops them."""
    assistant = saying_it(fake_vad, vad_settings, matcher, microphone, output, "Apro Chrome.")

    assert assistant._is_echo("Apro Chrome.") is True


# --- 26/11 16:29:27: the echo level is the reply's own, a much louder voice never sets it ---


def echoing(fake_vad, vad_settings, matcher, margin: float | None = 6.0) -> Assistant:
    """Webcam + monitor, the reply's echo measured at -28 dBFS, `margin` as claudio.toml ships."""
    assistant = saying_it(fake_vad, vad_settings, matcher, WEBCAM_MIC, MONITOR)
    assert assistant.barge_in is not None and assistant.reply_echo is not None
    assistant.barge_in.echo_level_margin_db = margin
    assistant.reply_echo.echo_phrase(-28.0)
    return assistant


async def test_a_voice_much_louder_than_the_replys_echo_never_sets_the_echo_level(
    fake_vad, vad_settings, matcher
) -> None:
    """16:29:27: the user's "Confermo." at -15, taken for the echo over an echo of -28, set the
    level to -15: from there a voice under -11 no longer lowered the reply."""
    assistant = echoing(fake_vad, vad_settings, matcher)

    await heard_over_it(assistant, -15.0)

    assert assistant._echo_dbfs is None


async def test_an_echo_near_the_replys_echo_sets_the_echo_level(
    fake_vad, vad_settings, matcher
) -> None:
    assistant = echoing(fake_vad, vad_settings, matcher)

    await heard_over_it(assistant, -23.0)
    assert assistant._echo_dbfs == pytest.approx(-23.0)
    await heard_over_it(assistant, -34.0)
    assert assistant._echo_dbfs == pytest.approx(-23.0)


async def test_without_an_echo_measured_a_phrase_never_sets_the_echo_level(
    fake_vad, vad_settings, matcher
) -> None:
    assistant = saying_it(fake_vad, vad_settings, matcher, WEBCAM_MIC, MONITOR)
    assert assistant.barge_in is not None and assistant.reply_echo is not None
    assistant.barge_in.echo_level_margin_db = 6.0
    assert assistant.reply_echo.measured() is None

    await heard_over_it(assistant, -23.0)

    assert assistant._echo_dbfs is None


async def test_without_a_margin_the_echo_level_learns_as_before(
    fake_vad, vad_settings, matcher
) -> None:
    assistant = echoing(fake_vad, vad_settings, matcher, margin=None)

    await heard_over_it(assistant, -15.0)

    assert assistant._echo_dbfs == pytest.approx(-15.0)


async def test_the_echo_level_is_read_before_the_phrase_counts_as_echo(
    fake_vad, vad_settings, matcher
) -> None:
    """_left_alone hands the phrase to ReplyEcho: compared after that, a phrase is always
    within the margin of itself."""
    assistant = echoing(fake_vad, vad_settings, matcher)

    await heard_over_it(assistant, -15.0)

    assert assistant.reply_echo is not None
    assert assistant.reply_echo.measured() == pytest.approx(-15.0)  # _left_alone gave it
    assert assistant._echo_dbfs is None


# --- 30/11 (W3): an expected echo per pair, the reply no longer lowers itself on the webcam ---

WEBCAM_ECHO = (("C270", "Odyssey G80SD", -24.0),)


def expecting_echo(
    fake_vad, vad_settings, matcher, microphone: str | None = WEBCAM_MIC, output: str = MONITOR
) -> Assistant:
    """CLAUDIO saying a reply out of `output`, heard by `microphone`, with the expected echo of
    the webcam with the monitor as claudio.toml ships it."""
    assistant = saying_it(fake_vad, vad_settings, matcher, microphone, output)
    assert assistant.barge_in is not None
    assistant.barge_in.echo_level_by_pair = WEBCAM_ECHO
    return assistant


@pytest.mark.parametrize(
    ("microphone", "output", "level"),
    [
        (WEBCAM_MIC, MONITOR, -24.0),
        (HEADSET_MIC, HEADSET_OUT, -30.0),
        (HEADSET_MIC, MONITOR, -30.0),
        (WEBCAM_MIC, HEADSET_OUT, -30.0),
        (None, MONITOR, -30.0),  # no automatic gain: the microphone has no name
        (WEBCAM_MIC, "", -30.0),  # the output's name could not be read
    ],
)
def test_the_echo_level_follows_the_pair(
    fake_vad, vad_settings, matcher, microphone: str | None, output: str, level: float
) -> None:
    assistant = expecting_echo(fake_vad, vad_settings, matcher, microphone)
    assistant._echo_dbfs = -30.0
    assert assistant.barge_in is not None
    assert assistant._echo_level(assistant.barge_in, output) == level


@pytest.mark.parametrize(
    ("speech_dbfs", "ducks", "echo_dbfs", "gain_db"),
    [
        (-24.0, [], None, 0.0),  # the echo itself: waits for Whisper at full volume
        (-21.0, [0.15], None, 0.0),  # the user's quietest voice over the reply: lowered
        (-24.0, [], -40.0, 0.0),  # the expected echo replaces whatever level was learnt
        # The webcam works at +3 dB live and the expected echo is written before the gain:
        (-21.0, [], None, 3.0),  # -24 before the gain: the echo itself
        (-18.0, [0.15], None, 3.0),  # -21 before the gain: the quietest voice
    ],
)
def test_the_reply_ducks_only_over_the_expected_echo_on_the_webcam_with_the_monitor(
    fake_vad,
    vad_settings,
    matcher,
    monkeypatch: pytest.MonkeyPatch,
    speech_dbfs: float,
    ducks: list[float],
    echo_dbfs: float | None,
    gain_db: float,
) -> None:
    assistant = expecting_echo(fake_vad, vad_settings, matcher)
    assistant.level = named_gain(WEBCAM_MIC, gain_db)
    barge = assistant.barge_in
    assert barge is not None
    barge.duck_volume_by_pair = (("C270", "Odyssey G80SD", 0.15),)
    assistant._echo_dbfs = echo_dbfs
    monkeypatch.setattr(barge.endpointer, "stats", lambda: {"speech_dbfs": speech_dbfs})

    assistant._on_barge_voice(barge)

    assert assistant.speaker.ducks == ducks


@pytest.mark.parametrize(
    ("at_start", "now", "speech_dbfs", "ducks"),
    [
        pytest.param(1, 1, -26.0, [0.15], id="a voice, cancelled since the reply began"),
        pytest.param(1, 1, -28.0, [], id="the most echo AEC3 leaves"),
        pytest.param(None, None, -26.0, [], id="never cancelled"),
        pytest.param(None, 1, -26.0, [], id="AEC3 begun during the reply"),
        pytest.param(1, None, -26.0, [], id="lost during the reply"),
        pytest.param(1, 2, -26.0, [], id="started again during the reply"),
        pytest.param(None, None, -20.0, [0.15], id="never cancelled, a voice over the old level"),
    ],
)
def test_the_expected_echo_is_lower_only_while_the_cancellation_works(
    fake_vad,
    vad_settings,
    matcher,
    monkeypatch: pytest.MonkeyPatch,
    at_start: int | None,
    now: int | None,
    speech_dbfs: float,
    ducks: list[float],
) -> None:
    """22/12: -24 was measured before AEC3, and only 10 of the user's 30 voices over the replies
    lowered the volume; the echo AEC3 leaves is -30 at most."""
    assistant = expecting_echo(fake_vad, vad_settings, matcher)
    barge = assistant.barge_in
    assert barge is not None
    barge.duck_volume_by_pair = (("C270", "Odyssey G80SD", 0.15),)
    barge.cancelled_echo_level_by_pair = (("C270", "Odyssey G80SD", -30.0),)
    barge.cancel_run = lambda: now
    assistant._reply_cancel_run = at_start  # as first_sound() reads it
    monkeypatch.setattr(barge.endpointer, "stats", lambda: {"speech_dbfs": speech_dbfs})

    assistant._on_barge_voice(barge)

    assert assistant.speaker.ducks == ducks


async def test_a_phrase_taken_for_echo_never_sets_the_level_on_a_pair_with_an_expected_echo(
    fake_vad, vad_settings, matcher, caplog: pytest.LogCaptureFixture
) -> None:
    """The learnt level never reaches a pair with an expected echo: "Confermo." at -15 taken for
    echo would raise it for the rest of the reply."""
    assistant = expecting_echo(fake_vad, vad_settings, matcher)
    assistant.level = named_gain(WEBCAM_MIC, 3.0)  # live gain: the log shows the level before it
    assert assistant.barge_in is not None
    assistant.barge_in.echo_level_margin_db = None  # the learning that would set it

    with caplog.at_level(logging.INFO, logger="claudio.app"):
        await heard_over_it(assistant, -12.0)  # -15 before the gain

    assert assistant._echo_dbfs is None
    assert "Eco sentita a -15.0 dBFS (eco attesa della coppia -24.0): non si impara" in [
        r.getMessage() for r in caplog.records
    ]
    assistant.barge_in.endpointer.stats = lambda: {"speech_dbfs": -18.0}  # type: ignore[method-assign]
    assert not assistant._sounds_like_echo(assistant.barge_in)  # the voice after lowers as before


async def test_without_an_expected_echo_the_level_is_learned_as_before(
    fake_vad, vad_settings, matcher
) -> None:
    assistant = expecting_echo(fake_vad, vad_settings, matcher, WEBCAM_MIC, MONITOR)
    assistant.level = named_gain(HEADSET_MIC, 0.0)  # headset microphone with the monitor
    assert assistant.reply_echo is not None and assistant.barge_in is not None
    assistant.barge_in.echo_level_margin_db = 6.0
    assistant.reply_echo.echo_phrase(-28.0)

    await heard_over_it(assistant, -23.0)

    assert assistant._echo_dbfs == pytest.approx(-23.0)


def test_the_deaf_end_uses_the_expected_echo_of_the_last_output(
    fake_vad, vad_settings, matcher
) -> None:
    """After the reply `_output_playing()` may be empty: the output of the last sound counts."""
    assistant = expecting_echo(fake_vad, vad_settings, matcher)
    assistant.speaker.output_name = ""
    assistant._sound_output = MONITOR
    assistant._set_state(State.LISTENING)

    def frame(dbfs: float) -> np.ndarray:
        return np.full(512, round(32768 * 10 ** (dbfs / 20)), dtype=np.int16)

    # The webcam's expected echo is -24: the floor is -21, so -22 is not a voice.
    frames = [frame(-10.0), frame(-22.0), frame(-10.0), frame(-10.0)]
    assert len(assistant._loud_end(frames)) == 2 * 512
    assistant.barge_in.echo_level_by_pair = ()  # type: ignore[union-attr]
    assert len(assistant._loud_end(frames)) == 4 * 512


async def test_each_reply_starts_without_an_echo_level(fake_vad, vad_settings, matcher) -> None:
    assistant = saying_it(fake_vad, vad_settings, matcher, WEBCAM_MIC, MONITOR)
    assistant._echo_dbfs = -20.0
    seen: list[float | None] = []

    async def question() -> AsyncIterator[str]:
        yield "Confermi?"

    await assistant._speak_reply(
        question(), Interaction(clock=assistant.clock), lambda: seen.append(assistant._echo_dbfs)
    )

    assert seen == [None]


async def test_the_real_auto_gain_names_the_microphone_the_pair_is_judged_on(
    fake_vad, vad_settings, matcher, tmp_path: Path
) -> None:
    """The microphone AutoGain follows after use(microphone_key(...)) is what _measured_pair
    reads: the headset's is measured, the webcam's is not. Headset + headset: the phrase
    without a name stays ignored."""
    assistant = saying_it(fake_vad, vad_settings, matcher, HEADSET_MIC, HEADSET_OUT)
    auto = AutoGain(0.0, lambda gain_db: None, state_file=tmp_path / "level.json")
    assistant.level = auto

    auto.use(microphone_key("Microfono (2- Wireless Stereo Headset) (Windows WASAPI)"))
    assert assistant._measured_pair(MONITOR) is True
    assert assistant._measured_pair(HEADSET_OUT) is True
    await heard_over_it(assistant, VOICE_DBFS)
    assert assistant._takeover is None

    auto.use(microphone_key("Microfono (Logi C270 HD WebCam) (Windows WASAPI)"))
    assert assistant._measured_pair(MONITOR) is False


async def heard_over_it(assistant: Assistant, dbfs: float) -> None:
    """OVER_IT heard over the reply at `dbfs`: the listener hands it to Whisper, then to
    _judge_barge_in."""
    barge = assistant.barge_in
    assert barge is not None
    barge.transcribe = lambda audio: OVER_IT
    assistant._interaction = Interaction(clock=assistant.clock)
    assistant._start_barge_check(np.ones(1600, dtype=np.float32), barge, dbfs)
    await asyncio.gather(*assistant._checks)


@pytest.mark.parametrize(
    ("microphone", "output", "kept"),
    [
        (HEADSET_MIC, HEADSET_OUT, False),  # measured, answer tail 0: no echo comes back
        (HEADSET_MIC, MONITOR, True),  # measured, but the monitor's echo is real (tail 200 ms)
        (WEBCAM_MIC, MONITOR, True),  # never measured
        (WEBCAM_MIC, HEADSET_OUT, True),  # the headset's output, but a microphone never measured
        (None, HEADSET_OUT, True),  # no automatic gain: the microphone has no name
        (HEADSET_MIC, "", True),  # the output's name could not be read
    ],
)
async def test_only_where_no_echo_comes_back_a_voice_taken_for_echo_leaves_the_echo_level(
    fake_vad, vad_settings, matcher, microphone: str | None, output: str, kept: bool
) -> None:
    """23/11 11:48:27, headset + headset: "Chiudi il blocco note." taken for the echo set
    _echo_dbfs to -30 for the rest of the session: the user's quieter voices no longer lowered a
    reply."""
    assistant = saying_it(fake_vad, vad_settings, matcher, microphone, output)

    await heard_over_it(assistant, VOICE_DBFS)

    assert (assistant._echo_dbfs is not None) is kept


@pytest.mark.parametrize(
    ("written", "closed"), [("Ho detto: chiudi la finestra.", []), ("sì", [7])], ids=["echo", "yes"]
)
async def test_the_echo_of_the_question_still_going_at_its_end_never_confirms(
    fake_vad, vad_settings, matcher, written: str, closed: list[int]
) -> None:
    """What AEC3 leaves of the question (-36), still going when it ends, reaches Whisper as the
    start of the answer: "Ho detto X" from there is asked again. A "sì" begun there runs."""
    stt = EchoStt(["chiudi la finestra"], echo=written)
    deaf = [*raw(-36.0, 3), *several(SILENCE, 4)]
    assistant, speaker, rec = answering(
        fake_vad, vad_settings, matcher, stt, len(deaf), MONITOR, WEBCAM_MIC
    )
    assert assistant.barge_in is not None
    assistant.barge_in.cancelled_pairs = (("C270", "Odyssey G80SD"),)
    assistant.barge_in.cancel_run = lambda: 1
    question = [*raw(ECHO_DBFS, 10), *raw(-36.0, 10)]

    steps = the_question_then(assistant, speaker, deaf, several(SILENCE, 30), [], question=question)
    await play(assistant, steps)

    assert stt.heard[1] == written
    assert rec.closed == closed


async def test_an_echo_left_alone_at_the_replys_end_raises_the_floor(
    fake_vad, vad_settings, matcher
) -> None:
    """Else its last word, in the session's deaf start, passes for a new request."""
    assistant = speaking(
        fake_vad, vad_settings, matcher, microphone=WEBCAM_MIC, input_gain_db=GAIN_DB
    )
    await hear(assistant, [*raw(ECHO_DBFS, 10), *raw(-36.0, 8)])
    assert floor(assistant) == -40.0

    await assistant._judge_stranded()

    assert floor(assistant) == pytest.approx(-26.0, abs=0.5)  # 10 dB over it


@pytest.mark.parametrize(
    ("microphone", "output", "at_reply", "at_window", "kept"),
    [
        pytest.param(WEBCAM_MIC, MONITOR, 1, 1, True, id="cancelled all along"),
        pytest.param(WEBCAM_MIC, MONITOR, None, None, False, id="never cancelled"),
        pytest.param(WEBCAM_MIC, MONITOR, 1, 2, False, id="AEC3 started again after the reply"),
        pytest.param(WEBCAM_MIC, MONITOR, 1, None, False, id="lost after the reply"),
        pytest.param(HEADSET_MIC, HEADSET_OUT, None, None, True, id="headset, no echo"),
        pytest.param(WEBCAM_MIC, "Altoparlanti (Realtek)", 1, 1, False, id="never measured"),
    ],
)
async def test_a_phrase_like_the_reply_is_kept_where_its_echo_does_not_come_back(
    fake_vad,
    vad_settings,
    matcher,
    microphone: str,
    output: str,
    at_reply: int | None,
    at_window: int | None,
    kept: bool,
) -> None:
    """22/12 18:32: "chiudi la barra" said at once after "Ecco la barra." was dropped as
    CLAUDIO's own voice. On trial (the user): on a measured pair it is a request, and noted."""
    stt = EchoStt(["chiudi la chat", "apri la chat"], echo="")  # after "Chiudo la chat."
    voice = FakeSpeaker()
    voice.output_name = output
    assistant, _, _ = assistant_for(
        fake_vad,
        vad_settings,
        matcher,
        stt,
        FakeWake({3}),
        speaker=voice,
        level=named_gain(microphone, 0.0),
        conversation_s=3.0,
        barge_in=barge_listener(),
    )
    assert assistant.barge_in is not None
    run = {"now": at_reply}
    assistant.barge_in.cancelled_pairs = (("C270", "Odyssey G80SD"),)
    assistant.barge_in.cancel_run = lambda: run["now"]

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(VOICE, 10):
            yield f
        async for f in until(assistant, lambda: len(assistant.history) == 1):
            yield f
        run.update(now=at_window)
        for f in several(VOICE, 12) + several(SILENCE, 30):
            yield f

    await play(assistant, steps())
    row = assistant.history[1]
    assert row["listened_ms"] <= 300 and row["voice_ms"] <= 1000
    assert row.get("command") == ("open_chat" if kept else None)
    assert row.get("like_reply", False) is kept

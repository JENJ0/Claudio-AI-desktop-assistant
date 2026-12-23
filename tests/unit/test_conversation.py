"""v0.1.2 voice extras: media keys, "ripeti", "basta" (also while speaking) and the
conversation window without the wake word."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping
from pathlib import Path

import numpy as np
import pytest

from claudio.app import Assistant, BargeIn, State, ends_question
from claudio.audio.recorder import UtteranceRecorder
from claudio.audio.vad import Endpointer, EndpointEvent
from claudio.brain.claude import ClaudeBrain
from claudio.config import (
    ConversationSettings,
    EchoSettings,
    NoiseSettings,
    PcSettings,
    VadSettings,
    load_settings,
)
from claudio.cost.pricing import load_pricing
from claudio.intake import BARGE_IN, CONVERSATION, FOLLOW_UP, Kind, Recovery, Segment, Verdict
from claudio.metrics import Interaction
from claudio.pc.tools import PcTools
from claudio.router.actions import MEDIA_KEYS
from claudio.router.matcher import CommandMatcher
from claudio.router.responder import LocalResponder
from claudio.safety.confirmation import ASK_AGAIN, ASK_LEVEL_3
from claudio.tts.speaker import StreamingSpeaker
from tests.unit.test_actions import Recorder, run
from tests.unit.test_app import AudioClock, FakeSpeaker, FakeStt, FakeWake
from tests.unit.test_cost import PRICES
from tests.unit.test_own_sound import (
    ECHO_DBFS,
    GAIN_DB,
    HEADSET,
    HEADSET_MIC,
    LEVEL_3,
    MONITOR,
    SILENCE,
    VOICE,
    VOICE_DBFS,
    HeardStt,
    asked,
    assistant_for,
    barge_listener,
    named_gain,
    play,
    raw,
    several,
    until,
    voice_by_level,
    voiced,
)
from tests.unit.test_safety import responder, say

# --- the commands ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "command"),
    [
        ("Metti in pausa la musica", "media_play_pause"),
        ("Riprendi la musica.", "media_play_pause"),
        ("Play", "media_play_pause"),
        ("Canzone successiva", "media_next"),
        ("Prossima canzone!", "media_next"),
        ("Salta 3 canzoni", "media_next"),
        ("Canzone precedente", "media_previous"),
        ("Ripeti", "repeat"),
        ("Puoi ripetere?", "repeat"),
        ("Non ho capito", "repeat"),
        ("Basta!", "stop"),
        ("Claudio, basta così.", "stop"),
        ("Stai zitto", "stop"),
        ("Stop.", "stop"),
    ],
)
def test_new_commands_match(matcher: CommandMatcher, text: str, command: str):
    match = matcher.match(text)
    assert match is not None and match.command.id == command


@pytest.mark.parametrize(
    "text",
    [
        "Mettiti in pausa",  # no longer Claudio's own command, and not the music's either
        "Vai in pausa",
        "Basta aprire Chrome",  # "basta" must be all that was said
        "Stop al computer",
        "Salta",  # too short to be sure
    ],
)
def test_lookalikes_are_not_media_or_stop(matcher: CommandMatcher, text: str) -> None:
    match = matcher.match(text)
    assert match is None or match.command.id not in {
        "media_play_pause",
        "media_next",
        "media_previous",
        "stop",
    }


@pytest.mark.parametrize(
    ("text", "key", "presses"),
    [
        ("metti in pausa la musica", "play_pause", 1),
        ("canzone successiva", "next_track", 1),
        ("salta 3 canzoni", "next_track", 3),
        ("canzone precedente", "previous_track", 1),
    ],
)
def test_media_keys_press_the_windows_key(
    matcher: CommandMatcher, text: str, key: str, presses: int
) -> None:
    rec = Recorder()
    assert run(matcher, rec, text) == ""  # the music itself is the answer
    assert rec.keys == [MEDIA_KEYS[key]] * presses


def test_media_virtual_key_codes() -> None:
    # https://learn.microsoft.com/windows/win32/inputdev/virtual-key-codes
    assert (MEDIA_KEYS["play_pause"], MEDIA_KEYS["next_track"], MEDIA_KEYS["previous_track"]) == (
        0xB3,
        0xB0,
        0xB1,
    )


async def test_repeat_says_the_last_reply(matcher: CommandMatcher) -> None:
    r = responder(matcher, Recorder())
    assert await say(r, "ripeti") == "Non ho ancora detto niente."
    assert await say(r, "che ore sono") == "Sono le 14 e 5."
    assert await say(r, "ripeti") == "Sono le 14 e 5."
    assert await say(r, "ripeti") == "Sono le 14 e 5."  # "ripeti" twice: still the same
    assert r.last_route["command"] == "repeat"


async def test_repeat_after_a_question_repeats_the_question(matcher: CommandMatcher) -> None:
    r = responder(matcher, Recorder())
    await say(r, "che ore sono")
    await say(r, "chiudi la finestra")
    await say(r, "no")  # "Annullato."
    assert await say(r, "ripeti") == "Va bene, non lo faccio."


async def test_stop_says_nothing(matcher: CommandMatcher) -> None:
    r = responder(matcher, Recorder())
    assert await say(r, "basta") == ""
    assert r.last_route["command"] == "stop"


@pytest.mark.parametrize(
    ("text", "stop"),
    [
        ("Basta.", True),
        ("Basta, basta!", True),
        ("Stop", True),
        ("Claudio basta", True),
        ("Apro Chrome.", False),  # CLAUDIO hearing itself through the speakers
        ("Basta aprire Chrome", False),
        ("", False),
    ],
)
def test_is_stop(matcher: CommandMatcher, text: str, stop: bool) -> None:
    assert responder(matcher, Recorder()).is_stop(text) is stop


# --- a stop at the end of a longer phrase: no API call --------------------------------

SAID_ON_01_11 = "No, Claudio, non parlare. Claudio, stop."  # went to Claude


def brain() -> tuple[Callable[[str], AsyncGenerator[str, None]], list[str]]:
    """Claude as the responder sees it, and what it was asked."""
    asked: list[str] = []

    async def fallback(text: str) -> AsyncGenerator[str, None]:
        asked.append(text)
        yield "Resto in silenzio."

    return fallback, asked


@pytest.mark.parametrize(
    "text",
    [
        SAID_ON_01_11,
        "no claudio non parlare claudio stop",  # Whisper wrote no punctuation
        "No, Claudio, non parlare! Claudio stop",
        "Claudio, che ore sono? Basta.",
        "Claudio, apri Chrome, stop.",  # the whole phrase is close to "apri chrome"
        "Claudio, non parlare, stop, grazie.",
        "Non parlare",
        "Claudio, non parlare.",
    ],
)
def test_a_stop_ending_a_phrase_to_claudio_is_the_stop_command(
    matcher: CommandMatcher, text: str
) -> None:
    match = matcher.match(text)
    assert match is not None and match.command.id == "stop", text


@pytest.mark.parametrize(
    "text",
    [
        "Claudio, come si dice stop in inglese?",  # a question
        "Claudio, si dice stop?",
        "Claudio, ti ho detto, stop?",  # the last clause is one, and it asks
        "Non dire basta",  # no name
        "Claudio, non dire basta",  # the clause is more than the stop
        "Stop alla musica, Claudio",  # the name comes after
        "Apri Chrome, basta, Claudio",
        "Claudio, stop alla musica",
        "Claudio, non fermarti",
        "Claudio, scrivi: basta.",  # what to write, not a clause of its own
        "Claudio, dimmi solo il totale e basta",  # "e basta" is how the request ends
        "Ho detto basta, grazie e poi niente altro",  # no name
        "Claudio apri chrome e poi basta",  # "only this", as "e basta": the request stands
        "Claudio, open Chrome and then stop.",
        "Apri Chrome, stop",  # no name: stays as today, the whole phrase is not a stop
    ],
)
def test_a_stop_word_inside_a_phrase_is_not_the_stop_command(
    matcher: CommandMatcher, text: str
) -> None:
    match = matcher.match(text)
    assert match is None or match.command.id != "stop", text


@pytest.mark.parametrize("text", ["basta così, grazie", "Claudio, basta così", "Stop!"])
def test_a_stop_said_alone_stays_as_it_was(matcher: CommandMatcher, text: str) -> None:
    match = matcher.match(text)
    assert match is not None and match.command.id == "stop", text


def test_only_a_stop_counts_at_the_end_of_a_phrase(matcher: CommandMatcher) -> None:
    assert matcher.match("Claudio, ti saluto, apri Chrome.") is None  # Claude's, as before


async def test_the_real_phrase_stops_with_no_call_to_claude(matcher: CommandMatcher) -> None:
    fallback, asked = brain()
    r = responder(matcher, Recorder())
    r.fallback = fallback
    assert r.understands(SAID_ON_01_11)
    assert await say(r, SAID_ON_01_11) == ""
    assert asked == []
    assert r.last_route["route"] == "local" and r.last_route["command"] == "stop"


async def test_claude_still_answers_a_phrase_that_only_mentions_a_stop(
    matcher: CommandMatcher,
) -> None:
    fallback, asked = brain()
    r = responder(matcher, Recorder())
    r.fallback = fallback
    await say(r, "Claudio, come si dice stop in inglese?")
    assert asked == ["Claudio, come si dice stop in inglese?"]


@pytest.mark.parametrize(
    "text",
    [SAID_ON_01_11, "no claudio non parlare claudio stop"],
)
async def test_the_whole_assistant_stops_in_silence_with_no_call_to_claude(
    fake_vad, vad_settings, make_frames, matcher, text: str
) -> None:
    """Heard after a wake word that had to be confirmed: the name is not at the start, so only
    a phrase the router understands gets through."""
    fallback, asked = brain()
    assistant, speaker, _, r = build(fake_vad, vad_settings, matcher, [text])
    r.fallback = fallback
    assistant.intake.verify_wake = True
    await talk(assistant, make_frames, speaker, requests=1)
    assert asked == []
    assert speaker.spoken == [""] and speaker.beeps == ["wake", "cancel"]  # as "basta": no "error"
    (row,) = assistant.history
    assert row["outcome"] == "stopped" and row["command"] == "stop"


async def test_a_stop_at_the_end_is_still_a_refusal_at_confirmi(matcher: CommandMatcher) -> None:
    rec = Recorder()
    r = responder(matcher, rec)
    await say(r, "chiudi la finestra")
    assert await say(r, "Claudio, stop.") == "Va bene, non lo faccio."
    assert rec.closed == [] and r.last_route["route"] == "refused"
    await say(r, "chiudi la finestra")
    assert await say(r, SAID_ON_01_11) == "Va bene, non lo faccio."
    assert rec.closed == [] and r.last_route["route"] == "refused"


async def test_a_stop_at_the_end_still_answers_hai_detto(matcher: CommandMatcher) -> None:
    rec = Recorder()
    r = responder(matcher, rec)
    r.propose("chiudi la finestra")
    assert await say(r, "Claudio, stop.") == "Va bene, lascio stare."
    assert r.last_route["route"] == "guess_refused"
    r.propose("chiudi la finestra")
    assert await say(r, SAID_ON_01_11) == "Va bene, lascio stare."
    assert rec.closed == [] and r.last_route["route"] == "guess_refused"


async def test_off_comes_before_a_stop_at_the_end(matcher: CommandMatcher) -> None:
    r = responder(matcher, Recorder())
    system = r.actions.system
    system.apply("off")
    assert await say(r, SAID_ON_01_11) == ""
    assert r.last_route == {"route": "off"} and not r.understands(SAID_ON_01_11)


async def test_a_memory_request_ending_in_a_stop_word_stays_the_memorys(
    matcher: CommandMatcher, tmp_path
) -> None:
    """Before a command, as "ricordati che la pausa pranzo è alle 13" is no "pausa"."""
    from claudio.memory.store import MemoryStore
    from claudio.memory.voice import MemoryVoice

    r = responder(matcher, Recorder())
    r.memory = MemoryVoice(MemoryStore(tmp_path / "memory.db"))
    await say(r, "Claudio, ricordati che la parola d'ordine è, stop.")
    assert r.last_route["route"] == "memory"


@pytest.mark.parametrize(
    ("text", "stop"),
    [
        (SAID_ON_01_11, True),  # also over a reply: it stops at once, with no second pass
        ("no claudio non parlare claudio stop", True),
        ("Non parlare.", True),
        ("Claudio, come si dice stop in inglese?", False),
        ("Claudio, dimmi solo il totale e basta", False),  # may be a request: judged whole
    ],
)
def test_is_stop_sees_a_stop_at_the_end_too(matcher: CommandMatcher, text: str, stop: bool) -> None:
    assert responder(matcher, Recorder()).is_stop(text) is stop


def test_conversation_settings_are_shipped() -> None:
    s = load_settings()
    assert s.conversation.window_s == 60.0
    assert s.conversation.barge_in and s.conversation.barge_in_max_s == 1.2
    assert s.conversation.barge_in_mode == "duck"


def test_endpointer_timeout_can_be_changed_per_phrase(fake_vad, vad_settings) -> None:
    ep = Endpointer(fake_vad, vad_settings)  # 3 s by default
    ep.reset(timeout_s=0.5)
    silence = np.zeros(1280, dtype=np.int16)
    events = [ep.process(silence) for _ in range(8)]  # 0.64 s
    assert EndpointEvent.TIMEOUT in events
    ep.reset()
    assert EndpointEvent.TIMEOUT not in [ep.process(silence) for _ in range(8)]


# --- speaker and player: a reply cut short ----------------------------------------------


class SlowPlayer:
    sample_rate = 22050
    output_name = ""

    def __init__(self) -> None:
        self.played = 0

    def write(self, audio, sample_rate=None, cancel: threading.Event | None = None) -> bool:
        for _ in range(10):  # ten slices, like AudioPlayer with a cancel event
            if cancel is not None and cancel.is_set():
                return False
            threading.Event().wait(0.005)
        self.played += 1
        return True

    def starts_in_s(self) -> float:
        return 0.0


class Synth:
    sample_rate = 22050

    def synthesize(self, text: str) -> np.ndarray:
        return np.zeros(100, dtype=np.int16)


async def test_interrupt_stops_the_reply_and_the_next_one_plays() -> None:
    player = SlowPlayer()
    speaker = StreamingSpeaker(Synth(), player)  # type: ignore[arg-type]

    async def text() -> AsyncIterator[str]:
        for i in range(20):
            yield f"Frase {i}. "

    async def basta() -> None:
        while player.played < 1:
            await asyncio.sleep(0.001)
        speaker.interrupt()

    await asyncio.gather(speaker.speak(text()), basta())
    assert 1 <= player.played < 5
    played = player.played

    async def one() -> AsyncIterator[str]:
        yield "Ciao."

    await speaker.speak(one())  # a new reply is not cut by the old "basta"
    assert player.played == played + 1


def test_player_stops_between_slices(monkeypatch) -> None:
    import claudio.audio.player as player_module

    written: list[int] = []

    class Stream:
        def write(self, data: np.ndarray) -> None:
            written.append(len(data))
            if len(written) == 2:
                cancel.set()

    p = player_module.AudioPlayer(10000, device=0)
    p._stream = Stream()
    cancel = threading.Event()
    assert p.write(np.zeros(10000, np.int16), cancel=cancel) is False
    assert written == [1000, 1000]  # 0.1 s slices: stopped after the second
    written.clear()
    assert p.write(np.zeros(10000, np.int16)) is True  # no event: one write, as before
    assert written == [10000]


# --- the assistant: conversation window and barge-in -----------------------------------


def build(
    fake_vad,
    vad_settings,
    matcher: CommandMatcher,
    texts: list[str],
    window_s: float = 1.0,
    speaker: FakeSpeaker | None = None,
    barge_in: BargeIn | None = None,
    stt: FakeStt | None = None,
):
    rec = Recorder()
    speaker = speaker or FakeSpeaker()
    r = responder(matcher, rec)
    assistant = Assistant(
        FakeWake({3}),
        Endpointer(fake_vad, vad_settings),
        stt or FakeStt(texts),
        r,
        speaker,
        clock=AudioClock(),
        system=r.actions.system,  # shared, as in __main__
        conversation_s=window_s,
        barge_in=barge_in,
    )
    return assistant, speaker, rec, r


async def talk(
    assistant: Assistant,
    make_frames: Callable[[str, int], list[np.ndarray]],
    speaker: FakeSpeaker,
    requests: int,
    tail_frames: int = 40,
) -> None:
    """The wake word and a request, then `requests - 1` more requests each said once
    CLAUDIO listens again after its reply, then `tail_frames` of silence."""
    clock = assistant.clock
    assert isinstance(clock, AudioClock)
    silence = np.zeros(1280, dtype=np.int16)

    def name_heard() -> bool:  # alone: no row, the request is still to come
        return assistant._interaction is not None and "relisten" in assistant._interaction.info

    async def gen():
        for f in make_frames("silence", 240) + make_frames("speech", 640):
            clock.t += 0.08
            yield f
            await asyncio.sleep(0)
        for n in range(1, requests):
            for _ in range(200):  # until the reply is over and CLAUDIO listens again
                if (
                    (len(assistant.history) >= n or name_heard())
                    and assistant.state is State.LISTENING
                    and not assistant.own_sound.playing  # beep over; its echo tail may still deafen
                ):
                    break
                clock.t += 0.08
                yield silence
                await asyncio.sleep(0.001)
            for f in make_frames("speech", 640):
                clock.t += 0.08
                yield f
                await asyncio.sleep(0)
        for _ in range(tail_frames):
            clock.t += 0.08
            yield silence
            await asyncio.sleep(0.001)

    await assistant.run(gen())


async def test_conversation_needs_no_wake_word_then_times_out(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    assistant, speaker, rec, _ = build(
        fake_vad, vad_settings, matcher, ["che ore sono", "canzone successiva", "ripeti"]
    )
    await talk(assistant, make_frames, speaker, requests=3)
    assert speaker.spoken == ["Sono le 14 e 5.", "", "Sono le 14 e 5."]
    assert rec.keys == [MEDIA_KEYS["next_track"]]
    rows = assistant.history
    assert [r["wake_word"] for r in rows] == ["hey_claudio", *["conversation"] * 3]
    assert [r["outcome"] for r in rows] == ["ok", "ok", "ok", "timeout"]
    assert speaker.beeps == ["wake", "cancel"]
    assert assistant.state is State.IDLE


async def test_a_line_for_others_keeps_the_session(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    assistant, speaker, _, _ = build(
        fake_vad, vad_settings, matcher, ["che ore sono", "e poi gli ho detto di no"], 5.0
    )
    await talk(assistant, make_frames, speaker, requests=2, tail_frames=100)
    assert speaker.spoken == ["Sono le 14 e 5."]  # the TV's line gets no "non lo so fare"
    assert [r["outcome"] for r in assistant.history] == ["ok", "conversation_end", "timeout"]
    assert speaker.beeps == ["wake", "cancel"] and assistant.state is State.IDLE


async def test_basta_when_silent_closes(fake_vad, vad_settings, make_frames, matcher) -> None:
    assistant, speaker, _, _ = build(fake_vad, vad_settings, matcher, ["che ore sono", "basta"])
    await talk(assistant, make_frames, speaker, requests=2)
    assert [r["outcome"] for r in assistant.history] == ["ok", "stopped"]
    assert speaker.beeps == ["wake", "cancel"]  # no third window
    assert assistant.state is State.IDLE


async def test_window_zero_is_the_old_behaviour(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    assistant, speaker, _, _ = build(fake_vad, vad_settings, matcher, ["che ore sono"], 0.0)
    await talk(assistant, make_frames, speaker, requests=1)
    assert [r["outcome"] for r in assistant.history] == ["ok"]
    assert speaker.beeps == ["wake"]


class LongSpeaker(FakeSpeaker):
    """FakeSpeaker whose first sentence lasts up to a second, or until interrupted."""

    def __init__(self) -> None:
        super().__init__()
        self.cut = False
        self._stop = asyncio.Event()

    def interrupt(self) -> None:
        self.cut = True
        self._stop.set()
        super().interrupt()

    async def speak(self, text_stream, on_first_audio=None) -> None:
        self._stop = asyncio.Event()
        await super().speak(text_stream, on_first_audio)

    async def _during_sentence(self) -> None:
        if len(self.played) == 1:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._stop.wait(), timeout=1.0)


def barge(vad_settings: VadSettings, heard: list[str], **kwargs) -> BargeIn:
    from tests.conftest import FakeVad

    texts = iter(heard)
    return BargeIn(
        Endpointer(FakeVad(), vad_settings.model_copy(update={"max_utterance_s": 2.0})),
        lambda audio: next(texts, ""),
        **kwargs,
    )


async def speak_over(
    assistant: Assistant,
    make_frames,
    speaker: LongSpeaker,
    ready: Callable[[], bool] = lambda: True,
) -> None:
    """A request, then speech while CLAUDIO is speaking (once `ready()`), then silence."""
    clock = assistant.clock
    assert isinstance(clock, AudioClock)
    silence = np.zeros(1280, dtype=np.int16)

    async def gen():
        for f in make_frames("silence", 240) + make_frames("speech", 640):
            clock.t += 0.08
            yield f
            await asyncio.sleep(0)
        for _ in range(200):
            if assistant.state is State.SPEAKING and ready():
                break
            clock.t += 0.08
            yield silence
            await asyncio.sleep(0.001)
        for f in make_frames("speech", 480) + make_frames("silence", 800):
            clock.t += 0.08
            yield f
            await asyncio.sleep(0.001)
        for _ in range(60):
            clock.t += 0.08
            yield silence
            await asyncio.sleep(0.005)

    await assistant.run(gen())


async def test_basta_while_speaking_interrupts_and_keeps_listening(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    speaker = LongSpeaker()
    assistant, _, _, _ = build(
        fake_vad,
        vad_settings,
        matcher,
        ["che ore sono"],
        speaker=speaker,
        barge_in=barge(vad_settings, ["Basta!"]),
    )
    await speak_over(assistant, make_frames, speaker)
    assert speaker.cut
    row = assistant.history[0]
    assert row["outcome"] == "interrupted" and row["barge_in"] == "Basta!"
    # no second request: the session only listens, until its silence
    assert [r["outcome"] for r in assistant.history][1:] == ["timeout"]


async def test_a_stop_ending_a_phrase_while_speaking_interrupts_with_no_call_to_claude(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    fallback, asked = brain()
    speaker = LongSpeaker()
    assistant, _, _, r = build(
        fake_vad,
        vad_settings,
        matcher,
        ["che ore sono"],
        speaker=speaker,
        barge_in=barge(vad_settings, [SAID_ON_01_11]),
    )
    r.fallback = fallback
    await speak_over(assistant, make_frames, speaker)
    assert speaker.cut and asked == []
    row, after = assistant.history
    assert row["outcome"] == "interrupted" and row["barge_in"] == SAID_ON_01_11
    assert after["outcome"] == "timeout"  # no second request: the session only listens


async def test_own_voice_while_speaking_does_not_interrupt(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    speaker = LongSpeaker()
    assistant, _, _, _ = build(
        fake_vad,
        vad_settings,
        matcher,
        ["che ore sono"],
        window_s=0.0,
        speaker=speaker,
        barge_in=barge(vad_settings, ["Sono le 14 e 5."]),
    )
    await speak_over(assistant, make_frames, speaker)
    assert not speaker.cut
    assert assistant.history[0]["outcome"] == "ok"


async def test_basta_cancels_a_question_being_asked(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    speaker = LongSpeaker()
    assistant, _, rec, r = build(
        fake_vad,
        vad_settings,
        matcher,
        ["chiudi la finestra"],
        speaker=speaker,
        barge_in=barge(vad_settings, ["basta"]),
    )
    await speak_over(assistant, make_frames, speaker)
    assert speaker.cut and not r.awaiting and rec.closed == []
    # the question is gone, the session listens on until its silence
    assert [row["outcome"] for row in assistant.history][1:] == ["timeout"]


# --- v0.3.2: any request said over the reply stops it and is heard ----------------------


async def test_a_request_over_the_reply_stops_it_and_is_answered(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    speaker = LongSpeaker()
    assistant, _, _, _ = build(
        fake_vad,
        vad_settings,
        matcher,
        ["che ore sono", "che giorno è oggi"],
        speaker=speaker,
        barge_in=barge(vad_settings, ["che giorno è oggi"], resume_min_chars=0),
    )
    await speak_over(assistant, make_frames, speaker)
    assert speaker.cut
    first, second = list(assistant.history)[:2]
    assert first["outcome"] == "interrupted" and first["barge_in"] == "che giorno è oggi"
    assert isinstance(first["barge_dbfs"], float)  # the level barge_in_min_dbfs is tuned on
    assert second["wake_word"] == "barge_in" and second["text"] == "che giorno è oggi"
    assert second["outcome"] == "ok"
    assert speaker.ducks[:2] == [0.3, None]  # lowered at once, full volume for the next reply
    assert speaker.beeps[0] == "wake" and speaker.beeps.count("wake") >= 1
    # Then the cut reply goes on (25/10): nothing of it had played in the fake.
    assert speaker.spoken[-1] == "Dicevo: Sono le 14 e 5." and second["resumed"] is True
    assert second["reply"] == "Oggi è domenica 18 ottobre 2026."  # the log keeps the answer


# --- the name alone while CLAUDIO already listens beeps and listens -------------------

CHROME = [["cmd", "/c", "start", "", "chrome"]]


async def test_the_name_alone_in_the_window_beeps_and_listens(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    # 19/11 15:56:54: "Claudio?" in the window was an empty request, with no beep
    assistant, speaker, rec, _ = build(
        fake_vad, vad_settings, matcher, ["che ore sono", "Claudio.", "apri chrome"]
    )
    await talk(assistant, make_frames, speaker, requests=3)
    assert speaker.beeps == ["wake", "wake", "cancel"]  # the wake word's, the name's own, the end
    assert rec.ran == CHROME
    assert "empty" not in [r["outcome"] for r in assistant.history]


async def test_the_name_alone_over_the_reply_beeps_and_listens(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    speaker = LongSpeaker()
    assistant, _, rec, _ = build(
        fake_vad,
        vad_settings,
        matcher,
        ["che ore sono", "Claudio.", "apri chrome"],
        speaker=speaker,
        barge_in=barge(vad_settings, ["Claudio."]),
    )

    def listens_after_the_names_beep() -> bool:
        return (
            speaker.beeps == ["wake", "wake"]  # the wake word's, then the name's own
            and assistant.state is State.LISTENING
            and not assistant.own_sound.playing
        )

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in make_frames("silence", 240) + make_frames("speech", 640):
            yield f
        async for f in until(assistant, lambda: assistant.state is State.SPEAKING):
            yield f
        for f in make_frames("speech", 480) + make_frames("silence", 800):  # "Claudio."
            yield f
        async for f in until(assistant, listens_after_the_names_beep):
            yield f
        for f in make_frames("speech", 640) + make_frames("silence", 4000):  # "apri chrome"
            yield f

    await play(assistant, steps())
    assert speaker.cut
    first, second = list(assistant.history)[:2]
    assert first["outcome"] == "interrupted" and first["barge_in"] == "Claudio."
    assert second["wake_word"] == "barge_in" and second["relisten"] == "Claudio."
    assert second["text"] == "apri chrome" and second["outcome"] == "ok"
    assert rec.ran == CHROME


async def test_the_name_alone_in_the_window_while_off_gets_no_beep(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    """The tray switches CLAUDIO off as the name begins: the session is not closed under it."""
    assistant, speaker, rec, r = build(
        fake_vad, vad_settings, matcher, ["che ore sono", "Claudio.", "apri chrome"]
    )
    began: list[bool] = []

    def off_as_the_name_begins() -> None:  # the wake word, then the voice in the session
        began.append(assistant.system.off)
        if len(began) == 2:
            assistant.system.apply("off")

    r.prepare = off_as_the_name_begins
    await talk(assistant, make_frames, speaker, requests=3)
    assert began[:2] == [False, False] and assistant.system.off
    assert speaker.beeps == ["wake"]  # no beep for the name
    assert rec.ran == []


class BusyStt(FakeStt):
    """FakeStt busy on the lone name until `done` is set: what is said meanwhile is held, as
    while Whisper transcribes."""

    def __init__(self, texts: list[str]) -> None:
        super().__init__(texts)
        self.done = threading.Event()

    def transcribe(self, audio: np.ndarray) -> str:
        text = super().transcribe(audio)
        if text == "Claudio.":
            self.done.wait(2)
        return text


@pytest.mark.parametrize("while_transcribing", [True, False], ids=["while transcribing", "after"])
async def test_the_request_after_the_name_alone_in_the_window_is_heard_whole(
    fake_vad, vad_settings, make_frames, matcher, while_transcribing: bool
) -> None:
    """The window is deaf to CLAUDIO's own sound; the name's beep is not: like after a real wake
    word, the request is heard over it, begun while Whisper heard the name or just after."""
    stt = BusyStt(["che ore sono", "Claudio.", "apri chrome"])
    assistant, speaker, rec, _ = build(
        fake_vad, vad_settings, matcher, stt.texts, window_s=5.0, stt=stt
    )
    assistant.own_sound.tail_ms = 400  # as shipped (echo_tail_ms)
    said: list[np.ndarray] = []  # the request's voice, all of it

    def relistened() -> bool:
        inter = assistant._interaction
        return inter is not None and "relisten" in inter.info

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in make_frames("silence", 240) + make_frames("speech", 640):
            yield f
        async for f in until(assistant, lambda: asked(assistant, speaker)):  # the window
            yield f
        name = make_frames("silence", 800) + make_frames("speech", 400)  # "Claudio."
        for f in [*name, *make_frames("silence", 480)]:
            yield f
        if while_transcribing:  # the request begins while Whisper is busy on the name
            said.extend(make_frames("speech", 320))
            for f in said:
                yield f
        stt.done.set()
        gap = said[-1] if while_transcribing else SILENCE
        for _ in range(50):  # until it listens again: the request goes on, or not begun yet
            if relistened():
                break
            if while_transcribing:
                said.append(gap)
            yield gap
        rest = make_frames("speech", 1280)  # over the name's beep and its tail
        said.extend(rest)
        for f in [*rest, *make_frames("silence", 1600)]:  # past long_end_silence_ms
            yield f

    await play(assistant, steps())
    assert assistant.history[1]["relisten"] == "Claudio."
    assert speaker.beeps[:2] == ["wake", "wake"]  # the name's own beep played
    assert len(stt.heard[2]) >= sum(map(len, said))  # none of the request was lost
    assert rec.ran == CHROME


async def test_resume_s_zero_never_resumes(fake_vad, vad_settings, make_frames, matcher) -> None:
    speaker = LongSpeaker()
    assistant, _, _, _ = build(
        fake_vad,
        vad_settings,
        matcher,
        ["che ore sono", "che giorno è oggi"],
        speaker=speaker,
        barge_in=barge(vad_settings, ["che giorno è oggi"], resume_s=0.0),
    )
    await speak_over(assistant, make_frames, speaker)
    assert speaker.cut and not any(t.startswith("Dicevo") for t in speaker.spoken)


async def test_basta_does_not_resume(fake_vad, vad_settings, make_frames, matcher) -> None:
    speaker = LongSpeaker()
    assistant, _, _, _ = build(
        fake_vad,
        vad_settings,
        matcher,
        ["che ore sono", "che giorno è oggi"],
        speaker=speaker,
        barge_in=barge(vad_settings, ["basta"]),
    )
    await speak_over(assistant, make_frames, speaker)
    assert speaker.cut and assistant._cut is None
    assert not any(t.startswith("Dicevo") for t in speaker.spoken)


# --- no "Dicevo:" after a question, nor after the answer to a doubtful hearing --


STORY = (  # no word like "giorno" or "oggi": "che giorno è oggi" would sound like its echo
    "C'era una volta un drago che viveva sulla montagna più alta della valle. Al mattino"
    " volava sopra il lago e contava le barche dei pescatori, una per una, senza mai sbagliare."
    " Una volta ne trovò una in più, tutta d'oro, e decise di seguirla."
)
QUESTION = (
    "Non è chiaro cosa intendi, amico: chi ha fatto cosa? Se parli della tesi, dimmi il titolo"
    " e ti dico cosa trovo."
)  # 30/10 14:08, the answer to "Chi ce l'ha fatta?" (said: "chiudi la chat")


def claude_says(r: LocalResponder, reply: str) -> None:
    """Claude's reply to whatever no command understands."""

    async def fallback(text: str) -> AsyncGenerator[str, None]:
        yield reply

    r.fallback = fallback


async def cut_by_a_request(
    fake_vad,
    vad_settings,
    make_frames,
    matcher,
    reply: str,
    unsure: bool = False,
    request: str = "che giorno è oggi",
) -> tuple[list[dict], LongSpeaker]:
    """A request Claude answers with `reply`, cut by `request` said over it."""
    speaker = LongSpeaker()
    assistant, _, _, r = build(
        fake_vad,
        vad_settings,
        matcher,
        ["chi ce l'ha fatta", request],
        speaker=speaker,
        barge_in=barge(vad_settings, [request]),
    )
    claude_says(r, reply)
    if unsure:  # Whisper doubted the first request (stt_unsure in metrics.jsonl)
        assistant.on_heard = r.heard
        assistant.unsure_logprob = -0.2
        assistant.stt_segments = lambda: [Segment(0.05, -0.65)]
    await speak_over(assistant, make_frames, speaker)
    assert speaker.cut
    return list(assistant.history), speaker


async def test_a_story_cut_by_a_request_goes_on(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    rows, speaker = await cut_by_a_request(fake_vad, vad_settings, make_frames, matcher, STORY)
    assert speaker.spoken[-1] == f"Dicevo: {STORY}" and rows[1]["resumed"] is True


async def test_a_story_cut_by_chiuditi_does_not_go_on(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    """21/12 13:44:31: "A presto.", then "Dicevo: Il Colosseo..." until the user said "stop"."""
    rows, speaker = await cut_by_a_request(
        fake_vad, vad_settings, make_frames, matcher, STORY, request="Claudio, chiuditi"
    )
    assert rows[1]["command"] == "shutdown" and "resumed" not in rows[1]
    assert not any(t.startswith("Dicevo") for t in speaker.spoken)


async def test_a_long_story_asking_for_more_still_goes_on(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    story = f"{STORY} Ti è piaciuta o ne vuoi un'altra?"
    rows, speaker = await cut_by_a_request(fake_vad, vad_settings, make_frames, matcher, story)
    assert speaker.spoken[-1] == f"Dicevo: {story}" and rows[1]["resumed"] is True


@pytest.mark.parametrize(
    "reply",
    [
        QUESTION,
        "Sono le 14 e 5.",  # short: an answer, not a story
    ],
)
async def test_a_question_or_a_short_answer_is_not_resumed(
    fake_vad, vad_settings, make_frames, matcher, reply: str
) -> None:
    rows, speaker = await cut_by_a_request(fake_vad, vad_settings, make_frames, matcher, reply)
    assert [r["outcome"] for r in rows[:2]] == ["interrupted", "ok"]
    assert not any(t.startswith("Dicevo") for t in speaker.spoken) and "resumed" not in rows[1]


async def test_the_answer_to_a_doubtful_hearing_is_not_resumed(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    rows, speaker = await cut_by_a_request(
        fake_vad, vad_settings, make_frames, matcher, STORY, unsure=True
    )
    assert rows[0]["stt_unsure"] is True and rows[1]["outcome"] == "ok"
    assert not any(t.startswith("Dicevo") for t in speaker.spoken) and "resumed" not in rows[1]


class StartSpeaker(LongSpeaker):
    """LongSpeaker that also keeps what it started to say, in order: one entry per reply, its
    first sentence."""

    def __init__(self) -> None:
        super().__init__()
        self.started: list[str] = []

    async def _during_sentence(self) -> None:
        if len(self.played) == 1:
            self.started.append(self.played[0])
        await super()._during_sentence()


async def test_a_resumed_story_cut_again_goes_on_again(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    # The story answers a request heard well: cut, resumed and cut again, it goes on again.
    b, c = "che ore sono", "che giorno è oggi"  # local answers: only they bring "Dicevo" back
    speaker = StartSpeaker()
    assistant, _, _, r = build(
        fake_vad,
        vad_settings,
        matcher,
        ["raccontami una storia", b, c],
        speaker=speaker,
        barge_in=barge(vad_settings, [b, c]),
    )
    replies = iter([STORY])

    async def claude(text: str) -> AsyncGenerator[str, None]:
        yield next(replies)

    r.fallback = claude
    stt = assistant.transcriber
    assert isinstance(stt, FakeStt)
    assistant.on_heard = r.heard
    clock = assistant.clock
    assert isinstance(clock, AudioClock)
    silence = np.zeros(1280, dtype=np.int16)

    async def until(done: Callable[[], bool], frames: bool = True) -> AsyncIterator[np.ndarray]:
        for _ in range(400):
            if done():
                return
            if frames:
                clock.t += 0.08
                yield silence
            await asyncio.sleep(0.005)
        raise AssertionError("never reached")

    async def said(kind: str, ms: int, pause: float = 0.001) -> AsyncIterator[np.ndarray]:
        for f in make_frames(kind, ms):
            clock.t += 0.08
            yield f
            await asyncio.sleep(pause)

    async def gen() -> AsyncIterator[np.ndarray]:
        for part in (
            said("silence", 240, 0),
            said("speech", 640, 0),  # A: "raccontami una storia"
            until(lambda: assistant.state is State.SPEAKING),
            said("speech", 480),  # B over the story
            said("silence", 800),
            until(lambda: len(speaker.started) >= 2),  # B's answer
            until(lambda: len(speaker.started) >= 3 and assistant.state is State.SPEAKING, False),
            said("speech", 480),  # C over "Dicevo: ..."
            said("silence", 800),
            said("silence", 4800, 0.005),
        ):
            async for frame in part:
                yield frame

    await assistant.run(gen())
    assert [t[:7] for t in speaker.started].count("Dicevo:") == 2


async def test_noise_over_the_reply_only_lowers_it_for_a_moment(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    speaker = LongSpeaker()
    assistant, _, _, _ = build(
        fake_vad,
        vad_settings,
        matcher,
        ["che ore sono"],
        window_s=0.0,
        speaker=speaker,
        barge_in=barge(vad_settings, ["eh"]),
    )
    await speak_over(assistant, make_frames, speaker)
    assert not speaker.cut
    assert speaker.ducks == [0.3, None]
    assert [r["outcome"] for r in assistant.history] == ["ok"]


async def test_a_quiet_voice_over_the_reply_is_not_even_transcribed(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    speaker = LongSpeaker()
    heard: list[str] = []
    b = barge(vad_settings, ["che giorno è oggi"], min_dbfs=0.0)  # nothing is that loud
    transcribe = b.transcribe
    b.transcribe = lambda audio: heard.append("x") or transcribe(audio)
    assistant, _, _, _ = build(
        fake_vad, vad_settings, matcher, ["che ore sono"], window_s=0.0, speaker=speaker, barge_in=b
    )
    await speak_over(assistant, make_frames, speaker)
    assert not speaker.cut and heard == [] and speaker.ducks == []


async def test_stop_mode_cuts_the_reply_as_soon_as_a_voice_starts(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    speaker = LongSpeaker()
    assistant, _, _, _ = build(
        fake_vad,
        vad_settings,
        matcher,
        ["che ore sono", "che giorno è oggi"],
        speaker=speaker,
        barge_in=barge(vad_settings, [], mode="stop"),  # Whisper is not even asked
    )
    await speak_over(assistant, make_frames, speaker)
    assert speaker.cut and speaker.ducks == [None]
    rows = list(assistant.history)
    assert rows[0]["barge_in"] == "voice" and rows[1]["wake_word"] == "barge_in"
    assert rows[1]["text"] == "che giorno è oggi"


async def test_confirm_mode_does_not_lower_the_reply(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    speaker = LongSpeaker()
    assistant, _, _, _ = build(
        fake_vad,
        vad_settings,
        matcher,
        ["che ore sono", "che giorno è oggi"],
        speaker=speaker,
        barge_in=barge(vad_settings, ["che giorno è oggi"], mode="confirm"),
    )
    await speak_over(assistant, make_frames, speaker)
    assert speaker.cut and speaker.ducks == [None]


def test_the_reply_echo_is_not_a_request(fake_vad, vad_settings, matcher) -> None:
    assistant, _, _, _ = build(fake_vad, vad_settings, matcher, ["x"])
    assistant._reply_parts = ["Sono le 14 ", "e 5, capo."]
    assert not assistant._is_talking_to_me("sono le 14 e 5")
    assert assistant._is_talking_to_me("aspetta, che giorno è oggi?")
    assert assistant._is_talking_to_me("Claudio")  # the name alone
    assert not assistant._is_talking_to_me("eh")
    assert not assistant._is_talking_to_me("")
    # The user's log, 25/10: Whisper wrote a noise as "Mm-hmm." and it stopped the story.
    assert not assistant._is_talking_to_me("Mm-hmm.")
    assert not assistant._is_talking_to_me("Ehm, mh.")


# --- a longer pause closes a longer phrase ------------------------------------------------


def test_a_long_phrase_gets_a_longer_pause(fake_vad, vad_settings, make_frames) -> None:
    settings = vad_settings.model_copy(update={"long_end_silence_ms": 800, "long_after_s": 1.5})
    ep = Endpointer(fake_vad, settings)
    events = [ep.process(f) for f in make_frames("speech", 640) + make_frames("silence", 480)]
    assert EndpointEvent.END in events  # a command: 0.4 s of pause is enough

    ep.reset()
    events = [ep.process(f) for f in make_frames("speech", 2000) + make_frames("silence", 560)]
    assert EndpointEvent.END not in events  # a question: a short pause to think
    events = [ep.process(f) for f in make_frames("speech", 400) + make_frames("silence", 960)]
    assert EndpointEvent.END in events
    assert len(ep.audio()) > 16000 * 2.4


def test_resume_continues_a_phrase_already_begun(fake_vad, vad_settings, make_frames) -> None:
    ep = Endpointer(fake_vad, vad_settings)
    start = np.concatenate(make_frames("speech", 480)).astype(np.float32) / 32768.0
    ep.resume(start)
    assert ep.started
    assert ep.stats()["speech_dbfs"] > -20  # its level counts (not "too far away")
    events = [ep.process(f) for f in make_frames("silence", 480)]
    assert EndpointEvent.END in events and EndpointEvent.TIMEOUT not in events
    assert len(ep.audio()) >= len(start)


def test_player_lowers_only_replies(monkeypatch) -> None:
    import claudio.audio.player as player_module

    written: list[np.ndarray] = []

    class Stream:
        def write(self, data: np.ndarray) -> None:
            written.append(data)

    p = player_module.AudioPlayer(10000, device=0)
    p._stream = Stream()
    p.gain = 0.5
    p.write(np.full(2000, 1000, np.int16), cancel=threading.Event())
    assert all(int(chunk.max()) == 500 for chunk in written)
    written.clear()
    p.write(np.full(2000, 1000, np.int16))  # a beep: never lowered
    assert int(written[0].max()) == 1000


async def test_a_phrase_over_the_reply_does_not_move_the_gain(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    """Said over the reply, louder and with its echo: the automatic gain ignores it
    (25/10: the gain fell to +0 dB after one and the next requests came in at -42 dBFS)."""

    class Level:
        gain_db = 0.0

        def __init__(self) -> None:
            self.seen: list[dict] = []

        def observe(self, stats) -> None:
            self.seen.append(dict(stats))

    speaker = LongSpeaker()
    assistant, _, _, _ = build(
        fake_vad,
        vad_settings,
        matcher,
        ["che ore sono", "che giorno è oggi"],
        speaker=speaker,
        barge_in=barge(vad_settings, ["che giorno è oggi"]),
    )
    level = Level()
    assistant.level = level
    await speak_over(assistant, make_frames, speaker)
    wakes = [r["wake_word"] for r in assistant.history]
    assert "barge_in" in wakes and len(level.seen) == wakes.index("barge_in")


# --- 26/10: CLAUDIO's own voice from the speakers is not a request -----------------------


async def test_needs_name_ignores_a_request_without_the_name(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    speaker = LongSpeaker()
    assistant, _, _, _ = build(
        fake_vad,
        vad_settings,
        matcher,
        ["che ore sono"],
        window_s=0.0,
        speaker=speaker,
        barge_in=barge(vad_settings, ["aspetta, raccontami una barzelletta"], needs_name=True),
    )
    await speak_over(assistant, make_frames, speaker)
    assert not speaker.cut
    assert [r["outcome"] for r in assistant.history] == ["ok"]


async def test_needs_name_takes_a_request_with_the_name(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    speaker = LongSpeaker()
    assistant, _, _, _ = build(
        fake_vad,
        vad_settings,
        matcher,
        ["che ore sono", "Claudio, che giorno è oggi"],
        speaker=speaker,
        barge_in=barge(vad_settings, ["Claudio, che giorno è oggi"], needs_name=True),
    )
    await speak_over(assistant, make_frames, speaker)
    assert speaker.cut
    second = list(assistant.history)[1]
    assert second["wake_word"] == "barge_in" and second["outcome"] == "ok"


def test_needs_name_still_lets_basta_and_commands_through(fake_vad, vad_settings, matcher) -> None:
    assistant, _, _, _ = build(
        fake_vad, vad_settings, matcher, ["x"], barge_in=barge(vad_settings, [], needs_name=True)
    )
    assistant._reply_parts = ["Sono le 14 ", "e 5, capo."]
    assert assistant._is_talking_to_me("Claudio, che giorno è oggi?")
    assert assistant._is_talking_to_me("canzone successiva")  # a local command
    assert not assistant._is_talking_to_me("aspetta, raccontami una barzelletta")


def test_a_misheard_echo_is_not_a_request(fake_vad, vad_settings, matcher) -> None:
    """The user's log 26/10 19:41: Whisper turned the reply's echo into new words."""
    speaker = FakeSpeaker()
    assistant, _, _, _ = build(
        fake_vad, vad_settings, matcher, ["x"], speaker=speaker, barge_in=barge(vad_settings, [])
    )
    speaker.played = ["Sono le 19 e 42.", "la storia dell'universo è in linea."]
    assistant._reply_parts = speaker.played[:]
    assert not assistant._is_talking_to_me("Se non le diciamo")
    assert not assistant._is_talking_to_me("dell'università e lì")
    assert assistant._is_talking_to_me("aspetta, che giorno è oggi?")


async def test_the_echo_in_the_conversation_window_is_dropped(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    assistant, speaker, _, _ = build(
        fake_vad,
        vad_settings,
        matcher,
        ["che ore sono", "Se non le quattordici e cinque"],
        barge_in=barge(vad_settings, []),
    )
    await talk(assistant, make_frames, speaker, requests=2)
    assert speaker.spoken == ["Sono le 14 e 5."]  # its own echo got no answer
    rows = list(assistant.history)
    assert [r["outcome"] for r in rows] == ["ok", "conversation_end"]


class UnderstandsOnly:
    """A responder that understands exactly the phrases it is given."""

    awaiting = False
    answer_expected = False

    def __init__(self, *phrases: str) -> None:
        self.phrases = set(phrases)

    def understands(self, text: str, memory: bool = True) -> bool:
        return text in self.phrases


def echo_before_name(
    fake_vad,
    vad_settings,
    matcher,
    text: str,
    wake_word: str = BARGE_IN,
    understands=(),
    reply: str = "Ciao anche a te! Come posso aiutarti?",
    awaiting: bool = False,
    relistened: bool = False,
):
    """What `_drop_echo_before_name` makes of `text`, said over `reply` to a responder that
    understands only `understands`."""
    speaker = FakeSpeaker()
    assistant, _, _, _ = build(
        fake_vad, vad_settings, matcher, ["x"], speaker=speaker, barge_in=barge(vad_settings, [])
    )
    speaker.played = [reply]
    assistant._said = reply
    assistant.responder = UnderstandsOnly(*understands)  # type: ignore[assignment]
    assistant.responder.awaiting = awaiting  # type: ignore[attr-defined]
    inter = Interaction(clock=assistant.clock, info={"wake_word": wake_word})
    if relistened:
        inter.info["relisten"] = "Claudio."
    return assistant._drop_echo_before_name(text, inter), inter.info


async def test_a_request_over_the_reply_drops_the_echo_before_the_name(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    speaker = LongSpeaker()
    assistant, _, rec, _ = build(
        fake_vad,
        vad_settings,
        matcher,
        ["che ore sono", "Sono le 14 e 5. Ehi Claudio.", "apri chrome"],
        speaker=speaker,
        barge_in=barge(vad_settings, ["Claudio."]),
    )

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in make_frames("silence", 240) + make_frames("speech", 640):
            yield f
        async for f in until(assistant, lambda: assistant.state is State.SPEAKING):
            yield f
        for f in make_frames("speech", 480) + make_frames("silence", 800):
            yield f
        async for f in until(assistant, lambda: speaker.beeps == ["wake", "wake"]):
            yield f
        for f in make_frames("speech", 640) + make_frames("silence", 4000):  # "apri chrome"
            yield f

    await play(assistant, steps())
    second = list(assistant.history)[1]
    assert second["wake_word"] == "barge_in" and second["echo_before_name"] == "Sono le 14 e 5."
    assert second["relisten"] == "Ehi Claudio."  # nothing of the echo reaches Claude
    assert second["text"] == "apri chrome" and rec.ran == CHROME


def test_words_before_the_name_the_reply_did_not_say_stay(fake_vad, vad_settings, matcher) -> None:
    text = "Scusa, Claudio, che tempo fa?"
    kept, info = echo_before_name(fake_vad, vad_settings, matcher, text)
    assert kept == text and "echo_before_name" not in info


def test_the_echo_after_the_name_is_left_alone(fake_vad, vad_settings, matcher) -> None:
    text = "Claudio, come posso aiutarti?"
    kept, info = echo_before_name(fake_vad, vad_settings, matcher, text)
    assert kept == text and "echo_before_name" not in info


def test_only_a_request_born_from_an_interruption_drops_the_echo(
    fake_vad, vad_settings, matcher
) -> None:
    text = "Ciao anche a te. Ehi Claudio."
    for wake_word in ("hey_claudio", CONVERSATION, FOLLOW_UP):
        kept, info = echo_before_name(fake_vad, vad_settings, matcher, text, wake_word)
        assert kept == text and "echo_before_name" not in info
    kept, info = echo_before_name(fake_vad, vad_settings, matcher, text)
    assert kept == "Ehi Claudio." and info["echo_before_name"] == "Ciao anche a te."


def test_the_echo_before_the_name_never_makes_a_local_command(
    fake_vad, vad_settings, matcher
) -> None:
    chrome = "Vuoi che apra Chrome?"
    whole = "Apri Chrome, ehi Claudio."
    kept, _ = echo_before_name(
        fake_vad, vad_settings, matcher, whole, understands=[whole], reply=chrome
    )
    assert kept == whole  # a command today stays as it is
    text = "Ciao anche a te. Claudio, apri chrome"
    kept, _ = echo_before_name(
        fake_vad, vad_settings, matcher, text, understands=["Claudio, apri chrome"]
    )
    assert kept == text  # only the cut would be a command: no cut, Claude gets it all
    kept, _ = echo_before_name(fake_vad, vad_settings, matcher, text)
    assert kept == "Claudio, apri chrome"  # no local command either way: the cut is made


def test_the_name_alone_after_the_cut_needs_a_greeting_before_it(
    fake_vad, vad_settings, matcher
) -> None:
    text = "Raccontami una barzelletta, Claudio."
    reply = "Vuoi che ti racconti una barzelletta?"
    kept, info = echo_before_name(fake_vad, vad_settings, matcher, text, reply=reply)
    assert kept == text and "echo_before_name" not in info  # the request goes to Claude whole
    text = "Ciao anche a te. Claudio Rossi, il vicino di casa. Ciao."
    kept, _ = echo_before_name(fake_vad, vad_settings, matcher, text)
    assert kept == "Claudio Rossi, il vicino di casa. Ciao."  # more than the name is left: cut


def test_a_phrase_heard_again_after_the_relisten_is_not_cut(
    fake_vad, vad_settings, matcher
) -> None:
    text = "Ciao anche a te. Ehi Claudio."
    kept, info = echo_before_name(fake_vad, vad_settings, matcher, text, relistened=True)
    assert kept == text and "echo_before_name" not in info


def test_an_answer_to_an_open_question_is_not_cut(fake_vad, vad_settings, matcher) -> None:
    text = "No, Claudio, aspetta."
    reply = "Sposto nome.txt in Download. Confermi?"
    kept, info = echo_before_name(fake_vad, vad_settings, matcher, text, reply=reply, awaiting=True)
    assert kept == text and "echo_before_name" not in info


async def test_the_request_after_the_relisten_keeps_the_second_opinion(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    """The relisten audio is new, with no echo: only the cut phrase goes without."""
    speaker = LongSpeaker()
    assistant, _, _, _ = build(
        fake_vad,
        vad_settings,
        matcher,
        ["che ore sono", "Sono le 14 e 5. Ehi Claudio.", "alza un pochino"],
        speaker=speaker,
        barge_in=barge(vad_settings, ["Claudio."]),
    )
    asked: list[str] = []

    async def recover(audio, text, inter):
        asked.append(text)

    assistant._may_recover = lambda decision, heard: True  # type: ignore[method-assign]
    assistant._recover_command = recover  # type: ignore[method-assign]

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in make_frames("silence", 240) + make_frames("speech", 640):
            yield f
        async for f in until(assistant, lambda: assistant.state is State.SPEAKING):
            yield f
        for f in make_frames("speech", 480) + make_frames("silence", 800):
            yield f
        async for f in until(assistant, lambda: speaker.beeps == ["wake", "wake"]):
            yield f
        for f in make_frames("speech", 640) + make_frames("silence", 4000):
            yield f

    await play(assistant, steps())
    assert "alza un pochino" in asked


async def test_a_cut_phrase_gets_no_second_opinion(fake_vad, vad_settings, matcher) -> None:
    """The second opinion works on all the audio, the echo too: it could make a command."""
    assistant, _, _, _ = build(fake_vad, vad_settings, matcher, ["x"])
    asked: list[str] = []

    async def recover(*args, **kwargs):
        asked.append("recover")

    assistant._may_recover = lambda decision, heard: True  # type: ignore[method-assign]
    assistant._recover_command = recover  # type: ignore[method-assign]
    inter = Interaction(
        clock=assistant.clock,
        info={"wake_word": BARGE_IN, "echo_before_name": "Ciao anche a te."},
    )
    await assistant._decide(np.zeros(16000, dtype=np.int16), "Ehi Claudio, alza", inter, [])
    assert asked == []


async def test_a_cut_phrase_dropped_as_noise_gets_no_guess(fake_vad, vad_settings, matcher) -> None:
    """The cut rest (4 words or fewer) with the whole phrase's unsure segments is dropped as
    noise: Haiku's guess must not turn it into a command (the request is lost, with a beep)."""
    assistant, _, _, _ = build(fake_vad, vad_settings, matcher, ["x"])
    reply = "Certo, te lo apro subito."
    text, info = echo_before_name(
        fake_vad, vad_settings, matcher, f"{reply} Claudio, cromo veloce.", reply=reply
    )
    assert text == "Claudio, cromo veloce." and "echo_before_name" in info
    assistant.intake.noise = NoiseSettings()
    asked: list[str] = []

    async def guess(doubt):
        asked.append(doubt.text)
        return Recovery(Verdict.ACT, said="apri chrome")

    assistant.guess = guess  # type: ignore[assignment]
    inter = Interaction(clock=assistant.clock, info={"wake_word": BARGE_IN, **info})
    decision = await assistant._decide(
        np.zeros(16000, dtype=np.int16), text, inter, [Segment(0.7, -1.2)]
    )
    assert asked == []
    assert decision.kind is not Kind.ANSWER or decision.text != "apri chrome"


async def test_the_window_starts_deaf_but_still_hears_the_next_request(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    assistant, speaker, _, _ = build(
        fake_vad, vad_settings, matcher, ["che ore sono", "che giorno è oggi"]
    )
    assistant.own_sound.tail_ms = 300
    await talk(assistant, make_frames, speaker, requests=2)
    assert len(speaker.spoken) == 2
    assert [r["outcome"] for r in assistant.history][:2] == ["ok", "ok"]


def test_echo_settings_are_shipped() -> None:
    """The answer tail as the user chose it after the 16/11 measurement: 200 ms with the monitor and
    with any output never measured, 0 with the PULSE 3D headset."""
    c = load_settings().conversation
    assert c.barge_in_needs_name and c.echo_similarity == 70.0 and c.echo_tail_ms == 400
    assert c.answer_echo_tail_ms == 200
    assert c.answer_echo_tail_by_output == {"Wireless Stereo Headset": 0}
    default = ConversationSettings()
    assert default.answer_echo_tail_ms == 200 and default.answer_echo_tail_by_output == {}
    # 26/11: a phrase taken for echo more than 6 dB over the reply's echo never sets the level
    assert c.echo_level_margin_db == 6.0 and default.echo_level_margin_db is None


def test_the_shipped_duck_volumes() -> None:
    """26/11: 0.3 for every pair, 0.15 on the webcam with the monitor; none in the code."""
    c = load_settings().conversation
    assert c.duck_volume == 0.3 and c.duck_volume_by_pair == [("C270", "Odyssey G80SD", 0.15)]
    assert ConversationSettings().duck_volume_by_pair == []


@pytest.mark.parametrize(
    "pairs",
    [
        [(" ", "Odyssey", 0.15)],
        [("C270", "", 0.15)],
        [("C270", "Odyssey", 1.5)],
        [("C270", "Odyssey", -0.1)],
    ],
)
def test_a_duck_pair_is_checked(pairs: list[tuple[str, str, float]]) -> None:
    """A blank name would match every microphone or output; a volume is 0-1."""
    with pytest.raises(ValueError, match="duck_volume_by_pair"):
        ConversationSettings(duck_volume_by_pair=pairs)


def test_the_shipped_echo_levels() -> None:
    """30/11: -24 dBFS expected on the webcam with the monitor; none in the code."""
    from tests.unit.test_own_sound import MONITOR, WEBCAM_MIC

    assert load_settings().conversation.echo_level_by_pair == [("C270", "Odyssey G80SD", -24.0)]
    # 22/12: what AEC3 leaves of it, while it works.
    assert load_settings().echo.echo_level_by_pair == [("C270", "Odyssey G80SD", -30.0)]
    assert ConversationSettings().echo_level_by_pair == []
    assert "C270".casefold() in WEBCAM_MIC.casefold()
    assert "Odyssey G80SD".casefold() in MONITOR.casefold()


@pytest.mark.parametrize(
    "pairs",
    [
        [(" ", "Odyssey", -24.0)],
        [("C270", "", -24.0)],
        [("C270", "Odyssey", 1.0)],
        [("C270", "Odyssey", -61.0)],
    ],
)
def test_an_echo_pair_is_checked(pairs: list[tuple[str, str, float]]) -> None:
    """A blank name would match every microphone or output; a level is -60 to 0 dBFS."""
    with pytest.raises(ValueError, match="echo_level_by_pair"):
        ConversationSettings(echo_level_by_pair=pairs)
    with pytest.raises(ValueError, match="echo_level_by_pair"):
        EchoSettings(echo_level_by_pair=pairs)


@pytest.mark.parametrize("tails", [{" ": 0}, {"Headset": -1}, {"Headset": 2001}])
def test_an_answer_tail_by_output_is_checked(tails: dict[str, int]) -> None:
    """A blank name would match every output; a tail is 0-2000 ms like answer_echo_tail_ms."""
    with pytest.raises(ValueError, match="answer_echo_tail_by_output"):
        ConversationSettings(answer_echo_tail_by_output=tails)


async def test_once_its_echo_is_known_the_reply_stops_lowering_itself(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    """With speakers every echo lowered the reply until Whisper had listened: once a phrase
    was the echo, voices no louder than it wait for Whisper at full volume."""
    speaker = LongSpeaker()
    assistant, _, _, _ = build(
        fake_vad,
        vad_settings,
        matcher,
        ["che ore sono"],
        window_s=0.0,
        speaker=speaker,
        barge_in=barge(vad_settings, ["Sono le 14 e 5."]),
    )
    await speak_over(assistant, make_frames, speaker)
    assert assistant._echo_dbfs is not None  # learnt from the first echo
    assert speaker.ducks == [0.3, None]  # that one still lowered it
    assert assistant._sounds_like_echo(assistant.barge_in)
    assistant._echo_dbfs = float("-inf")  # any voice is louder: lowered at once again
    assert not assistant._sounds_like_echo(assistant.barge_in)


# --- 28/10: CLAUDIO's own beeps and a "stop" lost in the echo ----------------------------


async def test_the_wake_word_does_not_hear_claudios_own_sounds(
    fake_vad, vad_settings, matcher
) -> None:
    """28/10: the low beep that ends a conversation woke the "claudio" model."""
    assistant, _, _, _ = build(fake_vad, vad_settings, matcher, ["x"])
    assistant.own_sound.tail_ms = 400
    frame = np.zeros(1280, dtype=np.int16)  # 80 ms
    assistant._beep("cancel")  # a beep is playing
    await assistant.handle_frame(frame)
    await assistant.wait_idle()  # the beep is over: its tail
    for _ in range(5):  # 400 ms
        await assistant.handle_frame(frame)
    assert assistant.wake.calls == 0
    await assistant.handle_frame(frame)
    assert assistant.wake.calls == 1  # then the wake word listens again
    assert assistant.wake.resets == 1  # starting clean, without the beep in its buffer


async def test_a_stop_mixed_with_the_echo_still_stops(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    speaker = LongSpeaker()
    assistant, _, _, _ = build(
        fake_vad,
        vad_settings,
        matcher,
        ["che ore sono"],
        speaker=speaker,
        barge_in=barge(vad_settings, ["Sono le 14 stop e 5"], needs_name=True),
    )
    await speak_over(assistant, make_frames, speaker)
    assert speaker.cut
    assert assistant.history[0]["outcome"] == "interrupted"


def test_a_stop_word_the_reply_says_is_not_a_stop(fake_vad, vad_settings, matcher) -> None:
    assistant, _, _, _ = build(fake_vad, vad_settings, matcher, ["x"])
    assistant._reply_parts = ["Non serve a niente, capo."]
    assert not assistant._says_stop("non serve a niente")  # its own echo
    assert assistant._says_stop("non serve basta")
    assert not assistant._says_stop("che ore sono")
    assistant._reply_parts = ["Chiama StopAllTasks()."]  # the voice says it in three words
    assert not assistant._says_stop("chiama stop all tasks")


@pytest.mark.parametrize("mode", ["duck", "stop"])
async def test_a_voice_no_louder_than_the_echo_waits_for_whisper(
    fake_vad, vad_settings, make_frames, matcher, mode: str
) -> None:
    heard: list[int] = []
    speaker = LongSpeaker()
    b = barge(vad_settings, ["eh"], mode=mode)
    transcribe = b.transcribe
    b.transcribe = lambda audio: heard.append(1) or transcribe(audio)
    assistant, _, _, _ = build(
        fake_vad, vad_settings, matcher, ["che ore sono"], window_s=0.0, speaker=speaker, barge_in=b
    )

    def echo_known() -> bool:
        assistant._echo_dbfs = 0.0  # no voice is louder than this echo (set once it sounds)
        return True

    await speak_over(assistant, make_frames, speaker, ready=echo_known)
    assert heard and not speaker.cut
    assert speaker.ducks == [None]  # only Whisper's verdict: never lowered, never stopped


async def test_the_barge_in_listener_goes_on_after_its_timeout(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    """WHILE_SPEAKING_S is an hour, not forever: a listener left timed out hears nothing more."""
    speaker = LongSpeaker()
    b = barge(vad_settings, ["Basta!"])
    assistant, _, _, _ = build(fake_vad, vad_settings, matcher, ["x"], speaker=speaker, barge_in=b)
    assistant._set_state(State.SPEAKING)
    b.endpointer.reset(timeout_s=0.16)
    frames = make_frames("silence", 320) + make_frames("speech", 480) + make_frames("silence", 800)
    for frame in frames:
        await assistant.handle_frame(frame)
    await assistant.wait_idle()
    assert speaker.cut


# --- the real speaker: it starts with the reply still arriving and stops halfway --------------


class QuietPlayer(SlowPlayer):
    """Also what the assistant reads of a real player."""

    def queued_s(self) -> float:
        return 0.0


class WrittenSynth(Synth):
    """Keeps what it was asked to say, in order."""

    def __init__(self) -> None:
        self.said: list[str] = []

    def synthesize(self, text: str) -> np.ndarray:
        self.said.append(text)
        return super().synthesize(text)


async def test_a_story_cut_with_the_real_speaker_goes_on_from_the_sentence_it_was_saying(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    """The speaker starts on the first sentence with the rest still arriving, the fake as the
    real one: this reply cannot end before it is cut, so reaching the cut means the barge-in
    listened from the first audio on. Its last
    words arrive once the next phrase is transcribed: the router waits for them, or they
    would write in the next request's route. No assertion on the first row's "reply": a cut
    reply can lose it (known bug, the speaker does not close its stream)."""
    first = "C'era una volta un drago che viveva sulla montagna più alta della valle."
    second = (
        "Al mattino volava sopra il lago e contava le barche dei pescatori, una per una,"
        " senza mai sbagliare."
    )
    third = "Una volta ne trovò una in più, tutta d'oro, e decise di seguirla."
    synth = WrittenSynth()
    speaker = StreamingSpeaker(synth, QuietPlayer())  # type: ignore[arg-type]
    assistant, _, _, r = build(
        fake_vad,
        vad_settings,
        matcher,
        ["raccontami una storia", "che giorno è oggi"],
        window_s=0.0,
        speaker=speaker,
        barge_in=barge(vad_settings, ["che giorno è oggi"]),
    )

    stt = assistant.transcriber
    assert isinstance(stt, FakeStt)

    async def claude(text: str) -> AsyncGenerator[str, None]:
        yield f"{first} {second} "
        for _ in range(1000):
            if len(stt.heard) == 2:
                break
            await asyncio.sleep(0.005)
        yield third

    r.fallback = claude
    r.fallback_info = lambda: {"model": "the reply that was cut"}
    await speak_over(assistant, make_frames, speaker, ready=lambda: len(speaker.played) == 2)
    first_row, second_row = assistant.history
    assert (first_row["outcome"], second_row["outcome"]) == ("interrupted", "ok")
    assert second_row["reply"] == "Oggi è domenica 18 ottobre 2026."
    assert second_row["resumed"] is True and "model" not in second_row
    assert synth.said[:3] == [first, second, "Oggi è domenica 18 ottobre 2026."]
    assert " ".join(synth.said[3:]) == f"Dicevo: {second} {third}"
    assert assistant.state is State.IDLE


async def test_a_reply_still_arriving_stops_when_the_phrase_that_cut_it_is_dropped(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    stopped: list[bool] = []
    speaker = StreamingSpeaker(Synth(), QuietPlayer())  # type: ignore[arg-type]
    assistant, _, _, r = build(
        fake_vad,
        vad_settings,
        matcher,
        ["raccontami una storia", ""],  # Whisper finds nothing in what took over
        window_s=0.0,
        speaker=speaker,
        barge_in=barge(vad_settings, ["che giorno è oggi"]),
    )

    async def claude(text: str) -> AsyncGenerator[str, None]:
        yield "C'era una volta un drago. "
        try:
            await asyncio.Event().wait()  # the rest never comes: only a cancel ends this
        finally:
            stopped.append(True)

    r.fallback = claude
    await speak_over(assistant, make_frames, speaker)
    assert [row["outcome"] for row in assistant.history] == ["interrupted", "empty"]
    assert stopped == [True] and assistant._cut is None


@pytest.mark.parametrize(
    ("piece", "mark"),
    [("Hey Claudio.", "relisten"), ("Dimmi...", "continued_from")],
)
async def test_a_cut_reply_waits_for_the_request_said_in_two_phrases(
    fake_vad, vad_settings, make_frames, matcher, piece: str, mark: str
) -> None:
    """What took over was only the name, or left halfway: still the same request, so the reply
    it cut goes on after its answer."""
    speaker = LongSpeaker()
    assistant, _, _, r = build(
        fake_vad,
        vad_settings,
        matcher,
        ["chi ce l'ha fatta", piece, "che giorno è oggi"],
        window_s=0.0,
        speaker=speaker,
        barge_in=barge(vad_settings, ["che giorno è oggi"]),
    )
    claude_says(r, STORY)
    assistant.continue_s = 2.0
    assistant.intake.continue_incomplete = True
    clock = assistant.clock
    assert isinstance(clock, AudioClock)
    silence = np.zeros(1280, dtype=np.int16)

    def listening_for_the_rest() -> bool:
        inter = assistant._interaction
        return assistant.state is State.LISTENING and inter is not None and mark in inter.info

    async def until(done: Callable[[], bool]) -> AsyncIterator[np.ndarray]:
        for _ in range(400):
            if done():
                return
            clock.t += 0.08
            yield silence
            await asyncio.sleep(0.005)
        raise AssertionError("never reached")

    async def said(kind: str, ms: int) -> AsyncIterator[np.ndarray]:
        for f in make_frames(kind, ms):
            clock.t += 0.08
            yield f
            await asyncio.sleep(0.001)

    async def gen() -> AsyncIterator[np.ndarray]:
        for part in (
            said("silence", 240),
            said("speech", 640),
            until(lambda: assistant.state is State.SPEAKING),
            said("speech", 480),  # takes over
            said("silence", 800),
            until(listening_for_the_rest),
            said("speech", 640),  # the rest of the request
            said("silence", 1200),
        ):
            async for frame in part:
                yield frame

    await assistant.run(gen())
    second = assistant.history[1]
    assert mark in second and second["text"] == "che giorno è oggi" and second["resumed"] is True
    assert speaker.spoken[-1] == f"Dicevo: {STORY}"


async def test_a_phrase_heard_while_whisper_is_busy_waits_its_turn(
    fake_vad, vad_settings, matcher
) -> None:
    """28/10: with the echo keeping Whisper busy, a phrase said meanwhile was dropped."""
    gate = threading.Event()
    heard: list[int] = []

    def transcribe(audio: np.ndarray) -> str:
        heard.append(len(audio))
        if len(heard) == 1:
            gate.wait(2)
            return "Sono le 14 e 5."  # the echo
        return "basta"

    speaker = LongSpeaker()
    b = barge(vad_settings, [])
    b.transcribe = transcribe
    assistant, _, _, _ = build(fake_vad, vad_settings, matcher, ["x"], speaker=speaker, barge_in=b)
    assistant._set_state(State.SPEAKING)
    assistant._reply_parts = ["Sono le 14 e 5."]
    one = np.ones(1600, dtype=np.float32)
    assistant._start_barge_check(one, b, -20.0)
    await asyncio.sleep(0.05)
    assistant._barge_pending = (one, -20.0)  # what _on_barge_frame keeps while busy
    gate.set()
    for _ in range(100):
        if speaker.cut:
            break
        await asyncio.sleep(0.01)
    assert heard == [1600, 1600] and speaker.cut


@pytest.mark.parametrize(("said", "takeover"), [("che giorno è oggi", True), ("basta", False)])
async def test_only_a_phrase_over_the_reply_keeps_claudes_question_armed(
    fake_vad, vad_settings, make_frames, matcher, said: str, takeover: bool
) -> None:
    speaker = LongSpeaker()
    assistant, _, _, r = build(
        fake_vad,
        vad_settings,
        matcher,
        ["che ore sono", said],
        speaker=speaker,
        barge_in=barge(vad_settings, [said], resume_min_chars=0),
    )
    seen: list[dict[str, bool]] = []
    real = r.cancel_pending

    def spy(silence: bool = False, cut: bool = False, takeover: bool = False) -> None:
        seen.append({"cut": cut, "takeover": takeover})
        real(silence=silence, cut=cut, takeover=takeover)

    r.cancel_pending = spy  # type: ignore[method-assign]
    await speak_over(assistant, make_frames, speaker)
    assert (seen[0]["takeover"], seen[0]["cut"]) == (takeover, not takeover)


# --- an answer said over the question ------------------------------------------

ASKED = ("Chiudo Blocco note.", "Confermi?")  # "chiudi la finestra" asks it in two pieces


class PieceSpeaker(FakeSpeaker):
    """The pieces named in `held` each play until the test lets them end (next()): what the
    microphone hears meanwhile is heard over that piece. Any other piece ends at once."""

    def __init__(self, *held: str) -> None:
        super().__init__()
        self.held = set(held)
        self.interrupted = False
        self._go = asyncio.Event()

    def next(self) -> None:
        self._go.set()

    def interrupt(self) -> None:
        self.interrupted = True
        super().interrupt()
        self._go.set()

    async def _during_sentence(self) -> None:
        if self.played[-1] in self.held:
            await self._go.wait()
            self._go.clear()


def asking(
    fake_vad,
    vad_settings,
    matcher: CommandMatcher,
    stt: HeardStt,
    over: list[str],
    held: tuple[str, ...] = ASKED,
    output: str = MONITOR,
    **kwargs,
) -> tuple[Assistant, PieceSpeaker, Recorder, list[np.ndarray]]:
    """The user asks for an action into the headset's microphone boosted by GAIN_DB; the reply comes
    out of `output` (by default the monitor: a pair with a measured echo). The listener over the
    reply is the shipped one (a new request over it needs the name) and its Whisper writes `over`,
    phrase by phrase; the answer window is deaf for 7 frames. Also returns the audio that Whisper
    over the reply heard."""
    speaker = PieceSpeaker(*held)
    speaker.output_name = output
    listener = barge_listener()
    listener.needs_name = True
    written, heard = iter(over), []

    def transcribe(audio: np.ndarray) -> str:
        heard.append(audio)
        return next(written, "")

    listener.transcribe = transcribe
    assistant, _, rec = assistant_for(
        fake_vad,
        vad_settings,
        matcher,
        stt,
        FakeWake({3}),
        speaker=speaker,
        barge_in=listener,
        level=named_gain(HEADSET_MIC, GAIN_DB),
        input_gain_db=GAIN_DB,
        voice_meter=voice_by_level,
        answer_echo_tail_ms=80 * 7 - 160,
        **kwargs,
    )
    assistant.intake.noise = NoiseSettings()
    return assistant, speaker, rec, heard


async def over_the_question(
    assistant: Assistant,
    speaker: PieceSpeaker,
    pieces: list[list[np.ndarray]],
    after: list[np.ndarray],
    at_after: Mapping[int, Callable[[], object]] | None = None,
    request: list[np.ndarray] | None = None,
) -> AsyncIterator[np.ndarray]:
    """The request (`request`, by default the user's loud voice); then, piece by piece of the
    reply, what the microphone heard while it played (`pieces`); the reply ends and, once
    Claudio listens again (the answer window, or the rest of a phrase that took over), `after`.
    `at_after`: what to do before that frame."""
    for f in several(SILENCE, 3) + (request or several(VOICE, 10)):
        yield f
    for n, frames in enumerate(pieces, start=1):

        def playing(n: int = n) -> bool:
            return len(speaker.played) >= n or speaker.interrupted

        async for f in until(assistant, playing):
            yield f
        for f in frames:
            yield f
        speaker.next()
    async for f in until(assistant, lambda: asked(assistant, speaker)):
        yield f
    for i, f in enumerate(after):
        if at_after and i in at_after:
            at_after[i]()
        yield f


async def test_the_question_waiting_is_the_one_last_said_with_its_level(matcher) -> None:
    """The router's question as it was last said, asked again after an unclear answer, and its
    level: the sentence an answer said over it must have begun under. None once answered."""
    r = responder(matcher, Recorder())
    none = r.question_waiting

    await say(r, "chiudi la finestra")
    first = r.question_waiting
    await say(r, "boh")
    again = r.question_waiting
    await say(r, "sì")

    assert none is None
    assert first == ("Chiudo Blocco note. Confermi?", 2)
    assert again == (ASK_AGAIN.format(what="Chiudi la finestra"), 2)
    assert r.question_waiting is None


def test_only_the_sentence_that_asks_ends_the_question() -> None:
    """The piece playing when a phrase began must be the question's own last
    sentence (or a piece ending with it), never the sentence before it nor nothing."""
    asked = "Chiudo Blocco note. Confermi?"

    assert ends_question("Confermi?", asked)
    assert ends_question("Chiudo Blocco note. Confermi?", asked)  # one piece: Qwen3-TTS's groups
    assert not ends_question("Chiudo Blocco note.", asked)
    assert not ends_question("", asked)
    assert not ends_question("Va bene. Confermi?", asked)


async def test_the_confermo_of_21_20_12_still_going_when_the_question_ends_runs(
    fake_vad, vad_settings, matcher
) -> None:
    """The «Confermo.» of 16/11 21:20:12, said over «Confermi?» on the monitor, was still going
    when the question ended: judged as a phrase left over the reply, its words were taken for
    the question's echo and it was lost. Clearly over the echo, it now goes before the answer
    window's deaf start, its words are never checked against the echo, and it runs. The window
    opens without its beep: the user is still talking (the user's decision)."""
    stt = HeardStt(["chiudi la finestra", "Confermo."])
    assistant, speaker, rec, over = asking(fake_vad, vad_settings, matcher, stt, ["Confermo."])
    question = [*raw(ECHO_DBFS, 4), *raw(VOICE_DBFS, 6)]  # its START over it, not its end
    after = [*raw(ECHO_DBFS, 7), *several(SILENCE, 30)]

    steps = over_the_question(assistant, speaker, [raw(ECHO_DBFS, 6), question], after)
    await play(assistant, steps)

    assert over == []  # no check of its words
    assert speaker.beeps == ["wake"]  # the request's: none for the answer window
    assert stt.heard == ["chiudi la finestra", "Confermo."]
    assert voiced(stt.audio[1]) == [-30] * 6
    assert rec.closed == [7]
    answer = assistant.history[1]
    assert (answer["wake_word"], answer["deaf_kept_ms"]) == (FOLLOW_UP, 480)


async def test_on_an_output_never_measured_a_phrase_going_on_is_judged_as_before(
    fake_vad, vad_settings, matcher
) -> None:
    """The question came out of an output whose echo the 17/11 measurement never covered. The
    «Confermo.» still going when it ended is judged as before the answer over the question, by the
    check of a phrase
    left over the reply: its words are the question's echo, it is left alone (and saved), the
    window opens with its beep and nothing runs."""
    stt = HeardStt(["chiudi la finestra", "Confermo."])
    assistant, speaker, rec, over = asking(
        fake_vad, vad_settings, matcher, stt, ["Confermo."], output="Altoparlanti (Realtek(R))"
    )
    question = [*raw(ECHO_DBFS, 4), *raw(VOICE_DBFS, 6)]
    after = [*raw(ECHO_DBFS, 7), *several(SILENCE, 30)]

    steps = over_the_question(assistant, speaker, [raw(ECHO_DBFS, 6), question], after)
    await play(assistant, steps)

    assert len(over) == 1
    assert speaker.beeps[:2] == ["wake", "wake"]
    assert stt.heard == ["chiudi la finestra"]
    assert rec.closed == []


@pytest.mark.parametrize(
    ("output", "closed"),
    [(MONITOR, [7]), ("Altoparlanti (Realtek(R) Audio)", [])],
    ids=["measured: the answer", "never measured: the echo"],
)
async def test_over_the_question_only_an_output_with_a_measured_echo_trusts_the_floor(
    fake_vad, vad_settings, matcher, caplog, output: str, closed: list[int]
) -> None:
    """On a loud output never measured: the echo of «Confermi?» comes back as
    loud as the user, written «Confermo.», over barge_in_min_dbfs. There it stays the question's
    echo, as before the answer over the question: no yes. On the monitor (its echo measured at -60
    at most, never this
    loud) the same frames stand for the user's answer."""
    stt = HeardStt(["chiudi la finestra", "Confermo."])
    assistant, speaker, rec, _ = asking(
        fake_vad, vad_settings, matcher, stt, ["Confermo."], output=output
    )
    echo = [*raw(VOICE_DBFS, 5), *several(SILENCE, 8)]

    with caplog.at_level(logging.INFO, logger="claudio.app"):
        steps = over_the_question(
            assistant, speaker, [several(SILENCE, 6), echo], several(SILENCE, 50)
        )
        await play(assistant, steps)

    assert rec.closed == closed
    assert ("Risposta sopra la domanda" in caplog.text) is bool(closed)


LOUD_ECHO_DBFS = -36.0  # the question's echo louder than measured: over -42, under the user


@pytest.mark.parametrize("output", [MONITOR, HEADSET], ids=["monitor", "headset"])
async def test_a_phrase_left_alone_over_the_reply_raises_the_floor_over_the_question(
    fake_vad, vad_settings, matcher, caplog, output: str
) -> None:
    """Final-review decision: on a measured output louder than on 17/11, the echo of «Chiudo
    Blocco note.» comes back over -42 and Whisper mangles it. Left alone, its level before the gain
    still raises the floor 10 dB over it; the echo of «Confermi?», as loud and written «Confermo.»,
    stays under the floor: the question's echo, no yes. Before, only an echo written as the reply's
    own words raised it."""
    stt = HeardStt(["chiudi la finestra"])
    stt.echo = "Confermo."  # how Whisper wrote the question's echo
    assistant, speaker, rec, over = asking(
        fake_vad, vad_settings, matcher, stt, ["Zio Bell'Antonio.", "Confermo."], output=output
    )
    echo = [*raw(LOUD_ECHO_DBFS, 5), *several(SILENCE, 8)]

    with caplog.at_level(logging.INFO, logger="claudio.app"):
        steps = over_the_question(assistant, speaker, [echo, echo], several(SILENCE, 50))
        await play(assistant, steps)

    assert rec.closed == []
    assert len(over) == 2
    assert "Risposta sopra la domanda" not in caplog.text
    assert stt.heard == ["chiudi la finestra"]


@pytest.mark.parametrize("output", [MONITOR, HEADSET], ids=["monitor", "headset"])
async def test_a_phrase_left_alone_over_the_reply_raises_the_floor_of_the_deaf_start(
    fake_vad, vad_settings, matcher, output: str
) -> None:
    """The same decision for the deaf start kept: the mangled echo of «Chiudo Blocco note.» over
    -42 raises
    the floor; the loud end of «Confermi?»'s echo in the answer window's deaf start stays under
    it, is not kept and never reaches Whisper (which would write it «Confermo.»): no yes."""
    stt = HeardStt(["chiudi la finestra"])
    stt.echo = "Confermo."  # how Whisper wrote the question's echo
    assistant, speaker, rec, over = asking(
        fake_vad, vad_settings, matcher, stt, ["Zio Bell'Antonio."], output=output
    )
    first = [*raw(LOUD_ECHO_DBFS, 5), *several(SILENCE, 8)]
    after = [*raw(LOUD_ECHO_DBFS, 4), *raw(ECHO_DBFS, 3), *several(SILENCE, 50)]

    steps = over_the_question(assistant, speaker, [first, raw(ECHO_DBFS, 6)], after)
    await play(assistant, steps)

    assert rec.closed == []
    assert len(over) == 1
    assert stt.heard == ["chiudi la finestra"]
    assert not assistant.history[1].get("deaf_kept_ms")


@pytest.mark.parametrize(("said", "closed"), [("Sì.", [7]), ("No.", [])])
async def test_a_yes_or_no_said_over_the_question_answers_it_at_once(
    fake_vad, vad_settings, matcher, caplog, said: str, closed: list[int]
) -> None:
    """With the headset (no echo: the floor is barge_in_min_dbfs) a «sì» said over «Confermi?»,
    and over before it ends, is judged while the question plays: no check of its words against
    the echo, no name needed; the question stops and the answer goes through the answer's own
    filters. A «no» cancels the question there and then. Before the answer over the question both
    were left alone."""
    stt = HeardStt(["chiudi la finestra", said])
    assistant, speaker, rec, _ = asking(fake_vad, vad_settings, matcher, stt, [said])
    question = [*several(SILENCE, 4), *raw(VOICE_DBFS, 5), *several(SILENCE, 8)]

    with caplog.at_level(logging.INFO, logger="claudio.app"):
        steps = over_the_question(
            assistant, speaker, [several(SILENCE, 6), question], several(SILENCE, 30)
        )
        await play(assistant, steps)

    logged = f"Risposta sopra la domanda: {said!r} (-30 dBFS prima del guadagno, soglia -42)"
    assert logged in caplog.text
    assert "frase prima" not in caplog.text  # the answer over the question, not an early answer
    assert assistant.history[1]["wake_word"] == BARGE_IN
    assert rec.closed == closed
    assert not assistant.responder.awaiting


@pytest.mark.xfail(
    strict=True,
    reason="limite noto: un sì della TV entro 15 dB dalla richiesta passa, come nella finestra "
    "della risposta dopo il bip",
)
async def test_a_yes_from_the_tv_over_the_question_on_the_headset_runs_nothing(
    fake_vad, vad_settings, matcher
) -> None:
    """On the headset the question's echo is digital silence,
    so the floor is barge_in_min_dbfs (-42), and on 17/11 the TV reached -41 p50 and -36
    at most on its microphone. A «Sì.» from the TV at -40 before the gain, over «Confermi?», with
    the request at -28: nothing should run. The level cannot tell the TV from the user there, and
    answer_close lets an answer up to 15 dB under the request through: it runs."""
    stt = HeardStt(["chiudi la finestra"])
    stt.echo = "Sì."  # the TV, quieter than the user: what Whisper wrote
    assistant, speaker, rec, _ = asking(
        fake_vad, vad_settings, matcher, stt, ["Sì."], output=HEADSET
    )
    tv = [*several(SILENCE, 4), *raw(-40.0, 5), *several(SILENCE, 8)]

    steps = over_the_question(
        assistant,
        speaker,
        [several(SILENCE, 6), tv],
        several(SILENCE, 30),
        request=raw(-28.0, 10),
    )
    await play(assistant, steps)

    assert rec.closed == []


async def test_a_yes_said_over_the_sentence_before_the_question_answers_it(
    fake_vad, vad_settings, matcher, caplog
) -> None:
    """Early answer (20/11): a «sì» begun over «Chiudo Blocco note.», the
    sentence right before «Confermi?», answers the question as one begun over it: the question
    stops and the window closes. On 19/11 both «Confermo.» began there and were lost."""
    stt = HeardStt(["chiudi la finestra", "Sì."])
    assistant, speaker, rec, over = asking(fake_vad, vad_settings, matcher, stt, ["Sì."])
    first = [*raw(VOICE_DBFS, 5), *several(SILENCE, 8)]

    with caplog.at_level(logging.INFO, logger="claudio.app"):
        await play(assistant, over_the_sentence_before(assistant, speaker, first))

    assert len(over) == 1
    logged = "Risposta sopra la domanda: 'Sì.' (-30 dBFS prima del guadagno, soglia -42)"
    assert f"{logged} (frase prima)" in caplog.text  # an early answer, told apart in the log
    assert assistant.history[1]["wake_word"] == BARGE_IN  # the question was cut
    assert stt.heard == ["chiudi la finestra", "Sì."]
    assert rec.closed == [7]


async def over_the_sentence_before(
    assistant: Assistant, speaker: PieceSpeaker, frames: list[np.ndarray]
) -> AsyncIterator[np.ndarray]:
    """The request, `frames` while the reply's first piece plays, then silence. No wait for an
    answer window, unlike over_the_question: an answer taken there runs, and none opens."""
    for f in several(SILENCE, 3) + several(VOICE, 10):
        yield f
    async for f in until(assistant, lambda: len(speaker.played) >= 1):
        yield f
    for f in frames:
        yield f
    for f in several(SILENCE, 40):
        speaker.next()  # a question said again plays on: a wrong verdict fails, never hangs
        yield f


CLAUDE_ASKED = ("Chiudo il Blocco note.", "Confermi?")  # Claude's own sentence, then its question


class ClaudeAsks:
    """Claude's question as the brain arms it: `said` is the reply that asks it, the sentence
    before «Confermi?» included (question_waiting); the next phrase is its answer."""

    def __init__(self, said: str, level: int = 2) -> None:
        self.said, self.level = said, level
        self.armed = False
        self.answers: list[str] = []

    async def __call__(self, text: str) -> AsyncGenerator[str, None]:
        if self.armed:
            self.armed = False
            self.answers.append(text)
            yield "Fatto."
            return
        self.armed = True
        yield self.said

    def question(self) -> tuple[str, int] | None:
        return (self.said, self.level) if self.armed else None

    def cancel(self, cut: bool) -> None:
        self.armed = False


def claude_asking(
    fake_vad, vad_settings, matcher, claude: ClaudeAsks, said: str, held: tuple[str, ...]
) -> tuple[Assistant, PieceSpeaker, HeardStt]:
    """`asking` with Claude's question instead of the router's: the request goes to Claude,
    which asks `claude.said` in the pieces `held`; both Whispers write `said` for the answer."""
    stt = HeardStt(["chiudi il blocco note", said])
    assistant, speaker, _, _ = asking(fake_vad, vad_settings, matcher, stt, [said], held=held)
    r = assistant.responder
    assert isinstance(r, LocalResponder)
    r.fallback, r.fallback_question, r.fallback_cancel = claude, claude.question, claude.cancel
    r.fallback_awaiting = lambda: claude.armed
    return assistant, speaker, stt


def wire_claude(assistant: Assistant, brain: ClaudeBrain) -> None:
    """The responder's hooks into the real brain, as __main__.build_responder sets them."""
    r = assistant.responder
    assert isinstance(r, LocalResponder)
    r.fallback, r.fallback_cancel, r.fallback_cut = brain.ask, brain.cancel_pending, brain.reply_cut
    r.fallback_awaiting = lambda: brain.awaiting
    r.fallback_question = lambda: brain.question_waiting
    r.fallback_repeats, r.fallback_stop = brain.repeats_waiting, brain.stop_acting
    r.fallback_dropped = brain.dropped_action


async def test_a_confermo_over_claudes_sentence_before_its_question_runs_it(
    fake_vad, vad_settings, matcher, caplog, tmp_path: Path
) -> None:
    """19/11 15:59:58: «Confermo.» began over the sentence Claude said right before «Confermi?»
    (level 2): left alone, it also raised the floor over the user's own voice, and the
    «Confermo.» said again after the question was lost too. Early answer: it answers the question at
    once; early-answer mark: though the cut came before «Confermi?» played, the question counts as
    heard (rule
    6 would have asked it again) and Claude runs the action."""
    # Here, not at the top: both modules import this one.
    from tests.unit import test_pc_tools as pc
    from tests.unit.test_claude_brain import ScriptedClient

    desk = pc.FakeDesktop()
    tools = PcTools(desk, PcSettings(), home=tmp_path)
    close = pc.use("close_window", window="chrome")
    client = ScriptedClient(
        (["Chiudo Chrome."], "tool_use", [pc.text("Chiudo Chrome."), close]),
        (["Chiusa."], "end_turn", [pc.text("Chiusa.")]),
    )
    brain = pc.acting_brain(load_pricing(PRICES), client, tools)
    stt = HeardStt(["chiudi il blocco note", "Confermo."])
    assistant, speaker, _, _ = asking(
        fake_vad, vad_settings, matcher, stt, ["Confermo."], held=("Chiudo Chrome.", "Confermi?")
    )
    wire_claude(assistant, brain)
    first = [*raw(ECHO_DBFS, 6), *raw(VOICE_DBFS, 5), *several(SILENCE, 8)]

    try:
        with caplog.at_level(logging.INFO):
            await play(assistant, over_the_sentence_before(assistant, speaker, first))
    finally:
        tools.close()

    assert "Risposta sopra la domanda: 'Confermo.'" in caplog.text
    assert "Conferma non sentita" not in caplog.text
    assert assistant.history[1]["wake_word"] == BARGE_IN
    assert pc.closed(desk)


async def test_a_question_cut_over_its_sentence_before_by_no_answer_is_still_unheard(
    fake_vad, vad_settings, matcher, caplog
) -> None:
    """The early-answer mark only for an answer the early-answer rule took: on an output never
    measured, «Claudio, sì.» over «Chiudo Blocco note.» is no answer over the question, it
    takes over by its name.
    The reply is cut before «Confermi?» played: the question was not heard and is said again
    nothing runs."""
    stt = HeardStt(["chiudi la finestra", "Claudio, sì."])
    assistant, speaker, rec, _ = asking(
        fake_vad, vad_settings, matcher, stt, ["Claudio, sì."], output="Altoparlanti (Realtek(R))"
    )
    first = [*raw(ECHO_DBFS, 6), *raw(VOICE_DBFS, 5), *several(SILENCE, 8)]

    with caplog.at_level(logging.INFO):
        steps = over_the_question(
            assistant, speaker, [first, raw(ECHO_DBFS, 6)], several(SILENCE, 30)
        )
        await play(assistant, steps)

    assert "Risposta sopra la domanda" not in caplog.text
    assert "Domanda non sentita: la ripeto (close_window)" in caplog.text
    assert speaker.spoken.count("Chiudo Blocco note. Confermi?") == 2
    assert rec.closed == []


async def test_an_answer_judged_after_the_question_ended_leaves_no_question_to_later_cuts(
    fake_vad, vad_settings, matcher
) -> None:
    """The early-answer mark lives only in the request that took the answer. A «sì» said over
    «Chiudo Blocco
    note.» whose check ends after the question played is judged at the handover, still as
    an early answer: the question was heard whole and nothing is cut. Its mark must not reach
    the next request (it starts clean, whether it replies or is dropped) nor its reply's cut: else a
    later question cut before its «Confermi?» would count as heard."""
    gate = threading.Event()

    def transcribe(audio: np.ndarray) -> str:
        gate.wait(2)  # the check ends once the question has played
        return "Sì."

    stt = HeardStt(["chiudi la finestra", "Sì."])
    assistant, speaker, rec, _ = asking(fake_vad, vad_settings, matcher, stt, [])
    assert assistant.barge_in is not None
    assistant.barge_in.transcribe = transcribe
    cuts: list[list[str]] = []
    at_takeover: list[str] = []
    played_and_asked, listen_to_takeover = (
        assistant._played_and_asked,
        assistant._listen_to_takeover,
    )

    def spy_cut() -> list[str]:
        cuts.append(played_and_asked())
        return cuts[-1]

    def spy_takeover() -> None:
        at_takeover.append(assistant._asked_over)
        listen_to_takeover()

    assistant._played_and_asked = spy_cut  # type: ignore[method-assign]
    assistant._listen_to_takeover = spy_takeover  # type: ignore[method-assign]

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(VOICE, 10):
            yield f
        async for f in until(assistant, lambda: len(speaker.played) >= 1):
            yield f
        for f in [*raw(VOICE_DBFS, 5), *several(SILENCE, 5)]:  # the «sì», its check held
            yield f
        speaker.next()
        async for f in until(assistant, lambda: len(speaker.played) >= 2):
            yield f
        speaker.next()  # «Confermi?» played whole: the reply is over
        for f in several(SILENCE, 3):
            yield f
        gate.set()
        for f in several(SILENCE, 40):
            speaker.next()
            yield f

    await play(assistant, steps())

    assert rec.closed == [7]  # the answer counted
    stale = [cut for cut in cuts[1:] if "Confermi?" in cut]  # the replies after the question's
    assert (at_takeover, stale) == ([""], [])


async def test_a_plain_yes_over_the_sentence_before_a_level_3_question_is_no_answer(
    fake_vad, vad_settings, matcher, caplog
) -> None:
    """The early-answer rule keeps the question's level: over the sentence right before «Dì
    confermo per procedere.» a plain «sì» is no answer at level 3, as over the question
    itself."""
    claude = ClaudeAsks(f"Cancello il file. {ASK_LEVEL_3}", level=3)
    assistant, speaker, _ = claude_asking(
        fake_vad, vad_settings, matcher, claude, "Sì.", ("Cancello il file.", ASK_LEVEL_3)
    )
    first = [*raw(ECHO_DBFS, 6), *raw(VOICE_DBFS, 5), *several(SILENCE, 8)]

    with caplog.at_level(logging.INFO, logger="claudio.app"):
        steps = over_the_question(
            assistant, speaker, [first, raw(ECHO_DBFS, 6)], several(SILENCE, 50)
        )
        await play(assistant, steps)

    assert "Risposta sopra la domanda" not in caplog.text
    assert assistant.history[1]["wake_word"] == FOLLOW_UP  # the question was not cut
    assert claude.answers == []


async def test_an_answer_begun_two_sentences_before_the_question_is_left_alone(
    fake_vad, vad_settings, matcher, caplog
) -> None:
    """The early-answer boundary: «Confermo.» begun over «Va bene.», two sentences before
    «Confermi?», is no answer yet: left alone, the question goes on, Claude gets nothing."""
    claude = ClaudeAsks("Va bene. Chiudo il Blocco note. Confermi?")
    assistant, speaker, _ = claude_asking(
        fake_vad, vad_settings, matcher, claude, "Confermo.", ("Va bene.", *CLAUDE_ASKED)
    )
    first = [*raw(ECHO_DBFS, 6), *raw(VOICE_DBFS, 5), *several(SILENCE, 8)]

    with caplog.at_level(logging.INFO, logger="claudio.app"):
        steps = over_the_question(
            assistant,
            speaker,
            [first, raw(ECHO_DBFS, 6), raw(ECHO_DBFS, 6)],
            several(SILENCE, 50),
        )
        await play(assistant, steps)

    assert "Risposta sopra la domanda" not in caplog.text
    assert assistant.history[1]["wake_word"] == FOLLOW_UP
    assert claude.answers == []


async def test_an_echo_as_loud_as_the_voice_written_confermo_is_left_alone(
    fake_vad, vad_settings, matcher, caplog
) -> None:
    """A loud output: the question's echo comes back as loud as the user. That of «Chiudo
    Blocco note.», written as the reply's own words, raises the floor 10 dB over it; that of
    «Confermi?», written «Confermo.», stays under it and is the echo, as before."""
    stt = HeardStt(["chiudi la finestra"])
    assistant, speaker, rec, over = asking(
        fake_vad, vad_settings, matcher, stt, ["Chiudo Blocco note.", "Confermo."]
    )
    echo = [*raw(VOICE_DBFS, 5), *several(SILENCE, 8)]

    with caplog.at_level(logging.INFO, logger="claudio.app"):
        steps = over_the_question(assistant, speaker, [echo, echo], several(SILENCE, 50))
        await play(assistant, steps)

    assert len(over) == 2
    assert "La mia voce nel microfono, la ignoro: 'Confermo.'" in caplog.text
    assert "Risposta sopra la domanda" not in caplog.text
    assert assistant.history[1]["wake_word"] == FOLLOW_UP
    assert rec.closed == []


async def test_a_yes_waiting_behind_the_check_of_the_echo_still_answers(
    fake_vad, vad_settings, matcher
) -> None:
    """Whisper still checks the echo of «Chiudo Blocco note.» (at -40, the floor goes to -30)
    when a «sì» said over «Confermi?» ends: it waits its turn (28/10) with the piece it began
    over, and once judged it answers the question."""
    gate = threading.Event()
    written = iter(["Chiudo Blocco note.", "Sì."])

    def transcribe(audio: np.ndarray) -> str:
        gate.wait(2)  # the first check waits for the «sì» to end; the second one finds it set
        return next(written, "")

    stt = HeardStt(["chiudi la finestra", "sì"])
    assistant, speaker, rec, _ = asking(fake_vad, vad_settings, matcher, stt, [])
    assert assistant.barge_in is not None
    assistant.barge_in.transcribe = transcribe

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(VOICE, 10):
            yield f
        async for f in until(assistant, lambda: len(speaker.played) >= 1):
            yield f
        for f in [*raw(-40.0, 5), *several(SILENCE, 5)]:  # the echo, judged later
            yield f
        speaker.next()
        async for f in until(assistant, lambda: len(speaker.played) >= 2):
            yield f
        for f in [*raw(-25.0, 5), *several(SILENCE, 5)]:  # The user, while Whisper is busy
            yield f
        gate.set()
        for f in several(SILENCE, 40):
            yield f
        speaker.next()
        for f in several(SILENCE, 30):
            yield f

    await play(assistant, steps())

    assert assistant.history[1]["wake_word"] == BARGE_IN
    assert rec.closed == [7]


async def test_a_yes_waiting_behind_a_check_keeps_the_piece_it_began_over(
    fake_vad, vad_settings, matcher
) -> None:
    """The early-answer boundary for a phrase waiting its turn: a «sì» said over «Va
    bene.», two sentences before «Confermi?», waits behind the check of an earlier phrase;
    meanwhile the sentence right before and «Confermi?» play and another voice begins over the
    question. Once judged, the «sì» keeps the piece it began over: no answer yet, nothing runs."""
    gate = threading.Event()
    written = iter(["Zio Bell'Antonio.", "Sì."])

    def transcribe(audio: np.ndarray) -> str:
        gate.wait(2)
        return next(written, "")

    claude = ClaudeAsks("Va bene. Chiudo il Blocco note. Confermi?")
    assistant, speaker, stt = claude_asking(
        fake_vad, vad_settings, matcher, claude, "Sì.", ("Va bene.", *CLAUDE_ASKED)
    )
    assert assistant.barge_in is not None
    assistant.barge_in.transcribe = transcribe

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(VOICE, 10):
            yield f
        async for f in until(assistant, lambda: len(speaker.played) >= 1):
            yield f
        for f in [*raw(-40.0, 5), *several(SILENCE, 5)]:  # its check waits for the gate
            yield f
        for f in [*raw(-25.0, 5), *several(SILENCE, 5)]:  # the «sì», waiting its turn
            yield f
        for n in (2, 3):
            speaker.next()
            async for f in until(assistant, lambda n=n: len(speaker.played) >= n):
                yield f
        for f in raw(-25.0, 5):  # another voice begins over «Confermi?»
            yield f
        gate.set()
        for f in several(SILENCE, 40):
            yield f
        speaker.next()
        for f in several(SILENCE, 30):
            yield f

    await play(assistant, steps())

    assert stt.heard == ["chiudi il blocco note"]
    assert claude.answers == []


async def test_a_phrase_still_going_when_the_question_ends_is_answered_once(
    fake_vad, vad_settings, matcher
) -> None:
    """«Claudio, confermo.», still going when «Confermi?» ended, was judged by the
    check of a phrase left over the reply and took over as a request of its own. Now only the
    answer window hears it, once: no other check of its words, one answer."""
    stt = HeardStt(["chiudi la finestra", "Claudio, confermo."])
    assistant, speaker, rec, over = asking(
        fake_vad, vad_settings, matcher, stt, ["Claudio, confermo."]
    )
    question = [*raw(ECHO_DBFS, 4), *raw(VOICE_DBFS, 8)]
    after = [*raw(VOICE_DBFS, 2), *raw(ECHO_DBFS, 5), *several(SILENCE, 30)]

    steps = over_the_question(assistant, speaker, [raw(ECHO_DBFS, 6), question], after)
    await play(assistant, steps)

    assert over == []
    assert [row["wake_word"] for row in assistant.history] == ["hey_claudio", FOLLOW_UP]
    assert stt.heard == ["chiudi la finestra", "Claudio, confermo."]
    assert rec.closed == [7]


@pytest.mark.parametrize("opened", [True, False], ids=["window opened", "question playing"])
async def test_a_check_still_running_when_the_answer_window_opens_answers_nothing(
    fake_vad, vad_settings, matcher, opened: bool
) -> None:
    """Whisper still checks a phrase heard over the question when the answer window
    opens and the user answers there. Its verdict comes while that answer is transcribed, with the
    listener over the reply on again: stale, it takes nothing over. While the question still
    plays the same verdict does."""
    gate = threading.Event()

    def transcribe(audio: np.ndarray) -> str:
        gate.wait(2)
        return "Claudio, confermo."

    listener = barge(vad_settings, [])
    listener.transcribe = transcribe
    assistant, _, _, r = build(fake_vad, vad_settings, matcher, ["x"], barge_in=listener)
    await say(r, "chiudi la finestra")  # the question waits for its answer
    assistant._interaction = Interaction(clock=assistant.clock)
    assistant._set_state(State.SPEAKING)
    assistant._start_barge_check(np.ones(1600, dtype=np.float32), listener, -20.0)
    await asyncio.sleep(0.05)
    if opened:
        assistant._listen_for_answer()  # the question ended: its window
        assistant._set_state(State.TRANSCRIBING)  # The user answered there
        assistant._listen_while_thinking()
    gate.set()
    await assistant.wait_idle()

    assert (assistant._takeover is None) is opened


async def test_a_phrase_waiting_behind_a_stale_check_is_stale_too(
    fake_vad, vad_settings, matcher
) -> None:
    """A «sì» heard over «Confermi?» waits behind a check still running
    when the answer window opens. That check is stale once the user's answer there is being
    transcribed, and so is the phrase behind it: it must not start with the new request and
    take its place (two answers)."""
    gate = threading.Event()
    written = iter(["boh", "Sì."])

    def transcribe(audio: np.ndarray) -> str:
        gate.wait(2)
        return next(written, "")

    listener = barge_listener()
    listener.transcribe = transcribe
    speaker = FakeSpeaker()
    speaker.output_name = MONITOR
    assistant, _, _, r = build(
        fake_vad, vad_settings, matcher, ["x"], speaker=speaker, barge_in=listener
    )
    assistant.level = named_gain(HEADSET_MIC, 0.0)  # a measured pair: the rule is armed
    await say(r, "chiudi la finestra")  # the question waits for its answer
    assistant._interaction = Interaction(clock=assistant.clock)
    assistant._reset_barge_listener()  # the question sounds: its echo is measured
    assistant._set_state(State.SPEAKING)
    for _ in range(6):
        await assistant.handle_frame(SILENCE)
    phrase = np.full(1600, 0.1, dtype=np.float32)
    assistant._start_barge_check(phrase, listener, -20.0)  # running when the window opens
    assistant._barge_slices, assistant._phrase_piece = [(phrase, -20.0)], "Confermi?"
    assistant._judge_barge_phrase(listener)  # the «sì», waiting its turn
    await asyncio.sleep(0.05)
    assistant._listen_for_answer()  # the question ended: its window
    assistant._set_state(State.TRANSCRIBING)  # The user answered there, the listener on again
    assistant._listens_while_thinking = True
    gate.set()
    while assistant._checks:  # also the check a phrase waiting behind it would start
        await asyncio.gather(*assistant._checks)

    assert assistant._takeover is None


async def test_a_no_cut_off_before_the_kept_stretch_is_never_a_yes(
    fake_vad, vad_settings, matcher
) -> None:
    """«no, va bene» still going when the question ended, with a pause after «no» under
    the floor: only «va bene» is kept, the «no» before it is voice lost and the answer is
    deaf_answer, asked again: never a yes."""
    stt = HeardStt(["chiudi la finestra", "Va bene."])
    assistant, speaker, rec, over = asking(fake_vad, vad_settings, matcher, stt, [])
    no, pause, va_bene = raw(VOICE_DBFS, 4), raw(ECHO_DBFS, 2), raw(VOICE_DBFS, 4)
    question = [*raw(ECHO_DBFS, 4), *no, *pause, *va_bene]
    after = [*raw(ECHO_DBFS, 7), *several(SILENCE, 30)]

    steps = over_the_question(assistant, speaker, [raw(ECHO_DBFS, 6), question], after)
    await play(assistant, steps)

    assert over == []
    assert voiced(stt.audio[1]) == [-30] * 4  # «va bene» only
    assert rec.closed == []
    answer = assistant.history[1]
    assert (answer["intake"], answer["deaf_kept_ms"]) == ("deaf_answer", 320)
    assert speaker.spoken[1] == ASK_AGAIN.format(what="Chiudi la finestra")


@pytest.mark.parametrize(
    ("before", "answer", "said", "closed", "intake"),
    [
        pytest.param(raw(-40.0, 3), -28.0, "Va bene.", [], "deaf_answer", id="no at -40"),
        pytest.param(raw(-30.0, 2), -30.0, "Va bene.", [], None, id="short no at -30"),
        pytest.param(raw(-30.0, 3), -30.0, "Va bene.", [], "deaf_answer", id="no at -30"),
        pytest.param(raw(-45.0, 3), -28.0, "Sì.", [7], None, id="noise under -42"),
        pytest.param(raw(ECHO_DBFS, 3), -30.0, "Sì.", [7], None, id="only the echo"),
    ],
)
async def test_a_voice_before_the_phrase_going_on_is_voice_lost(
    fake_vad,
    vad_settings,
    matcher,
    before: list[np.ndarray],
    answer: float,
    said: str,
    closed: list[int],
    intake: str | None,
) -> None:
    """«il no conta»: over «Confermi?», 240 ms before a pause of 240 ms and an answer
    still going when the question ends. A «no» at -40, 12 dB under «va bene»: only its last
    frame is in the phrase going on and the rest raised the floor to -30, under «va bene»; its
    frames at or over barge_in_min_dbfs since the listener last started over count as voice
    lost, so the answer is deaf_answer, never a yes. A «no» at -30 too short to be heard (160
    ms) raises the floor over «va bene»: nothing kept, no yes; one of 240 ms begins the phrase
    itself: voice lost, the question is asked again. Noise under -42 or the echo before a «sì»
    lose nothing: it runs."""
    stt = HeardStt(["chiudi la finestra", said])
    assistant, speaker, rec, _ = asking(fake_vad, vad_settings, matcher, stt, [])
    question = [*raw(ECHO_DBFS, 4), *before, *raw(ECHO_DBFS, 3), *raw(answer, 4)]
    after = [*raw(ECHO_DBFS, 7), *several(SILENCE, 50)]  # nothing kept: until the timeout

    steps = over_the_question(assistant, speaker, [raw(ECHO_DBFS, 6), question], after)
    await play(assistant, steps)

    assert rec.closed == closed
    assert assistant.history[1].get("intake") == intake


async def test_a_phrase_longer_than_what_is_kept_loses_its_head_and_is_never_a_yes(
    fake_vad, vad_settings, matcher
) -> None:
    """A phrase over the question, still going when it ended, longer than the answer
    window keeps of it (BARGE_PHRASE_MAX_S): its head is lost, and the answer is deaf_answer
    whatever Whisper makes of the rest."""
    stt = HeardStt(["chiudi la finestra", "Sì."])
    assistant, speaker, rec, _ = asking(fake_vad, vad_settings, matcher, stt, [])
    question = [*raw(ECHO_DBFS, 4), *raw(VOICE_DBFS, 104)]
    after = [*raw(ECHO_DBFS, 7), *several(SILENCE, 30)]

    steps = over_the_question(assistant, speaker, [raw(ECHO_DBFS, 6), question], after)
    await play(assistant, steps)

    assert stt.heard == ["chiudi la finestra", "Sì."]
    assert rec.closed == []
    assert assistant.history[1].get("intake") == "deaf_answer"


@pytest.mark.parametrize(
    ("said", "closed", "window"), [("Confermo.", [7], BARGE_IN), ("Sì.", [], FOLLOW_UP)]
)
async def test_level_3_over_its_question_takes_only_its_explicit_word(
    fake_vad, vad_settings, said: str, closed: list[int], window: str
) -> None:
    """Level 3 (16/11): «confermo» said over «Dì confermo per procedere.» confirms, its
    explicit word, though it sounds like the question's own; a plain «sì» is no answer at
    level 3 and is left alone, as before."""
    stt = HeardStt(["cancella tutto", said])
    matcher = CommandMatcher([LEVEL_3])
    assistant, speaker, rec, _ = asking(
        fake_vad, vad_settings, matcher, stt, [said], held=(ASK_LEVEL_3,)
    )
    question = [*several(SILENCE, 4), *raw(VOICE_DBFS, 5), *several(SILENCE, 8)]

    await play(assistant, over_the_question(assistant, speaker, [question], several(SILENCE, 50)))

    assert assistant.history[1]["wake_word"] == window  # the «sì» did not cut the question
    assert rec.closed == closed


@pytest.mark.parametrize("off", [False, True], ids=["on", "off"])
async def test_a_phrase_left_over_the_end_of_a_reply_is_saved_with_the_rejected_ones(
    fake_vad, vad_settings, matcher, tmp_path: Path, caplog, off: bool
) -> None:
    """Why the «Confermo.» of 21:20:12 is not in logs/audio/rejected/: still going when the reply
    ended, it was judged by the check of a phrase left over the reply, which left it alone
    without saving it, unlike a phrase judged while the reply plays (21:19:09, 21:19:13). It is
    saved the same way now; while off nothing heard is."""
    stt = HeardStt(["che ore sono"])
    assistant, speaker, _, over = asking(
        fake_vad,
        vad_settings,
        matcher,
        stt,
        ["e poi gli ho detto di no"],
        held=("Sono le 14 e 5.",),
        rejected_sink=UtteranceRecorder(tmp_path),
    )

    async def steps() -> AsyncIterator[np.ndarray]:
        for f in several(SILENCE, 3) + several(VOICE, 10):
            yield f
        async for f in until(assistant, lambda: bool(speaker.played)):
            yield f
        if off:
            assistant.system.apply("off")
        for f in raw(VOICE_DBFS, 6):  # still going when the reply ends
            yield f
        speaker.next()
        for f in several(SILENCE, 40):
            yield f

    with caplog.at_level(logging.INFO, logger="claudio.app"):
        await play(assistant, steps())

    assert len(over) == 1
    saved = list(tmp_path.glob("*_barge_ignored.wav"))
    assert len(saved) == (0 if off else 1)
    assert ("Salvato in" in caplog.text) is not off


@pytest.mark.parametrize("on_again", [True, False], ids=["off and on again", "off"])
async def test_the_phrase_going_on_is_dropped_when_claudio_goes_off(
    fake_vad, vad_settings, matcher, tmp_path: Path, on_again: bool
) -> None:
    """The answer over the question: the tray switches Claudio off as the answer window
    opens (and on again
    before it listens). The «Confermo.» still going when the question ended answers nothing
    any more: it is not kept, never reaches Whisper, and nothing of it is saved."""
    stt = HeardStt(["chiudi la finestra", "Confermo."])
    assistant, speaker, rec, _ = asking(
        fake_vad,
        vad_settings,
        matcher,
        stt,
        ["Confermo."],
        rejected_sink=UtteranceRecorder(tmp_path),
    )
    system = assistant.system
    switches = {0: lambda: system.apply("off")}
    if on_again:
        switches[5] = lambda: system.apply("on")
    question = [*raw(ECHO_DBFS, 4), *raw(VOICE_DBFS, 6)]
    after = [*raw(ECHO_DBFS, 7), *several(SILENCE, 50)]

    steps = over_the_question(assistant, speaker, [raw(ECHO_DBFS, 6), question], after, switches)
    await play(assistant, steps)

    assert system.off is not on_again
    assert stt.heard == ["chiudi la finestra"]
    assert rec.closed == []
    assert not assistant.history[1].get("deaf_kept_ms")
    assert not list(tmp_path.glob("*.wav"))

"""v0.1.2 voice extras: media keys, "ripeti", "basta" (also while speaking) and the
conversation window without the wake word."""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Callable

import numpy as np
import pytest

from claudio.app import Assistant, BargeIn, State
from claudio.audio.vad import Endpointer, EndpointEvent
from claudio.config import ConversationSettings, VadSettings, load_settings
from claudio.intake import Segment
from claudio.router.actions import MEDIA_KEYS
from claudio.router.matcher import CommandMatcher
from claudio.router.responder import LocalResponder
from claudio.tts.speaker import StreamingSpeaker
from tests.unit.test_actions import Recorder, run
from tests.unit.test_app import AudioClock, FakeSpeaker, FakeStt, FakeWake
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
        "Mettiti in pausa",  # CLAUDIO's own pause, not the music's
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


async def test_off_and_paused_come_before_a_stop_at_the_end(matcher: CommandMatcher) -> None:
    r = responder(matcher, Recorder())
    system = r.actions.system
    system.apply("pause")
    assert await say(r, SAID_ON_01_11) == ""
    assert r.last_route == {"route": "paused"}
    system.apply("resume")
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
    assert s.conversation.window_s == 6.0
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
):
    rec = Recorder()
    speaker = speaker or FakeSpeaker()
    r = responder(matcher, rec)
    assistant = Assistant(
        FakeWake({3}),
        Endpointer(fake_vad, vad_settings),
        FakeStt(texts),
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

    async def gen():
        for f in make_frames("silence", 240) + make_frames("speech", 640):
            clock.t += 0.08
            yield f
            await asyncio.sleep(0)
        for n in range(1, requests):
            for _ in range(200):  # until the reply is over and CLAUDIO listens again
                if (
                    len(speaker.beeps) > n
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
    assert speaker.beeps == ["wake", "wake", "wake", "wake", "cancel"]
    assert assistant.state is State.IDLE


async def test_conversation_ends_on_what_is_not_a_request(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    assistant, speaker, _, _ = build(
        fake_vad, vad_settings, matcher, ["che ore sono", "e poi gli ho detto di no"]
    )
    await talk(assistant, make_frames, speaker, requests=2)
    assert speaker.spoken == ["Sono le 14 e 5."]  # the TV's line gets no "non lo so fare"
    assert [r["outcome"] for r in assistant.history] == ["ok", "conversation_end"]
    assert speaker.beeps[-1] == "cancel" and assistant.state is State.IDLE


async def test_basta_ends_the_conversation(fake_vad, vad_settings, make_frames, matcher) -> None:
    assistant, speaker, _, _ = build(fake_vad, vad_settings, matcher, ["che ore sono", "basta"])
    await talk(assistant, make_frames, speaker, requests=2)
    assert [r["outcome"] for r in assistant.history] == ["ok", "stopped"]
    assert speaker.beeps == ["wake", "wake", "cancel"]  # no third window
    assert assistant.state is State.IDLE


async def test_window_zero_is_the_old_behaviour(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    assistant, speaker, _, _ = build(fake_vad, vad_settings, matcher, ["che ore sono"], 0.0)
    await talk(assistant, make_frames, speaker, requests=1)
    assert [r["outcome"] for r in assistant.history] == ["ok"]
    assert speaker.beeps == ["wake"]


async def test_no_conversation_after_pausing(fake_vad, vad_settings, make_frames, matcher) -> None:
    assistant, speaker, _, _ = build(fake_vad, vad_settings, matcher, ["vai in pausa"])
    await talk(assistant, make_frames, speaker, requests=1)
    assert len(assistant.history) == 1 and speaker.beeps == ["wake"]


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


async def test_basta_while_speaking_interrupts(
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
    assert len(assistant.history) == 1  # "basta" also closes the conversation
    assert assistant.state is State.IDLE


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
    (row,) = assistant.history  # no second request: the conversation is over
    assert row["outcome"] == "interrupted" and row["barge_in"] == SAID_ON_01_11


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
    assert len(assistant.history) == 1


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
    # Then the cut reply goes on (the user, 25/10): nothing of it had played in the fake.
    assert speaker.spoken[-1] == "Dicevo: Sono le 14 e 5." and second["resumed"] is True
    assert second["reply"] == "Oggi è domenica 18 ottobre 2026."  # the log keeps the answer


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


# --- IT-1 5.4: no "Dicevo:" after a question, nor after the answer to a doubtful hearing --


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
    fake_vad, vad_settings, make_frames, matcher, reply: str, unsure: bool = False
) -> tuple[list[dict], LongSpeaker]:
    """A request Claude answers with `reply`, cut by "che giorno è oggi" said over it."""
    speaker = LongSpeaker()
    assistant, _, _, r = build(
        fake_vad,
        vad_settings,
        matcher,
        ["chi ce l'ha fatta", "che giorno è oggi"],
        speaker=speaker,
        barge_in=barge(vad_settings, ["che giorno è oggi"]),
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
    # the user's log, 25/10: Whisper wrote a noise as "Mm-hmm." and it stopped the story.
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
    """Said over the reply, louder and with its echo: the automatic gain ignores it (the user
    25/10: the gain fell to +0 dB after one and the next requests came in at -42 dBFS)."""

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
    """the user's log 26/10 19:41: Whisper turned the reply's echo into new words."""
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
    """The answer tail as the user chose it on prova M (16/11): 200 ms with the monitor and with
    any output never measured, 0 with the PULSE 3D headset."""
    c = load_settings().conversation
    assert c.barge_in_needs_name and c.echo_similarity == 70.0 and c.echo_tail_ms == 400
    assert c.answer_echo_tail_ms == 200
    assert c.answer_echo_tail_by_output == {"Wireless Stereo Headset": 0}
    default = ConversationSettings()
    assert default.answer_echo_tail_ms == 200 and default.answer_echo_tail_by_output == {}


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
    """the user 28/10: the low beep that ends a conversation woke the "claudio" model."""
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
    assistant._echo_dbfs = 0.0  # no voice is louder than this echo
    await speak_over(assistant, make_frames, speaker)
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

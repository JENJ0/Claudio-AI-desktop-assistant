"""State machine with fake components: normal path, timeout, STT error, unknown command."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections.abc import AsyncIterator, Callable, Sequence

import numpy as np
import pytest

from claudio.app import Assistant, State
from claudio.audio.vad import Endpointer
from claudio.metrics import Interaction, MetricsWriter
from claudio.stt.recovery import NO_FIT, Fit, SecondHearing
from claudio.system import SystemControl
from claudio.tts.sentence_splitter import split_stream


class FakeWake:
    def __init__(self, fire_on: set[int], miss_on: set[int] | None = None) -> None:
        self.fire_on, self.miss_on, self.calls, self.resets = fire_on, miss_on or set(), 0, 0
        self.assistant: Assistant | None = None
        self.states: list[State] = []

    def process(self, frame: np.ndarray) -> tuple[str, float] | None:
        self.calls += 1
        if self.assistant is not None:
            self.states.append(self.assistant.state)
        return ("hey_claudio", 0.9) if self.calls in self.fire_on else None

    def pop_near_miss(self) -> tuple[str, float] | None:
        return ("hey_claudio", 0.3) if self.calls in self.miss_on else None

    def reset(self) -> None:
        self.resets += 1


class FakeStt:
    """Returns `text`, or the items of a list one call after another (the last one repeats)."""

    def __init__(
        self,
        text: str | list[str] = "apri chrome",
        error: bool = False,
        delay: float = 0,
    ) -> None:
        self.texts = [text] if isinstance(text, str) else text
        self.error, self.delay, self.audio = error, delay, None
        self.heard: list[np.ndarray] = []

    def transcribe(self, audio: np.ndarray) -> str:
        self.audio = audio
        self.heard.append(audio)
        if self.delay:
            time.sleep(self.delay)  # runs in a worker thread, like Whisper
        if self.error:
            raise RuntimeError("CUDA esplosa")
        return self.texts[min(len(self.heard), len(self.texts)) - 1]

    def hear_name(self, audio: np.ndarray) -> SecondHearing:
        """The wake word's check, wired by the real startup: the text, nothing scored."""
        return SecondHearing(self.transcribe(audio), lambda texts: [NO_FIT] * len(texts))


class FakeResponder:
    def __init__(self) -> None:
        self.last_route: dict = {}
        self.seen: list[str] = []
        self.awaiting = False
        self.name_needed = False
        self.asked_question = False
        self.answer_expected = False
        self.question_waiting: tuple[str, int] | None = None
        self.claude_replied = False
        self.prepared = 0

    def name_said(self) -> None:
        pass

    @property
    def needs_voice(self) -> bool:
        return self.awaiting  # the fake's questions are all "Confermi?"

    def prepare(self) -> None:
        self.prepared += 1

    def understands(self, text: str, memory: bool = True) -> bool:
        return True

    def keeps_verb(self, heard: str, candidate: str) -> bool:
        return True

    def is_stop(self, text: str) -> bool:
        return False

    def closes_session(self, text: str) -> bool:
        return False

    def is_resume(self, text: str) -> bool:
        return False

    def cancel_pending(
        self, silence: bool = False, cut: bool = False, takeover: bool = False
    ) -> None:
        pass

    def stop_acting(self) -> None:
        pass

    def reply_cut(self, played: Sequence[str], handle: object | None = None) -> None:
        return None

    async def respond(self, text: str, named: bool = False) -> AsyncIterator[str]:
        self.seen.append(text)
        if "chrome" in text:
            self.last_route = {"route": "local", "command": "open_chrome"}
            yield "Apro "
            yield "Chrome."
        else:
            self.last_route = {"route": "unknown"}
            yield "Questo non lo so ancora fare."


class FakeSpeaker:
    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.beeps: list[str] = []
        self.ducks: list[float | None] = []
        self.played: list[str] = []
        self.queued = 0.0  # seconds still coming out of the speakers after a sound
        self.output_name = ""  # the output it plays on: one never measured
        self.first_sound_delay_s = 0.0
        self._cancel = threading.Event()  # set by interrupt(): the reply stops at once
        self._wake: Callable[[], None] | None = None  # wakes speak() waiting for text

    async def _before_first_sound(self) -> None:
        """Hook: time before the first sentence is audible (a subclass makes it last)."""

    async def _during_sentence(self) -> None:
        """Hook: time a sentence lasts once it started (a subclass makes it last)."""

    def queued_s(self) -> float:
        return self.queued

    def interrupt(self) -> None:
        self._cancel.set()
        if (wake := self._wake) is not None:
            wake()  # may come from another thread, as the real one's

    def duck(self, volume: float | None) -> None:
        self.ducks.append(volume)

    async def beep(self, kind: str = "wake") -> None:
        self.beeps.append(kind)

    async def speak(
        self,
        text_stream: AsyncIterator[str],
        on_first_audio: Callable[[], None] | None = None,
    ) -> None:
        """Like the real speaker: sentence by sentence, first audio at the first one, and
        interrupt() stops it, also while it waits for text. `spoken` is what it read."""
        self._cancel.clear()
        self.played = []
        read: list[str] = []
        queue: asyncio.Queue[str | None] = asyncio.Queue()

        async def produce() -> None:
            try:
                async for sentence in split_stream(chunks()):
                    queue.put_nowait(sentence)
                    await asyncio.sleep(0)  # speak() acts before more text is read
            finally:
                queue.put_nowait(None)

        async def chunks() -> AsyncIterator[str]:
            async for chunk in text_stream:
                read.append(chunk)
                yield chunk

        loop = asyncio.get_running_loop()
        self._wake = lambda: loop.call_soon_threadsafe(queue.put_nowait, None)
        producer = asyncio.create_task(produce())
        first = True
        try:
            while (sentence := await queue.get()) is not None and not self._cancel.is_set():
                if first:
                    await self._before_first_sound()
                    if self._cancel.is_set():
                        break
                    if on_first_audio:
                        on_first_audio()
                first = False
                self.played.append(sentence)
                await self._during_sentence()
        finally:
            self._wake = None
            producer.cancel()
            (result,) = await asyncio.gather(producer, return_exceptions=True)
            self.spoken.append("".join(read))
        if isinstance(result, Exception):
            raise result


class AudioClock:
    """Advances 80 ms per frame, as a live microphone does."""

    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def build(
    fake_vad, vad_settings, stt: FakeStt, wake_frames: set[int], tmp_path=None, audio_sink=None
):
    wake = FakeWake(wake_frames)
    speaker = FakeSpeaker()
    responder = FakeResponder()
    metrics = MetricsWriter(tmp_path / "metrics.jsonl") if tmp_path else None
    assistant = Assistant(
        wake,
        Endpointer(fake_vad, vad_settings),
        stt,
        responder,
        speaker,
        metrics,
        clock=AudioClock(),
        audio_sink=audio_sink,
    )
    wake.assistant = assistant
    return assistant, wake, speaker, responder


async def run_frames(assistant: Assistant, frames: list[np.ndarray]) -> None:
    clock = assistant.clock
    assert isinstance(clock, AudioClock)

    async def gen():
        for f in frames:
            clock.t += 0.08
            yield f
            for _ in range(5):  # let the pipeline task progress, like real audio
                await asyncio.sleep(0)

    await assistant.run(gen())


async def test_normal_path(fake_vad, vad_settings, make_frames, tmp_path) -> None:
    stt = FakeStt()
    assistant, wake, speaker, responder = build(fake_vad, vad_settings, stt, {3}, tmp_path)
    frames = (
        make_frames("silence", 400)
        + make_frames("silence", 240)
        + make_frames("speech", 1000)
        + make_frames("silence", 800)
    )
    await run_frames(assistant, frames)

    assert speaker.beeps == ["wake"]
    assert speaker.spoken == ["Apro Chrome."]
    assert responder.seen == ["apri chrome"]
    assert responder.prepared == 1  # at the wake word: Claude's connection opens early
    assert stt.audio is not None and len(stt.audio) > 16000
    assert assistant.state is State.IDLE
    assert wake.resets >= 1  # at the end, and again once the beep it heard is over
    row = assistant.history[-1]
    assert row["outcome"] == "ok" and row["command"] == "open_chrome"
    assert row["wake_word"] == "hey_claudio"
    assert row["m1_ms"] is not None and row["m2_ms"] >= row["m1_ms"] >= 0
    assert (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").count("\n") == 1


async def test_state_listeners_hear_every_change(fake_vad, vad_settings, make_frames) -> None:
    """The on-screen presence follows these. A listener that fails is only logged: the next
    ones still hear the change and the request is answered as usual."""
    assistant, _wake, speaker, _ = build(fake_vad, vad_settings, FakeStt(), {3})
    heard: list[State] = []

    def broken(state: State) -> None:
        raise RuntimeError("the window is gone")

    assistant.subscribe(broken)
    assistant.subscribe(heard.append)
    frames = make_frames("silence", 640) + make_frames("speech", 1000) + make_frames("silence", 800)
    await run_frames(assistant, frames)

    assert heard == [
        State.LISTENING,
        State.TRANSCRIBING,
        State.RESPONDING,
        State.SPEAKING,
        State.IDLE,
    ]
    assert speaker.spoken == ["Apro Chrome."]


async def test_audible_ms_adds_the_delay_to_m1(fake_vad, vad_settings, make_frames) -> None:
    assistant, _wake, speaker, _ = build(fake_vad, vad_settings, FakeStt(), {3})
    speaker.first_sound_delay_s = 0.125
    frames = make_frames("silence", 640) + make_frames("speech", 1000) + make_frames("silence", 800)
    await run_frames(assistant, frames)
    row = assistant.history[-1]
    assert row["audible_ms"] == pytest.approx(row["m1_ms"] + 125, abs=0.2)

    quiet, _wake, _speaker, _ = build(fake_vad, vad_settings, FakeStt(), {1})
    await run_frames(quiet, make_frames("silence", 3600))
    assert quiet.history[-1]["audible_ms"] is None  # nothing was said back


async def test_first_audible_is_written_only_the_first_time(fake_vad, vad_settings) -> None:
    """The first audio can be marked by the reply path and again by `_on_first_audio`: the
    mark of the first sound stays, a later call does not move it."""
    assistant, _wake, speaker, _ = build(fake_vad, vad_settings, FakeStt(), {3})
    clock = assistant.clock
    assert isinstance(clock, AudioClock)
    inter = Interaction(clock=clock)
    speaker.first_sound_delay_s = 0.125
    assistant._mark_first_audio(inter)
    first = inter.marks["first_audible"]
    clock.t += 1.0
    speaker.first_sound_delay_s = 0.5
    assistant._mark_first_audio(inter)
    assert first == pytest.approx(clock.t - 1.0 + 0.125)
    assert inter.marks["first_audible"] == first


async def test_timeout_without_speech(fake_vad, vad_settings, make_frames) -> None:
    stt = FakeStt()
    assistant, _wake, speaker, _ = build(fake_vad, vad_settings, stt, {1})
    await run_frames(assistant, make_frames("silence", 3600))
    assert speaker.beeps == ["wake", "cancel"]
    assert stt.audio is None and speaker.spoken == []
    assert assistant.history[-1]["outcome"] == "timeout"
    assert assistant.state is State.IDLE


async def test_stt_error_plays_error_beep_and_recovers(fake_vad, vad_settings, make_frames) -> None:
    stt = FakeStt(error=True)
    assistant, _wake, speaker, _ = build(fake_vad, vad_settings, stt, {1, 40})
    utterance = make_frames("speech", 800) + make_frames("silence", 800)
    # first wake (frame 1) fails in STT; second wake later works again
    frames = make_frames("silence", 80) + utterance + make_frames("silence", 1600)
    await run_frames(assistant, frames)
    assert speaker.beeps[:2] == ["wake", "error"]
    assert assistant.history[0]["outcome"] == "error"
    assert assistant.state is State.IDLE


async def test_unknown_command_gets_fixed_reply(fake_vad, vad_settings, make_frames) -> None:
    stt = FakeStt(text="prenota un volo")
    assistant, _, speaker, _ = build(fake_vad, vad_settings, stt, {1})
    await run_frames(
        assistant,
        make_frames("silence", 80) + make_frames("speech", 800) + make_frames("silence", 800),
    )
    assert speaker.spoken == ["Questo non lo so ancora fare."]
    assert assistant.history[-1]["route"] == "unknown"


async def test_empty_transcription_cancels(fake_vad, vad_settings, make_frames) -> None:
    stt = FakeStt(text="")
    assistant, _, speaker, _ = build(fake_vad, vad_settings, stt, {1})
    await run_frames(
        assistant,
        make_frames("silence", 80) + make_frames("speech", 800) + make_frames("silence", 800),
    )
    assert speaker.spoken == [] and speaker.beeps == ["wake", "cancel"]
    assert assistant.history[-1]["outcome"] == "empty"


async def test_wake_word_ignored_while_busy(fake_vad, vad_settings, make_frames) -> None:
    stt = FakeStt()
    # wake fires on every frame it sees: frames must reach it only in IDLE
    assistant, wake, _speaker, _ = build(fake_vad, vad_settings, stt, set(range(1, 1000)))
    frames = make_frames("speech", 800) + make_frames("silence", 800)
    await run_frames(assistant, frames)
    assert wake.states and set(wake.states) == {State.IDLE}
    assert wake.calls < len(frames) / 4


async def test_heard_audio_is_saved_with_its_level(fake_vad, vad_settings, make_frames) -> None:
    saved: list[tuple[np.ndarray, str]] = []

    def sink(audio: np.ndarray, outcome: str) -> str:
        saved.append((audio, outcome))
        return f"{outcome}.wav"

    assistant, *_ = build(fake_vad, vad_settings, FakeStt(), {3, 25}, audio_sink=sink)
    frames = (
        make_frames("silence", 400)  # wake on frame 3
        + make_frames("speech", 1000)
        + make_frames("silence", 800)
        + make_frames("silence", 5000)  # second wake after 1.8 s, then nothing said
    )
    await run_frames(assistant, frames)

    ok, timeout = assistant.history
    assert (ok["outcome"], ok["audio_file"], ok["vad_max"]) == ("ok", "ok.wav", 0.9)
    assert ok["prewake_ms"] == 240 and ok["input_dbfs"] > -20
    assert timeout["audio_file"] == "timeout.wav" and timeout["vad_max"] == 0.0
    assert timeout["prewake_ms"] == 1500 and timeout["input_dbfs"] == -120.0
    audio, outcome = saved[0]
    assert outcome == "ok" and audio.dtype == np.float32
    assert len(audio) > 16000 * (0.24 + 1.0)  # 240 ms before the wake word + the phrase


async def test_failing_audio_sink_does_not_break_the_request(
    fake_vad, vad_settings, make_frames
) -> None:
    def sink(audio: np.ndarray, outcome: str) -> str:
        raise OSError("disk full")

    assistant, _, speaker, _ = build(fake_vad, vad_settings, FakeStt(), {1}, audio_sink=sink)
    await run_frames(
        assistant,
        make_frames("silence", 80) + make_frames("speech", 800) + make_frames("silence", 800),
    )
    assert speaker.spoken == ["Apro Chrome."]
    assert assistant.history[-1]["outcome"] == "ok" and "audio_file" not in assistant.history[-1]
    assert assistant.state is State.IDLE


class NotingSink:
    """An audio sink with a note(), like UtteranceRecorder."""

    def __init__(self, error: bool = False) -> None:
        self.error, self.notes = error, []

    def __call__(self, audio: np.ndarray, outcome: str) -> str:
        return f"{outcome}.wav"

    def note(self, name: str, meta: dict) -> None:
        if self.error:
            raise OSError("disk full")
        self.notes.append((name, meta))


async def test_finish_saves_the_gain_before_the_level_moves(
    fake_vad, vad_settings, make_frames
) -> None:
    class Level:
        gain_db = 6.0

        def observe(self, stats) -> None:
            self.gain_db += 3  # the next request is heard with this one

    stt = FakeStt()
    stt.last_prompt = "Cartelle: Tesi."
    sink = NotingSink()
    assistant = Assistant(
        FakeWake({1}),
        Endpointer(fake_vad, vad_settings),
        stt,
        FakeResponder(),
        FakeSpeaker(),
        clock=AudioClock(),
        level=Level(),
        audio_sink=sink,
    )
    await run_frames(
        assistant,
        make_frames("silence", 80) + make_frames("speech", 800) + make_frames("silence", 800),
    )
    assert assistant.history[-1]["gain_db"] == 6.0
    assert sink.notes == [("ok.wav", {"whisper_prompt": "Cartelle: Tesi.", "gain_db": 6.0})]


async def test_a_timeout_note_has_no_prompt_of_an_earlier_request(
    fake_vad, vad_settings, make_frames
) -> None:
    stt = FakeStt()
    stt.last_prompt = "Cartelle: Tesi."  # what the first request's pass left behind
    sink = NotingSink()
    assistant, *_ = build(fake_vad, vad_settings, stt, {3, 25}, audio_sink=sink)
    frames = (
        make_frames("silence", 400)
        + make_frames("speech", 1000)
        + make_frames("silence", 800)
        + make_frames("silence", 5000)  # second wake after 1.8 s, then nothing said
    )
    await run_frames(assistant, frames)
    assert [r["outcome"] for r in assistant.history] == ["ok", "timeout"]
    assert [(n, m["whisper_prompt"]) for n, m in sink.notes] == [
        ("ok.wav", "Cartelle: Tesi."),
        ("timeout.wav", ""),
    ]


class PromptedStt(FakeStt):
    """Each pass leaves the prompt `P<n>`, like the real transcriber's last_prompt."""

    last_prompt = ""

    def transcribe(self, audio: np.ndarray) -> str:
        text = super().transcribe(audio)
        self.last_prompt = f"P{len(self.heard)}"
        return text


async def test_a_wake_word_alone_then_silence_keeps_the_pass_that_ran_in_the_note(
    fake_vad, vad_settings, make_frames
) -> None:
    sink = NotingSink()
    stt = PromptedStt(text="Hey Claudio.")
    assistant, *_ = build(fake_vad, vad_settings, stt, {1}, audio_sink=sink)
    frames = (
        make_frames("silence", 80)
        + make_frames("speech", 400)
        + make_frames("silence", 480)  # only the wake word, then nothing
        + make_frames("silence", 5000)
    )
    await run_frames(assistant, frames)
    (row,) = assistant.history
    assert row["outcome"] == "timeout" and row["relisten"] == "Hey Claudio."
    assert sink.notes == [
        ("timeout.wav", {"whisper_prompt": "P1", "gain_db": 0.0})
    ]  # the pass that ran, and the one a replay of this clip would run again


async def test_a_request_after_the_wake_word_alone_ends_with_its_own_prompt(
    fake_vad, vad_settings, make_frames
) -> None:
    sink = NotingSink()
    stt = PromptedStt(text=["Hey Claudio.", "apri chrome"], delay=0.2)
    assistant, *_ = build(fake_vad, vad_settings, stt, {1}, audio_sink=sink)
    frames = (
        make_frames("silence", 80)
        + make_frames("speech", 400)
        + make_frames("silence", 480)
        + make_frames("speech", 800)
        + make_frames("silence", 800)
    )
    await run_frames(assistant, frames)
    assert assistant.history[-1]["relisten"] == "Hey Claudio."
    assert [m["whisper_prompt"] for _, m in sink.notes] == ["P2"]


async def test_a_note_that_cannot_be_written_does_not_stop_the_reply(
    fake_vad, vad_settings, make_frames, caplog
) -> None:
    assistant, _, speaker, _ = build(
        fake_vad, vad_settings, FakeStt(), {1}, audio_sink=NotingSink(error=True)
    )
    with caplog.at_level("ERROR"):
        await run_frames(
            assistant,
            make_frames("silence", 80) + make_frames("speech", 800) + make_frames("silence", 800),
        )
    row = assistant.history[-1]
    assert speaker.spoken == ["Apro Chrome."]
    assert row["outcome"] == "ok" and row["audio_file"] == "ok.wav"
    assert "Impossibile salvare la nota" in caplog.text


async def test_a_metrics_file_held_by_another_program_does_not_wedge_the_assistant(
    fake_vad, vad_settings, make_frames, tmp_path
) -> None:
    # A directory where metrics.jsonl should be: opening it for append raises OSError, as a
    # file locked by another program does on Windows.
    (tmp_path / "metrics.jsonl").mkdir()
    assistant, _wake, _speaker, responder = build(
        fake_vad, vad_settings, FakeStt(), {1, 40}, tmp_path
    )
    utterance = make_frames("speech", 800) + make_frames("silence", 800)
    frames = make_frames("silence", 80) + utterance + make_frames("silence", 1600) + utterance
    await run_frames(assistant, frames + make_frames("silence", 800))
    assert assistant.state is State.IDLE
    assert responder.seen == ["apri chrome", "apri chrome"]  # the next request was heard
    assert len(assistant.history) == 2 and assistant.history[-1]["outcome"] == "ok"


async def test_near_miss_is_logged_without_waking(fake_vad, vad_settings, make_frames, tmp_path):
    saved: list[str] = []

    def sink(audio: np.ndarray, outcome: str) -> str:
        saved.append(outcome)
        return f"{outcome}.wav"

    wake = FakeWake(set(), miss_on={20})
    speaker = FakeSpeaker()
    assistant = Assistant(
        wake,
        Endpointer(fake_vad, vad_settings),
        FakeStt(),
        FakeResponder(),
        speaker,
        MetricsWriter(tmp_path / "metrics.jsonl"),
        clock=AudioClock(),
        audio_sink=sink,
    )
    await run_frames(assistant, make_frames("silence", 2400))
    assert speaker.beeps == [] and assistant.state is State.IDLE and not assistant.history
    assert saved == ["near_miss"]
    row = json.loads((tmp_path / "metrics.jsonl").read_text(encoding="utf-8"))
    assert row["outcome"] == "near_miss" and row["wake_score"] == 0.3
    assert row["audio_file"] == "near_miss.wav" and row["m2_ms"] is None


class SecondChance:
    """Stands for Whisper listening to the last 2.5 s after a near miss."""

    def __init__(
        self,
        text: str = "",
        error: bool = False,
        gate: threading.Event | None = None,
        fit: Callable[[Sequence[str]], list[Fit]] | None = None,
    ) -> None:
        self.text, self.error, self.gate, self.heard = text, error, gate, []
        # The forced score of any text on the same audio: nothing fits unless a test says so.
        self.fit = fit or (lambda texts: [NO_FIT] * len(texts))

    def __call__(self, audio: np.ndarray) -> SecondHearing:
        self.heard.append(audio)
        if self.gate is not None:
            self.gate.wait(5)  # runs in a worker thread, like Whisper
        if self.error:
            raise RuntimeError("CUDA esplosa")
        return SecondHearing(self.text, self.fit)


def with_second_chance(fake_vad, vad_settings, check: SecondChance, tmp_path):
    wake = FakeWake(set(), miss_on={20})
    speaker = FakeSpeaker()
    assistant = Assistant(
        wake,
        Endpointer(fake_vad, vad_settings),
        FakeStt(),
        FakeResponder(),
        speaker,
        MetricsWriter(tmp_path / "metrics.jsonl"),
        clock=AudioClock(),
        audio_sink=lambda audio, outcome: f"{outcome}.wav",
        second_chance=check,
    )
    return assistant, speaker


async def test_second_chance_wakes_when_whisper_hears_the_name(
    fake_vad, vad_settings, make_frames, tmp_path
) -> None:
    check = SecondChance("Hey Claudio.")
    assistant, speaker = with_second_chance(fake_vad, vad_settings, check, tmp_path)
    await run_frames(assistant, make_frames("silence", 2400))
    assert len(check.heard) == 1 and 0 < len(check.heard[0]) <= 40000  # the last 2.5 s
    assert speaker.beeps == ["wake"] and assistant.state is State.LISTENING
    info = assistant._interaction.info
    assert info["second_chance"] == "Hey Claudio." and info["wake_score"] == 0.3
    assert info["second_chance_ms"] >= 0
    await run_frames(assistant, make_frames("speech", 800) + make_frames("silence", 800))
    assert speaker.spoken == ["Apro Chrome."]
    assert assistant.history[-1]["outcome"] == "ok"
    assert assistant.history[-1]["second_chance"] == "Hey Claudio."
    assert not (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").count("near_miss")


async def test_second_chance_keeps_the_near_miss_when_it_hears_something_else(
    fake_vad, vad_settings, make_frames, tmp_path
) -> None:
    assistant, speaker = with_second_chance(
        fake_vad, vad_settings, SecondChance("il gatto dorme sul divano"), tmp_path
    )
    await run_frames(assistant, make_frames("silence", 2400))
    assert speaker.beeps == [] and assistant.state is State.IDLE
    row = json.loads((tmp_path / "metrics.jsonl").read_text(encoding="utf-8"))
    assert row["outcome"] == "near_miss" and row["audio_file"] == "near_miss.wav"
    assert row["second_chance"] == "il gatto dorme sul divano" and row["second_chance_ms"] >= 0


class NoCommands(FakeResponder):
    def understands(self, text: str) -> bool:
        return False


def second_chance_with(
    fake_vad, vad_settings, check: SecondChance, tmp_path, responder=None, **options
):
    """A near miss of "hey_claudio" (0.3) at frame 20, with the given Assistant options."""
    speaker = FakeSpeaker()
    assistant = Assistant(
        FakeWake(set(), miss_on={20}),
        Endpointer(fake_vad, vad_settings),
        FakeStt(),
        responder or FakeResponder(),
        speaker,
        MetricsWriter(tmp_path / "metrics.jsonl"),
        clock=AudioClock(),
        second_chance=check,
        **options,
    )
    return assistant, speaker


async def test_no_voice_no_whisper(fake_vad, vad_settings, make_frames, tmp_path) -> None:
    """A click, a key, the headset's gate opening: Silero hears no voice, Whisper is not even
    asked, and no audio is kept: the row alone counts it."""
    saved: list[str] = []
    check = SecondChance("Claudio.")
    assistant, speaker = second_chance_with(
        fake_vad,
        vad_settings,
        check,
        tmp_path,
        voice_meter=lambda audio: 32,
        wake_min_voice_ms=96,
        rejected_sink=lambda audio, kind: saved.append(kind) or f"rejected/{kind}.wav",
    )
    await run_frames(assistant, make_frames("silence", 2400))
    assert check.heard == [] and speaker.beeps == [] and assistant.state is State.IDLE
    assert saved == []  # no voice, nothing worth keeping: only the row stays
    row = json.loads((tmp_path / "metrics.jsonl").read_text(encoding="utf-8"))
    assert row["outcome"] == "near_miss" and row["rejected"] == "no_voice"
    assert row["wake_voice_ms"] == 32 and "audio_file" not in row


def no_voice_click(fake_vad, vad_settings, tmp_path, saved: list[str], **options):
    """A weak "hey_claudio" on a click: the voice meter hears 32 ms; sinks record what is saved."""
    options.setdefault(
        "rejected_sink", lambda audio, kind: saved.append(kind) or f"rejected/{kind}.wav"
    )
    return second_chance_with(
        fake_vad,
        vad_settings,
        SecondChance("Claudio."),
        tmp_path,
        voice_meter=lambda audio: 32,
        wake_min_voice_ms=96,
        audio_sink=lambda audio, kind: saved.append(kind) or f"{kind}.wav",
        **options,
    )


async def test_a_near_miss_with_no_voice_saves_no_wav(
    fake_vad, vad_settings, make_frames, tmp_path
) -> None:
    saved: list[str] = []
    assistant, _ = no_voice_click(fake_vad, vad_settings, tmp_path, saved)
    await run_frames(assistant, make_frames("silence", 2400))
    assert saved == []


async def test_a_near_miss_with_voice_still_saves_its_wav(
    fake_vad, vad_settings, make_frames, tmp_path
) -> None:
    saved: list[str] = []
    assistant, _ = second_chance_with(
        fake_vad,
        vad_settings,
        SecondChance("il gatto dorme sul divano"),
        tmp_path,
        voice_meter=lambda audio: 480,
        wake_min_voice_ms=96,
        rejected_sink=lambda audio, kind: saved.append(kind) or f"rejected/{kind}.wav",
    )
    await run_frames(assistant, make_frames("silence", 2400))
    assert saved == ["no_name"]
    row = json.loads((tmp_path / "metrics.jsonl").read_text(encoding="utf-8"))
    assert row["audio_file"] == "rejected/no_name.wav"


async def test_a_near_miss_with_no_voice_still_counts_in_the_metrics(
    fake_vad, vad_settings, make_frames, tmp_path
) -> None:
    notes: list[str] = []

    def sink(audio: np.ndarray, kind: str) -> str:
        return f"rejected/{kind}.wav"

    sink.note = lambda name, meta: notes.append(name)  # type: ignore[attr-defined]
    assistant, _ = no_voice_click(fake_vad, vad_settings, tmp_path, [], rejected_sink=sink)
    await run_frames(assistant, make_frames("silence", 2400))
    rows = (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 1
    row = json.loads(rows[0])
    assert row["outcome"] == "near_miss" and row["rejected"] == "no_voice"
    assert "audio_file" not in row
    assert notes == []  # nothing was noted for a file that was not written


async def test_noise_writes_no_info_line(
    fake_vad, vad_settings, make_frames, tmp_path, caplog
) -> None:
    """A click (weak wake, then no voice) and a clear wake on silence: debug lines only."""
    caplog.set_level(logging.INFO, logger="claudio")
    assistant, _ = no_voice_click(fake_vad, vad_settings, tmp_path, [], confirm_below=0.95)
    assistant.wake.fire_on = {20}  # a real weak detection: reaches "Wake word debole"
    await run_frames(assistant, make_frames("silence", 2400))
    quiet, _ = strong_wake_with(
        fake_vad,
        vad_settings,
        tmp_path,
        voice_meter=lambda audio: 0,
        wake_min_voice_ms=96,
        rejected_sink=lambda audio, kind: f"rejected/{kind}.wav",
    )
    await run_frames(quiet, make_frames("silence", 2400))
    noise = [r.getMessage() for r in caplog.records if r.name.startswith("claudio.app")]
    noise = [m for m in noise if not m.startswith("Pronto")]  # the start-up line, not noise
    assert noise == []


async def test_a_noisy_model_with_no_voice_leaves_no_wav_and_no_row(
    fake_vad, vad_settings, make_frames, tmp_path
) -> None:
    saved: list[str] = []
    assistant, _ = no_voice_click(
        fake_vad, vad_settings, tmp_path, saved, always_confirm=frozenset({"hey_claudio"})
    )
    await run_frames(assistant, make_frames("silence", 2400))
    assert saved == []
    assert not (tmp_path / "metrics.jsonl").exists()


def strong_wake_with(fake_vad, vad_settings, tmp_path, **options):
    """A clear "hey_claudio" (0.9) at frame 20, no second chance needed."""
    speaker = FakeSpeaker()
    assistant = Assistant(
        FakeWake({20}),
        Endpointer(fake_vad, vad_settings),
        FakeStt(),
        FakeResponder(),
        speaker,
        MetricsWriter(tmp_path / "metrics.jsonl"),
        clock=AudioClock(),
        **options,
    )
    return assistant, speaker


async def test_a_clear_wake_on_silence_is_no_wake(
    fake_vad, vad_settings, make_frames, tmp_path
) -> None:
    """31/10 12:45:36: "hey_claudio" at 0.77 on the headset's gate (-87 dBFS), then "Nessuna
    richiesta": a clear score needs a voice too, as a weak one does. Fired for several frames
    in a row, it is logged and saved once."""
    saved: list[str] = []
    assistant, speaker = strong_wake_with(
        fake_vad,
        vad_settings,
        tmp_path,
        voice_meter=lambda audio: 0,
        wake_min_voice_ms=96,
        rejected_sink=lambda audio, kind: saved.append(kind) or f"rejected/{kind}.wav",
    )
    assistant.wake.fire_on = {20, 21, 22}
    await run_frames(assistant, make_frames("silence", 2400))
    assert speaker.beeps == [] and assistant.state is State.IDLE
    assert saved == []
    row = json.loads((tmp_path / "metrics.jsonl").read_text(encoding="utf-8"))
    assert row["outcome"] == "near_miss" and row["rejected"] == "no_voice"
    assert row["wake_score"] == 0.9 and row["wake_voice_ms"] == 0


async def test_a_clear_wake_with_a_voice_wakes_at_once(
    fake_vad, vad_settings, make_frames, tmp_path
) -> None:
    assistant, speaker = strong_wake_with(
        fake_vad, vad_settings, tmp_path, voice_meter=lambda audio: 480, wake_min_voice_ms=96
    )
    await run_frames(assistant, make_frames("silence", 2400))
    assert speaker.beeps == ["wake"]
    assert assistant._interaction is not None
    assert assistant._interaction.info["wake_voice_ms"] == 480


async def test_a_voice_goes_on_to_whisper(fake_vad, vad_settings, make_frames, tmp_path) -> None:
    check = SecondChance("Claudio.")
    assistant, speaker = second_chance_with(
        fake_vad, vad_settings, check, tmp_path, voice_meter=lambda audio: 480, wake_min_voice_ms=96
    )
    await run_frames(assistant, make_frames("silence", 2400))
    assert len(check.heard) == 1 and speaker.beeps == ["wake"]
    assert assistant._interaction is not None
    assert assistant._interaction.info["wake_voice_ms"] == 480


@pytest.mark.parametrize(
    ("heard", "voice", "wakes"),
    [
        ("", None, False),  # 30/10 14:00:43: too quiet for Whisper, then "Nessuna richiesta"
        ("", 480, True),  # a voice Whisper could not write: the request will be verified
        ("Grazie.", None, True),  # Whisper's guess on a lone word
    ],
)
async def test_an_unclear_name_wakes_only_on_a_voice(
    fake_vad, vad_settings, make_frames, tmp_path, heard: str, voice: int | None, wakes: bool
) -> None:
    assistant, speaker = second_chance_with(
        fake_vad,
        vad_settings,
        SecondChance(heard),
        tmp_path,
        responder=NoCommands(),
        voice_meter=None if voice is None else (lambda audio: voice),
        wake_min_voice_ms=96,
        verify_wake=True,
        always_confirm=frozenset({"hey_claudio"}),
        unclear_min=0.2,
    )
    await run_frames(assistant, make_frames("silence", 2400))
    assert (speaker.beeps == ["wake"]) is wakes
    assert (assistant.state is State.LISTENING) is wakes


async def test_a_zero_voice_floor_still_never_wakes_on_silence(
    fake_vad, vad_settings, make_frames, tmp_path
) -> None:
    """min_voice_ms = 0 lets Whisper hear everything, but an empty text on 0 ms of voice is
    still silence, never an unclear name (review 31/10)."""
    assistant, speaker = second_chance_with(
        fake_vad,
        vad_settings,
        SecondChance(""),
        tmp_path,
        responder=NoCommands(),
        voice_meter=lambda audio: 0,
        wake_min_voice_ms=0,
        verify_wake=True,
        always_confirm=frozenset({"hey_claudio"}),
        unclear_min=0.2,
    )
    await run_frames(assistant, make_frames("silence", 2400))
    assert speaker.beeps == [] and assistant.state is State.IDLE


async def test_a_noisy_models_misfires_leave_only_their_audio(
    fake_vad, vad_settings, make_frames, tmp_path
) -> None:
    """ "claudio" alone fires often on noise: its rejected detections are saved apart (the
    negatives to retrain it on), without a metrics row each."""
    saved: list[str] = []
    assistant, speaker = second_chance_with(
        fake_vad,
        vad_settings,
        SecondChance("il gatto dorme"),
        tmp_path,
        responder=NoCommands(),
        always_confirm=frozenset({"hey_claudio"}),
        rejected_sink=lambda audio, kind: saved.append(kind) or f"{kind}.wav",
    )
    await run_frames(assistant, make_frames("silence", 2400))
    assert saved == ["no_name"] and speaker.beeps == []
    assert not (tmp_path / "metrics.jsonl").exists()


async def test_a_failing_second_chance_is_a_plain_near_miss(
    fake_vad, vad_settings, make_frames, tmp_path, caplog
) -> None:
    assistant, speaker = with_second_chance(
        fake_vad, vad_settings, SecondChance(error=True), tmp_path
    )
    with caplog.at_level("ERROR"):
        await run_frames(assistant, make_frames("silence", 2400))
    assert speaker.beeps == [] and assistant.state is State.IDLE
    row = json.loads((tmp_path / "metrics.jsonl").read_text(encoding="utf-8"))
    assert row["outcome"] == "near_miss" and row["second_chance"] == ""
    assert "CUDA esplosa" in caplog.text


async def test_second_chance_never_wakes_a_busy_assistant(
    fake_vad, vad_settings, make_frames, tmp_path
) -> None:
    """Whisper answers after the model itself woke CLAUDIO: no second wake, no second beep."""
    gate = threading.Event()
    check = SecondChance("Hey Claudio", gate=gate)
    assistant, speaker = with_second_chance(fake_vad, vad_settings, check, tmp_path)
    assistant.wake.fire_on = {22}
    for frame in make_frames("silence", 2400):
        assistant.clock.t += 0.08
        await assistant.handle_frame(frame)
        await asyncio.sleep(0)  # lets the second chance start (it waits on the gate)
    assert assistant.state is State.LISTENING and speaker.beeps == ["wake"]
    gate.set()
    await assistant.wait_idle()
    assert speaker.beeps == ["wake"] and assistant.state is State.LISTENING
    row = json.loads((tmp_path / "metrics.jsonl").read_text(encoding="utf-8"))
    assert row["outcome"] == "near_miss" and row["second_chance"] == "Hey Claudio"
    # Not a rejection: no WAV kept apart as a negative to retrain the wake word on.
    assert row["superseded"] is True and "audio_file" not in row and "rejected" not in row


async def test_a_wake_word_check_in_progress_is_told_while_the_state_is_still_idle(
    fake_vad, vad_settings, make_frames, tmp_path
) -> None:
    """capture.may_switch: no switch of microphone while Whisper listens to the phrase."""
    gate = threading.Event()
    check = SecondChance("il gatto dorme", gate=gate)
    assistant, _ = with_second_chance(fake_vad, vad_settings, check, tmp_path)
    assert not assistant.checking_wake
    for frame in make_frames("silence", 2400):
        assistant.clock.t += 0.08
        await assistant.handle_frame(frame)
        await asyncio.sleep(0)  # lets the second chance start (it waits on the gate)
    assert assistant.state is State.IDLE and assistant.checking_wake
    gate.set()
    await assistant.wait_idle()
    assert not assistant.checking_wake


async def test_going_busy_counts_ahead_of_no_voice(
    fake_vad, vad_settings, make_frames, tmp_path
) -> None:
    """Busy by the time the voice meter answers: a row for the record, and no WAV kept apart as
    a negative to retrain the wake word on, even if the meter heard no voice."""
    reached, gate = threading.Event(), threading.Event()
    saved: list[str] = []

    def meter(audio: np.ndarray) -> int:
        reached.set()
        gate.wait(5)
        return 0

    assistant, _ = second_chance_with(
        fake_vad,
        vad_settings,
        SecondChance("Hey Claudio"),
        tmp_path,
        voice_meter=meter,
        wake_min_voice_ms=96,
        rejected_sink=lambda audio, kind: saved.append(kind) or f"{kind}.wav",
    )
    for frame in make_frames("silence", 1840):  # near miss on the 20th, +3 for the wait
        await assistant.handle_frame(frame)
    for _ in range(500):
        if reached.is_set():
            break
        await asyncio.sleep(0.01)
    assert reached.is_set()
    assistant.state = State.RESPONDING
    gate.set()
    await assistant.wait_idle()
    row = json.loads((tmp_path / "metrics.jsonl").read_text(encoding="utf-8"))
    assert row["superseded"] is True and "rejected" not in row and saved == []


async def test_a_second_chance_over_a_phrase_already_begun_keeps_to_its_lead_in(
    fake_vad, vad_settings, make_frames, tmp_path
) -> None:
    """The name heard with the voice still going: the phrase is the 1.5 s of lead-in and what
    follows. The 2.4 s the second chance heard replace them only for a phrase already over."""
    assistant, _ = second_chance_with(
        fake_vad, vad_settings, SecondChance("Claudio, apri Chrome."), tmp_path
    )
    assistant.wake.miss_on = {30}
    for frame in make_frames("speech", 2400):  # the near miss is on the last one
        await assistant.handle_frame(frame)
    await assistant.wait_idle()
    for frame in make_frames("silence", 1200):
        await assistant.handle_frame(frame)
    await assistant.wait_idle()
    assert 1.4 < len(assistant.transcriber.audio) / 16000 < 1.8


async def test_quiet_microphone_is_reported_once(fake_vad, vad_settings, make_frames, caplog):
    assistant, *_ = build(fake_vad, vad_settings, FakeStt(), {1, 30})
    stats = assistant.endpointer.stats
    assistant.endpointer.stats = lambda: {**stats(), "speech_dbfs": -36.0}
    utterance = make_frames("speech", 800) + make_frames("silence", 800)
    with caplog.at_level("WARNING"):
        await run_frames(
            assistant,
            make_frames("silence", 80) + utterance + make_frames("silence", 1600) + utterance,
        )
    assert [r["outcome"] for r in assistant.history] == ["ok", "ok"]
    warnings = [r for r in caplog.records if "Microfono basso" in r.getMessage()]
    assert len(warnings) == 1 and "INPUT_GAIN_DB" in warnings[0].getMessage()


async def test_one_breath_request_keeps_the_words_before_the_wake_word(
    fake_vad, vad_settings, make_frames
) -> None:
    stt = FakeStt()
    # speech from the first frame, wake word fires on frame 10 while the request goes on
    assistant, *_ = build(fake_vad, vad_settings, stt, {10})
    await run_frames(assistant, make_frames("speech", 1600) + make_frames("silence", 800))
    assert stt.audio is not None
    # 800 ms heard before the wake word + 800 ms after it, and ~100 ms of the final silence
    assert 1.55 < len(stt.audio) / 16000 < 1.75
    assert assistant.history[-1]["outcome"] == "ok"


async def test_only_the_wake_word_listens_again(fake_vad, vad_settings, make_frames) -> None:
    # "Hey Claudio." [the beep] "apri Chrome": the request arrives while the first phrase is
    # being transcribed, and must not be lost
    stt = FakeStt(text=["Hey Claudio.", "apri chrome"], delay=0.2)
    saved: list[np.ndarray] = []
    assistant, wake, speaker, responder = build(
        fake_vad, vad_settings, stt, {1}, audio_sink=lambda audio, _: saved.append(audio)
    )
    frames = (
        make_frames("silence", 80)
        + make_frames("speech", 400)
        + make_frames("silence", 480)  # end of the first phrase
        + make_frames("speech", 800)  # the request, said during the transcription
        + make_frames("silence", 800)
    )
    await run_frames(assistant, frames)
    assert len(stt.heard) == 2 and len(stt.heard[1]) / 16000 > 0.8
    assert responder.seen == ["apri chrome"] and speaker.spoken == ["Apro Chrome."]
    assert speaker.beeps == ["wake"]
    (row,) = assistant.history
    assert row["outcome"] == "ok" and row["relisten"] == "Hey Claudio."
    assert row["text"] == "apri chrome" and row["m1_ms"] is not None
    assert row["prewake_ms"] == 80 and len(saved[0]) / 16000 > 1.9  # both phrases and pauses
    assert assistant.state is State.IDLE and wake.resets == 1


async def test_a_lone_greeting_does_not_listen_again(fake_vad, vad_settings, make_frames) -> None:
    # 18/11 21:54:05: hey_claudio 0.69 on "Ehi!", and the phrase after it, without the name,
    # went to Claude
    stt = FakeStt(text=["Ehi!", "Non mi ha tolto le cose in tempo."], delay=0.2)
    assistant, _, speaker, _ = build(fake_vad, vad_settings, stt, {1})
    responder = LiteralResponder()  # "Ehi!" is no command: the wake is checked for the name
    assistant.responder = responder
    assistant.intake.verify_wake = True  # as shipped: only a checked wake is a false one
    frames = (
        make_frames("silence", 80)
        + make_frames("speech", 400)
        + make_frames("silence", 480)  # end of the first phrase
        + make_frames("speech", 800)  # the phrase after it, said during the transcription
        + make_frames("silence", 800)
    )
    await run_frames(assistant, frames)
    assert responder.seen == [] and speaker.spoken == []
    (row,) = assistant.history
    assert row["outcome"] == "false_wake"
    assert assistant.state is State.IDLE


async def test_what_was_held_stops_at_the_timeout(fake_vad, vad_settings, make_frames) -> None:
    """ "Hey Claudio." took Whisper longer than the timeout, and only silence was held: the
    window times out in the middle of those frames, and the rest are not listened to."""
    assistant, _, speaker, _ = build(fake_vad, vad_settings, FakeStt("Hey Claudio."), {1})
    phrase = make_frames("silence", 80) + make_frames("speech", 400) + make_frames("silence", 480)
    for frame in phrase + make_frames("silence", 3600):  # no await that suspends: all held
        await assistant.handle_frame(frame)
    await assistant.wait_idle()
    assert assistant.history[-1]["outcome"] == "timeout" and assistant.state is State.IDLE
    assert speaker.beeps == ["wake", "cancel"]
    assert assistant._task is not None and assistant._task.exception() is None


async def test_wake_word_twice_then_gives_up(fake_vad, vad_settings, make_frames) -> None:
    stt = FakeStt(text="Hey Claudio.")
    assistant, _, speaker, responder = build(fake_vad, vad_settings, stt, {1})
    phrase = make_frames("speech", 400) + make_frames("silence", 960)
    await run_frames(assistant, make_frames("silence", 80) + phrase + phrase)
    assert len(stt.heard) == 2 and responder.seen == []
    assert speaker.beeps == ["wake", "cancel"]
    assert assistant.history[-1]["outcome"] == "empty"


async def test_microphone_level_is_adjusted_after_speech_only(
    fake_vad, vad_settings, make_frames
) -> None:
    class Level:
        gain_db = 6.0

        def __init__(self) -> None:
            self.seen: list[dict] = []

        def observe(self, stats) -> None:
            self.seen.append(dict(stats))
            self.gain_db += 3

    level = Level()
    wake = FakeWake({1, 30})
    assistant = Assistant(
        wake,
        Endpointer(fake_vad, vad_settings),
        FakeStt(),
        FakeResponder(),
        FakeSpeaker(),
        clock=AudioClock(),
        level=level,
    )
    utterance = make_frames("speech", 800) + make_frames("silence", 800)
    # a request, then a wake word followed by nothing (timeout): only the first one counts
    await run_frames(
        assistant, make_frames("silence", 80) + utterance + make_frames("silence", 6000)
    )
    assert [r["outcome"] for r in assistant.history] == ["ok", "timeout"]
    assert len(level.seen) == 1 and level.seen[0]["speech_dbfs"] > -12
    assert [r["gain_db"] for r in assistant.history] == [6.0, 9.0]


async def test_a_phrase_without_words_does_not_move_the_microphone_level(
    fake_vad, vad_settings, make_frames
) -> None:
    """26/10 19:50: an empty phrase at -50 dBFS raised the gain, the next request saturated."""

    class Level:
        gain_db = 6.0

        def __init__(self) -> None:
            self.seen: list[dict] = []

        def observe(self, stats) -> None:
            self.seen.append(dict(stats))

    level = Level()
    assistant = Assistant(
        FakeWake({1}),
        Endpointer(fake_vad, vad_settings),
        FakeStt(""),
        FakeResponder(),
        FakeSpeaker(),
        clock=AudioClock(),
        level=level,
    )
    await run_frames(
        assistant,
        make_frames("silence", 80) + make_frames("speech", 800) + make_frames("silence", 800),
    )
    assert assistant.history[0]["outcome"] not in {"ok", "timeout"}
    assert level.seen == []


class SeenLevel:
    gain_db = 6.0
    microphone = "Cuffie"

    def __init__(self) -> None:
        self.seen: list[dict] = []

    def observe(self, stats) -> None:
        self.seen.append(dict(stats))


class FailingResponder(FakeResponder):
    async def respond(self, text: str, named: bool = False) -> AsyncIterator[str]:
        self.seen.append(text)
        raise RuntimeError("Claude non risponde")
        yield ""  # an async generator


class StopResponder(FakeResponder):
    async def respond(self, text: str, named: bool = False) -> AsyncIterator[str]:
        self.seen.append(text)
        self.last_route = {"route": "local", "command": "stop"}
        yield "Ok."


class SwitchingResponder(FakeResponder):
    """The capture moves to the webcam while the reply is still going."""

    def __init__(self, level: SeenLevel) -> None:
        super().__init__()
        self.level = level

    async def respond(self, text: str, named: bool = False) -> AsyncIterator[str]:
        self.level.microphone = "Webcam"
        async for part in super().respond(text, named):
            yield part


@pytest.mark.parametrize(
    ("responder", "outcome", "learns"),
    [(FailingResponder, "error", False), (StopResponder, "stopped", True)],
)
async def test_only_the_outcomes_of_a_real_request_move_the_microphone_level(
    fake_vad, vad_settings, make_frames, responder, outcome: str, learns: bool
) -> None:
    level = SeenLevel()
    assistant = Assistant(
        FakeWake({1}),
        Endpointer(fake_vad, vad_settings),
        FakeStt(),
        responder(),
        FakeSpeaker(),
        clock=AudioClock(),
        level=level,
    )
    await run_frames(
        assistant,
        make_frames("silence", 80) + make_frames("speech", 800) + make_frames("silence", 800),
    )
    assert assistant.history[0]["outcome"] == outcome and assistant.history[0]["text"]
    assert bool(level.seen) is learns


async def test_a_phrase_heard_on_another_microphone_does_not_move_this_ones_level(
    fake_vad, vad_settings, make_frames
) -> None:
    level = SeenLevel()
    assistant = Assistant(
        FakeWake({1}),
        Endpointer(fake_vad, vad_settings),
        FakeStt(),
        SwitchingResponder(level),
        FakeSpeaker(),
        clock=AudioClock(),
        level=level,
    )
    await run_frames(
        assistant,
        make_frames("silence", 80) + make_frames("speech", 800) + make_frames("silence", 800),
    )
    assert assistant.history[0]["outcome"] == "ok" and level.seen == []


async def test_an_error_beep_that_cannot_play_still_closes_the_request(
    fake_vad, vad_settings, make_frames
) -> None:
    class Unplugged(FakeSpeaker):
        async def beep(self, kind: str = "wake") -> None:
            if kind == "error":
                raise RuntimeError("device gone")
            await super().beep(kind)

    assistant = Assistant(
        FakeWake({1}),
        Endpointer(fake_vad, vad_settings),
        FakeStt(),
        FailingResponder(),
        Unplugged(),
        clock=AudioClock(),
    )
    await run_frames(
        assistant,
        make_frames("silence", 80) + make_frames("speech", 800) + make_frames("silence", 800),
    )
    assert assistant.history[0]["outcome"] == "error" and assistant.state is State.IDLE
    assert assistant._task is not None and assistant._task.exception() is None


async def test_a_request_cancelled_during_its_last_beep_keeps_its_outcome(
    fake_vad, vad_settings, make_frames
) -> None:
    class EndlessBeep(FakeSpeaker):
        def __init__(self) -> None:
            super().__init__()
            self.beeping = asyncio.Event()

        async def beep(self, kind: str = "wake") -> None:
            await super().beep(kind)
            if kind == "cancel":
                self.beeping.set()
                await asyncio.Event().wait()

    speaker = EndlessBeep()
    assistant = Assistant(
        FakeWake({1}),
        Endpointer(fake_vad, vad_settings),
        FakeStt(),
        StopResponder(),
        speaker,
        clock=AudioClock(),
    )
    frames = make_frames("silence", 80) + make_frames("speech", 800) + make_frames("silence", 800)
    for frame in frames:
        await assistant.handle_frame(frame)
    await asyncio.wait_for(speaker.beeping.wait(), 5)
    assert assistant._task is not None
    assistant._task.cancel()
    await assistant.wait_idle()
    assert assistant.history[0]["outcome"] == "stopped" and assistant.state is State.IDLE


class SystemResponder(FakeResponder):
    """The real system commands on top of the fake router: shut down."""

    def __init__(self, system: SystemControl) -> None:
        super().__init__()
        self.system = system

    async def respond(self, text: str, named: bool = False) -> AsyncIterator[str]:
        self.seen.append(text)
        command = {"spegniti": "shutdown"}.get(text)
        if command:
            self.system.apply(command)
            self.last_route = {"route": "local", "command": command}
            yield "Ok."
        else:
            async for chunk in super().respond(text):
                yield chunk


class OnsetWake(FakeWake):
    """Fires at the start of every burst of speech heard while idle."""

    def __init__(self) -> None:
        super().__init__(set())
        self._loud = False

    def process(self, frame: np.ndarray) -> tuple[str, float] | None:
        self.calls += 1
        loud, was = bool(np.abs(frame).max() > 1000), self._loud
        self._loud = loud
        return ("claudio", 0.9) if loud and not was else None


def build_system(fake_vad, vad_settings, texts: list[str]):
    system = SystemControl()
    wake, speaker, responder = OnsetWake(), FakeSpeaker(), SystemResponder(system)
    assistant = Assistant(
        wake,
        Endpointer(fake_vad, vad_settings),
        FakeStt(texts),
        responder,
        speaker,
        clock=AudioClock(),
        system=system,
    )
    return assistant, speaker, system


async def whisper_done(assistant: Assistant) -> None:
    """The made-up audio waits for Whisper's thread. It runs far faster than real time: 100 ms of
    a busy PC were 2 s of audio, and the phrase was over before the wake it came with."""
    deadline = time.monotonic() + 10
    while assistant._checks or assistant.state is State.TRANSCRIBING:
        assert time.monotonic() < deadline, f"Whisper still at work: {assistant.state}"
        await asyncio.sleep(0.001)


async def run_requests(assistant: Assistant, make_frames, n: int) -> None:
    """n requests (a wake word at the start of 800 ms of speech), each sent only once the
    previous one is over, with silence in between: no race with the STT worker thread."""
    clock = assistant.clock
    assert isinstance(clock, AudioClock)
    request = make_frames("silence", 160) + make_frames("speech", 800)
    silence = np.zeros(1280, dtype=np.int16)

    async def gen():
        for _ in range(n):
            for f in request:
                clock.t += 0.08
                yield f
                await asyncio.sleep(0)
                await whisper_done(assistant)
            for _ in range(100):  # listening ends, then the reply
                clock.t += 0.08
                yield silence
                await asyncio.sleep(0.001)
                await whisper_done(assistant)
                # Over: back to idle, and no second chance still deciding whether to wake.
                if (
                    assistant.state is State.IDLE
                    and assistant.endpointer.started
                    and not assistant._checks
                ):
                    break

    await assistant.run(gen())


async def test_shutdown_ends_the_run_after_the_reply(fake_vad, vad_settings, make_frames) -> None:
    assistant, speaker, system = build_system(fake_vad, vad_settings, ["spegniti", "apri chrome"])
    await run_requests(assistant, make_frames, 3)
    assert speaker.spoken == ["Ok."] and system.stopping
    assert len(assistant.history) == 1  # the second wake word never came: CLAUDIO had closed
    assert assistant.state is State.IDLE


def test_history_is_bounded(fake_vad, vad_settings) -> None:
    from claudio.app import HISTORY_MAX

    assistant, *_ = build(fake_vad, vad_settings, FakeStt("apri chrome"), {1})
    for i in range(HISTORY_MAX + 50):
        assistant.history.append({"n": i})
    assert len(assistant.history) == HISTORY_MAX
    assert assistant.history[-1] == {"n": HISTORY_MAX + 49}


# --- v0.2.2: messages written in the chat window --------------------------------------


async def test_typed_message_is_answered_in_silence(fake_vad, vad_settings, tmp_path) -> None:
    assistant, _, speaker, responder = build(fake_vad, vad_settings, FakeStt(), set(), tmp_path)
    reply = await assistant.handle_typed("apri chrome")
    assert reply == "Apro Chrome." and responder.seen == ["apri chrome"]
    assert speaker.spoken == [] and speaker.beeps == []  # The user's choice: written reply only
    row = assistant.history[-1]
    assert row["wake_word"] == "typed" and row["text"] == "apri chrome"
    assert row["reply"] == "Apro Chrome." and row["outcome"] == "ok"
    assert assistant.state is State.IDLE


async def test_typed_message_can_be_spoken(fake_vad, vad_settings) -> None:
    assistant, _, speaker, _ = build(fake_vad, vad_settings, FakeStt(), set())
    await assistant.handle_typed("apri chrome", speak=True)
    assert speaker.spoken == ["Apro Chrome."]


async def test_typed_message_waits_for_the_spoken_request(fake_vad, vad_settings) -> None:
    assistant, _, _, responder = build(fake_vad, vad_settings, FakeStt(), set())
    assistant.state = State.SPEAKING
    task = asyncio.create_task(assistant.handle_typed("apri chrome"))
    await asyncio.sleep(0.12)
    assert responder.seen == []  # not while Claudio speaks
    assistant.state = State.IDLE
    await task
    assert responder.seen == ["apri chrome"]


async def test_typed_actions_to_confirm_need_the_voice(fake_vad, vad_settings) -> None:
    assistant, _, _, responder = build(fake_vad, vad_settings, FakeStt(), set())
    cancelled: list[bool] = []
    responder.awaiting = True  # the router asked "Confermi?"
    responder.cancel_pending = lambda **_: cancelled.append(True)  # type: ignore[method-assign]
    reply = await assistant.handle_typed("chiudi la finestra")
    assert "a voce" in reply and cancelled
    assert assistant.history[-1]["outcome"] == "needs_voice"


async def test_serve_inbox_answers_the_window(fake_vad, vad_settings, tmp_path) -> None:
    from claudio.__main__ import serve_inbox
    from claudio.chat.store import ChatStore
    from claudio.config import Settings

    store = ChatStore(tmp_path / "claudio.db", "s")
    assistant, _, _, responder = build(fake_vad, vad_settings, FakeStt(), set())
    store.enqueue("apri chrome")
    settings = Settings(chat={"poll_s": 0.05})
    task = asyncio.create_task(serve_inbox(assistant, store, settings))
    for _ in range(100):
        await asyncio.sleep(0.02)
        if responder.seen:
            break
    task.cancel()
    assert responder.seen == ["apri chrome"]


# --- startup: "Sono pronto" once Qwen3-TTS has loaded, between two requests -------------------


async def test_announce_waits_for_the_request_in_progress(fake_vad, vad_settings) -> None:
    assistant, _, speaker, _ = build(fake_vad, vad_settings, FakeStt(), set())
    assistant.state = State.SPEAKING
    task = asyncio.create_task(assistant.announce("Sono pronto."))
    await asyncio.sleep(0.12)
    assert speaker.spoken == []  # never over a reply
    assistant.state = State.IDLE
    await task
    assert speaker.spoken == ["Sono pronto."]
    assert assistant.state is State.IDLE


async def test_announce_waits_while_claudio_is_off(fake_vad, vad_settings) -> None:
    assistant, _, speaker, _ = build(fake_vad, vad_settings, FakeStt(), set())
    assistant.system.off = True
    task = asyncio.create_task(assistant.announce("Attenzione."))
    await asyncio.sleep(0.12)
    assert speaker.spoken == []  # "spegniti": no reply of its own either
    assistant.system.off = False
    await task
    assert speaker.spoken == ["Attenzione."]


class LiteralResponder(FakeResponder):
    """No local command understands the phrase: it is for Claude."""

    def understands(self, text: str, memory: bool = True) -> bool:
        return False


def build_continuing(fake_vad, vad_settings, stt: FakeStt, continue_s: float = 2.0):
    assistant, _wake, speaker, _ = build(fake_vad, vad_settings, stt, {1})
    responder = LiteralResponder()
    assistant.responder = responder
    assistant.continue_s = continue_s
    assistant.intake.continue_incomplete = continue_s > 0
    return assistant, speaker, responder


async def test_a_phrase_left_halfway_waits_for_the_rest(
    fake_vad, vad_settings, make_frames
) -> None:
    # 26/10: "Apri Chrome e cerca..." [a pause] "Dainese Moto" was answered at the pause
    stt = FakeStt(text=["Apri Chrome e cerca...", "Apri Chrome e cerca Dainese Moto."], delay=0.1)
    assistant, speaker, responder = build_continuing(fake_vad, vad_settings, stt)
    frames = (
        make_frames("silence", 80)
        + make_frames("speech", 800)
        + make_frames("silence", 1200)  # the phrase ends, then the user thinks
        + make_frames("speech", 640)
        + make_frames("silence", 1200)  # a long phrase now: it ends after long_end_silence_ms
    )
    await run_frames(assistant, frames)
    assert responder.seen == ["Apri Chrome e cerca Dainese Moto."]
    assert len(stt.heard) == 2 and len(stt.heard[1]) > len(stt.heard[0]) + 0.6 * 16000
    assert speaker.beeps == ["wake"]  # no beep in between: the same request
    (row,) = assistant.history
    assert row["outcome"] == "ok" and row["continued_from"] == "Apri Chrome e cerca..."
    assert row["m1_ms"] is not None
    assert assistant.state is State.IDLE


async def test_nothing_more_said_answers_the_first_part(
    fake_vad, vad_settings, make_frames
) -> None:
    stt = FakeStt(text="Dimmi...")
    assistant, _speaker, responder = build_continuing(fake_vad, vad_settings, stt)
    frames = make_frames("silence", 80) + make_frames("speech", 800) + make_frames("silence", 3200)
    await run_frames(assistant, frames)
    assert responder.seen == ["Dimmi..."]
    assert len(stt.heard) == 1  # the same audio is not transcribed twice
    assert assistant.history[-1]["outcome"] == "ok" and assistant.state is State.IDLE


async def test_the_request_after_the_name_alone_may_pause(
    fake_vad, vad_settings, make_frames
) -> None:
    """23/12 20:27:19: "Claudio." [a pause] "Dimmi in breve." was answered 0.4 s after "breve",
    over the rest of the request."""
    whole = "Dimmi in breve cosa devo fare per questo."
    stt = FakeStt(text=["Hey Claudio.", whole])
    assistant, _speaker, responder = build_continuing(fake_vad, vad_settings, stt)
    frames = (
        make_frames("silence", 80)
        + make_frames("speech", 480)
        + make_frames("silence", 1200)
        + make_frames("speech", 800)
        + make_frames("silence", 640)
        + make_frames("speech", 1200)
        + make_frames("silence", 1200)
    )
    await run_frames(assistant, frames)
    assert responder.seen == [whole] and len(stt.heard) == 2
    assert len(stt.heard[1]) > 2.6 * 16000  # both parts


async def test_a_phrase_cut_at_the_longest_one_waits_for_the_rest(
    fake_vad, vad_settings, make_frames
) -> None:
    """23/12 20:27:55: cut at 29.9 s with the voice going on, and Whisper had put its full stop."""
    stt = FakeStt(text=["Ti spiego tutto.", "Ti spiego tutto, dimmi le nozioni nuove."], delay=0.1)
    settings = vad_settings.model_copy(update={"max_utterance_s": 2.0})
    assistant, _speaker, responder = build_continuing(fake_vad, settings, stt)
    frames = make_frames("silence", 80) + make_frames("speech", 3200) + make_frames("silence", 1200)
    await run_frames(assistant, frames)
    assert responder.seen == ["Ti spiego tutto, dimmi le nozioni nuove."]
    assert len(stt.heard[1]) > len(stt.heard[0]) + 16000
    assert [row["outcome"] for row in assistant.history] == ["ok"]


async def test_a_finished_phrase_is_answered_at_once(fake_vad, vad_settings, make_frames) -> None:
    stt = FakeStt(text="Apri Chrome e cerca Dainese Moto.")
    assistant, _speaker, responder = build_continuing(fake_vad, vad_settings, stt)
    frames = make_frames("silence", 80) + make_frames("speech", 800) + make_frames("silence", 800)
    await run_frames(assistant, frames)
    assert responder.seen == ["Apri Chrome e cerca Dainese Moto."]
    assert "continued_from" not in assistant.history[-1]


async def test_a_phrase_left_over_from_another_one_is_not_the_request(
    fake_vad, vad_settings, make_frames
) -> None:
    assistant, _, _, responder = build(fake_vad, vad_settings, FakeStt("apri chrome"), {1})
    assistant._continued = "Dimmi..."  # its phrase ended another way
    frames = make_frames("silence", 80) + make_frames("speech", 800) + make_frames("silence", 800)
    await run_frames(assistant, frames)
    assert responder.seen == ["apri chrome"]


async def test_a_wake_word_reset_failing_once_still_goes_back_to_idle(
    fake_vad, vad_settings, make_frames
) -> None:
    # "Hey Claudio." listens again and the window times out while the held frames are replayed.
    # That _finish fails after clearing the interaction, so the request closes with none left.
    assistant, wake, _, _ = build(fake_vad, vad_settings, FakeStt("Hey Claudio."), {1})
    real_reset = wake.reset
    failures = [RuntimeError("onnx hiccup")]

    def reset_failing_once() -> None:
        if failures and assistant.history:  # its row is written just before the reset
            raise failures.pop()
        real_reset()

    wake.reset = reset_failing_once
    phrase = make_frames("silence", 80) + make_frames("speech", 400) + make_frames("silence", 480)
    for frame in phrase + make_frames("silence", 3600):
        await assistant.handle_frame(frame)
    await assistant.wait_idle()
    assert not failures  # it did fail
    assert assistant.state is State.IDLE


async def test_continuing_is_off_with_zero(fake_vad, vad_settings, make_frames) -> None:
    stt = FakeStt(text="Dimmi...")
    assistant, _speaker, responder = build_continuing(fake_vad, vad_settings, stt, continue_s=0)
    frames = make_frames("silence", 80) + make_frames("speech", 800) + make_frames("silence", 800)
    await run_frames(assistant, frames)
    assert responder.seen == ["Dimmi..."]


# --- a row takes the route only of its own request -------------------------------------

CLAUDE_ROUTE = {
    "route": "claude",
    "model": "claude-haiku",
    "tools": ["web_search ok"],
    "cost": 0.0018,
    "input_tokens": 900,
}


def after_a_claude_reply(fake_vad, vad_settings, text: str, verify_wake: bool = False):
    """A request that never reaches the router, right after a Claude reply left its route."""
    assistant, *_ = build_continuing(fake_vad, vad_settings, FakeStt(text))
    assistant.intake.verify_wake = verify_wake
    previous = dict(CLAUDE_ROUTE)
    assistant.responder.last_route = previous
    return assistant, previous


def phrase(make_frames) -> list[np.ndarray]:
    return make_frames("silence", 80) + make_frames("speech", 800) + make_frames("silence", 800)


async def test_a_false_wake_row_does_not_copy_the_route_of_the_reply_before(
    fake_vad, vad_settings, make_frames
) -> None:
    assistant, previous = after_a_claude_reply(
        fake_vad, vad_settings, "Hey, ciao, come stai?", verify_wake=True
    )
    await run_frames(assistant, phrase(make_frames))
    row = assistant.history[-1]
    assert row["outcome"] == "false_wake"
    assert not {"route", "tools", "cost", "model", "input_tokens"} & row.keys()
    # Claude's question to the next turn is still there for asked_question to read.
    assert assistant.responder.last_route is previous


async def test_a_dropped_noise_row_does_not_copy_the_route_of_the_reply_before(
    fake_vad, vad_settings, make_frames
) -> None:
    assistant, previous = after_a_claude_reply(fake_vad, vad_settings, "")
    await run_frames(assistant, phrase(make_frames))
    row = assistant.history[-1]
    assert row["outcome"] == "empty"
    assert not {"route", "tools", "cost", "model", "input_tokens"} & row.keys()
    assert assistant.responder.last_route is previous


async def test_a_real_request_row_has_its_own_route_not_the_one_before(
    fake_vad, vad_settings, make_frames
) -> None:
    assistant, _ = after_a_claude_reply(fake_vad, vad_settings, "prenota un volo")
    await run_frames(assistant, phrase(make_frames))
    row = assistant.history[-1]
    assert row["outcome"] == "ok" and row["route"] == "unknown"
    assert not {"tools", "cost", "model"} & row.keys()


async def test_a_request_said_in_two_phrases_keeps_its_route(
    fake_vad, vad_settings, make_frames
) -> None:
    stt = FakeStt(text=["Prenota un volo...", "Prenota un volo per Roma."], delay=0.1)
    assistant, _ = after_a_claude_reply(fake_vad, vad_settings, "")
    assistant.transcriber = stt
    frames = (
        make_frames("silence", 80)
        + make_frames("speech", 800)
        + make_frames("silence", 1200)
        + make_frames("speech", 640)
        + make_frames("silence", 1200)
    )
    await run_frames(assistant, frames)
    (row,) = assistant.history
    assert row["continued_from"] == "Prenota un volo..." and row["route"] == "unknown"
    assert "tools" not in row


async def test_a_typed_message_that_never_reaches_the_router_has_no_route(
    fake_vad, vad_settings, tmp_path
) -> None:
    assistant, _, _, responder = build(fake_vad, vad_settings, FakeStt(), set(), tmp_path)
    responder.last_route = dict(CLAUDE_ROUTE)

    async def broken(text: str) -> AsyncIterator[str]:
        raise RuntimeError("boom")
        yield ""

    responder.respond = broken  # type: ignore[method-assign]
    await assistant.handle_typed("apri chrome")
    row = assistant.history[-1]
    assert row["outcome"] == "error"
    assert not {"route", "tools", "cost"} & row.keys()

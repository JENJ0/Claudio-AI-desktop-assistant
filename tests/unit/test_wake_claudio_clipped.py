"""The "claudio" wake word missed on the user's 25/10 test: Whisper heard "l'audio" because the
check got only 1.5 s and the model fires late, on the word after the name."""

from __future__ import annotations

import pytest

from claudio.app import PREWAKE_S, WAKE_CHECK_S, Assistant, State
from claudio.audio.vad import Endpointer
from claudio.metrics import MetricsWriter
from claudio.wakeword.verifier import after_clipped_name, clipped_name
from tests.unit.test_app import AudioClock, FakeSpeaker, FakeStt, SecondChance, run_frames
from tests.unit.test_user_test_fixes import ClaudioWake, OnlyCommands, WeakWake

RATE = 16000


@pytest.mark.parametrize(
    ("text", "clipped"),
    [
        ("L'audio?", True),
        ("l'audio apri...", True),
        ("Audio.", True),
        ("Fraudio.", True),  # 26/10, said at 0.88
        ("Radio Italia", False),
        ("Studio", False),
        ("Alza l'audio della TV", False),  # the name is never cut in the middle of the audio
        ("Grazie.", False),
        ("", False),
    ],
)
def test_clipped_name(text: str, clipped: bool) -> None:
    assert clipped_name(text) is clipped


@pytest.mark.parametrize(
    ("text", "clipped"),
    [
        ("La audio...", True),  # 19/11 15:52:04, claudio 0.50: a real name (S ter, clip 01)
        ("La audio, apri Chrome.", True),
        ("la radio", False),
        ("La studio.", False),
        ("l'aula", False),
        ("Apri la audio", False),  # only at the start of the text
    ],
)
def test_la_before_a_clipped_name(text: str, clipped: bool) -> None:
    assert clipped_name(text) is clipped


def test_the_words_after_la_audio() -> None:
    assert after_clipped_name("La audio, apri Chrome.") == "apri chrome"


def assistant_with(wake, heard: str, tmp_path, fake_vad, vad_settings):
    check = SecondChance(heard)
    assistant = Assistant(
        wake,
        Endpointer(fake_vad, vad_settings),
        FakeStt(),
        OnlyCommands(),
        FakeSpeaker(),
        MetricsWriter(tmp_path / "metrics.jsonl"),
        clock=AudioClock(),
        second_chance=check,
        confirm_below=0.45,
        always_confirm=frozenset({"claudio"}),
        verify_wake=True,
    )
    return assistant, check


async def run(assistant: Assistant, frames) -> None:
    for frame in frames:
        await assistant.handle_frame(frame)
    await assistant.wait_idle()


async def test_claudio_model_wakes_on_a_clipped_name(
    fake_vad, vad_settings, make_frames, tmp_path
) -> None:
    assistant, _ = assistant_with(ClaudioWake({20}), "L'audio?", tmp_path, fake_vad, vad_settings)
    await run(assistant, make_frames("silence", 1700))
    assert assistant.state is State.LISTENING


async def test_hey_claudio_model_does_not_take_audio_for_the_name(
    fake_vad, vad_settings, make_frames, tmp_path
) -> None:
    """Only the "claudio" model has heard something like the name: elsewhere it is a word."""
    assistant, _ = assistant_with(WeakWake({20}), "L'audio?", tmp_path, fake_vad, vad_settings)
    await run(assistant, make_frames("silence", 1700))
    assert assistant.state is State.IDLE


async def test_the_check_hears_2_5_seconds_and_the_request_keeps_1_5(
    fake_vad, vad_settings, make_frames, tmp_path
) -> None:
    assistant, check = assistant_with(
        ClaudioWake({50}), "Claudio", tmp_path, fake_vad, vad_settings
    )
    await run(assistant, make_frames("silence", 4100))
    assert len(check.heard[0]) == int(WAKE_CHECK_S * RATE)
    assert assistant.state is State.LISTENING
    assert len(assistant._prewake) == int(PREWAKE_S * RATE)


class StrongClaudio(ClaudioWake):
    def __init__(self, fire_on: set[int], score: float) -> None:
        super().__init__(fire_on)
        self.score = score

    def process(self, frame):
        hit = super().process(frame)
        return ("claudio", self.score) if hit else None


def unclear_assistant(tmp_path, fake_vad, vad_settings, *, score=0.9, request="apri chrome"):
    speaker = FakeSpeaker()
    assistant = Assistant(
        StrongClaudio({20}, score),
        Endpointer(fake_vad, vad_settings),
        FakeStt(request),
        OnlyCommands(),
        speaker,
        MetricsWriter(tmp_path / "metrics.jsonl"),
        clock=AudioClock(),
        second_chance=SecondChance("Grazie."),
        always_confirm=frozenset({"claudio"}),
        verify_wake=True,
        unclear_min=0.6,
    )
    return assistant, speaker


@pytest.mark.parametrize(("text", "is_unclear"), [("", True), ("Grazie.", True), ("Ciao", False)])
def test_unclear(text: str, is_unclear: bool) -> None:
    from claudio.wakeword.verifier import unclear

    assert unclear(text) is is_unclear


async def test_a_strong_claudio_heard_as_grazie_wakes_and_a_command_passes(
    fake_vad, vad_settings, make_frames, tmp_path
) -> None:
    assistant, speaker = unclear_assistant(tmp_path, fake_vad, vad_settings)
    await run_frames(assistant, make_frames("silence", 1700))
    assert assistant.state is State.LISTENING and speaker.beeps == ["wake"]
    assert assistant._interaction.info["wake_unclear"] == "Grazie."
    await run_frames(assistant, make_frames("speech", 800) + make_frames("silence", 800))
    assert speaker.spoken == ["Apro Chrome."]


async def test_an_unclear_wake_without_the_name_or_a_command_is_dropped(
    fake_vad, vad_settings, make_frames, tmp_path
) -> None:
    """The TV: the request has no name and is no command, so nothing reaches Haiku."""
    assistant, speaker = unclear_assistant(tmp_path, fake_vad, vad_settings, request="il gatto")
    await run_frames(assistant, make_frames("silence", 1700))
    await run_frames(assistant, make_frames("speech", 800) + make_frames("silence", 800))
    assert speaker.spoken == []
    assert assistant.history[-1]["outcome"] == "false_wake"


async def test_a_weak_claudio_heard_as_grazie_stays_silent(
    fake_vad, vad_settings, make_frames, tmp_path
) -> None:
    assistant, speaker = unclear_assistant(tmp_path, fake_vad, vad_settings, score=0.5)
    await run_frames(assistant, make_frames("silence", 1700))
    assert assistant.state is State.IDLE and speaker.beeps == []


async def test_a_clipped_wake_is_verified_a_stray_ciao_is_dropped(
    fake_vad, vad_settings, make_frames, tmp_path
) -> None:
    """26/10 19:41: "L'audio?" at 0.33, then "Ciao." went to Haiku. Now it needs the name."""
    speaker = FakeSpeaker()
    assistant = Assistant(
        StrongClaudio({20}, 0.33),
        Endpointer(fake_vad, vad_settings),
        FakeStt("ciao"),
        OnlyCommands(),
        speaker,
        MetricsWriter(tmp_path / "metrics.jsonl"),
        clock=AudioClock(),
        second_chance=SecondChance("L'audio?"),
        always_confirm=frozenset({"claudio"}),
        verify_wake=True,
        unclear_min=0.6,
    )
    await run_frames(assistant, make_frames("silence", 1700))
    assert assistant.state is State.LISTENING
    await run_frames(assistant, make_frames("speech", 800) + make_frames("silence", 800))
    assert speaker.spoken == []
    assert assistant.history[-1]["outcome"] == "false_wake"


def test_a_word_in_not_names_is_never_the_name() -> None:
    text = "Chiudi la calcolatrice."
    assert after_clipped_name(text, max_edits=3) == "la calcolatrice"
    assert after_clipped_name(text, max_edits=3, not_names=frozenset({"chiudi"})) == ""
    assert after_clipped_name(text) == ""
    # a verb form one letter from an opener ("chiudo") is no name either
    chiudo = "Chiudo la calcolatrice."
    assert after_clipped_name(chiudo, max_edits=3, not_names=frozenset({"chiudi"})) == ""

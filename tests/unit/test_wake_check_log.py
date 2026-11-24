"""Group W (14/11): the wake word check logs what really happened.

H2 quater read "Seconda possibilità ... (punteggio 0.28)" as a model under its threshold:
it was "claudio" over its 0.25, checked by Whisper by design (`confirm`), and 0.28 was only
the first frame over the threshold (the replay gave 0.97 one frame later)."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pytest

from claudio.app import WAKE_CHECK_S, Assistant, State
from claudio.audio.vad import Endpointer
from claudio.metrics import MetricsWriter
from claudio.system import SystemControl
from tests.unit.test_app import (
    AudioClock,
    FakeResponder,
    FakeSpeaker,
    FakeStt,
    FakeWake,
    SecondChance,
    run_frames,
)

LOGGER = "claudio.app"
RISING = {20: 0.28, 21: 0.97, 22: 0.95}  # frame -> score: 23:25:43 on 13/11, as replayed


class RisingClaudio(FakeWake):
    """The "claudio" model on one word: over its threshold at 0.28, then 0.97 and 0.95."""

    def process(self, frame: np.ndarray) -> tuple[str, float] | None:
        super().process(frame)
        score = RISING.get(self.calls)
        return None if score is None else ("claudio", score)


class NoCommands(FakeResponder):
    def understands(self, text: str, memory: bool = True) -> bool:
        return False  # "Grazie." must not pass as a command said without the name


def checked_claudio(fake_vad, vad_settings, heard: str) -> tuple[Assistant, threading.Event]:
    gate = threading.Event()  # Whisper is still listening while frames 21-22 arrive
    assistant = Assistant(
        RisingClaudio(set()),
        Endpointer(fake_vad, vad_settings),
        FakeStt(),
        NoCommands(),
        FakeSpeaker(),
        clock=AudioClock(),
        second_chance=SecondChance(heard, gate=gate),
        always_confirm=frozenset({"claudio"}),
    )
    return assistant, gate


async def run_check(assistant: Assistant, gate: threading.Event, make_frames) -> None:
    for frame in make_frames("silence", 2400)[:25]:
        await assistant.handle_frame(frame)
    gate.set()
    await assistant.wait_idle()


async def test_a_failed_check_logs_the_frames_it_dropped(
    fake_vad, vad_settings, make_frames, caplog
) -> None:
    """The evidence T2 waits for: frames over the threshold that Whisper never heard."""
    assistant, gate = checked_claudio(fake_vad, vad_settings, "Grazie.")
    with caplog.at_level("INFO", logger=LOGGER):
        await run_check(assistant, gate, make_frames)
    assert assistant.state is State.IDLE
    line = next(r.getMessage() for r in caplog.records if "niente da fare" in r.getMessage())
    assert line.startswith("Conferma di Whisper: ha sentito 'Grazie.'")
    assert "claudio 0.28 sopra soglia, picco 0.97" in line
    assert "2 blocchi sopra soglia durante il controllo" in line
    assert " ms)" in line


async def test_a_confirmed_wake_keeps_the_peak(fake_vad, vad_settings, make_frames, caplog) -> None:
    assistant, gate = checked_claudio(fake_vad, vad_settings, "Claudio.")
    with caplog.at_level("INFO", logger=LOGGER):
        await run_check(assistant, gate, make_frames)
    assert assistant.state is State.LISTENING and assistant._interaction is not None
    info = assistant._interaction.info
    assert info["wake_score"] == 0.28 and info["wake_peak"] == 0.97
    assert "Conferma di Whisper: ha sentito 'Claudio.' (claudio 0.28 sopra soglia" in caplog.text
    assert "Seconda possibilità" not in caplog.text


async def test_a_near_miss_is_still_a_second_chance(
    fake_vad, vad_settings, make_frames, caplog
) -> None:
    assistant = Assistant(
        FakeWake(set(), miss_on={20}),  # hey_claudio 0.3, under its threshold
        Endpointer(fake_vad, vad_settings),
        FakeStt(),
        FakeResponder(),
        FakeSpeaker(),
        clock=AudioClock(),
        second_chance=SecondChance("Hey Claudio."),
    )
    with caplog.at_level("INFO", logger=LOGGER):
        await run_frames(assistant, make_frames("silence", 2400))
    assert assistant.state is State.LISTENING and assistant._interaction is not None
    assert "wake_peak" not in assistant._interaction.info  # no frame went higher
    assert (
        "Seconda possibilità: Whisper ha sentito 'Hey Claudio.' (hey_claudio 0.30 sotto soglia"
        in caplog.text
    )


# --- hey_claudio from 0.7, and the clip a check hears (23/11, measure W) ---------------------

BLOCK = 1280


class ScoredWake(FakeWake):
    """Detections of "hey_claudio" at the given scores, by call number."""

    def __init__(self, scores: dict[int, float], miss_on: set[int] | None = None) -> None:
        super().__init__(set(), miss_on=miss_on)
        self.scores = scores

    def process(self, frame: np.ndarray) -> tuple[str, float] | None:
        super().process(frame)
        score = self.scores.get(self.calls)
        return None if score is None else ("hey_claudio", score)

    def pop_near_miss(self) -> tuple[str, float] | None:
        return ("hey_claudio", 0.2) if self.calls in self.miss_on else None


def weak_assistant(fake_vad, vad_settings, wake, heard: str, **options):
    check = SecondChance(heard)
    assistant = Assistant(
        wake,
        Endpointer(fake_vad, vad_settings),
        FakeStt(),
        NoCommands(),
        FakeSpeaker(),
        clock=AudioClock(),
        second_chance=check,
        confirm_below=0.7,
        **options,
    )
    return assistant, check


async def feed(assistant: Assistant, frames: list[np.ndarray]) -> None:
    for frame in frames:
        await assistant.handle_frame(frame)
    await assistant.wait_idle()


@pytest.mark.parametrize(("heard", "wakes"), [("Grazie.", False), ("Ehi Claudio.", True)])
async def test_a_hey_claudio_under_0_7_goes_through_the_check(
    fake_vad, vad_settings, make_frames, heard: str, wakes: bool
) -> None:
    assistant, check = weak_assistant(fake_vad, vad_settings, ScoredWake({20: 0.69}), heard)
    await feed(assistant, make_frames("silence", 2400))
    assert len(check.heard) == 1
    assert (assistant.state is State.LISTENING) is wakes


async def test_a_hey_claudio_at_0_7_wakes_without_the_check(
    fake_vad, vad_settings, make_frames
) -> None:
    assistant, check = weak_assistant(fake_vad, vad_settings, ScoredWake({20: 0.7}), "Grazie.")
    await feed(assistant, make_frames("silence", 2400))
    assert assistant.state is State.LISTENING and check.heard == []


async def test_hey_claudio_near_misses_keep_their_second_chance_and_row(
    fake_vad, vad_settings, make_frames, tmp_path: Path
) -> None:
    wake = ScoredWake({}, miss_on={20, 21, 22})  # one burst under the threshold, at 0.2
    assistant, check = weak_assistant(
        fake_vad, vad_settings, wake, "Grazie.", metrics=MetricsWriter(tmp_path / "m.jsonl")
    )
    await feed(assistant, make_frames("silence", 2400))
    assert len(check.heard) == 1 and assistant.state is State.IDLE
    lines = (tmp_path / "m.jsonl").read_text(encoding="utf-8").splitlines()
    (row,) = [json.loads(line) for line in lines]
    assert row["outcome"] == "near_miss" and row["rejected"] == "no_name"


def numbered(count: int) -> list[np.ndarray]:
    """Frame k is filled with the value k: a clip says which samples it was cut from."""
    return [np.full(BLOCK, k, dtype=np.int16) for k in range(1, count + 1)]


async def test_the_check_hears_200_ms_after_the_detection(fake_vad, vad_settings) -> None:
    assistant, check = weak_assistant(
        fake_vad, vad_settings, ScoredWake({}, miss_on={40}), "Grazie."
    )
    await feed(assistant, numbered(50))
    (clip,) = check.heard
    values = np.rint(clip * 32768)
    assert len(clip) == int(WAKE_CHECK_S * 16000)
    # block 40 started it; 3200 samples on is 640 into block 43 (3 blocks came, 640 too many)
    assert values[-1] == 43 and values[-640] == 43 and values[-641] == 42


async def test_a_detection_while_the_check_waits_is_late(
    fake_vad, vad_settings, make_frames
) -> None:
    wake = ScoredWake({20: 0.5, 21: 0.6})
    assistant, check = weak_assistant(fake_vad, vad_settings, wake, "Ehi Claudio.")
    frames = make_frames("silence", 2400)
    for frame in frames[:21]:
        await assistant.handle_frame(frame)
    assert assistant.checking_wake and check.heard == []  # the check waits for its 200 ms
    for frame in frames[21:]:
        await assistant.handle_frame(frame)
    await assistant.wait_idle()
    assert len(check.heard) == 1
    assert assistant._interaction is not None and assistant._interaction.info["wake_peak"] == 0.6


async def test_frames_ending_while_the_check_waits_leave_nothing_pending(
    fake_vad, vad_settings, make_frames
) -> None:
    assistant, check = weak_assistant(
        fake_vad, vad_settings, ScoredWake({}, miss_on={20}), "Grazie."
    )
    await run_frames(assistant, make_frames("silence", 1600))  # 20 frames: the last one starts it
    assert not assistant.checking_wake and not assistant._checks
    assert len(check.heard) == 1 and len(check.heard[0]) == 20 * BLOCK  # what there was


async def test_the_tray_switching_off_while_the_check_waits(
    fake_vad, vad_settings, make_frames
) -> None:
    system = SystemControl()
    assistant, _ = weak_assistant(
        fake_vad, vad_settings, ScoredWake({}, miss_on={20}), "Ehi Claudio.", system=system
    )
    frames = make_frames("silence", 2400)
    for frame in frames[:20]:
        await assistant.handle_frame(frame)
    system.apply("off")  # after the check began, before its 200 ms are over
    for frame in frames[20:]:
        await assistant.handle_frame(frame)
    await assistant.wait_idle()
    assert assistant.state is State.IDLE and assistant.speaker.beeps == []

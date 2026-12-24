"""Group W (14/11): the wake word check logs what really happened.

H2 quater read "Seconda possibilità ... (punteggio 0.28)" as a model under its threshold:
it was "claudio" over its 0.25, checked by Whisper by design (`confirm`), and 0.28 was only
the first frame over the threshold (the replay gave 0.97 one frame later)."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path

import numpy as np
import pytest

from claudio.app import WAKE_CHECK_S, Assistant, State
from claudio.audio.vad import Endpointer
from claudio.config import DEFAULT_CONFIG, load_settings
from claudio.metrics import MetricsWriter
from claudio.stt.recovery import Fit
from claudio.system import SystemControl
from tests.unit.test_app import (
    AudioClock,
    FakeResponder,
    FakeSpeaker,
    FakeStt,
    FakeWake,
    NotingSink,
    SecondChance,
    run_frames,
)
from tests.unit.test_app_verify_closed_list import request
from tests.unit.test_app_verify_closed_list import setup as verified_setup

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
    assert line.startswith("Conferma di Whisper: ha sentito altro (claudio 0.28")
    assert "Grazie" not in caplog.text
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

    def __init__(
        self,
        scores: dict[int, float],
        miss_on: set[int] | None = None,
        model: str = "hey_claudio",
    ) -> None:
        super().__init__(set(), miss_on=miss_on)
        self.scores, self.model = scores, model

    def process(self, frame: np.ndarray) -> tuple[str, float] | None:
        super().process(frame)
        score = self.scores.get(self.calls)
        return None if score is None else (self.model, score)

    def pop_near_miss(self) -> tuple[str, float] | None:
        return ("hey_claudio", 0.2) if self.calls in self.miss_on else None


def weak_assistant(fake_vad, vad_settings, wake, heard: str, **options):
    check = SecondChance(heard)
    # A test value, not the shipped one: the shipped 0.9 is fixed by the tests
    # `...from_0_9` and `...under_0_9...`.
    options.setdefault("confirm_below", 0.7)
    assistant = Assistant(
        wake,
        Endpointer(fake_vad, vad_settings),
        FakeStt(),
        NoCommands(),
        FakeSpeaker(),
        clock=AudioClock(),
        second_chance=check,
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


# --- the forced score of the name (W, task 5): a name Whisper did not write still wakes ----

NAME_TEXTS = ("Claudio.", "Ehi Claudio.", "Ehi, Claudio.")
HEY = ("hey_claudio", {"hey_claudio": (-2.2, 0.0)}, frozenset[str](), 0.5)
CLAUDIO = ("claudio", {"claudio": (-3.0, 0.5)}, frozenset({"claudio"}), 0.6)


class ScoreSpy:
    """The forced score of Whisper's three name texts: their means, and every ask."""

    def __init__(self, *means: float) -> None:
        self.means, self.asked = means, []

    def __call__(self, texts) -> list[Fit]:
        self.asked.append(tuple(texts))
        return [Fit(mean * 3, mean) for mean in self.means]


def scoring_assistant(
    fake_vad, vad_settings, case, heard: str, spy: ScoreSpy, score: float | None = None, **options
):
    model, name_fit, confirmed, default_score = case
    wake = ScoredWake({20: default_score if score is None else score}, model=model)
    options.setdefault("name_fit_texts", NAME_TEXTS)
    options.setdefault("name_fit", name_fit)
    # A test value, not the shipped one: the shipped 0.9 is fixed by the tests
    # `...from_0_9` and `...under_0_9...`.
    options.setdefault("confirm_below", 0.7)
    return Assistant(
        wake,
        Endpointer(fake_vad, vad_settings),
        FakeStt(),
        NoCommands(),
        FakeSpeaker(),
        clock=AudioClock(),
        second_chance=SecondChance(heard, fit=spy),
        always_confirm=confirmed,
        **options,
    )


@pytest.mark.parametrize(
    ("case", "means", "best"),
    [(HEY, (-2.9, -2.0, -2.5), -2.0), (CLAUDIO, (-3.4, -2.8, -2.9), -2.8)],
)
async def test_a_lone_name_written_grazie_wakes_on_its_forced_score(
    fake_vad, vad_settings, make_frames, case, means, best: float
) -> None:
    spy = ScoreSpy(*means)
    assistant = scoring_assistant(fake_vad, vad_settings, case, "Grazie.", spy)
    await feed(assistant, make_frames("silence", 2400))
    assert assistant.state is State.LISTENING and assistant._interaction is not None
    info = assistant._interaction.info
    assert info["name_scored"] == best and "second_chance" not in info
    assert spy.asked == [NAME_TEXTS]  # the best of the three, on the one encoder pass


@pytest.mark.parametrize(("score", "wakes"), [(0.5, True), (0.49, False)])
async def test_claudio_needs_its_model_score_too(
    fake_vad, vad_settings, make_frames, score: float, wakes: bool
) -> None:
    spy = ScoreSpy(-2.9, -2.9, -2.9)
    assistant = scoring_assistant(fake_vad, vad_settings, CLAUDIO, "Grazie.", spy, score=score)
    await feed(assistant, make_frames("silence", 2400))
    assert (assistant.state is State.LISTENING) is wakes
    assert bool(spy.asked) is wakes  # under the score minimum it is not even asked


async def test_a_forced_score_below_the_minimum_stays_rejected_with_its_score(
    fake_vad, vad_settings, make_frames, tmp_path: Path
) -> None:
    hey = scoring_assistant(
        fake_vad,
        vad_settings,
        HEY,
        "Grazie.",
        ScoreSpy(-2.5, -2.6, -2.7),
        metrics=MetricsWriter(tmp_path / "m.jsonl"),
    )
    await feed(hey, make_frames("silence", 2400))
    assert hey.state is State.IDLE
    (line,) = (tmp_path / "m.jsonl").read_text(encoding="utf-8").splitlines()
    row = json.loads(line)
    assert row["rejected"] == "no_name" and row["name_fit"] == -2.5 and "name_scored" not in row
    # "claudio" writes no row (a noisy model): the score is in its WAV's note
    sink = NotingSink()
    claudio = scoring_assistant(
        fake_vad, vad_settings, CLAUDIO, "Grazie.", ScoreSpy(-3.1, -3.4, -3.2), rejected_sink=sink
    )
    await feed(claudio, make_frames("silence", 2400))
    assert claudio.state is State.IDLE
    ((_, meta),) = sink.notes
    assert meta["name_fit"] == -3.1


@pytest.mark.parametrize("case", [HEY, CLAUDIO])
async def test_the_forced_score_is_not_asked_when_the_name_is_written(
    fake_vad, vad_settings, make_frames, case
) -> None:
    spy = ScoreSpy(-1.0, -1.0, -1.0)
    assistant = scoring_assistant(fake_vad, vad_settings, case, "Ehi Claudio.", spy)
    await feed(assistant, make_frames("silence", 2400))
    assert assistant.state is State.LISTENING and spy.asked == []
    assert assistant._interaction is not None
    assert "name_scored" not in assistant._interaction.info


@pytest.mark.parametrize("case", [HEY, CLAUDIO])
async def test_without_name_fit_nothing_changes(fake_vad, vad_settings, make_frames, case) -> None:
    spy = ScoreSpy(-1.0, -1.0, -1.0)
    assistant = scoring_assistant(fake_vad, vad_settings, case, "Grazie.", spy, name_fit={})
    await feed(assistant, make_frames("silence", 2400))
    assert assistant.state is State.IDLE and spy.asked == []


def test_the_shipped_name_fit_values() -> None:
    wakeword = load_settings(DEFAULT_CONFIG).wakeword
    by_name = {m.name: m for m in wakeword.models}
    assert by_name["hey_claudio"].name_fit_min == -2.2
    assert by_name["hey_claudio"].name_fit_score_min == 0.0
    assert (by_name["claudio"].name_fit_min, by_name["claudio"].name_fit_score_min) == (-2.75, 0.6)
    assert wakeword.name_fit_texts == list(NAME_TEXTS)


@pytest.mark.parametrize(
    ("forced", "state"), [(-2.807, State.IDLE), (-2.800, State.IDLE), (-2.05, State.LISTENING)]
)
async def test_the_empty_beeps_of_26_11_no_longer_wake_claudio(
    fake_vad, vad_settings, make_frames, forced: float, state: State
) -> None:
    shipped = {m.name: m for m in load_settings(DEFAULT_CONFIG).wakeword.models}["claudio"]
    case = (
        "claudio",
        {"claudio": (shipped.name_fit_min, shipped.name_fit_score_min)},
        frozenset({"claudio"}),
        0.6,
    )
    assistant = scoring_assistant(fake_vad, vad_settings, case, "Grazie.", ScoreSpy(forced))
    await feed(assistant, make_frames("silence", 2400))
    assert assistant.state is state


async def test_the_empty_beep_of_29_11_no_longer_wakes_claudio(
    fake_vad, vad_settings, make_frames
) -> None:
    """A forced "claudio" at model 0.59 (score -2.735) was an empty beep: the minimum is first."""
    shipped = {m.name: m for m in load_settings(DEFAULT_CONFIG).wakeword.models}["claudio"]
    case = (
        "claudio",
        {"claudio": (shipped.name_fit_min, shipped.name_fit_score_min)},
        frozenset({"claudio"}),
        0.59,
    )
    spy = ScoreSpy(-2.735)
    assistant = scoring_assistant(fake_vad, vad_settings, case, "Grazie.", spy)
    await feed(assistant, make_frames("silence", 2400))
    assert assistant.state is State.IDLE and spy.asked == []


@pytest.mark.parametrize(("score", "checked"), [(0.89, True), (0.9, False)])
async def test_the_shipped_hey_claudio_under_0_9_goes_through_the_check(
    fake_vad, vad_settings, make_frames, score: float, checked: bool
) -> None:
    """The 29/11 empty beep scored 0.72-0.88 and Whisper heard "Oh!"."""
    shipped = load_settings(DEFAULT_CONFIG).wakeword.confirm_below
    assistant, check = weak_assistant(
        fake_vad, vad_settings, ScoredWake({20: score}), "Oh!", confirm_below=shipped
    )
    await feed(assistant, make_frames("silence", 2400))
    assert (len(check.heard) == 1) is checked
    assert (assistant.state is State.LISTENING) is (not checked)


async def test_switched_off_while_scoring_the_row_has_no_words(
    fake_vad, vad_settings, make_frames, tmp_path: Path
) -> None:
    system = SystemControl()

    class SwitchedOff(ScoreSpy):
        def __call__(self, texts) -> list[Fit]:
            system.apply("off")
            return super().__call__(texts)

    assistant = scoring_assistant(
        fake_vad,
        vad_settings,
        HEY,
        "Una ricetta.",
        SwitchedOff(-2.0),
        system=system,
        metrics=MetricsWriter(tmp_path / "m.jsonl"),
    )
    await feed(assistant, make_frames("silence", 2400))
    written = (tmp_path / "m.jsonl").read_text(encoding="utf-8")
    row = json.loads(written)
    assert row["superseded"] is True and row["name_fit"] == -2.0 and row["wake_score"] == 0.5
    assert "ricetta" not in written


async def test_off_a_forced_score_only_ticks(fake_vad, vad_settings, make_frames) -> None:
    system = SystemControl()
    system.apply("off")
    assistant = scoring_assistant(
        fake_vad, vad_settings, HEY, "Grazie.", ScoreSpy(-2.0, -2.1, -2.2), system=system
    )
    await feed(assistant, make_frames("silence", 2400))
    assert assistant.state is State.LISTENING
    assert assistant.speaker.beeps == ["tick"]  # never the wake beep


async def test_name_before_reads_only_the_text(fake_vad, vad_settings, make_frames) -> None:
    """The request said after a pause: the wake audio is only read, never scored."""
    assistant, _, _, _ = verified_setup(fake_vad, vad_settings, "Come ti chiami?")
    spy = ScoreSpy(-1.0, -1.0, -1.0)
    assistant.second_chance = SecondChance("Hey Claudio.", fit=spy)
    await run_frames(assistant, request(make_frames))
    assert spy.asked == []
    assert assistant.history[-1]["wake_check"] == "Hey Claudio."


# --- the relisten after a forced wake (W, task 6) ---------------------------------------------


class NamedSpy(NoCommands):
    """Records the `named` flag each request reaches the responder with."""

    def __init__(self) -> None:
        super().__init__()
        self.named: list[bool] = []

    async def respond(self, text: str, named: bool = False):
        self.named.append(named)
        async for part in super().respond(text, named=named):
            yield part


def forced_wake_assistant(fake_vad, vad_settings, phrases: list[str], awaiting: bool = False):
    model, name_fit, confirmed, score = HEY
    responder = NamedSpy()
    responder.awaiting = awaiting
    assistant = Assistant(
        ScoredWake({20: score}, model=model),
        Endpointer(fake_vad, vad_settings),
        FakeStt(phrases, delay=0.2),
        responder,
        FakeSpeaker(),
        clock=AudioClock(),
        second_chance=SecondChance("Grazie.", fit=ScoreSpy(-2.0, -2.5, -2.5)),
        confirm_below=0.7,
        always_confirm=confirmed,
        name_fit_texts=NAME_TEXTS,
        name_fit=name_fit,
    )
    assistant.intake.verify_wake = True
    return assistant, responder


async def say_twice(assistant: Assistant, make_frames) -> None:
    """The wake, a phrase, and the second one said while Whisper (0.2 s a pass) is on the first."""
    phrase = make_frames("speech", 800) + make_frames("silence", 800)
    await run_frames(assistant, make_frames("silence", 2400))  # run() ends after the check
    assert assistant.state is State.LISTENING
    await run_frames(assistant, phrase + phrase)
    await assistant.wait_idle()


async def test_the_request_after_a_forced_wake_is_not_named(
    fake_vad, vad_settings, make_frames
) -> None:
    assistant, responder = forced_wake_assistant(
        fake_vad, vad_settings, ["Grazie.", "che ore sono"]
    )
    await say_twice(assistant, make_frames)
    assert responder.seen == ["che ore sono"]
    assert responder.named == [False]  # the name was only scored: the phrase is not named
    assert assistant.history[-1]["relisten"] == "Grazie."


async def test_a_forced_wake_empty_twice_relistens_only_once(
    fake_vad, vad_settings, make_frames
) -> None:
    assistant, responder = forced_wake_assistant(fake_vad, vad_settings, ["", ""])
    await say_twice(assistant, make_frames)
    assert responder.seen == []
    assert assistant.history[-1]["relisten"] == ""  # listened again once, then as today
    assert assistant.history[-1]["outcome"] == "empty"


@pytest.mark.parametrize("yes", ["sì", "confermo"])  # a level 2 yes, an explicit level 3 yes
async def test_a_forced_wake_never_confirms_an_open_question(
    fake_vad, vad_settings, make_frames, yes: str
) -> None:
    """Open question, forced wake, an empty phrase, the relisten, then the yes: no action."""
    assistant, responder = forced_wake_assistant(fake_vad, vad_settings, ["", yes], awaiting=True)
    await say_twice(assistant, make_frames)
    row = assistant.history[-1]
    assert responder.seen == []
    assert row["relisten"] == "" and row["outcome"] == "false_wake"


async def test_a_forced_wake_with_grazie_and_an_open_question_is_a_false_wake(
    fake_vad, vad_settings, make_frames
) -> None:
    assistant, responder = forced_wake_assistant(
        fake_vad, vad_settings, ["Grazie.", "sì"], awaiting=True
    )
    await say_twice(assistant, make_frames)
    row = assistant.history[-1]
    assert responder.seen == [] and "relisten" not in row and row["outcome"] == "false_wake"


# --- the final review's fixes (W, 24/11) -------------------------------------------------------


class KindSink(NotingSink):
    """A rejected-audio sink that remembers which kind each WAV was saved as."""

    def __init__(self) -> None:
        super().__init__()
        self.saved: list[str] = []

    def __call__(self, audio: np.ndarray, outcome: str) -> str:
        self.saved.append(outcome)
        return super().__call__(audio, outcome)


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


async def test_a_strong_wake_while_the_check_waits_wakes_once(
    fake_vad, vad_settings, make_frames
) -> None:
    wake = ScoredWake({20: 0.5, 21: 0.9})  # weak, then strong on the next block
    assistant, _ = weak_assistant(fake_vad, vad_settings, wake, "Ehi Claudio.")
    frames = make_frames("silence", 80 * 120)  # past the no-speech timeout
    for frame in frames[:22]:
        await assistant.handle_frame(frame)
    await asyncio.gather(*assistant._checks)  # Whisper ends long before the timeout
    await feed(assistant, frames[22:])
    assert assistant.speaker.beeps == ["wake", "cancel"]  # never a second wake


async def test_the_tray_turning_on_during_the_forced_score_keeps_nothing_heard_off(
    fake_vad, vad_settings, make_frames, tmp_path: Path
) -> None:
    system = SystemControl()
    system.apply("off")

    class TurnsOn(ScoreSpy):
        def __call__(self, texts):
            system.apply("on")  # the tray, while the forced score runs
            return super().__call__(texts)

    sink = KindSink()
    assistant = scoring_assistant(
        fake_vad,
        vad_settings,
        HEY,
        "Grazie.",
        TurnsOn(-9.0, -9.0, -9.0),  # under the minimum: it would be a no_name WAV
        system=system,
        rejected_sink=sink,
        metrics=MetricsWriter(tmp_path / "m.jsonl"),
    )
    await feed(assistant, make_frames("silence", 2400))
    (row,) = read_rows(tmp_path / "m.jsonl")
    assert sink.saved == [] and row["superseded"] is True
    assert "Grazie" not in json.dumps(row)  # what was said while off does not stay


async def test_the_state_leaving_idle_during_the_forced_score_is_not_a_negative(
    fake_vad, vad_settings, make_frames, tmp_path: Path
) -> None:
    holder: dict[str, Assistant] = {}

    class WakesMeanwhile(ScoreSpy):
        def __call__(self, texts):
            holder["a"].state = State.LISTENING  # the model woke CLAUDIO meanwhile
            return super().__call__(texts)

    sink = KindSink()
    assistant = scoring_assistant(
        fake_vad,
        vad_settings,
        HEY,
        "Grazie.",
        WakesMeanwhile(-2.0, -2.0, -2.0),  # over the minimum: a real name
        rejected_sink=sink,
        metrics=MetricsWriter(tmp_path / "m.jsonl"),
    )
    holder["a"] = assistant
    for frame in make_frames("silence", 2400)[:25]:
        await assistant.handle_frame(frame)
    await asyncio.gather(*assistant._checks)
    (row,) = read_rows(tmp_path / "m.jsonl")
    assert sink.saved == [] and row["superseded"] is True and "rejected" not in row


async def test_the_forced_score_is_timed_where_it_is_asked(
    fake_vad, vad_settings, make_frames, tmp_path: Path
) -> None:
    low = scoring_assistant(
        fake_vad, vad_settings, HEY, "Grazie.", ScoreSpy(-2.5, -2.6, -2.7),
        metrics=MetricsWriter(tmp_path / "low.jsonl"),
    )  # fmt: skip
    await feed(low, make_frames("silence", 2400))
    (row,) = read_rows(tmp_path / "low.jsonl")
    assert isinstance(row["name_fit_ms"], int)
    high = scoring_assistant(fake_vad, vad_settings, HEY, "Grazie.", ScoreSpy(-2.0, -2.1, -2.2))
    await feed(high, make_frames("silence", 2400))
    assert high._interaction is not None
    assert isinstance(high._interaction.info["name_fit_ms"], int)
    asked_not = scoring_assistant(
        fake_vad, vad_settings, HEY, "Grazie.", ScoreSpy(-2.0), name_fit={},
        metrics=MetricsWriter(tmp_path / "none.jsonl"),
    )  # fmt: skip
    await feed(asked_not, make_frames("silence", 2400))
    (row,) = read_rows(tmp_path / "none.jsonl")
    assert "name_fit_ms" not in row and "name_fit" not in row


async def test_a_forced_score_exactly_at_the_minimum_wakes(
    fake_vad, vad_settings, make_frames
) -> None:
    assistant = scoring_assistant(
        fake_vad, vad_settings, HEY, "Grazie.", ScoreSpy(-2.2, -2.2, -2.2)
    )
    await feed(assistant, make_frames("silence", 2400))
    assert assistant.state is State.LISTENING


# --- a free wake with little voice goes through the check (W2, 26/11) ----------------------------

SHORT = {"wake_min_voice_ms": 96, "free_min_voice_ms": 300}


class VoiceByCall:
    """The voice meter: the n-th reading is `readings[n]`, the last one repeats."""

    def __init__(self, *readings: int) -> None:
        self.readings, self.calls = readings, 0

    def __call__(self, audio: np.ndarray) -> int:
        reading = self.readings[min(self.calls, len(self.readings) - 1)]
        self.calls += 1
        return reading


@pytest.mark.parametrize(("voice", "checked"), [(299, True), (300, False)])
async def test_a_free_wake_needs_300_ms_of_voice(
    fake_vad, vad_settings, make_frames, voice: int, checked: bool
) -> None:
    assistant, check = weak_assistant(
        fake_vad, vad_settings, ScoredWake({20: 0.9}), "Grazie.", voice_meter=lambda a: voice,
        **SHORT,
    )  # fmt: skip
    await feed(assistant, make_frames("silence", 2400))
    assert len(check.heard) == (1 if checked else 0)
    assert (assistant.state is State.IDLE) is checked


async def test_a_short_free_wake_wakes_when_whisper_hears_the_name(
    fake_vad, vad_settings, make_frames
) -> None:
    assistant, _ = weak_assistant(
        fake_vad, vad_settings, ScoredWake({20: 0.79}), "Ehi Claudio.", voice_meter=lambda a: 128,
        **SHORT,
    )  # fmt: skip
    await feed(assistant, make_frames("silence", 2400))
    assert assistant.state is State.LISTENING and assistant._interaction is not None
    info = assistant._interaction.info
    assert info["free_voice_ms"] == 128 and "second_chance" in info


@pytest.mark.parametrize(("score", "voice"), [(0.794, 128), (0.957, 288)])
async def test_a_short_free_wake_is_rejected_on_the_forced_score_of_26_11(
    fake_vad, vad_settings, make_frames, tmp_path: Path, score: float, voice: int
) -> None:
    assistant = scoring_assistant(
        fake_vad, vad_settings, HEY, "Grazie.", ScoreSpy(-3.31), score=score,
        metrics=MetricsWriter(tmp_path / "m.jsonl"), voice_meter=lambda a: voice, **SHORT,
    )  # fmt: skip
    await feed(assistant, make_frames("silence", 2400))
    assert assistant.state is State.IDLE
    (row,) = read_rows(tmp_path / "m.jsonl")
    assert row["rejected"] == "no_name" and row["name_fit"] == -3.31
    assert row["free_voice_ms"] == voice


async def test_a_short_free_wake_counts_a_command_like_a_weak_one(
    fake_vad, vad_settings, make_frames
) -> None:
    assistant = Assistant(
        ScoredWake({20: 0.9}),
        Endpointer(fake_vad, vad_settings),
        FakeStt(),
        FakeResponder(),  # understands every text
        FakeSpeaker(),
        clock=AudioClock(),
        second_chance=SecondChance("apri chrome"),
        confirm_below=0.7,
        voice_meter=lambda a: 200,
        **SHORT,
    )
    await feed(assistant, make_frames("silence", 2400))
    assert assistant.state is State.LISTENING


async def test_the_rest_of_a_short_burst_is_checked_too(
    fake_vad, vad_settings, make_frames, tmp_path: Path
) -> None:
    wake = ScoredWake({20: 0.79, 21: 0.9, 22: 0.95})
    assistant, check = weak_assistant(
        fake_vad, vad_settings, wake, "Grazie.", voice_meter=VoiceByCall(288, 368, 448),
        metrics=MetricsWriter(tmp_path / "m.jsonl"), **SHORT,
    )  # fmt: skip
    await feed(assistant, make_frames("silence", 2400))
    assert len(check.heard) == 1 and assistant.state is State.IDLE
    assert assistant.speaker.beeps == []
    (row,) = read_rows(tmp_path / "m.jsonl")
    assert row["wake_peak"] == 0.95


async def test_a_short_burst_going_on_after_its_check_is_never_freed(
    fake_vad, vad_settings, make_frames
) -> None:
    wake = ScoredWake(
        {n: 0.79 for n in (20, 21, 22, 23, 24)} | {25: 0.9, 26: 0.9, 27: 0.9, 30: 0.9}
    )
    assistant, check = weak_assistant(
        fake_vad, vad_settings, wake, "Grazie.", voice_meter=VoiceByCall(288, 400), **SHORT
    )
    frames = make_frames("silence", 80 * 120)
    for frame in frames[:24]:
        await assistant.handle_frame(frame)
    await asyncio.gather(*assistant._checks)  # the first check is over, rejected
    assert len(check.heard) == 1 and assistant.state is State.IDLE
    for frame in frames[24:29]:  # the burst goes on with 400 ms of voice
        await assistant.handle_frame(frame)
    await asyncio.gather(*assistant._checks)
    assert len(check.heard) == 2 and assistant.state is State.IDLE
    await assistant.handle_frame(frames[29])  # call 30: after a block without a detection
    assert assistant.state is State.LISTENING and len(check.heard) == 2


async def test_a_strong_wake_while_the_check_waits_still_wakes_with_enough_voice(
    fake_vad, vad_settings, make_frames
) -> None:
    wake = ScoredWake({20: 0.5, 21: 0.9})
    assistant, _ = weak_assistant(
        fake_vad, vad_settings, wake, "Ehi Claudio.", voice_meter=lambda a: 400, **SHORT
    )
    frames = make_frames("silence", 80 * 120)
    for frame in frames[:22]:
        await assistant.handle_frame(frame)
    await asyncio.gather(*assistant._checks)
    await feed(assistant, frames[22:])
    assert assistant.speaker.beeps == ["wake", "cancel"]


@pytest.mark.parametrize(
    "options", [{"wake_min_voice_ms": 96, "free_min_voice_ms": 0}, {"free_min_voice_ms": 300}]
)
async def test_without_free_min_voice_ms_or_a_meter_a_free_wake_is_as_before(
    fake_vad, vad_settings, make_frames, options
) -> None:
    meter = {"voice_meter": lambda a: 128} if options["free_min_voice_ms"] == 0 else {}
    assistant, check = weak_assistant(
        fake_vad, vad_settings, ScoredWake({20: 0.9}), "Grazie.", **options, **meter
    )
    await feed(assistant, make_frames("silence", 2400))
    assert assistant.state is State.LISTENING and check.heard == []

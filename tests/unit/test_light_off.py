"""Off, Whisper leaves the graphics card; the wake word brings him back, and "accenditi" said
meanwhile is heard."""

from __future__ import annotations

import contextlib
import os
import sys
import threading
from collections.abc import Callable
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from claudio.app import Assistant, State
from claudio.assistant.light_off import OFF_KEEP_S, SLOW_NOTE
from claudio.audio.vad import Endpointer
from claudio.config import RecoverySettings, SttSettings, WakeWordSettings
from claudio.router.actions import ActionRunner
from claudio.router.matcher import load_commands
from claudio.router.responder import LocalResponder
from claudio.stt.recovery import NO_FIT, CommandRecovery, Fit, SecondHearing
from claudio.stt.transcriber import (
    MAX_NEW_TOKENS,
    QUICK_NEW_TOKENS,
    WhisperTranscriber,
    register_cuda_dlls,
)
from claudio.system import OFF, ON, SystemControl
from claudio.wakeword.detector import at_least
from tests.conftest import COMMANDS_FILE
from tests.unit.test_actions import Recorder
from tests.unit.test_app import AudioClock, FakeSpeaker, FakeWake, OnsetWake, run_requests
from tests.unit.test_name_anywhere import loud, pause
from tests.unit.test_off_mode import disk, holding, on_disk, real_whisper, wavs  # noqa: F401
from tests.unit.test_session import Room, outcomes

TURN_ON = "Claudio, accenditi."
VOICE = np.full(16000, 0.1, dtype=np.float32)


class CardStt:
    """Whisper as the assistant sees him, with a card to leave and to come back to. `checks`:
    what the wake word's check hears, `texts`: what a request is."""

    def __init__(self, checks: list[str], texts: list[str]) -> None:
        self.checks, self.texts = list(checks), list(texts)
        self.checked: list[np.ndarray] = []
        self.heard: list[np.ndarray] = []
        self.loaded, self.device, self.back_on = True, "cuda", "cuda"
        self.moves: list[str] = []
        self.threads: set[int] = set()
        self.failures = 0
        self.may_leave, self.may_return = threading.Event(), threading.Event()
        self.may_leave.set()
        self.may_return.set()
        self.last_prompt = ""

    def load(self) -> None:
        if self.loaded:
            return
        self.threads.add(threading.get_ident())
        assert self.may_return.wait(5)
        if self.failures:
            self.failures -= 1
            raise RuntimeError("CUDA out of memory")
        self.loaded, self.device = True, self.back_on
        self.moves.append("back")

    def unload(self) -> None:
        self.threads.add(threading.get_ident())
        assert self.may_leave.wait(5)
        self.loaded = False
        self.moves.append("away")

    def hear_name(self, audio: np.ndarray) -> SecondHearing:
        self.load()
        self.checked.append(audio)
        text = self.checks.pop(0)
        fit = Fit(-0.5, -0.5) if text.startswith("Fraudio") else NO_FIT
        return SecondHearing(text, lambda texts: [fit] * len(texts))

    def transcribe(self, audio: np.ndarray) -> str:
        self.load()
        self.heard.append(audio)
        return self.texts.pop(0)


@pytest.fixture
def light(fake_vad, vad_settings, make_frames, matcher) -> Callable[..., SimpleNamespace]:
    """The assistant already off, with Whisper on the card."""

    def build(checks=(), texts=(), wake=None, **options) -> SimpleNamespace:
        system, speaker = SystemControl(), FakeSpeaker()
        stt = CardStt(list(checks), list(texts))
        assistant = Assistant(
            wake or OnsetWake(),
            Endpointer(fake_vad, vad_settings),
            stt,
            LocalResponder(matcher, ActionRunner(Recorder().ctx(), system)),
            speaker,
            clock=AudioClock(),
            system=system,
            second_chance=stt.hear_name,
            conversation_s=0,
            light_off=True,
            **options,
        )
        system.apply(OFF)
        room = Room(assistant, make_frames)
        return SimpleNamespace(
            assistant=assistant, speaker=speaker, stt=stt, system=system, room=room
        )

    return build


def later(it: SimpleNamespace, seconds: float):
    """`seconds` go by at once, then silence until what they started is over."""

    async def part():
        it.assistant.clock.t += seconds
        yield it.room.make_frames("silence", 80)[0]
        async for f in it.room.quiet(lambda: not it.assistant._checks):
            yield f

    return part


def until(it: SimpleNamespace, done: Callable[[], bool]):
    async def part():
        async for f in it.room.quiet(done):
            yield f

    return part


def then(act: Callable[[], object]):
    async def part():
        act()
        return
        yield

    return part


# --- leaving ------------------------------------------------------------------------------------


async def test_whisper_leaves_the_card_thirty_seconds_after_off(light) -> None:
    it = light()
    seen: list[list[str]] = []

    await it.room.run(
        later(it, OFF_KEEP_S - 1.0), then(lambda: seen.append(list(it.stt.moves))),
        later(it, 1.0), later(it, 60.0),
    )  # fmt: skip

    assert seen == [[]] and it.stt.moves == ["away"]
    assert threading.get_ident() not in it.stt.threads  # the card's memory: worker threads only


async def test_whisper_stays_while_claudio_is_on(light) -> None:
    it = light()
    it.system.apply(ON)

    await it.room.run(later(it, 600.0))

    assert it.stt.moves == []


async def test_on_a_pc_without_the_card_whisper_stays(light) -> None:
    it = light()
    it.assistant.light_off = False

    await it.room.run(later(it, 600.0))

    assert it.stt.moves == []


async def test_a_click_on_his_icon_calls_whisper_back(light) -> None:
    from claudio.__main__ import answer_click

    it = light()

    await it.room.run(
        later(it, 31.0), then(lambda: answer_click(it.system, None)),
        until(it, lambda: "back" in it.stt.moves),
    )  # fmt: skip

    assert not it.system.off and it.stt.moves == ["away", "back"]


async def test_off_again_before_he_left_counts_from_there(light) -> None:
    it = light()

    await it.room.run(
        later(it, 20.0), then(lambda: (it.system.apply(ON), it.system.apply(OFF))), later(it, 20.0)
    )

    assert it.stt.moves == []


# --- coming back --------------------------------------------------------------------------------


async def test_accenditi_said_while_whisper_returns_is_heard(light) -> None:
    """He takes over 2 s and the lead-in is 1.5 s: the phrase is over when he is back."""
    it = light([TURN_ON])
    it.stt.may_return.clear()

    await it.room.run(
        later(it, 31.0), it.room.say, pause(it.room, 2400), then(it.stt.may_return.set),
        until(it, lambda: bool(it.assistant.history)),
    )  # fmt: skip

    assert not it.system.off and it.speaker.spoken == ["Eccomi, sono acceso."]
    assert it.speaker.beeps == ["tick"] and it.stt.moves == ["away", "back"]
    assert loud(it.stt.checked[0]) == loud(*it.room.make_frames("speech", 640))
    assert it.stt.heard == []  # done as the check heard it: no second pass


@pytest.mark.parametrize("check", ["Claudio, sai che c'è", "Fraudio, sai che c'è"])
async def test_a_phrase_still_going_on_when_whisper_is_back_is_heard_whole(light, check) -> None:
    """Also when he did not write the name, but the sound scores as it."""
    it = light([check], [TURN_ON], name_fit={"claudio": (-1.0, 0.0)}, name_fit_texts=("Claudio.",))
    it.stt.may_return.clear()

    async def long_phrase():
        for i, f in enumerate(it.room.make_frames("speech", 3200)):
            if i == 30:
                it.stt.may_return.set()
            yield f

    await it.room.run(later(it, 31.0), long_phrase, until(it, lambda: bool(it.assistant.history)))

    assert loud(it.stt.heard[0]) == loud(*it.room.make_frames("speech", 3200))
    assert not it.system.off


async def test_the_name_alone_still_waits_for_accenditi(light) -> None:
    it = light(["Claudio."], ["Accenditi."])
    it.stt.may_return.clear()
    before: list[int] = []

    await it.room.run(
        later(it, 31.0), it.room.say, pause(it.room, 2400), then(it.stt.may_return.set),
        until(it, lambda: it.assistant.state is State.LISTENING), pause(it.room, 1200),
        then(lambda: before.append(len(it.stt.heard))), it.room.say,
        until(it, lambda: bool(it.assistant.history)),
    )  # fmt: skip

    assert before == [0]  # the name alone is no request
    assert it.speaker.beeps == ["tick"] and not it.system.off


async def test_what_is_kept_while_he_returns_has_an_end(light) -> None:
    it = light(["Domani piove."])
    it.stt.may_return.clear()

    await it.room.run(
        later(it, 31.0), it.room.say, pause(it.room, 12000), then(it.stt.may_return.set),
        until(it, lambda: not it.assistant._checks),
    )  # fmt: skip

    assert len(it.stt.checked[0]) == 8 * 16000
    assert loud(it.stt.checked[0]) == loud(*it.room.make_frames("speech", 640))  # its start


async def test_a_turn_on_while_whisper_leaves_is_heard(light) -> None:
    it = light([TURN_ON])
    it.stt.may_leave.clear()

    async def said_while_he_leaves():
        it.assistant.clock.t += 31.0
        yield it.room.make_frames("silence", 80)[0]
        async for f in it.room.say():
            yield f
        async for f in pause(it.room, 2400)():
            yield f
        it.stt.may_leave.set()

    await it.room.run(said_while_he_leaves, until(it, lambda: bool(it.assistant.history)))

    assert not it.system.off and it.stt.moves == ["away", "back"]
    assert loud(it.stt.checked[0]) == loud(*it.room.make_frames("speech", 640))


async def test_a_failed_return_is_tried_again(light, caplog) -> None:
    """The return fails, and so does the check's own try: the next call is heard."""
    it = light([TURN_ON])
    it.stt.failures = 2

    await it.room.run(
        later(it, 31.0), it.room.say, pause(it.room), until(it, lambda: not it.assistant._checks),
        it.room.say, until(it, lambda: bool(it.assistant.history)),
    )  # fmt: skip

    assert it.stt.failures == 0 and "Whisper non è tornato" in caplog.text
    assert not it.system.off


async def test_a_false_call_sends_whisper_away_again(light) -> None:
    it = light(["Domani piove."])

    await it.room.run(
        later(it, 31.0), it.room.say, until(it, lambda: not it.assistant._checks),
        later(it, 29.0), then(lambda: it.stt.moves.append("still here")), later(it, 2.0),
    )  # fmt: skip

    assert it.stt.moves == ["away", "back", "still here", "away"]
    assert it.system.off and it.speaker.beeps == []


async def test_a_score_under_the_threshold_does_not_call_whisper(light) -> None:
    it = light([], wake=FakeWake(set(), miss_on={3, 9}))

    await it.room.run(it.room.say, pause(it.room), later(it, 31.0), it.room.say, pause(it.room))

    assert it.stt.checked == [] and it.stt.moves == ["away"]


async def test_the_tray_brings_whisper_back_at_once(light) -> None:
    it = light()

    await it.room.run(
        later(it, 31.0), then(lambda: it.system.apply(ON)),
        until(it, lambda: not it.assistant._checks), pause(it.room, 1200),
    )  # fmt: skip

    assert it.stt.moves == ["away", "back"] and it.speaker.spoken == []


async def test_turned_on_just_as_he_was_leaving_he_stays(light) -> None:
    it = light()

    async def on_at_once():
        async with it.assistant._stt_lock:  # his turn to leave has not come yet
            it.assistant.clock.t += 31.0
            yield it.room.make_frames("silence", 80)[0]
            it.system.apply(ON)

    await it.room.run(on_at_once, until(it, lambda: not it.assistant._checks))

    assert it.stt.loaded and it.stt.moves == []


async def test_each_use_starts_the_thirty_seconds_again(light) -> None:
    """A false call, then a name with something else after it: he is still on the card."""
    it = light(["Domani piove.", "Claudio."], ["Che ore sono?"])
    still: list[list[str]] = []

    async def said_after_the_tick():
        async for f in it.room.quiet(lambda: it.assistant.state is State.LISTENING):
            yield f
        async for f in it.room.say():
            yield f
        async for f in it.room.quiet(lambda: bool(it.assistant.history)):
            yield f

    await it.room.run(
        later(it, 25.0), it.room.say, until(it, lambda: len(it.stt.checked) == 1),
        later(it, 25.0), then(lambda: still.append(list(it.stt.moves))),
        it.room.say, said_after_the_tick,
        later(it, 25.0), then(lambda: still.append(list(it.stt.moves))),
    )  # fmt: skip

    assert outcomes(it.assistant) == ["off"] and still == [[], []]


# --- back on the processor ----------------------------------------------------------------------


@pytest.mark.parametrize("by", ["voice", "tray"])
async def test_a_return_on_the_processor_is_said(light, by: str) -> None:
    it = light([TURN_ON])
    it.stt.back_on = "cpu"
    turn_on = it.room.say if by == "voice" else then(lambda: it.system.apply(ON))

    await it.room.run(
        later(it, 31.0), turn_on, until(it, lambda: SLOW_NOTE in it.speaker.spoken),
        pause(it.room, 1200),
    )  # fmt: skip

    assert it.speaker.spoken.count(SLOW_NOTE) == 1 and it.speaker.spoken[-1] == SLOW_NOTE


async def test_off_nothing_is_said_of_the_processor(light) -> None:
    it = light(["Domani piove."])
    it.stt.back_on = "cpu"

    await it.room.run(
        later(it, 31.0), it.room.say, until(it, lambda: not it.assistant._checks),
        pause(it.room, 1200),
    )  # fmt: skip

    assert it.speaker.spoken == [] and it.stt.device == "cpu"


def test_on_the_processor_there_is_no_second_opinion(matcher) -> None:
    """`build_recovery` looks at the start alone; after a return the card may be lost."""
    whisper = SimpleNamespace(device="cuda")
    commands = load_commands(COMMANDS_FILE)
    recovery = CommandRecovery(whisper, matcher, commands, RecoverySettings())
    assert recovery.wants("Scaniti.")

    whisper.device = "cpu"

    assert not recovery.wants("Scaniti.")


# --- Whisper himself ----------------------------------------------------------------------------


class Card:
    """CTranslate2's model: what faster-whisper's own holds on the graphics card."""

    def __init__(self) -> None:
        self.moves: list[str] = []
        self.taken = False  # by a game: no room to come back

    def unload_model(self) -> None:
        self.moves.append("unload")

    def load_model(self) -> None:
        self.moves.append("load")
        if self.taken:
            raise RuntimeError("CUDA failed with error out of memory")


def whisper(phrases: list[str]) -> tuple[WhisperTranscriber, Card]:
    """The real transcriber on the card; its model is a fake. Made anew, it is on the
    processor."""
    stt = real_whisper(phrases, phrases, SttSettings().initial_prompt)
    stt.device, stt.last_prompt = "cuda", ""
    stt._model.model = card = Card()

    def anew() -> object:
        card.moves.append("anew")
        stt.device, stt._model = "cpu", real_whisper(phrases, phrases)._model
        return stt._model

    stt._load = anew
    return stt, card


@pytest.mark.parametrize("hear", ["transcribe", "hear_at_rest", "hear_name"])
def test_every_way_of_hearing_brings_the_model_back(hear: str) -> None:
    stt, card = whisper(["Che ore sono?"])
    model = stt._model
    stt.load()
    assert stt.loaded and card.moves == []  # already there

    stt.unload()
    assert not stt.loaded

    getattr(stt, hear)(VOICE)
    assert stt.loaded and card.moves == ["unload", "load"]
    assert stt._model is model  # a new one would leave 8 MB on the card each time (22/12)


@pytest.mark.parametrize("hear", ["candidates", "listen_again", "_fit"])
def test_the_other_passes_bring_it_back_too(hear: str) -> None:
    stt, card = whisper([])
    stt.unload()
    arguments = {"candidates": (VOICE,), "listen_again": (VOICE, "Apri."), "_fit": (None, ["a"])}

    with contextlib.suppress(Exception):  # the fake model has no real decoder
        getattr(stt, hear)(*arguments[hear])

    assert card.moves == ["unload", "load"]


def test_with_the_card_taken_whisper_is_made_anew_on_the_processor() -> None:
    stt, card = whisper([])
    card.taken = True
    stt.unload()

    stt.load()

    assert stt.loaded and stt.device == "cpu" and card.moves == ["unload", "load", "anew"]


def test_from_the_processor_the_card_is_tried_again() -> None:
    stt, card = whisper([])
    stt.device = "cpu"
    stt.unload()

    stt.load()

    assert stt.loaded and card.moves == ["unload", "anew"]


def test_a_return_that_fails_leaves_whisper_away() -> None:
    stt, card = whisper([])
    card.taken = True
    anew, stt._load = stt._load, lambda: 1 / 0
    stt.unload()

    with pytest.raises(ZeroDivisionError):
        stt.load()
    assert not stt.loaded
    stt._load = anew
    stt.load()

    assert stt.loaded and card.moves[-1] == "anew"


def test_the_warm_up_of_a_new_model_does_not_load_another() -> None:
    """`_load` hears something before it is done, through the same methods."""
    stt, card = whisper(["Ciao."])
    anew = stt._load

    def with_warm_up() -> object:
        model = anew()
        stt.transcribe(VOICE)
        return model

    stt._load, stt.device = with_warm_up, "cpu"
    stt.unload()

    stt.load()

    assert card.moves == ["unload", "anew"]


def test_coming_back_many_times_does_not_grow_the_path(monkeypatch, tmp_path) -> None:
    """Each new model used to put CUDA's folders in front of PATH: some hundred returns and Windows
    refuses it (32,767 characters), so Whisper would come back on the processor."""
    (tmp_path / "cublas" / "bin").mkdir(parents=True)
    added: list[str] = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "nvidia", SimpleNamespace(__path__=[str(tmp_path)]))
    monkeypatch.setattr(os, "add_dll_directory", added.append, raising=False)
    monkeypatch.setenv("PATH", "before")
    register_cuda_dlls.cache_clear()
    try:
        for _ in range(3):
            register_cuda_dlls()
        assert os.environ["PATH"].count("cublas") == len(added) == 1
    finally:
        register_cuda_dlls.cache_clear()


def test_silence_does_not_bring_it_back() -> None:
    stt, card = whisper([])
    stt.unload()

    assert stt.transcribe(np.zeros(16000, dtype=np.float32)) == ""
    assert card.moves == ["unload"]


@pytest.mark.parametrize(("seconds", "tokens"), [(2.5, QUICK_NEW_TOKENS), (4.7, MAX_NEW_TOKENS)])
def test_a_long_check_is_written_to_its_end(seconds: float, tokens: int) -> None:
    """Kept while Whisper came back, the audio may hold more words than 2.5 s do."""
    stt, _ = whisper([TURN_ON])
    asked: list[int] = []
    real = stt._model.transcribe

    def transcribe(audio: np.ndarray, **kwargs):
        asked.append(kwargs["max_new_tokens"])
        return real(audio, **kwargs)

    stt._model.transcribe = transcribe
    stt.hear_name(np.full(int(seconds * 16000), 0.1, dtype=np.float32))

    assert asked == [tokens]


# --- how clear the name must be -----------------------------------------------------------------


def test_off_every_model_wants_the_same_score() -> None:
    off = WakeWordSettings().off_threshold
    assert off == 0.6  # the user, 22/12: 6 false calls an hour, all the turn-ons over 0.897
    assert at_least({"hey_claudio": 0.25, "claudio": 0.7}, off) == {
        "hey_claudio": 0.6,
        "claudio": 0.7,
    }


@pytest.mark.parametrize("value", [-0.1, 1.0])
def test_the_off_threshold_is_validated(value: float) -> None:
    with pytest.raises(ValueError):
        WakeWordSettings(off_threshold=value)


# --- what stays of a name heard while off -------------------------------------------------------


@pytest.mark.parametrize(
    ("check", "then_heard", "kept"),
    [
        ("Claudio, lo zafferano", "Claudio, lo zafferano.", True),
        ("Lo zafferano è finito.", None, False),
    ],
    ids=["the name", "no name"],
)
async def test_the_name_without_accenditi_keeps_its_audio_only(
    disk,  # noqa: F811
    fake_vad,
    vad_settings,
    make_frames,
    matcher,
    check: str,
    then_heard: str | None,
    kept: bool,
) -> None:
    """The mistakes of the turn-on are worth hearing again; the words stay hidden."""
    phrases = [then_heard] if then_heard else []
    assistant = on_disk(disk, fake_vad, vad_settings, matcher, phrases, [check], wake=OnsetWake())
    assistant.system.apply(OFF)

    await run_requests(assistant, make_frames, 1)

    assert holding("zafferano", disk) == set()
    names = wavs(disk)
    assert len(names) == int(kept) and all(name.endswith("_off_name.wav") for name in names)
    if kept:
        audio, _ = sf.read(disk / "audio" / "rejected" / names.pop(), dtype="float32")
        assert loud(audio) == pytest.approx(loud(*make_frames("speech", 800)), rel=0.01)  # whole
        assert outcomes(assistant) == ["off"] and "audio_file" not in assistant.history[0]


# --- the real wiring ----------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_the_startup_wires_the_light_off(matcher, monkeypatch, device: str) -> None:
    import claudio.__main__ as entry
    import claudio.audio.vad as vad_module
    from claudio.config import load_settings
    from tests.conftest import FakeVad

    monkeypatch.setattr(vad_module, "SileroVad", lambda *args, **kwargs: FakeVad())
    settings = load_settings()
    assert settings.wakeword.off_threshold == 0.6
    assistant = entry.build_assistant(
        settings,
        wake=SimpleNamespace(confirmed=frozenset(), name_fit={}),
        vad=FakeVad(),
        wake_vad=FakeVad(),
        transcriber=SimpleNamespace(hear_at_rest=lambda a: "", hear_name=None, device=device),
        responder=SimpleNamespace(fallback=None, fallback_guess=None, matcher=matcher, heard=None),
        speaker=FakeSpeaker(),
        system=SystemControl(),
    )
    assert assistant.light_off is (device == "cuda")

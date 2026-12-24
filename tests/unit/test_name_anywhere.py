"""At rest: the name is heard anywhere in a phrase, and what does not say it goes nowhere."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from claudio.__main__ import free_to_switch
from claudio.app import Assistant, State
from claudio.audio.vad import Endpointer
from claudio.config import NoiseSettings, SttSettings
from claudio.intake import ANYWHERE, Segment
from claudio.router.actions import ActionRunner
from claudio.router.normalizer import request_after_name, says_name
from claudio.router.responder import LocalResponder
from claudio.session_log import REST_LOG, RestLog, purge_old_logs
from claudio.stt.recovery import NO_FIT, SecondHearing
from claudio.stt.transcriber import WhisperTranscriber, prompt_without_name
from claudio.system import OFF, SystemControl
from tests.conftest import FakeVad
from tests.unit.test_actions import Recorder
from tests.unit.test_app import AudioClock, FakeSpeaker, FakeStt, FakeWake
from tests.unit.test_conversation import brain
from tests.unit.test_off_mode import (
    SAID_ON,
    WORD,
    disk,  # noqa: F401  (a fixture)
    holding,
    on_disk,
    real_whisper,
    rows,
    seg,
    wavs,
)
from tests.unit.test_session import Room, outcomes

# --- the words ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("Che ore sono, Claudio?", True),
        ("CLAUDIO", True),
        ("Ho detto a Claudio di aprire Chrome.", True),
        ("Claude, scrivi un test.", False),
        ("È arrivata Claudia.", False),
        ("Che gaudio!", False),
        ("Alza l'audio.", False),
        ("", False),
    ],
)
def test_says_name_wants_the_exact_word(text: str, said: bool) -> None:
    assert says_name(text) is said


@pytest.mark.parametrize(
    ("text", "request_"),
    [
        ("Domani piove. Claudio, che ore sono?", "che ore sono?"),
        ("Domani piove, ehi Claudio, alza il volume", "alza il volume"),
        ("Claudio, apri Chrome.", "apri Chrome."),
        ("Ho detto a Claudio di aprire Chrome.", ""),
        ("Che ore sono, Claudio?", ""),
        ("Claude, che ore sono?", ""),
    ],
)
def test_request_after_name(text: str, request_: str) -> None:
    assert request_after_name(text) == request_


# --- Whisper's pass at rest -------------------------------------------------------------------


def test_the_shipped_prompt_without_the_name() -> None:
    from claudio.config import Settings

    shipped = Settings().stt.initial_prompt
    assert prompt_without_name(shipped) == (
        "Apri Chrome e la cartella Download, poi alza il volume."
    )


VOICE = np.full(16000, 0.1, dtype=np.float32)


class Prompts:
    """Whisper's model: writes `text`, and keeps the prompt of each pass."""

    def __init__(self, stt: WhisperTranscriber) -> None:
        self.seen: list[str | None] = []
        real = stt._model.transcribe

        def transcribe(audio: np.ndarray, **kwargs):
            self.seen.append(kwargs["initial_prompt"])
            return real(audio, **kwargs)

        stt._model.transcribe = transcribe


def at_rest(phrases: list[str], device: str = "cuda") -> tuple[WhisperTranscriber, Prompts]:
    stt = real_whisper(phrases, [], SttSettings().initial_prompt)
    stt.settings.initial_prompt = "Ehi Claudio, che ore sono? Apri Chrome."
    stt.device, stt.last_prompt = device, "the request before"
    return stt, Prompts(stt)


def test_hear_at_rest_uses_the_prompt_without_the_name_and_leaves_the_request_alone() -> None:
    stt, prompts = at_rest(["Domani piove."])

    assert stt.hear_at_rest(VOICE) == "Domani piove."
    assert prompts.seen == ["Apri Chrome."]
    assert stt.last_prompt == "the request before" and stt.last_segments == []


def test_hear_at_rest_never_logs_the_words(caplog) -> None:
    stt, _ = at_rest(["Sottotitoli a cura di Zafferano"])
    caplog.set_level("DEBUG")

    assert stt.hear_at_rest(VOICE) == ""
    assert caplog.records and "Zafferano" not in caplog.text


@pytest.mark.parametrize("check", [None, "heard", "failed"])
def test_a_quick_look_logs_what_it_discards_also_after_a_check(caplog, check) -> None:
    """Said over a reply, or after the wake word's check is over, even badly: not at rest."""
    stt = real_whisper([], ["Claudio.", f"Grazie per la visione, {WORD}."])
    caplog.set_level("INFO")
    if check == "heard":
        assert stt.hear_name(VOICE).text == "Claudio."
    else:
        stt._model.names.pop(0)
    if check == "failed":
        works, stt._model.transcribe = stt._model.transcribe, None
        with pytest.raises(TypeError):
            stt.hear_name(VOICE)
        stt._model.transcribe = works

    assert stt.transcribe(VOICE, quick=True) == ""
    assert WORD in caplog.text


def test_whisper_on_the_processor_does_not_listen_at_rest() -> None:
    stt, prompts = at_rest(["Che ore sono, Claudio?"], device="cpu")

    assert stt.hear_at_rest(VOICE) is None
    assert prompts.seen == []


# --- its log ----------------------------------------------------------------------------------


def test_rest_log_keeps_seven_days(tmp_path: Path) -> None:
    now, day = 1_800_000_000.0, 86400
    path = tmp_path / REST_LOG
    old, kept = ({"ts": now - days * day, "text": t} for days, t in ((8, "old"), (6, "kept")))
    path.write_text("".join(json.dumps(r) + "\n" for r in (old, kept)), encoding="utf-8")

    purge_old_logs(tmp_path, 30, now=now, rest_days=7)
    RestLog(path).add("perché no?")

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["text"] for r in rows] == ["kept", "perché no?"]
    assert set(rows[1]) == {"ts", "text"}


def test_a_rest_log_that_cannot_be_written_stops_nothing(tmp_path: Path) -> None:
    RestLog(tmp_path / "missing" / REST_LOG).add("ciao")


# --- the whole assistant ------------------------------------------------------------------------


class Whispered:
    """Whisper's pass at rest: one text after another, once `open` is set."""

    def __init__(self, texts: Sequence[str | Exception | None]) -> None:
        self.texts, self.heard = list(texts), []
        self.open = threading.Event()
        self.open.set()

    def __call__(self, audio: np.ndarray) -> str | None:
        self.heard.append(audio)
        said = self.texts[len(self.heard) - 1]
        assert self.open.wait(10)
        if isinstance(said, Exception):
            raise said
        return said


class Sounds(FakeSpeaker):
    """Beeps and replies in the order they were played."""

    def __init__(self) -> None:
        super().__init__()
        self.order: list[str] = []

    async def beep(self, kind: str = "wake") -> None:
        self.order.append(kind)
        await super().beep(kind)

    async def _before_first_sound(self) -> None:
        self.order.append("reply")


@pytest.fixture
def resting(fake_vad, vad_settings, make_frames, matcher) -> Callable[..., SimpleNamespace]:
    """The assistant at rest. `at_rest`: what Whisper writes of each phrase without a wake;
    `heard`: what it writes with today's prompt."""

    def build(at_rest, heard=("",), wake=None, window_s=1.0, rest_max_s=8.0, **options):
        rec, system = Recorder(), SystemControl()
        fallback, asked = brain()
        whisper, stt, speaker, log = Whispered(at_rest), FakeStt(list(heard)), Sounds(), []
        rest = Endpointer(
            FakeVad(), vad_settings.model_copy(update={"max_utterance_s": rest_max_s})
        )
        assistant = Assistant(
            wake or FakeWake(set()),
            Endpointer(fake_vad, vad_settings),
            stt,
            LocalResponder(matcher, ActionRunner(rec.ctx(), system), fallback=fallback),
            speaker,
            clock=AudioClock(),
            system=system,
            conversation_s=window_s,
            room=rest,
            hear_at_rest=whisper,
            room_log=log.append,
            **options,
        )
        room = Room(assistant, make_frames)
        room.rec = rec
        return SimpleNamespace(
            room=room, assistant=assistant, speaker=speaker, stt=stt, whisper=whisper, log=log,
            asked=asked, system=system, rec=rec,
        )  # fmt: skip

    return build


def pause(room: Room, ms: int = 640):
    async def part():
        for f in room.make_frames("silence", ms):
            yield f

    return part


def loud(*pieces: np.ndarray) -> int:
    """How many samples of speech there are, whatever the silence around them."""
    audio = np.concatenate(pieces)
    scale = 32768 if audio.dtype == np.int16 else 1
    return int((np.abs(audio / scale) > 0.1).sum())


def heard_at_rest(it: SimpleNamespace, n: int = 1):
    """Silence until Whisper's pass at rest number `n` is over."""

    async def part():
        async for f in it.room.quiet(
            lambda: len(it.whisper.heard) >= n and not it.assistant._checks
        ):
            yield f

    return part


async def test_the_name_at_the_end_is_answered(resting) -> None:
    it = resting(["Che ore sono, Claudio?"])

    await it.room.run(pause(it.room), it.room.say(), it.room.rows(1))

    (row,) = it.assistant.history
    assert (row["outcome"], row["command"], row["wake_word"]) == ("ok", "tell_time", ANYWHERE)
    assert it.speaker.order == ["reply"]  # no beep, before nor after
    assert it.log == [] and it.asked == []
    assert row["vad_wait_ms"] == pytest.approx(400, abs=80)  # latency from the end of the voice


async def test_a_command_is_not_transcribed_twice(resting) -> None:
    it = resting(["Alza il volume, Claudio."])

    await it.room.run(pause(it.room), it.room.say(), it.room.rows(1))

    assert it.assistant.history[0]["command"] == "volume_up"
    assert it.stt.heard == [] and len(it.whisper.heard) == 1


async def test_the_name_after_another_sentence_is_answered(resting) -> None:
    it = resting(["Domani piove. Claudio, che ore sono?"])

    await it.room.run(pause(it.room), it.room.say(), it.room.rows(1))

    assert it.assistant.history[0]["command"] == "tell_time"
    assert it.assistant.history[0]["text"] == "che ore sono?" and it.asked == []


async def test_a_request_for_claude_is_heard_again_with_todays_prompt(resting) -> None:
    it = resting(
        ["Consigliami un film di Totti, Claudio."], ["Consigliami un film di Totò, Claudio."]
    )

    await it.room.run(pause(it.room), it.room.say(), it.room.rows(1))

    assert it.asked == ["Consigliami un film di Totò, Claudio."]
    np.testing.assert_array_equal(it.stt.heard[0], it.whisper.heard[0])  # the same phrase


async def test_the_second_hearing_may_find_the_command(resting) -> None:
    it = resting(["Domani piove. Claudio, che re?"], ["Domani piove. Claudio, che ore sono?"])

    await it.room.run(pause(it.room), it.room.say(), it.room.rows(1))

    assert it.assistant.history[0]["command"] == "tell_time" and it.asked == []


async def test_the_name_alone_beeps_and_listens(resting) -> None:
    """The request begins while Whisper still works on the name: it is heard whole."""
    it = resting(["Claudio."], ["Alza il volume."])
    it.whisper.open.clear()

    async def request():
        for i, f in enumerate(it.room.make_frames("speech", 640)):
            if i == 4:
                it.whisper.open.set()
            yield f

    await it.room.run(pause(it.room), it.room.say(), pause(it.room), request, it.room.rows(1))

    assert it.assistant.history[0]["command"] == "volume_up"
    assert it.speaker.order[0] == "wake"
    assert loud(it.stt.heard[0]) == loud(*it.room.make_frames("speech", 640))


async def test_a_phrase_without_the_name_goes_only_to_its_log(
    disk,  # noqa: F811
    fake_vad,
    vad_settings,
    make_frames,
    matcher,
) -> None:
    said = f"Una ricetta col {SAID_ON}."
    assistant = on_disk(
        disk,
        fake_vad,
        vad_settings,
        matcher,
        [said, "Claudio, che ore sono?"],
        wake=FakeWake(set()),
        room=Endpointer(FakeVad(), vad_settings),
        room_log=RestLog(disk / REST_LOG).add,
    )
    assistant.transcriber.device = "cuda"
    assistant.hear_at_rest = assistant.transcriber.hear_at_rest
    room = Room(assistant, make_frames)

    await room.run(pause(room), room.say(), pause(room, 1200), room.say(), room.rows(1))

    assert holding(SAID_ON, disk) == {REST_LOG}
    assert len(wavs(disk)) == 1 and outcomes(assistant) == ["ok"]  # the request's alone


@pytest.mark.parametrize(
    ("checked", "prompt"),
    [
        pytest.param([f"Una ricetta col {WORD}."], "", id="other words"),
        pytest.param([f"Grazie per la visione, {WORD}."], "", id="a hallucination"),
        pytest.param([seg(f"{WORD} {WORD}", ratio=3.0)], "", id="a repetition"),
        pytest.param([seg(WORD, 0.99, -2.0)], "", id="sounds like silence"),
        pytest.param(
            [f"Assaggia lo {WORD}.", f"Lo {WORD}."],
            f"Apri Chrome, poi assaggia lo {WORD}.",
            id="a piece of the prompt",
        ),
    ],
)
async def test_a_missed_wake_leaves_its_words_only_in_the_rest_log(
    disk,  # noqa: F811
    fake_vad,
    vad_settings,
    make_frames,
    matcher,
    checked,
    prompt,
) -> None:
    """The wake word's check at rest hears no name: the logs (DEBUG too), the metrics and the
    notes say which model, its score and why, never the words."""
    said = f"Una ricetta col {WORD}."
    assistant = on_disk(
        disk,
        fake_vad,
        vad_settings,
        matcher,
        [said],
        checked,
        prompt,
        wake=FakeWake(set(), miss_on={12}),
        room=Endpointer(FakeVad(), vad_settings),
        room_log=RestLog(disk / REST_LOG).add,
    )
    stt = assistant.transcriber
    stt.device, assistant.hear_at_rest = "cuda", stt.hear_at_rest
    room = Room(assistant, make_frames)

    await room.run(pause(room), room.say(), pause(room, 1200))

    written = {p.name for p in disk.rglob("*") if p.is_file() and WORD in p.read_text("latin-1")}
    assert written == {REST_LOG}
    (row,) = rows(disk)
    assert (row["wake_word"], row["wake_score"]) == ("hey_claudio", 0.3)
    assert (row["outcome"], row["rejected"]) == ("near_miss", "no_name")
    console = (disk / "console.log").read_text(encoding="utf-8")
    assert "hey_claudio 0.30 sotto soglia" in console and "niente da fare" in console


async def test_the_last_unnamed_phrase_stays_in_memory_alone(resting) -> None:
    it = resting(["Domani piove.", "Porto l'ombrello."])
    kept: list = []

    async def remember():
        kept.append(it.assistant._unnamed)
        for f in it.room.make_frames("silence", 80):
            yield f

    await it.room.run(
        pause(it.room), it.room.say(), heard_at_rest(it), remember,
        it.room.say(), heard_at_rest(it, 2), remember,
    )  # fmt: skip

    assert [text for _, text, _ in kept] == it.log == ["Domani piove.", "Porto l'ombrello."]
    np.testing.assert_array_equal(kept[1][2], it.whisper.heard[1])
    assert outcomes(it.assistant) == [] and it.speaker.order == []
    it.system.apply(OFF)
    assert it.assistant._unnamed is None


async def test_off_hears_no_phrase_at_rest(resting) -> None:
    it = resting([])
    it.system.apply(OFF)

    await it.room.run(pause(it.room), it.room.say(), pause(it.room, 1200))

    assert it.whisper.heard == [] and it.log == []


async def test_switched_off_during_the_check_leaves_nothing(resting) -> None:
    it = resting(["Claudio, che ore sono?", "Domani piove."])
    it.whisper.open.clear()

    async def off():
        async for f in it.room.quiet(lambda: len(it.whisper.heard) == 1):
            yield f
        it.system.apply(OFF)
        it.whisper.open.set()

    await it.room.run(pause(it.room), it.room.say(), off, pause(it.room, 1200))

    assert it.log == [] and it.assistant._unnamed is None and outcomes(it.assistant) == []
    assert it.speaker.order == []


async def test_a_far_voice_is_not_transcribed(resting) -> None:
    it = resting([], noise=NoiseSettings(min_speech_dbfs=-1.0))

    await it.room.run(pause(it.room), it.room.say(), pause(it.room, 1200))

    assert it.whisper.heard == []


async def test_a_sound_too_short_for_a_name_is_not_transcribed(resting) -> None:
    it = resting([], wake_min_voice_ms=2000)

    await it.room.run(pause(it.room), it.room.say(), pause(it.room, 1200))

    assert it.whisper.heard == []


async def test_a_phrase_cut_at_its_longest_goes_on(resting) -> None:
    it = resting(["Claudio, che"], ["Claudio, che ore sono?"], rest_max_s=1.0)

    await it.room.run(pause(it.room), it.room.say(), it.room.say(), it.room.say(), it.room.rows(1))

    assert it.assistant.history[0]["command"] == "tell_time"
    assert loud(it.stt.heard[0]) == 3 * loud(*it.room.make_frames("speech", 640))  # all of it


async def test_whisper_on_the_processor_leaves_no_trace(resting) -> None:
    it = resting([None])

    await it.room.run(pause(it.room), it.room.say(), heard_at_rest(it))

    assert it.log == [] and it.assistant._unnamed is None


async def test_a_failed_pass_at_rest_does_not_stop_claudio(resting) -> None:
    it = resting([RuntimeError("CUDA"), "Che ore sono, Claudio?"])

    await it.room.run(
        pause(it.room), it.room.say(), heard_at_rest(it), it.room.say(), it.room.rows(1)
    )

    assert outcomes(it.assistant) == ["ok"]


async def test_the_model_waking_on_a_phrase_takes_it(resting) -> None:
    it = resting([], ["Claudio, che ore sono?"], wake=FakeWake({10}))  # while it is being said

    await it.room.run(pause(it.room), it.room.say(), it.room.rows(1))

    assert it.whisper.heard == [] and outcomes(it.assistant) == ["ok"]
    assert it.speaker.order == ["wake", "reply"]  # the beep at once, as ever


async def test_a_phrase_the_model_woke_on_is_answered_once(resting) -> None:
    """The model fires late, with the phrase already in Whisper's hands."""
    it = resting(["Claudio, che ore sono?"], ["Claudio, che ore sono?"], wake=FakeWake({23}))
    it.whisper.open.clear()

    async def woken():
        async for f in it.room.quiet(lambda: it.assistant.state is not State.IDLE):
            yield f
        it.whisper.open.set()

    await it.room.run(pause(it.room), it.room.say(), woken, it.room.rows(2))

    assert len(it.whisper.heard) == 1
    assert outcomes(it.assistant) == ["ok", "timeout"]  # one answer, then the session ends
    assert it.assistant.history[0]["wake_word"] == "hey_claudio"  # the model's, already begun


@pytest.mark.parametrize(
    ("said", "order"),
    [
        ("Claudio, che ore sono?", ["reply"]),
        ("Claudio.", ["wake"]),  # the name alone: he listens
    ],
)
async def test_a_name_cut_by_the_wake_check_is_heard_in_the_whole_phrase(
    resting, said: str, order: list[str]
) -> None:
    """22/12 15:43:29 and 15:44:25: the model fired early in the word, the check heard 0.2 s more
    of it and Whisper wrote "Grazie.": both calls were lost. The phrase goes on being heard."""
    checked: list[np.ndarray] = []

    def check(audio: np.ndarray) -> SecondHearing:
        checked.append(audio)
        return SecondHearing("Grazie.", lambda texts: [NO_FIT] * len(texts))

    it = resting([said], wake=FakeWake({10}), window_s=0.0, second_chance=check, confirm_below=0.95)

    await it.room.run(
        pause(it.room), it.room.say(), it.room.quiet(lambda: it.speaker.order == order)
    )

    whole = loud(*it.room.make_frames("speech", 640))
    assert 0 < loud(checked[0]) < whole == loud(it.whisper.heard[0])
    assert len(checked) == len(it.whisper.heard) == 1


async def test_claudios_own_voice_is_not_a_phrase_at_rest(resting) -> None:
    it = resting([])

    async def while_it_plays():
        it.assistant.own_sound.started()
        async for f in it.room.say():
            yield f
        it.assistant.own_sound.ended(0.0)

    await it.room.run(pause(it.room), while_it_plays, pause(it.room, 1200))

    assert it.whisper.heard == []


async def test_a_phrase_at_rest_holds_the_microphone(resting) -> None:
    it = resting(["Domani piove."])
    free, seen = free_to_switch(it.assistant), []

    async def ask():
        seen.append(free())
        for f in it.room.make_frames("silence", 80):
            yield f

    await it.room.run(pause(it.room), ask, it.room.say(), ask, heard_at_rest(it), ask)

    assert seen == [True, False, True]


@pytest.mark.parametrize(
    ("then", "closed"),
    [
        ("Claudio, confermo.", 1),
        ("Ho detto a Claudio sì, confermo.", 0),
        ("Sì, ho parlato con Claudio.", 0),
        ("Claudio mi ha chiesto conferma e gli ho detto sì.", 0),
    ],
)
async def test_a_yes_inside_a_longer_phrase_never_confirms(resting, then: str, closed: int) -> None:
    it = resting(["Claudio, chiudi la finestra.", then], [then])

    await it.room.run(
        pause(it.room), it.room.say(), it.room.rows(2), it.room.say(), it.room.rows(3)
    )

    assert outcomes(it.assistant)[:2] == ["ok", "timeout"]  # the question, then nobody answers
    assert len(it.rec.closed) == closed


@pytest.mark.parametrize(("logprob", "closed"), [(-0.2, 1), (-2.0, 0)], ids=["sure", "unsure"])
async def test_a_lone_name_at_rest_opens_the_answer_only_if_whisper_is_sure(
    resting, logprob: float, closed: int
) -> None:
    """An action waits for "Claudio, confermo": a name made up on noise must not let the TV's
    "sì" run it."""
    it = resting(
        ["Claudio, chiudi la finestra.", "Claudio."],
        ["Claudio.", "Sì."],
        stt_segments=lambda: [Segment(0.0, logprob)],
    )

    async def answer():
        async for f in it.room.quiet(lambda: it.assistant.state is State.LISTENING):
            yield f
        async for f in it.room.say():
            yield f

    await it.room.run(
        pause(it.room), it.room.say(), it.room.rows(2), it.room.say(), heard_at_rest(it, 2),
        answer, it.room.rows(3),
    )  # fmt: skip

    assert it.stt.heard and len(it.rec.closed) == closed


# --- the real wiring ------------------------------------------------------------------------------


@pytest.mark.parametrize("anywhere", [True, False])
def test_the_startup_wires_the_rest(matcher, monkeypatch, anywhere: bool) -> None:
    import claudio.__main__ as entry
    import claudio.audio.vad as vad_module
    from claudio.config import load_settings

    monkeypatch.setattr(vad_module, "SileroVad", lambda *args, **kwargs: FakeVad())
    settings = load_settings()
    assert settings.wakeword.name_anywhere and settings.logging.rest_days == 7  # as shipped
    wakeword = settings.wakeword.model_copy(update={"name_anywhere": anywhere})
    vad, log = FakeVad(), []
    assistant = entry.build_assistant(
        settings.model_copy(update={"wakeword": wakeword}),
        wake=SimpleNamespace(confirmed=frozenset(), name_fit={}),
        vad=vad,
        wake_vad=FakeVad(),
        transcriber=(stt := SimpleNamespace(hear_at_rest=lambda audio: "", hear_name=None)),
        responder=SimpleNamespace(fallback=None, fallback_guess=None, matcher=matcher, heard=None),
        speaker=FakeSpeaker(),
        system=SystemControl(),
        room_log=log.append,
    )
    assert assistant.errors_dir.parts[-2:] == ("samples", "errori")  # out of Git: .gitignore
    if not anywhere:
        assert assistant.room is None and assistant.hear_at_rest is None
        return
    assert assistant.room.settings.max_utterance_s == 8.0  # 21/12
    assert assistant.room.settings.end_silence_ms == settings.vad.end_silence_ms
    assert assistant.room.vad is not vad  # a state of its own
    assert assistant.hear_at_rest is stt.hear_at_rest and assistant.room_log == log.append


async def test_a_phrase_whisper_is_writing_at_rest_keeps_the_turn(resting) -> None:
    """A notice or a written message came then: the request was lost without a word."""
    it = resting(["Che ore sono, Claudio?"])
    it.whisper.open.clear()
    free: list[bool] = []

    async def judged():
        async for f in it.room.quiet(lambda: bool(it.whisper.heard)):
            yield f
        free.append(it.assistant.free)
        it.whisper.open.set()

    assert it.assistant.free
    await it.room.run(pause(it.room), it.room.say(), judged, it.room.rows(1))

    assert free == [False]


def test_the_words_at_rest_go_after_their_days_with_claudio_left_on(
    tmp_path: Path, monkeypatch
) -> None:
    path, day = tmp_path / REST_LOG, 86400.0
    now = [1000 * day]
    monkeypatch.setattr("claudio.session_log.time.time", lambda: now[0])
    log = RestLog(path, days=7)
    for text, after in (("vecchia", 0), ("recente", 5), ("oggi", 3)):
        now[0] += after * day
        log.add(text)

    kept = [json.loads(line)["text"] for line in path.read_text(encoding="utf-8").splitlines()]
    assert kept == ["recente", "oggi"]

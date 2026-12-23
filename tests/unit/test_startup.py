"""Startup: the models load together, and what each one cost is logged."""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import subprocess
import sys
import threading
import time
from typing import ClassVar

import numpy as np
import pytest

from claudio import bundle, logging_setup
from claudio.__main__ import (
    answer_click,
    jack_needed_now,
    jack_on_demand,
    load_all,
    startup_notices,
)
from claudio.chat.launcher import Clickable


class FakeCalls:
    def start(self, answer) -> None:
        self.answer, self.closed = answer, 0

    def close(self) -> None:
        self.closed += 1


def sleeper(value: str, seconds: float = 0.3):
    def load() -> str:
        time.sleep(seconds)
        return value

    return load


def test_loaders_run_at_the_same_time(caplog) -> None:
    caplog.set_level(logging.INFO, logger="claudio")
    start = time.perf_counter()
    loaded = load_all({"whisper": sleeper("w"), "voce": sleeper("v"), "claude": sleeper("c")})
    assert time.perf_counter() - start < 0.8  # 3 x 0.3 s one after the other would be 0.9
    assert loaded == {"whisper": "w", "voce": "v", "claude": "c"}
    assert "whisper 0.3 s" in caplog.text and "voce 0.3 s" in caplog.text


def test_sequential_start_still_works() -> None:
    start = time.perf_counter()
    loaded = load_all({"a": sleeper("a", 0.1), "b": sleeper("b", 0.1)}, parallel=False)
    assert time.perf_counter() - start >= 0.2
    assert loaded == {"a": "a", "b": "b"}


@pytest.mark.parametrize("fails", [False, True])
def test_the_trace_says_where_each_loader_is_and_stops_with_the_load(
    tmp_path, monkeypatch, fails: bool
) -> None:
    monkeypatch.setattr(logging_setup, "TRACE_EVERY_S", 0.05)
    trace = tmp_path / "loading.txt"
    loading: list[str] = []
    looks: list[int] = []
    enough = threading.Event()
    frames = sys._current_frames

    def look():  # the trace asks for them once a look
        if len(loading) == 2:
            looks.append(1)
        if len(looks) > 3:  # three are written: this one may not be yet
            enough.set()
        return frames()

    monkeypatch.setattr(sys, "_current_frames", look)

    # They end after the looks, not after a time: on a busy PC 0.3 s were fewer than three.
    def load_whisper() -> str:
        loading.append("whisper")
        assert enough.wait(10), f"{len(looks)} looks in 10 s"
        if fails:
            raise FileNotFoundError("models/whisper")
        return "w"

    def load_voce() -> str:
        loading.append("voce")
        assert enough.wait(10), f"{len(looks)} looks in 10 s"
        return "v"

    with pytest.raises(FileNotFoundError) if fails else contextlib.nullcontext():
        logging_setup.loading_trace(trace)(load_all)({"whisper": load_whisper, "voce": load_voce})
    written = trace.read_text(encoding="utf-8")
    assert written.count("load_whisper") >= 3 and written.count("load_voce") >= 3
    time.sleep(0.15)
    assert trace.read_text(encoding="utf-8") == written


@pytest.mark.filterwarnings("error::pytest.PytestUnhandledThreadExceptionWarning")
@pytest.mark.parametrize("depth", [1, 40])  # the error comes at the end, or while it looks
def test_a_full_disk_does_not_stop_the_start(tmp_path, monkeypatch, depth: int) -> None:
    class Full(io.RawIOBase):
        def writable(self) -> bool:
            return True

        def write(self, _data) -> int:
            raise OSError(28, "No space left on device")

    file = io.TextIOWrapper(io.BufferedWriter(Full()), encoding="utf-8")
    monkeypatch.setattr(logging_setup, "open", lambda *_, **__: file, raising=False)
    monkeypatch.setattr(logging_setup, "TRACE_EVERY_S", 0.05)
    monkeypatch.setattr(logging_setup, "TRACE_DEPTH", depth)
    traced = logging_setup.loading_trace(tmp_path / "loading.txt")(load_all)
    assert traced({"voce": sleeper("v")}) == {"voce": "v"}


def test_a_trace_that_cannot_be_written_does_not_stop_the_start(tmp_path, caplog) -> None:
    traced = logging_setup.loading_trace(tmp_path / "missing" / "loading.txt")(load_all)
    loaded = traced({"voce": sleeper("v", 0)})
    assert loaded == {"voce": "v"} and "non apribile" in caplog.text


@pytest.mark.parametrize("parallel", [True, False])
def test_a_failing_loader_raises_after_the_others_end(parallel: bool) -> None:
    ended: list[str] = []

    def other() -> str:
        time.sleep(0.2)
        ended.append("other")
        return "ok"

    def broken() -> str:
        raise FileNotFoundError("models/whisper")

    with pytest.raises(FileNotFoundError):
        load_all({"broken": broken, "other": other}, parallel=parallel)
    assert ended == (["other"] if parallel else [])


def test_spend_counter_works_after_a_threaded_load(tmp_path) -> None:
    """25/10 on the user's PC: the SQLite counter opened in a loader thread broke every Claude
    request ("SQLite objects created in a thread can only be used in that same thread")."""
    from claudio.__main__ import build_responder, build_tracker
    from claudio.config import load_settings
    from tests.unit.test_actions import Recorder

    settings = load_settings()
    settings = settings.model_copy(
        update={
            "cost": settings.cost.model_copy(update={"db_file": tmp_path / "spesa.db"}),
            "memory": settings.memory.model_copy(update={"enabled": False}),  # not the user's own
        }
    )
    tracker = build_tracker(settings)  # on this thread, as run_assistant does
    loaded = load_all(
        {"claude": lambda: build_responder(settings, Recorder().ctx(), tracker=tracker)}
    )
    assert loaded["claude"] is not None
    tracker.check()  # raised sqlite3.ProgrammingError when opened in the loader thread


async def test_the_scipy_loaders_preload_before_their_work(tmp_path, monkeypatch) -> None:
    """17/11, 18/11 and 19/11: the wake word and voice threads imported scipy at the same time
    and the start fell on a half-made scipy module. Whisper and Claude do not wait for it."""
    from claudio import __main__ as entry
    from claudio.audio import vad
    from claudio.stt import transcriber
    from claudio.wakeword import detector

    calls: list[str] = []
    tasks: dict = {}

    class Stop(Exception):
        pass

    def fake_load_all(given, parallel=True):
        tasks.update(given)
        raise Stop  # run_assistant goes no further: the loaders run below, with fakes

    def fake(name: str):
        return lambda *args, **kwargs: calls.append(name)

    monkeypatch.setattr(entry, "load_all", fake_load_all)
    monkeypatch.setattr(entry, "preload", fake("preload"))
    monkeypatch.setattr(entry, "build_tracker", lambda settings: None)
    monkeypatch.setattr(entry, "build_speaker", fake("voce"))
    monkeypatch.setattr(entry, "build_responder", fake("claude"))
    monkeypatch.setattr(transcriber, "WhisperTranscriber", fake("whisper"))
    monkeypatch.setattr(vad, "SileroVad", fake("vad"))
    monkeypatch.setattr(detector, "OpenWakeWordDetector", fake("wake word"))
    base = _with_engine("kokoro")  # no Qwen3-TTS worker started
    settings = base.model_copy(update={"startup": base.startup.model_copy(update={"tray": False})})
    with pytest.raises(Stop):
        await entry.run_assistant(settings, tmp_path)
    order: dict[str, list[str]] = {}
    for name, load in tasks.items():
        calls.clear()
        load()
        order[name] = list(calls)
    assert order == {
        "whisper": ["whisper"],
        "wake word": ["preload", "vad", "wake word"],
        "voce": ["preload", "voce"],
        "claude": ["claude"],
    }


async def test_the_screen_comes_alive_before_the_models_and_goes_with_claudio(
    tmp_path, monkeypatch
) -> None:
    from types import SimpleNamespace

    from claudio import __main__ as entry

    events: list[str] = []

    class Stop(Exception):
        pass

    def fake_load_all(given, parallel=True):
        events.append("models")
        raise Stop

    def fake_start(settings):
        events.append("screen")
        return SimpleNamespace(close=lambda: events.append("closed"), photo=None)

    monkeypatch.setattr(entry, "load_all", fake_load_all)
    monkeypatch.setattr(entry, "build_tracker", lambda settings: None)
    monkeypatch.setattr(entry, "start_presence", fake_start)
    monkeypatch.setattr(bundle, "use", lambda folder: events.append(folder.name))
    base = _with_engine("kokoro")
    settings = base.model_copy(update={"startup": base.startup.model_copy(update={"tray": False})})
    with pytest.raises(Stop):
        await entry.run_assistant(settings, tmp_path)
    assert events == ["screen", "bundle", "models", "closed"]  # the library, before it is needed


@pytest.mark.parametrize("with_window", [False, True])
async def test_the_screen_is_wired_to_everything_that_needs_it(
    tmp_path, monkeypatch, with_window: bool
) -> None:
    """Each wire is one argument that nothing else would miss: voice commands and pictures,
    the tray's menu, the states. Where a chat window can open, the wide bar takes its place."""
    from types import SimpleNamespace

    from claudio import __main__ as entry
    from claudio import tray
    from claudio.audio import devices, vad

    class Stop(Exception):
        pass

    ended: list[str] = []
    presence = SimpleNamespace(close=lambda: ended.append("screen"), photo=object())
    wide = SimpleNamespace(
        stop=lambda: ended.append("panel"),
        open=lambda: ended.append("opened"),
        click=lambda only_open: ended.append("opened"),
        photo=object(),
        waiting=None,
    )
    window = object() if with_window else None
    got: dict[str, object] = {}
    calls = FakeCalls()
    speaker = SimpleNamespace(
        synth=object(), player=SimpleNamespace(start_when_there=lambda: None, close=lambda: None)
    )

    responder = SimpleNamespace(yes_with_name="confermo")

    def fake_load_all(given, parallel=True):
        given["claude"]()
        whisper = SimpleNamespace(model_name="tiny", device="cpu", vocabulary=None)
        return {"whisper": whisper, "wake word": (None, None), "voce": speaker, "claude": responder}

    def fake_follow(*args):
        got["follow"] = args
        raise Stop

    monkeypatch.setattr(entry, "start_presence", lambda settings: presence)
    monkeypatch.setattr(entry, "load_all", fake_load_all)
    monkeypatch.setattr(entry, "build_tracker", lambda settings: None)
    monkeypatch.setattr(entry, "build_vocabulary", lambda settings: SimpleNamespace(text=""))
    monkeypatch.setattr(
        entry, "build_responder", lambda *a, **kw: got.update(responder=kw, chat=a[3])
    )
    monkeypatch.setattr(entry, "wide_bar", lambda *args: got.update(wide=args) or wide)
    monkeypatch.setattr(tray, "start_tray", lambda *args: got.update(tray=args))
    monkeypatch.setattr(entry, "build_echo", lambda *args: (None, None))
    monkeypatch.setattr(
        entry, "build_capture", lambda *args: SimpleNamespace(set_gain_db=lambda db: None)
    )
    monkeypatch.setattr(entry, "build_assistant", lambda *a, **kw: "assistant")
    monkeypatch.setattr(devices, "resolve_device", lambda spec, kind: 0)
    monkeypatch.setattr(vad, "SileroVad", lambda *args: None)
    monkeypatch.setattr(entry, "follow", fake_follow)
    settings = _with_engine("kokoro").model_copy(
        update={"data_dir": tmp_path / "data", "logs_dir": tmp_path / "logs"}
    )
    with pytest.raises(Stop):
        await entry.run_assistant(settings, tmp_path, window, calls=calls)  # type: ignore[arg-type]
    chat = wide if with_window else None
    assert got["responder"]["presence"] is presence  # type: ignore[index]
    assert got["responder"]["photo"] is (chat or presence).photo  # type: ignore[index]
    assert got["chat"] is chat
    assert got["tray"][-2:] == (chat, presence)  # type: ignore[index]
    assert got["follow"][:2] == (presence, "assistant")  # type: ignore[index]
    assert got["follow"][3:5] == (speaker, chat)  # type: ignore[index]
    assert got["follow"][5]() == "confermo"  # type: ignore[index]
    if with_window:
        assert got["wide"] == (presence, window, settings.presence, tmp_path / "data")
        assert wide.waiting is not None  # an action that waits for a yes keeps it open
    assert ended == (["panel", "screen"] if with_window else ["screen"])
    calls.answer()  # from its own thread: it opens on the event loop, when that is free
    await asyncio.sleep(0)
    assert ended[2:] == (["opened"] if with_window else [])
    system = got["tray"][1]  # type: ignore[index]
    system.apply("off")
    assert not calls.closed
    system.apply("shutdown")  # from here on a click starts a new one
    assert calls.closed


def test_preload_lets_one_thread_import_at_a_time(monkeypatch) -> None:
    from claudio import __main__ as entry

    events: list[str] = []
    together = threading.Barrier(2, timeout=5)

    def slow_import(name: str) -> None:
        events.append("in")
        time.sleep(0.05)
        events.append("out")

    def loader() -> None:
        together.wait()  # both loaders reach preload at the same moment
        entry.preload()

    monkeypatch.setattr(entry, "import_module", slow_import)
    threads = [threading.Thread(target=loader) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert events == ["in", "out"] * 2 * len(entry.PRELOAD)


# A fresh process: this one may have imported scipy already.
NEW_SCIPY_AFTER_PRELOAD = """
import sys
from claudio.__main__ import preload

def scipy_modules():
    return {m for m in sys.modules if m.split(".")[0] == "scipy"}

preload()
before = scipy_modules()
import openwakeword.model
print(sorted(scipy_modules() - before))
"""


def test_preload_brings_every_scipy_module_the_wake_word_imports() -> None:
    """Ruling 16: the lock holds only because scipy.signal brings every scipy module that
    openwakeword and sklearn import. An update of scipy or sklearn in uv.lock could reopen the
    race; this catches it."""
    done = subprocess.run(
        [sys.executable, "-c", NEW_SCIPY_AFTER_PRELOAD],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


async def test_run_text_acts_for_real(tmp_path, monkeypatch) -> None:
    """`run_text` is a place where Claudio really acts: it builds the real context."""
    from claudio import __main__ as entry
    from claudio.config import load_settings
    from claudio.router import actions

    class FakeSpeaker:
        def __init__(self) -> None:
            self.player = type("P", (), {"close": lambda self: None})()

        async def speak(self, replies, on_first_audio=None) -> None:
            async for _ in replies:
                pass

    ran: list[list[str]] = []
    monkeypatch.setattr(actions, "_run", ran.append)
    monkeypatch.setattr(entry, "build_speaker", lambda settings: FakeSpeaker())
    settings = load_settings()
    settings = settings.model_copy(
        update={
            "data_dir": tmp_path,
            "logs_dir": tmp_path,
            "claude": settings.claude.model_copy(update={"enabled": False}),
            "memory": settings.memory.model_copy(update={"enabled": False}),
            "cost": settings.cost.model_copy(update={"db_file": tmp_path / "spend.db"}),
        }
    )
    await entry.run_text(settings, "apri il blocco note")
    assert ran


def _with_engine(engine: str):
    from claudio.config import Settings

    base = Settings()
    return base.model_copy(update={"tts": base.tts.model_copy(update={"engine": engine})})


def test_startup_notice_when_the_online_voice_did_not_start() -> None:
    notices = startup_notices(
        _with_engine("elevenlabs"), jack_running=True, stt_device="cuda", online_ok=False
    )
    assert notices == ["La voce online non è partita: uso quella locale.", "Il motivo è nel log."]


def test_jack_notice_also_with_the_elevenlabs_engine() -> None:
    notices = startup_notices(
        _with_engine("elevenlabs"), jack_running=False, stt_device="cuda", online_ok=True
    )
    assert "La voce locale non è partita: uso quella di riserva." in notices


@pytest.mark.parametrize("engine", ["jack", "kokoro", "piper"])
def test_no_online_notice_for_the_other_engines(engine: str) -> None:
    notices = startup_notices(
        _with_engine(engine), jack_running=True, stt_device="cuda", online_ok=False
    )
    assert notices == []


def test_no_notice_when_the_online_voice_and_jack_started() -> None:
    notices = startup_notices(
        _with_engine("elevenlabs"), jack_running=True, stt_device="cuda", online_ok=True
    )
    assert notices == []


def test_online_voice_ok() -> None:
    import httpx2

    from claudio.__main__ import online_voice_ok
    from claudio.tts.elevenlabs import ElevenLabsSynth

    def synth_answering(status: int) -> ElevenLabsSynth:
        transport = httpx2.MockTransport(lambda request: httpx2.Response(status))
        return ElevenLabsSynth("KEY", "VOICE", "m", object(), transport=transport)

    ok, refused = synth_answering(200), synth_answering(401)
    ok.probe()
    refused.probe()
    assert online_voice_ok(ok) is True
    assert online_voice_ok(refused) is False
    assert online_voice_ok(object()) is False


def test_startup_notices_say_the_credits() -> None:
    credit = "Attenzione, la voce online ha usato l'80 per cento dei crediti del mese."
    alone = startup_notices(
        _with_engine("elevenlabs"), True, "cuda", online_ok=True, credit_notice=credit
    )
    assert alone == [credit]  # not a failure: no "Il motivo è nel log."
    failing = startup_notices(
        _with_engine("elevenlabs"), False, "cuda", online_ok=True, credit_notice=credit
    )
    assert failing.index(credit) < failing.index("Il motivo è nel log.")


def _on_demand(engine: str, on: bool):
    base = _with_engine(engine)
    return base.model_copy(update={"tts": base.tts.model_copy(update={"jack_on_demand": on})})


def online(problem: str | None, exhausted: bool | Exception):
    """A real ElevenLabsSynth (so isinstance and online_voice_ok are the real ones) without
    its transport: only the probe's verdict and the credits' answer are set."""
    from claudio.tts.elevenlabs import ElevenLabsSynth

    class FakeCredits:
        def exhausted(self) -> bool:
            if isinstance(exhausted, Exception):
                raise exhausted
            return exhausted

    synth = object.__new__(ElevenLabsSynth)
    synth.problem = problem
    synth.credits = FakeCredits()  # type: ignore[assignment]
    return synth


def test_jack_on_demand_only_with_the_online_voice_and_the_setting() -> None:
    assert jack_on_demand(_on_demand("elevenlabs", True))
    assert not jack_on_demand(_on_demand("elevenlabs", False))  # off: Qwen3-TTS at start
    assert not jack_on_demand(_on_demand("jack", True))


def test_jack_is_needed_now_unless_the_online_voice_answered_with_credits_left() -> None:
    assert not jack_needed_now(online(problem=None, exhausted=False))
    assert jack_needed_now(online(problem="HTTP 401", exhausted=False))
    assert jack_needed_now(online(problem=None, exhausted=True))
    assert jack_needed_now(object())  # no key: Qwen3-TTS is the voice on top


def test_unreadable_credits_do_not_stop_the_start(caplog) -> None:
    assert not jack_needed_now(online(problem=None, exhausted=RuntimeError("db")))
    assert "Crediti" in caplog.text


def test_credits_missing_count_as_not_finished() -> None:
    synth = online(problem=None, exhausted=False)
    synth.credits = None
    assert not jack_needed_now(synth)


def _with_min_vram(tmp_path, need: int):
    from claudio.config import Settings

    base = Settings(models_dir=tmp_path, data_dir=tmp_path / "data")
    return base.model_copy(
        update={"tts": base.tts.model_copy(update={"jack_min_free_vram_mb": need})}
    )


def test_make_jack_sets_the_card_check_whatever_the_start_mode(monkeypatch, tmp_path) -> None:
    import claudio.__main__ as entry

    asked: list[int] = []
    monkeypatch.setattr(entry, "has_room", lambda need: asked.append(need) or True)
    jack = entry.make_jack(_with_min_vram(tmp_path, 6000))
    assert jack.can_start is not None and jack.can_start() is True
    assert asked == [6000]
    assert entry.make_jack(_with_min_vram(tmp_path, 0)).can_start is None


@pytest.mark.parametrize(("free_mb", "busy", "wait"), [(1000, True, 0.0), (9000, False, None)])
def test_start_jack_returns_whether_the_card_was_busy(
    monkeypatch, tmp_path, free_mb: int, busy: bool, wait: float | None
) -> None:
    import claudio.__main__ as entry
    from claudio.gpu import GpuMemory

    monkeypatch.setattr(entry, "read_gpu", lambda: GpuMemory(free_mb=free_mb, total_mb=12000))
    calls: list[float | None] = []

    class FakeJack:
        can_start = None

        def start_in_background(self, on_error, wait_s) -> None:
            calls.append(wait_s)

    jack = FakeJack()
    result = entry.start_jack(jack, _with_min_vram(tmp_path, 6000), [])  # type: ignore[arg-type]
    assert result is busy and calls == [wait]
    assert jack.can_start is None  # make_jack sets it, start_jack does not


def test_text_mode_on_demand_returns_jack_without_starting_it(monkeypatch) -> None:
    import claudio.__main__ as entry

    started: list[bool] = []

    class FakeJack:
        fallback = None

        def start(self) -> None:
            started.append(True)

    monkeypatch.setattr(entry, "make_jack", lambda settings, session=None: FakeJack())
    monkeypatch.setattr(entry, "build_base_synth", lambda settings: ("base", "Kokoro"))
    synth, name = entry._jack_over_base(_on_demand("elevenlabs", True), None)
    assert isinstance(synth, FakeJack) and synth.fallback == "base"
    assert not started and "Qwen3-TTS" in name


# -- reviewer's extra tests (G12 final review) -------------------------------------------------


@pytest.mark.parametrize(("problem", "started"), [(None, []), ("HTTP 401", [None])])
async def test_run_assistant_loads_jack_at_start_only_when_the_online_voice_failed(
    monkeypatch, tmp_path, problem, started
) -> None:
    from types import SimpleNamespace

    from claudio import __main__ as entry

    class Stop(Exception):
        pass

    calls: list[float | None] = []

    class FakeJack:
        fallback = None

        def start_in_background(self, on_done, wait_s=None) -> None:
            calls.append(wait_s)

        def wait_started(self, timeout=None) -> bool:
            return True

    def stop() -> None:
        raise Stop  # run_assistant goes no further than the player

    def fake_load_all(given, parallel=True):
        assert calls == []  # on demand: nothing started before the loaders
        speaker = SimpleNamespace(
            synth=online(problem, False), player=SimpleNamespace(start_when_there=stop)
        )
        whisper = SimpleNamespace(vocabulary=None)
        return {"whisper": whisper, "wake word": (None, None), "voce": speaker, "claude": None}

    monkeypatch.setattr(entry, "make_jack", lambda settings, session=None: FakeJack())
    monkeypatch.setattr(entry, "load_all", fake_load_all)
    monkeypatch.setattr(entry, "build_tracker", lambda settings: None)
    monkeypatch.setattr(entry, "build_vocabulary", lambda settings: SimpleNamespace(text=""))
    monkeypatch.setattr(entry, "read_gpu", lambda: None)
    base = _on_demand("elevenlabs", True)
    settings = base.model_copy(update={"startup": base.startup.model_copy(update={"tray": False})})
    with pytest.raises(Stop):
        await entry.run_assistant(settings, tmp_path)
    assert calls == started


class FakeLoopback:
    created: ClassVar[list[FakeLoopback]] = []

    def __init__(self, endpoint, **kwargs) -> None:
        self.endpoint = endpoint
        self.started = False
        self.closed = False
        self.opens = 1
        self.jumps = 0
        self.pauses = 0
        self.taken: list[int] = []
        FakeLoopback.created.append(self)

    def start(self) -> None:
        self.started = True

    def take(self, samples: int):
        self.taken.append(samples)
        return np.zeros(samples, dtype=np.int16)

    def close(self) -> None:
        self.closed = True


def test_no_canceller_when_echo_is_off(monkeypatch) -> None:
    from claudio import __main__ as entry
    from claudio.audio import loopback
    from claudio.config import load_settings

    FakeLoopback.created.clear()
    monkeypatch.setattr(loopback, "LoopbackReference", FakeLoopback)
    settings = load_settings()
    settings.echo.cancel = False
    assert entry.build_echo(settings, lambda: "Speakers") == (None, None)
    assert FakeLoopback.created == []


def test_canceller_follows_the_speaker_output(monkeypatch) -> None:
    from claudio import __main__ as entry
    from claudio.audio import loopback
    from claudio.config import load_settings

    FakeLoopback.created.clear()
    monkeypatch.setattr(loopback, "LoopbackReference", FakeLoopback)
    settings = load_settings()
    settings.echo.cancel = True
    outputs = ["Speakers (Realtek) (Windows WASAPI)", ""]
    loop, canceller = entry.build_echo(settings, lambda: outputs.pop(0))
    assert loop is FakeLoopback.created[0] and loop.started and canceller is not None  # type: ignore[union-attr]
    assert loop.endpoint() == "Speakers (Realtek)"  # type: ignore[union-attr]
    assert loop.endpoint() is None  # the player has opened nothing yet


@pytest.mark.parametrize(
    ("output", "heard"),
    [
        ("Altoparlanti (2- Wireless Stereo Headset) (Windows WASAPI)", False),
        ("Odyssey G80SD (NVIDIA High Definition Audio) (Windows WASAPI)", True),
        ("", True),  # nothing opened yet
    ],
)
def test_aec3_hears_the_pc_only_on_outputs_with_echo(monkeypatch, output: str, heard: bool) -> None:
    from claudio import __main__ as entry
    from claudio.audio import echo_cancel, loopback
    from claudio.config import load_settings

    class Loud(FakeLoopback):
        def take(self, samples: int):
            return np.full(samples, 1000, dtype=np.int16)

    given: list[bool] = []

    class Apm:
        def process_reverse_stream(self, frame) -> None:
            given.append(any(frame.data))

        def set_stream_delay_ms(self, ms: int) -> None:
            pass

        def process_stream(self, frame) -> None:
            pass

    monkeypatch.setattr(loopback, "LoopbackReference", Loud)
    monkeypatch.setattr(echo_cancel, "_default_apm", Apm)
    settings = load_settings()
    settings.echo.cancel = True
    settings.echo.no_echo_outputs = ["headset"]  # any case, as raw_microphones
    _, canceller = entry.build_echo(settings, lambda: output)
    assert canceller is not None
    canceller.process(np.zeros(settings.audio.block_size, dtype=np.int16))
    assert set(given) == {heard}


def test_a_non_wasapi_output_follows_the_windows_default(monkeypatch) -> None:
    """The player fell back on PortAudio's default (MME): its name is no WASAPI endpoint's."""
    from claudio import __main__ as entry
    from claudio.audio import loopback
    from claudio.config import load_settings

    FakeLoopback.created.clear()
    monkeypatch.setattr(loopback, "LoopbackReference", FakeLoopback)
    settings = load_settings()
    settings.echo.cancel = True
    outputs = iter(["Mappatore suoni Microsoft - Output (MME)", "", "Speakers (Windows WASAPI)"])
    entry.build_echo(settings, lambda: next(outputs))
    endpoint = FakeLoopback.created[0].endpoint
    assert endpoint() == ""  # Windows' default output
    assert endpoint() is None  # still nothing opened
    assert endpoint() == "Speakers"


def test_the_canceller_reads_the_loopback_with_take_and_prepares_aec3(monkeypatch) -> None:
    from claudio import __main__ as entry
    from claudio.audio import echo_cancel, loopback
    from claudio.config import load_settings

    FakeLoopback.created.clear()
    monkeypatch.setattr(loopback, "LoopbackReference", FakeLoopback)
    built: list[int] = []
    monkeypatch.setattr(echo_cancel, "_default_apm", lambda: built.append(1) or _real_apm())
    settings = load_settings()
    settings.echo.cancel = True
    loop, canceller = entry.build_echo(settings, lambda: "")
    assert canceller is not None and loop is not None
    assert len(built) == 1  # built in build_echo, on the main thread
    block = np.zeros(settings.audio.block_size, dtype=np.int16)
    canceller.process(block)
    assert loop.taken == [settings.audio.block_size] and len(built) == 1  # type: ignore[attr-defined]
    loop.opens = 2  # type: ignore[attr-defined]  # the loopback opened again on another output
    canceller.process(block)
    assert len(built) == 2


def _real_apm():
    from livekit import rtc

    return rtc.AudioProcessingModule(echo_cancellation=True)


def test_echo_stats_line_counts_the_reference_jumps(caplog) -> None:
    import logging

    from claudio import __main__ as entry

    class Canceller:
        def stats(self):
            from claudio.audio.echo_cancel import CpuStats

            return CpuStats(0.3, 0.9)

    loop = FakeLoopback(lambda: "")
    loop.jumps, loop.pauses = 4, 2
    with caplog.at_level(logging.INFO, logger="claudio"):
        entry.log_echo_stats(Canceller(), loop)  # type: ignore[arg-type]
    assert "ogni 80 ms, salti del riferimento 4, pause del loopback 2" in caplog.text


def test_tape_only_with_the_option(tmp_path) -> None:
    from claudio import __main__ as entry
    from claudio.config import load_settings

    settings = load_settings()
    assert entry.build_tape(settings, False, None) is None
    assert "nastro" not in " ".join(entry.startup_notices(settings, True, "cuda")).lower()
    notices = entry.startup_notices(settings, True, "cuda", tape_on=True)
    assert notices == [
        "Il nastro è acceso: registro il microfono e l'audio del PC per un'ora al massimo."
    ]


def test_tape_option_opens_the_loopback_without_cancelling(monkeypatch) -> None:
    from claudio import __main__ as entry
    from claudio.audio import loopback
    from claudio.config import load_settings

    FakeLoopback.created.clear()
    monkeypatch.setattr(loopback, "LoopbackReference", FakeLoopback)
    settings = load_settings()
    settings.echo.cancel = False
    taps = []
    loop, canceller = entry.build_echo(settings, lambda: "", tape=lambda m, r: taps.append(1))  # type: ignore[arg-type]
    assert loop is FakeLoopback.created[0] and loop.started and canceller is not None  # type: ignore[union-attr]
    assert canceller.process(np.zeros(settings.audio.block_size, dtype=np.int16)) is not None
    assert taps == [1]  # the tape sees the block although nothing is cancelled


def test_the_capture_asks_for_the_microphone_of_the_output() -> None:
    from claudio import __main__ as entry
    from claudio.audio.devices import MicrophoneForOutput
    from claudio.config import load_settings

    settings = load_settings()
    microphone = entry.build_capture(settings, None).windows_default
    assert isinstance(microphone, MicrophoneForOutput)
    assert microphone.by_output == settings.audio.microphone_by_output != {}


async def test_the_tape_and_the_loopback_close_when_start_up_fails(monkeypatch, tmp_path) -> None:
    """They are born before the main try: a failure after them must still close them, the
    tape first (the loopback feeds it)."""
    from types import SimpleNamespace

    from claudio import __main__ as entry
    from claudio.audio import capture, devices

    class Stop(Exception):
        pass

    events: list[str] = []

    class FakeTape:
        def write(self, mic, reference) -> None:
            pass

        def close(self) -> None:
            events.append("tape")

    class FakeReference:
        def close(self) -> None:
            events.append("loopback")

    def boom(*args, **kwargs):
        raise Stop

    def fake_load_all(given, parallel=True):
        speaker = SimpleNamespace(
            synth=online(None, False),
            player=SimpleNamespace(
                start_when_there=lambda: None, output_name="", close=lambda: None
            ),
        )
        whisper = SimpleNamespace(vocabulary=None, model_name="tiny", device="cpu")
        return {"whisper": whisper, "wake word": (None, None), "voce": speaker, "claude": None}

    class FakeJack:
        fallback = None

        def start_in_background(self, on_done, wait_s=None) -> None:
            pass

        def wait_started(self, timeout=None) -> bool:
            return True

    monkeypatch.setattr(entry, "make_jack", lambda settings, session=None: FakeJack())
    monkeypatch.setattr(entry, "load_all", fake_load_all)
    monkeypatch.setattr(entry, "build_tracker", lambda settings: None)
    monkeypatch.setattr(entry, "build_vocabulary", lambda settings: SimpleNamespace(text=""))
    monkeypatch.setattr(entry, "read_gpu", lambda: None)
    monkeypatch.setattr(devices, "resolve_device", lambda spec, kind: 0)
    monkeypatch.setattr(entry, "build_tape", lambda *args: FakeTape())
    monkeypatch.setattr(entry, "build_echo", lambda *args: (FakeReference(), None))
    monkeypatch.setattr(capture, "AudioCapture", boom)  # the failure, after both were born
    base = _on_demand("elevenlabs", True)
    settings = base.model_copy(update={"startup": base.startup.model_copy(update={"tray": False})})
    with pytest.raises(Stop):
        await entry.run_assistant(settings, tmp_path, tape_on=True)
    assert events == ["tape", "loopback"]


def test_tape_probes_read_the_live_objects() -> None:
    import math
    from types import SimpleNamespace

    from claudio import __main__ as entry
    from claudio.app import State

    late: dict = {}
    system = SimpleNamespace(off=False)
    player = SimpleNamespace(output_name="Speakers (Windows WASAPI)")
    probes = entry.tape_probes(late, system, player)
    assert probes.speaking() is False  # the assistant does not exist yet
    late["assistant"] = SimpleNamespace(state=State.SPEAKING)
    late["capture"] = SimpleNamespace(gain=2.0, microphone="Mic (Windows WASAPI)")
    assert probes.speaking() is True
    late["assistant"].state = State.IDLE
    assert probes.speaking() is False
    assert probes.off() is False
    system.off = True
    assert probes.off() is True
    assert probes.gain_db() == pytest.approx(20 * math.log10(2.0))
    assert probes.microphone() == "Mic (Windows WASAPI)"
    assert probes.output() == "Speakers (Windows WASAPI)"


class IconWindow(Clickable):
    def __init__(self, in_sight: bool = False) -> None:
        self.in_sight = in_sight
        self.done: list[str] = []

    def open(self) -> bool:
        self.done.append("open")
        return True

    def close(self) -> bool:
        self.done.append("close")
        return True


@pytest.mark.parametrize("off", [True, False])
def test_the_second_click_on_his_icon_closes_the_conversation(off: bool) -> None:
    """22/12. Off, the click is to have him back, not to send him away."""
    from claudio.system import OFF, SystemControl

    system, window = SystemControl(), IconWindow(in_sight=True)
    if off:
        system.apply(OFF)
    answer_click(system, window)
    assert (system.off, window.done) == (False, ["open" if off else "close"])


@pytest.mark.parametrize("off", [True, False])
def test_a_click_on_his_icon_wakes_him_and_opens_the_conversation(off: bool) -> None:
    from claudio.system import OFF, SystemControl

    system, window, changes = SystemControl(), IconWindow(), []
    if off:
        system.apply(OFF)
    system.subscribe(changes.append)
    answer_click(system, window)
    assert (system.off, window.done) == (False, ["open"])
    assert changes == (["on"] if off else [])  # already on, nobody is told
    answer_click(system, None)  # without the chat

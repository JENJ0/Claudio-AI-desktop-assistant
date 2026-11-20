"""Startup: the models load together, and what each one cost is logged."""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
import time

import pytest

from claudio.__main__ import load_all, startup_notices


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
    base = _with_engine("kokoro")  # no Voice worker started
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
    assert "La voce di Voice non è partita: uso quella di riserva." in notices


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

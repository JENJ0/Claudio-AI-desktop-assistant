"""The Windows audio effects check (EffectsGuard) with a fake reader: no COM in the suite."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
import time
from collections.abc import Awaitable
from pathlib import Path

import pytest

from claudio.audio.effects import Effect, EffectsGuard, find_endpoint, spoken_name
from claudio.system import OFF, ON, PAUSE, RESUME, SystemControl
from tests.unit.test_app import FakeStt, build

NS = "{6F64ADBF-8211-11E2-8C70-2C27D7F001FA}"
AGC = "{6F64ADC0-8211-11E2-8C70-2C27D7F001FA}"
DEEP_NS = "{6F64ADD0-8211-11E2-8C70-2C27D7F001FA}"
UNKNOWN = "{11111111-2222-3333-4444-555555555555}"
HEADSET = "Microfono (2- Wireless Stereo Headset)"
WEBCAM = "Microfono (Logi C270 HD WebCam)"
TOLD_NS = (
    "Attenzione: Windows ha acceso la soppressione del rumore sul microfono Wireless Stereo "
    "Headset. Spegnila in Ottimizzazione audio."
)
STATE = "microphone_effects.json"


class FakeReader:
    """Stands in for read_capture_effects: what Windows reports for the microphone asked."""

    def __init__(self, effects: list[Effect], friendly: str = HEADSET) -> None:
        self.effects, self.friendly = effects, friendly
        self.asked: list[str] = []

    def __call__(self, name: str) -> tuple[str, list[Effect]]:
        self.asked.append(name)
        return self.friendly, list(self.effects)


def make_guard(tmp_path: Path, read, said: list[str], timeout_s: float = 2.0) -> EffectsGuard:
    async def say(text: str) -> bool:
        said.append(text)
        return True

    return EffectsGuard(say, tmp_path / STATE, read, timeout_s=timeout_s)


async def settled(guard: EffectsGuard) -> None:
    """Until every check `guard.check` started is over."""
    for _ in range(200):
        await asyncio.sleep(0.01)
        if not guard._tasks:
            return
    raise AssertionError("checks still running")


def lines(caplog: pytest.LogCaptureFixture, level: int) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == level]


# --- the effects Windows reports -----------------------------------------------------------


async def test_an_effect_on_is_told_once_then_only_logged(tmp_path, caplog) -> None:
    said: list[str] = []
    read = FakeReader([Effect(NS, True), Effect(AGC, False)])
    with caplog.at_level(logging.INFO):
        await make_guard(tmp_path, read, said).run(HEADSET)
        await make_guard(tmp_path, read, said).run(HEADSET)  # the next start: remembered
    assert said == [TOLD_NS]
    warnings = lines(caplog, logging.WARNING)
    assert len(warnings) == 2  # in the log every time
    assert all("accesi" in w and "soppressione del rumore: sì" in w for w in warnings)
    assert json.loads((tmp_path / STATE).read_text(encoding="utf-8")) == {
        HEADSET: ["soppressione del rumore"]
    }
    assert [p.name for p in tmp_path.iterdir()] == [STATE]  # written whole: no .tmp left


async def test_a_changed_set_of_effects_is_told_again(tmp_path) -> None:
    said: list[str] = []
    read = FakeReader([Effect(NS, True)])
    await make_guard(tmp_path, read, said).run(HEADSET)
    read.effects = [Effect(NS, True), Effect(AGC, True), Effect(DEEP_NS, True)]
    await make_guard(tmp_path, read, said).run(HEADSET)
    read.effects = [Effect(NS, False)]  # the user turned them off: forgotten
    await make_guard(tmp_path, read, said).run(HEADSET)
    read.effects = [Effect(NS, True)]  # Windows turned it back on
    await make_guard(tmp_path, read, said).run(HEADSET)
    assert said == [
        TOLD_NS,
        "Attenzione: Windows ha acceso la soppressione del rumore, il controllo automatico del "
        "volume e la soppressione del rumore avanzata sul microfono Wireless Stereo Headset. "
        "Spegnili in Ottimizzazione audio.",
        TOLD_NS,
    ]


@pytest.mark.parametrize("between", [[Effect(NS, False)], []], ids=["turned off", "none declared"])
async def test_the_same_effect_back_on_is_told_again(tmp_path, between) -> None:
    """Told, then off (or no effect declared at all), then Windows turns the same one back on."""
    said: list[str] = []
    read = FakeReader([Effect(NS, True)])
    await make_guard(tmp_path, read, said).run(HEADSET)
    read.effects = between
    await make_guard(tmp_path, read, said).run(HEADSET)
    read.effects = [Effect(NS, True)]
    await make_guard(tmp_path, read, said).run(HEADSET)
    assert said == [TOLD_NS, TOLD_NS]


async def test_effects_off_are_only_logged(tmp_path, caplog) -> None:
    said: list[str] = []
    with caplog.at_level(logging.INFO):
        await make_guard(tmp_path, FakeReader([Effect(NS, False)]), said).run(HEADSET)
    assert said == []
    assert not lines(caplog, logging.WARNING)
    infos = lines(caplog, logging.INFO)
    assert any("spenti" in i and "soppressione del rumore: no" in i and " ms" in i for i in infos)
    assert not (tmp_path / STATE).exists()


async def test_no_effect_declared_is_only_logged(tmp_path, caplog) -> None:
    said: list[str] = []
    with caplog.at_level(logging.INFO):
        await make_guard(tmp_path, FakeReader([]), said).run(HEADSET)
    assert said == []
    assert not lines(caplog, logging.WARNING)
    assert any("nessun effetto dichiarato" in i for i in lines(caplog, logging.INFO))


async def test_an_unknown_effect_on_is_logged_not_told(tmp_path, caplog) -> None:
    said: list[str] = []
    with caplog.at_level(logging.INFO):
        await make_guard(tmp_path, FakeReader([Effect(UNKNOWN, True)]), said).run(HEADSET)
    assert said == []
    assert any(UNKNOWN in i for i in lines(caplog, logging.INFO))


# --- a check that cannot be done: one log line, never a false warning ---------------------


@pytest.mark.parametrize(
    "error",
    [
        OSError("errore COM 0x88890004"),  # the endpoint went away (AUDCLNT_E_DEVICE_INVALIDATED)
        OSError("errore COM 0x80004002"),  # Windows before build 22000 (E_NOINTERFACE)
        LookupError("endpoint non trovato"),
        LookupError("endpoint ambiguo (2)"),
    ],
)
async def test_a_failing_read_is_one_log_line_and_no_warning(tmp_path, caplog, error) -> None:
    def read(name: str) -> tuple[str, list[Effect]]:
        raise error

    said: list[str] = []
    with caplog.at_level(logging.INFO):
        await make_guard(tmp_path, read, said).run(HEADSET)
    assert said == []
    assert lines(caplog, logging.WARNING) == [
        f"Effetti del microfono non controllati su «{HEADSET}»: {error}"
    ]
    assert not (tmp_path / STATE).exists()


async def test_a_read_that_hangs_times_out_and_its_late_answer_is_ignored(tmp_path, caplog) -> None:
    release = threading.Event()
    workers: list[threading.Thread] = []

    def read(name: str) -> tuple[str, list[Effect]]:
        workers.append(threading.current_thread())
        release.wait(5.0)  # Windows stuck in a COM call
        return HEADSET, [Effect(NS, True)]

    said: list[str] = []
    guard = make_guard(tmp_path, read, said, timeout_s=0.1)
    start = time.monotonic()
    with caplog.at_level(logging.INFO):
        await guard.run(HEADSET)
    assert time.monotonic() - start < 1.0
    assert lines(caplog, logging.WARNING) == [
        f"Effetti del microfono non controllati su «{HEADSET}»: Windows non ha risposto in 0.1 s"
    ]
    (worker,) = workers
    assert worker.daemon  # a stuck one never holds up Claudio's exit
    release.set()
    worker.join(2.0)
    await asyncio.sleep(0.05)  # the late answer reaches the loop: nobody waits for it
    assert said == []
    assert not (tmp_path / STATE).exists()


def test_a_late_answer_after_the_loop_closed_raises_nothing(tmp_path) -> None:
    release = threading.Event()
    workers: list[threading.Thread] = []

    def read(name: str) -> tuple[str, list[Effect]]:
        workers.append(threading.current_thread())
        release.wait(5.0)
        return HEADSET, [Effect(NS, True)]

    said: list[str] = []
    asyncio.run(make_guard(tmp_path, read, said, timeout_s=0.05).run(HEADSET))
    (worker,) = workers
    failures: list[BaseException] = []
    hook, threading.excepthook = threading.excepthook, lambda a: failures.append(a.exc_value)
    try:
        release.set()
        worker.join(2.0)
    finally:
        threading.excepthook = hook
    assert failures == []
    assert said == []


# --- when it runs ----------------------------------------------------------------------------


async def test_the_check_runs_in_the_background(tmp_path) -> None:
    release = threading.Event()

    def read(name: str) -> tuple[str, list[Effect]]:
        release.wait(5.0)
        return HEADSET, [Effect(NS, True)]

    said: list[str] = []
    guard = make_guard(tmp_path, read, said)
    start = time.monotonic()
    guard.check(HEADSET)  # the capture's hook: it must not wait for Windows
    assert time.monotonic() - start < 0.05
    release.set()
    for _ in range(100):
        await asyncio.sleep(0.01)
        if said:
            break
    assert said == [TOLD_NS]


async def test_every_new_microphone_is_checked(tmp_path) -> None:
    said: list[str] = []
    read = FakeReader([Effect(NS, False)])
    guard = make_guard(tmp_path, read, said)
    guard.check(HEADSET)
    guard.check(HEADSET)  # the same one reopened (a USB hiccup): already checked
    guard.check(WEBCAM)  # Claudio moved to another microphone
    for _ in range(100):
        await asyncio.sleep(0.01)
        if len(read.asked) == 2:
            break
    await asyncio.sleep(0.05)
    assert read.asked == [HEADSET, WEBCAM]


@pytest.mark.parametrize("failure", ["error", "timeout"])
async def test_a_check_that_failed_is_tried_again_when_the_microphone_reopens(
    tmp_path, failure
) -> None:
    """The dongle moved to another port: a passing 0x88890004 (or no answer) is no check."""
    release = threading.Event()
    asked: list[str] = []

    def read(name: str) -> tuple[str, list[Effect]]:
        asked.append(name)
        if len(asked) == 1:
            if failure == "error":
                raise OSError("errore COM 0x88890004")
            release.wait(5.0)  # Windows stuck in a COM call
        return HEADSET, [Effect(NS, True)]

    said: list[str] = []
    guard = make_guard(tmp_path, read, said, timeout_s=0.1)
    guard.check(HEADSET)
    await settled(guard)
    guard.check(HEADSET)  # the stream reopened on the same microphone
    await settled(guard)
    release.set()
    assert asked == [HEADSET, HEADSET]
    assert said == [TOLD_NS]


async def test_one_microphone_checked_twice_at_once_is_told_once(tmp_path) -> None:
    """A, B, A while Claudio is busy, off or paused: both checks of A wait to say the same."""
    release = asyncio.Event()
    said: list[str] = []

    async def say(text: str) -> bool:
        said.append(text)
        await release.wait()  # Assistant.announce waits for its turn
        return True

    asked: list[str] = []

    def read(name: str) -> tuple[str, list[Effect]]:
        asked.append(name)
        return name, [Effect(NS, True)]

    guard = EffectsGuard(say, tmp_path / STATE, read)
    guard.check(HEADSET)
    for _ in range(100):
        await asyncio.sleep(0.01)
        if said:
            break
    guard.check(WEBCAM)
    guard.check(HEADSET)  # back on A: its warning is still waiting
    await asyncio.sleep(0.2)
    release.set()
    await settled(guard)
    assert asked == [HEADSET, WEBCAM, HEADSET]
    assert said == [TOLD_NS, TOLD_NS.replace("Wireless Stereo Headset", "Logi C270 HD WebCam")]


async def test_nothing_is_said_while_claudio_is_off(tmp_path, fake_vad, vad_settings) -> None:
    """ "Spegniti": the warning waits for "accenditi" (Assistant.announce); closed before it,
    it was never told, so the next start tells it."""
    from claudio.__main__ import announce_after

    assistant, _, speaker, _ = build(fake_vad, vad_settings, FakeStt(), set())
    ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    ready.set_result(None)  # "Sono pronto." said
    say = announce_after(ready, assistant)
    state = tmp_path / STATE
    read = FakeReader([Effect(NS, True)])
    assistant.system.off = True
    task = asyncio.create_task(EffectsGuard(say, state, read).run(HEADSET))
    await asyncio.sleep(0.15)
    assert speaker.spoken == []
    assert not state.exists()
    task.cancel()  # "chiuditi" while off
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assistant.system.off = False
    await EffectsGuard(say, state, read).run(HEADSET)
    assert speaker.spoken == [TOLD_NS]
    assert json.loads(state.read_text(encoding="utf-8")) == {HEADSET: ["soppressione del rumore"]}


async def test_a_warning_cut_by_chiuditi_is_not_taken_as_said(
    tmp_path, fake_vad, vad_settings
) -> None:
    """ "Chiuditi" while the warning waits for its turn: once free it may start and be cut
    short by the closing, so the next start says it again."""
    from claudio.__main__ import announce_after
    from claudio.app import State

    assistant, _, speaker, _ = build(fake_vad, vad_settings, FakeStt(), set())
    ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    ready.set_result(None)
    state = tmp_path / STATE
    read = FakeReader([Effect(NS, True)])
    assistant.state = State.SPEAKING  # replying to "chiuditi"
    task = asyncio.create_task(
        EffectsGuard(announce_after(ready, assistant), state, read).run(HEADSET)
    )
    await asyncio.sleep(0.1)
    assistant.system.stopping = True
    assistant.state = State.IDLE
    await task
    assert speaker.spoken == [TOLD_NS]  # started, maybe not heard to the end
    assert not state.exists()
    assistant.system.stopping = False  # the next start
    await EffectsGuard(announce_after(ready, assistant), state, read).run(HEADSET)
    assert speaker.spoken == [TOLD_NS, TOLD_NS]
    assert json.loads(state.read_text(encoding="utf-8")) == {HEADSET: ["soppressione del rumore"]}


class Announcer:
    def __init__(self) -> None:
        self.said: list[str] = []
        self.system = SystemControl()

    async def announce(self, text: str) -> None:
        self.said.append(text)


async def test_a_notice_found_while_running_waits_for_sono_pronto() -> None:
    from claudio.__main__ import announce_after

    assistant = Announcer()
    ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    task = asyncio.create_task(announce_after(ready, assistant)("Attenzione."))
    await asyncio.sleep(0.05)
    assert assistant.said == []  # "Sono pronto." is still to come: never delayed by this
    ready.set_result(None)
    await task
    assert assistant.said == ["Attenzione."]


async def test_a_warning_is_told_even_if_sono_pronto_failed(tmp_path) -> None:
    """announce_ready raised (Voice's start, in a thread): the check still tells its warning and
    ends cleanly, with no exception left unread in its task."""
    from claudio.__main__ import announce_after

    assistant = Announcer()
    ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    ready.set_exception(RuntimeError("Voice non è partito"))
    say = announce_after(ready, assistant)
    await EffectsGuard(say, tmp_path / STATE, FakeReader([Effect(NS, True)])).run(HEADSET)
    assert assistant.said == [TOLD_NS]
    assert json.loads((tmp_path / STATE).read_text(encoding="utf-8")) == {
        HEADSET: ["soppressione del rumore"]
    }


async def test_closing_before_sono_pronto_says_nothing_and_remembers_nothing(tmp_path) -> None:
    from claudio.__main__ import announce_after

    assistant = Announcer()
    ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    say = announce_after(ready, assistant)
    guard = EffectsGuard(say, tmp_path / STATE, FakeReader([Effect(NS, True)]))
    task = asyncio.create_task(guard.run(HEADSET))
    waiting = asyncio.create_task(say("Attenzione."))
    await asyncio.sleep(0.05)
    waiting.cancel()  # a notice given up never cancels "Sono pronto."
    with contextlib.suppress(asyncio.CancelledError):
        await waiting
    assert not ready.cancelled()
    ready.cancel()  # "chiuditi" while Voice still loads: run_assistant cancels announce_ready
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert assistant.said == []
    assert not (tmp_path / STATE).exists()


@pytest.mark.parametrize("content", ["{non è json", "[1, 2]"])
async def test_an_unreadable_state_file_starts_again(tmp_path, caplog, content) -> None:
    (tmp_path / STATE).write_text(content, encoding="utf-8")
    said: list[str] = []
    with caplog.at_level(logging.INFO):
        await make_guard(tmp_path, FakeReader([Effect(NS, True)]), said).run(HEADSET)
    assert said == [TOLD_NS]
    assert any("illeggibile" in w for w in lines(caplog, logging.WARNING))


# --- the notice of a switch Claudio made on his own (capture.on_switch) -----------------------

NAMES = {"C270": "alla webcam", "Wireless Stereo Headset": "alle cuffie"}  # config.py's default


def ready_now() -> asyncio.Future[None]:
    ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    ready.set_result(None)  # "Sono pronto." said
    return ready


async def test_a_switch_is_said_with_the_microphone_spoken_name() -> None:
    from claudio.__main__ import announce_after, switch_notice

    assistant = Announcer()
    notice = switch_notice(announce_after(ready_now(), assistant), assistant.system, NAMES)
    notice(HEADSET)
    await asyncio.sleep(0.02)
    assert assistant.said == ["Passo alle cuffie."]


@pytest.mark.parametrize(
    ("full_name", "names", "target"),
    [
        (HEADSET, NAMES, "alle cuffie"),
        (WEBCAM, NAMES, "alla webcam"),
        ("Microfono (2- USB Audio Device)", NAMES, "al microfono USB Audio Device"),
        (WEBCAM, {"c270 hd": "alla webcam"}, "alla webcam"),  # any case
        # The first key in the table's order, not the first one in the name.
        (HEADSET, {"Headset": "alle cuffie", "Wireless": "al wireless"}, "alle cuffie"),
    ],
)
def test_a_microphone_is_named_by_the_table_first(full_name, names, target) -> None:
    from claudio.__main__ import switch_target

    assert switch_target(full_name, names) == target


@pytest.mark.parametrize("silenced", ["off", "paused"])
async def test_a_switch_while_off_or_paused_is_only_logged(
    fake_vad, vad_settings, caplog, silenced
) -> None:
    """Not said, not even after "accenditi" or "svegliati" (Assistant.announce would wait)."""
    from claudio.__main__ import announce_after, switch_notice

    assistant, _, speaker, _ = build(fake_vad, vad_settings, FakeStt(), set())
    notice = switch_notice(announce_after(ready_now(), assistant), assistant.system, NAMES)
    setattr(assistant.system, silenced, True)
    with caplog.at_level(logging.INFO):
        notice(HEADSET)
    setattr(assistant.system, silenced, False)
    await asyncio.sleep(0.15)  # Assistant.announce looks every 50 ms
    assert speaker.spoken == []
    assert any("Passo alle cuffie." in line for line in lines(caplog, logging.INFO))


async def test_two_switches_before_the_notice_say_only_the_last() -> None:
    """Case 5: both wait for "Sono pronto."; the first named a microphone already left."""
    from claudio.__main__ import announce_after, switch_notice

    assistant = Announcer()
    ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    notice = switch_notice(announce_after(ready, assistant), assistant.system, NAMES)
    notice(WEBCAM)
    await asyncio.sleep(0.02)
    notice(HEADSET)
    ready.set_result(None)
    await asyncio.sleep(0.02)
    assert assistant.said == ["Passo alle cuffie."]


async def test_a_switch_while_off_drops_the_notice_still_waiting() -> None:
    from claudio.__main__ import announce_after, switch_notice

    assistant = Announcer()
    ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    notice = switch_notice(announce_after(ready, assistant), assistant.system, NAMES)
    notice(WEBCAM)  # waits for "Sono pronto."
    await asyncio.sleep(0.02)
    assistant.system.off = True
    notice(HEADSET)
    assistant.system.off = False
    ready.set_result(None)
    await asyncio.sleep(0.02)
    assert assistant.said == []
    assert not ready.cancelled()


@pytest.mark.parametrize(("silence", "back"), [(OFF, ON), (PAUSE, RESUME)])
async def test_a_notice_waiting_when_claudio_goes_off_or_paused_is_never_said(
    fake_vad, vad_settings, silence, back
) -> None:
    """Switched while on, the notice waits for a reply to end; "spegniti" (or the pause) comes
    first: not said after "accenditi" (or "svegliati") either."""
    from claudio.__main__ import announce_after, switch_notice
    from claudio.app import State

    assistant, _, speaker, _ = build(fake_vad, vad_settings, FakeStt(), set())
    notice = switch_notice(announce_after(ready_now(), assistant), assistant.system, NAMES)
    assistant.state = State.SPEAKING  # a reply: the notice waits for it
    notice(HEADSET)
    await asyncio.sleep(0.1)
    assistant.system.apply(silence)
    assistant.state = State.IDLE
    await asyncio.sleep(0.1)
    assistant.system.apply(back)
    await asyncio.sleep(0.15)  # Assistant.announce looks every 50 ms
    assert speaker.spoken == []


async def test_the_switch_notice_never_raises(caplog) -> None:
    """It runs inside the capture's error handling: an exception there reads as a lost
    microphone, and the stream would reopen over and over."""
    from claudio.__main__ import switch_notice

    def broken_say(text: str) -> Awaitable[bool]:
        raise RuntimeError("voce rotta")

    with caplog.at_level(logging.ERROR):
        switch_notice(broken_say, SystemControl(), NAMES)(HEADSET)
    assert len(lines(caplog, logging.ERROR)) == 1


# --- the endpoint of the microphone PortAudio opened -----------------------------------------

ENDPOINTS = {
    "{0.0.1.00000000}.{508f0bdf}": HEADSET,
    "{0.0.1.00000000}.{11111111}": "Microfono (Wireless Stereo Headset)",  # the old USB port
    "{0.0.1.00000000}.{22222222}": WEBCAM,
}


def test_the_endpoint_is_found_by_its_exact_name() -> None:
    assert find_endpoint(HEADSET, ENDPOINTS) == "{0.0.1.00000000}.{508f0bdf}"
    assert find_endpoint(WEBCAM, ENDPOINTS) == "{0.0.1.00000000}.{22222222}"


def test_a_name_mme_cut_short_finds_the_one_endpoint_it_starts() -> None:
    assert find_endpoint(HEADSET[:31], ENDPOINTS) == "{0.0.1.00000000}.{508f0bdf}"


@pytest.mark.parametrize(
    ("name", "endpoints", "error"),
    [
        ("Mapper suoni Microsoft - Input", ENDPOINTS, "endpoint non trovato"),
        ("Microfono", ENDPOINTS, "endpoint non trovato"),  # short: never a prefix
        (HEADSET, {"a": HEADSET, "b": HEADSET}, "endpoint ambiguo (2)"),
        (HEADSET[:31], {"a": HEADSET, "b": HEADSET[:31] + "phone)"}, "endpoint ambiguo (2)"),
    ],
)
def test_no_endpoint_or_more_than_one_is_an_error(name, endpoints, error) -> None:
    with pytest.raises(LookupError, match=error.replace("(", r"\(").replace(")", r"\)")):
        find_endpoint(name, endpoints)


@pytest.mark.parametrize(
    ("friendly", "spoken"),
    [
        (HEADSET, "Wireless Stereo Headset"),
        (WEBCAM, "Logi C270 HD WebCam"),
        ("Microphone Array (Intel® SST (USB))", "Intel® SST (USB)"),
        ("Webcam", "Webcam"),
    ],
)
def test_the_microphone_is_named_as_user_knows_it(friendly, spoken) -> None:
    assert spoken_name(friendly) == spoken

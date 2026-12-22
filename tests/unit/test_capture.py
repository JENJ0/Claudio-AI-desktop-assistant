"""AudioCapture with a fake sounddevice: the microphone unplugged and plugged back in."""

from __future__ import annotations

import asyncio
import logging
import sys
import types

import numpy as np
import pytest

from claudio.audio import capture, devices, watch
from claudio.audio.switching import Switch


class FakeSd(types.ModuleType):
    class PortAudioError(Exception):
        pass

    def __init__(self, failures: int) -> None:
        super().__init__("sounddevice")
        self.failures, self.opened, self.rescans = failures, 0, 0
        self.closed = 0
        self.devices: list[int | None] = []  # the device asked for by every stream
        self.values: tuple[int, ...] = (0, 1, 2)  # the frames a stream delivers as it opens
        self.values_of: dict[int | None, tuple[int, ...]] = {}  # per device, instead of values
        self.silent = 0  # how many streams, after the failures, open and deliver nothing
        self.status: str | None = None  # told to the callback with every frame
        self.rescan_failures = 0  # how many re-scans fail
        self.initializes = 0  # how many times PortAudio was started again
        self.initialize_failures = 0  # how many of those fail
        self.bad_devices: set[int | None] = set()  # the ones that never open
        self.refuse_extra = False  # a stream asked with extra_settings (RAW) does not open
        sd = self

        class InputStream:
            def __init__(self, callback, device=None, **kwargs) -> None:
                self.callback, self.device = callback, device
                sd.devices.append(device)
                if sd.refuse_extra and kwargs.get("extra_settings") is not None:
                    raise sd.PortAudioError("Invalid stream info")

            def __enter__(self):
                sd.opened += 1
                if sd.opened <= sd.failures or self.device in sd.bad_devices:
                    raise sd.PortAudioError("Error querying device -1")
                if sd.opened > sd.failures + sd.silent:
                    for i in sd.values_of.get(self.device, sd.values):
                        self.callback(np.full((4, 1), i, np.int16), 4, None, sd.status)
                return self

            def __exit__(self, *exc) -> None:
                sd.closed += 1

        self.InputStream = InputStream

    def _terminate(self) -> None:
        self.rescans += 1
        if self.rescan_failures:
            self.rescan_failures -= 1
            raise self.PortAudioError("Error terminating")

    def _initialize(self) -> None:
        self.initializes += 1
        if self.initialize_failures:
            self.initialize_failures -= 1
            raise self.PortAudioError("Error initializing")


@pytest.fixture
def fake_sd(monkeypatch: pytest.MonkeyPatch):
    def install(failures: int) -> FakeSd:
        sd = FakeSd(failures)
        monkeypatch.setitem(sys.modules, "sounddevice", sd)
        monkeypatch.setattr(capture, "pick_device", lambda spec, kind, default=None: 1)
        monkeypatch.setattr(capture, "describe_device", lambda index, kind: "Webcam C270")
        monkeypatch.setattr(capture, "stream_settings", lambda index, raw=False: None)
        monkeypatch.setattr(capture, "match_endpoint", lambda name, kind: None)  # not listed
        monkeypatch.setattr(capture, "RETRY_S", 0.0)
        monkeypatch.setattr(watch, "candidate_inputs", lambda: [])  # no other microphone
        return sd

    return install


async def take(n: int, mic: capture.AudioCapture | None = None) -> list[np.ndarray]:
    mic = mic or capture.AudioCapture(16000, 4, device="C270")
    frames = []
    async for frame in mic.frames():
        frames.append(frame)
        if len(frames) == n:
            break
    return frames


def test_unplugged_microphone_comes_back(fake_sd, caplog: pytest.LogCaptureFixture) -> None:
    sd = fake_sd(failures=65)  # about a minute unplugged
    with caplog.at_level(logging.INFO, logger=capture.__name__):
        frames = asyncio.run(take(3))
    assert [int(f[0]) for f in frames] == [0, 1, 2]
    assert sd.rescans == 65  # the device list is read again at every try
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    # One warning when it goes missing, one every 30 tries after: not one per second.
    assert len(warnings) == 3
    assert "non disponibile" in warnings[0] and "ancora non disponibile" in warnings[1]
    assert any("di nuovo disponibile" in r.getMessage() for r in caplog.records)


def test_the_microphone_opened_is_told_by_its_own_name(fake_sd, monkeypatch) -> None:
    """AutoGain.use: every microphone keeps its own gain, whatever host API opened it."""
    fake_sd(failures=0)
    monkeypatch.setattr(
        capture, "describe_device", lambda index, kind: "Cuffie (Wireless Head) (Windows WASAPI)"
    )
    mic = capture.AudioCapture(16000, 4, device="C270")
    told: list[str] = []
    mic.on_device = lambda name: (told.append(name), mic.set_gain_db(12.0))

    async def first() -> np.ndarray:
        async for frame in mic.frames():
            return frame
        raise AssertionError("no frame")

    asyncio.run(first())
    assert told == ["Cuffie (Wireless Head)"]
    assert mic.gain > 3.9  # the gain it set is the one the frames get


def test_the_microphone_opened_is_told_by_its_full_name_too(fake_sd, monkeypatch) -> None:
    """EffectsGuard.check: Windows' endpoint is found by the whole name, "2-" included."""
    fake_sd(failures=0)
    monkeypatch.setattr(
        capture,
        "describe_device",
        lambda index, kind: "Microfono (2- Wireless Stereo Headset) (Windows WASAPI)",
    )
    mic = capture.AudioCapture(16000, 4, device="C270")
    keys: list[str] = []
    names: list[str] = []
    mic.on_device = keys.append
    mic.on_device_name = names.append
    asyncio.run(take(1, mic))
    assert keys == ["Microfono (2- Wireless Stereo H"]  # AutoGain's key, cut as MME cuts it
    assert names == ["Microfono (2- Wireless Stereo Headset)"]


async def test_the_microphone_opened_has_its_windows_effects_checked(
    fake_sd, monkeypatch, tmp_path
) -> None:
    """run_assistant's wiring, with a fake reader: the stream opens, EffectsGuard checks it."""
    from claudio.audio.effects import Effect, EffectsGuard
    from tests.unit.test_effects import HEADSET, NS, TOLD_NS, FakeReader

    fake_sd(failures=0)
    monkeypatch.setattr(
        capture, "describe_device", lambda index, kind: f"{HEADSET} (Windows WASAPI)"
    )
    said: list[str] = []

    async def say(text: str) -> bool:
        said.append(text)
        return True

    read = FakeReader([Effect(NS, True)])
    mic = capture.AudioCapture(16000, 4, device="C270")
    mic.on_device_name = EffectsGuard(say, tmp_path / "effects.json", read).check
    await take(1, mic)
    for _ in range(100):
        await asyncio.sleep(0.01)
        if said:
            break
    assert read.asked == [HEADSET]
    assert said == [TOLD_NS]


def test_working_microphone_logs_no_warning(fake_sd, caplog: pytest.LogCaptureFixture) -> None:
    fake_sd(failures=0)
    with caplog.at_level(logging.INFO, logger=capture.__name__):
        asyncio.run(take(2))
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert not any("di nuovo" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("device", ["", "auto"])
def test_follows_the_windows_microphone(fake_sd, monkeypatch, caplog, device: str) -> None:
    """No device configured, or "auto": when Windows switches microphone the stream reopens
    on it."""
    sd = fake_sd(failures=0)
    monkeypatch.setattr(capture, "FOLLOW_S", 0.0)
    names = iter(["Webcam C270", "Webcam C270", "Cuffie", "Cuffie", "Cuffie", "Cuffie"])
    opened_on: list[str | None] = []

    def pick(spec, kind, default=None):
        opened_on.append(default)
        return 1

    monkeypatch.setattr(capture, "pick_device", pick)
    mic = capture.AudioCapture(
        16000, 4, device=device, windows_default=lambda: next(names, "Cuffie")
    )

    async def run() -> int:
        n = 0
        async for _ in mic.frames():
            n += 1
            if n == 4:
                return n
        return n

    with caplog.at_level(logging.INFO, logger=capture.__name__):
        asyncio.run(run())
    assert opened_on == ["Webcam C270", "Cuffie"]
    assert sd.opened == 2 and sd.rescans == 1
    assert any("cambiato" in r.getMessage() for r in caplog.records)


def test_configured_microphone_is_not_followed() -> None:
    assert capture.AudioCapture(16000, 4, device="C270").windows_default is None


def test_auto_opens_the_windows_microphone_without_probing(fake_sd, monkeypatch) -> None:
    """With "auto" (the user, 16/11: order while alive): Windows' microphone at once, no other
    one opened to compare levels."""
    sd = fake_sd(failures=0)
    picked: list[tuple[str | int, str | None]] = []

    def pick(spec, kind, default=None):
        picked.append((spec, default))
        return 1

    monkeypatch.setattr(capture, "pick_device", pick)
    mic = capture.AudioCapture(16000, 4, device="auto", windows_default=lambda: "Webcam C270")
    asyncio.run(take(1, mic))
    assert picked == [("", "Webcam C270")]
    assert sd.devices == [1]  # one stream only: nothing probed


# -- input_device = "auto": a switch of microphone of its own --

HEADSET_NAME = "Microfono (Wireless Stereo Headset)"
WEBCAM_NAME = "Microfono (Logi C270 HD WebCam)"


class ScriptedChooser:
    """MicrophoneChooser's place in frames(): one answer per frame, then no switch."""

    def __init__(self, *switches: Switch | None) -> None:
        self.switches = list(switches)
        self.asked: list[tuple[int | None, bool]] = []  # (windows, free) at every frame
        self.forgotten = 0

    def choose(self, windows: int | None, free: bool) -> Switch | None:
        self.asked.append((windows, free))
        return self.switches.pop(0) if self.switches else None

    def forget(self) -> None:
        self.forgotten += 1


TO_WEBCAM = Switch(15, WEBCAM_NAME, f"Passo al microfono {WEBCAM_NAME}: muto")
BACK = Switch(None, HEADSET_NAME, f"Torno al microfono {HEADSET_NAME}: di nuovo vivo")


def switching(
    fake_sd, monkeypatch, *switches: Switch | None, windows: list[str] | None = None
) -> tuple[FakeSd, capture.AudioCapture, ScriptedChooser, list[str]]:
    """input_device = "auto" on the headset (Windows' one, index 1); `windows`: what Windows
    says at every check, then "USB" (index 20)."""
    sd = fake_sd(failures=0)
    indexes = {"Cuffie": 1, "USB": 20}
    monkeypatch.setattr(capture, "pick_device", lambda spec, kind, default=None: indexes[default])
    if windows is not None:
        monkeypatch.setattr(capture, "FOLLOW_S", 0.0)
    names = iter(windows or [])
    mic = capture.AudioCapture(
        16000, 4, device="auto", windows_default=lambda: next(names, "USB" if windows else "Cuffie")
    )
    chooser = ScriptedChooser(*switches)
    mic.chooser = chooser  # type: ignore[assignment]
    told: list[str] = []
    mic.on_switch = told.append
    return sd, mic, chooser, told


def test_a_mute_microphone_is_left_for_the_one_chosen_without_a_rescan(
    fake_sd, monkeypatch, caplog
) -> None:
    """Switch notice: the same device list (no re-scan: it can cost the player a sentence); the
    notice
    hook hears the whole name once the new stream is open."""
    sd, mic, chooser, told = switching(fake_sd, monkeypatch, TO_WEBCAM)
    with caplog.at_level(logging.INFO, logger=capture.__name__):
        frames = asyncio.run(take(3, mic))
    assert [int(f[0]) for f in frames] == [1, 2, 0]  # the frame it was found on is dropped
    assert sd.devices == [1, 15] and sd.rescans == 0
    assert told == [WEBCAM_NAME]
    assert chooser.asked[:2] == [(None, True), (1, True)]  # then away: Windows' one is 1
    assert any(r.getMessage() == TO_WEBCAM.reason for r in caplog.records)


def test_away_from_windows_microphone_it_is_watched_for_going_back(fake_sd, monkeypatch) -> None:
    """What the reopen case reads: the index frames() names as Windows' one is a watched
    microphone."""
    _, mic, chooser, _ = switching(fake_sd, monkeypatch, TO_WEBCAM)
    monkeypatch.setattr(watch, "candidate_inputs", lambda: [1, 15, 20])
    monkeypatch.setattr(watch, "describe_device", lambda index, kind: f"Mic {index} (WASAPI)")
    monkeypatch.setattr(watch, "stream_settings", lambda index: None)
    watched: list[list[int]] = []
    choose = chooser.choose

    def spy(windows: int | None, free: bool) -> Switch | None:
        assert mic.watch is not None
        watched.append(sorted(mic.watch.levels))
        return choose(windows, free)

    chooser.choose = spy  # type: ignore[method-assign]
    asyncio.run(take(2, mic))
    assert watched[:2] == [[15, 20], [1, 20]]  # on the headset; away on the webcam
    assert chooser.asked[1] == (1, True)


def test_back_to_windows_microphone_is_a_switch_too(fake_sd, monkeypatch) -> None:
    """Windows' microphone opened again by Windows' name, told like a switch."""
    sd, mic, chooser, told = switching(fake_sd, monkeypatch, TO_WEBCAM, BACK)
    asyncio.run(take(4, mic))
    assert sd.devices == [1, 15, 1] and sd.rescans == 0
    assert told == [WEBCAM_NAME, HEADSET_NAME]
    assert chooser.asked[2] == (None, True)
    assert chooser.forgotten == 3  # at every open: a switch waiting named the old streams


def test_a_switch_waits_until_claudio_is_free(fake_sd, monkeypatch) -> None:
    _, mic, chooser, _ = switching(fake_sd, monkeypatch)
    mic.may_switch = lambda: False
    asyncio.run(take(3, mic))
    assert chooser.asked == [(None, False)] * 3


def test_windows_changing_microphone_while_away_is_followed_without_a_notice(
    fake_sd, monkeypatch
) -> None:
    """Case 3: Claudio left the headset for the webcam, then the user picks the USB microphone in
    Windows: that one opens and is the new preference; he chose it, nothing is said."""
    sd, mic, chooser, told = switching(
        fake_sd, monkeypatch, TO_WEBCAM, windows=["Cuffie", "Cuffie", "Cuffie"]
    )
    asyncio.run(take(4, mic))
    assert sd.devices == [1, 15, 20] and sd.rescans == 1
    assert told == [WEBCAM_NAME]
    assert chooser.asked[1:] == [(None, True)] * (len(chooser.asked) - 1)


def test_a_chosen_microphone_that_fails_goes_back_to_windows_one(fake_sd, monkeypatch) -> None:
    """Not a notice (it never opened), and not PortAudio's own default: Windows' WASAPI
    microphone did not fail."""
    sd, mic, chooser, told = switching(fake_sd, monkeypatch, TO_WEBCAM)
    sd.bad_devices = {15}
    asyncio.run(take(3, mic))
    assert sd.devices == [1, 15, 1]
    assert told == []
    assert chooser.asked[1] == (None, True)


def test_a_chosen_microphone_lost_in_use_is_told_going_back_to_windows_one(
    fake_sd, monkeypatch
) -> None:
    """the user 17/11: the webcam the switch moved to is unplugged; back on Windows' microphone, said
    like
    a switch once that one opens, even after more failed tries (a 2 s test: no frame for 2 s)."""
    sd, mic, _, told = switching(fake_sd, monkeypatch, TO_WEBCAM)
    sd.values_of[15] = ()  # the webcam opens, then nothing comes
    names = {1: HEADSET_NAME, 15: WEBCAM_NAME}
    monkeypatch.setattr(
        capture, "describe_device", lambda index, kind: f"{names[index]} (Windows WASAPI)"
    )
    fails = [ValueError("nessun microfono")]

    def pick(spec, kind, default=None):
        if sd.devices == [1, 15] and fails:  # the first try to go back fails
            raise fails.pop()
        return 1

    monkeypatch.setattr(capture, "pick_device", pick)
    asyncio.run(take(3, mic))
    assert sd.devices == [1, 15, 1]
    assert told == [WEBCAM_NAME, HEADSET_NAME]


def test_windows_own_microphone_failing_is_not_told(fake_sd, monkeypatch) -> None:
    """Windows' microphone fails and opens again: nothing changed for the user."""
    sd, mic, _, told = switching(fake_sd, monkeypatch)
    sd.failures = 1
    asyncio.run(take(1, mic))
    assert sd.devices == [1, None]  # PortAudio's default after the WASAPI one failed
    assert told == []


async def test_a_switch_is_said_and_following_windows_is_not(fake_sd, monkeypatch) -> None:
    """Case 3 at the voice: "Passo alla webcam." for the switch; the user's change in Windows,
    nothing."""
    from claudio.__main__ import announce_after, switch_notice
    from tests.unit.test_effects import NAMES, Announcer, ready_now

    sd, mic, _, _ = switching(fake_sd, monkeypatch, TO_WEBCAM, windows=["Cuffie"] * 3)
    assistant = Announcer()
    mic.on_switch = switch_notice(announce_after(ready_now(), assistant), assistant.system, NAMES)
    await take(4, mic)
    await asyncio.sleep(0.02)
    assert sd.devices == [1, 15, 20]
    assert assistant.said == ["Passo alla webcam."]


def test_only_auto_switches_on_its_own() -> None:
    assert capture.AudioCapture(16000, 4, device="").chooser is None
    assert capture.AudioCapture(16000, 4, device="auto").chooser is not None


def test_claudio_is_free_for_a_switch_only_when_idle() -> None:
    """run_assistant's wiring of capture.may_switch; off is idle too. Whisper
    checking a wake word leaves the state IDLE: not free, the phrase is being listened to."""
    from claudio.__main__ import free_to_switch
    from claudio.app import State

    assistant = types.SimpleNamespace(state=State.SPEAKING, checking_wake=False)
    free = free_to_switch(assistant)
    assert free() is False
    assistant.state = State.IDLE
    assert free() is True
    assistant.checking_wake = True
    assert free() is False


def test_claudio_lets_a_rescan_run_unless_his_own_sound_plays() -> None:
    """run_assistant's wiring of capture.may_rescan: a reply, an announcement or a beep holds a
    re-scan back; listening or idle do not. The echo tail is not waited for: it is counted in
    microphone frames, which a lost microphone does not deliver."""
    from claudio.__main__ import free_to_rescan
    from claudio.audio.own_sound import OwnSound

    assistant = types.SimpleNamespace(own_sound=OwnSound(16000, tail_ms=500))
    free = free_to_rescan(assistant)
    assert free() is True
    assistant.own_sound.started()
    assert free() is False
    assistant.own_sound.ended(queued_s=0.2)
    assert free() is True


# -- input_device = "auto": the microphones worth listening to --


def test_candidates_skip_loopbacks_and_prefer_wasapi() -> None:
    from claudio.audio.devices import candidate_inputs

    hostapis = [{"name": "MME"}, {"name": "Windows WASAPI"}]
    devices = [
        {"name": "Microfono (C270)", "hostapi": 0, "max_input_channels": 1},
        {"name": "Microfono (C270)", "hostapi": 1, "max_input_channels": 1},
        {"name": "Missaggio stereo (Realtek)", "hostapi": 1, "max_input_channels": 2},
        {"name": "Cuffie", "hostapi": 1, "max_input_channels": 0},
        {"name": "Microfono (Headset)", "hostapi": 1, "max_input_channels": 1},
    ]
    assert candidate_inputs(devices, hostapis) == [1, 4]


# -- what happens when the microphone fails --


@pytest.mark.parametrize("device", ["", "auto"])
def test_a_failed_open_moves_to_portaudio_default_until_windows_changes(
    fake_sd, monkeypatch, device: str
) -> None:
    """No device configured, or "auto": the WASAPI default failed, so PortAudio's own (no device
    given) is used, until Windows changes microphone and the choice is made again."""
    sd = fake_sd(failures=1)
    monkeypatch.setattr(capture, "FOLLOW_S", 0.0)
    names = iter(["Webcam C270", "Webcam C270"])
    mic = capture.AudioCapture(
        16000, 4, device=device, windows_default=lambda: next(names, "Cuffie")
    )
    asyncio.run(take(1, mic))
    assert sd.devices == [1, None, 1]


def test_a_microphone_that_stops_delivering_is_opened_again(fake_sd, caplog) -> None:
    """No frame for 2 s (TimeoutError): the same device again, not PortAudio's default."""
    sd = fake_sd(failures=0)
    sd.silent = 1
    mic = capture.AudioCapture(16000, 4, device="", windows_default=lambda: "Webcam C270")
    with caplog.at_level(logging.INFO, logger=capture.__name__):
        frames = asyncio.run(take(1, mic))
    assert [int(f[0]) for f in frames] == [0]
    assert sd.devices == [1, 1] and sd.rescans == 1
    assert sd.closed == 2  # the silent one at once, the other as asyncio.run() ends
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "non disponibile" in warnings[0]
    assert any("di nuovo disponibile" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    "error",
    [lambda sd: ValueError("nessun microfono"), lambda sd: sd.PortAudioError("host API")],
    ids=["ValueError", "PortAudioError"],
)
def test_a_microphone_that_cannot_be_picked_is_picked_again(fake_sd, monkeypatch, error) -> None:
    """Nothing was opened, so nothing says the WASAPI default is broken: PortAudio's stays out."""
    sd = fake_sd(failures=0)
    failures = [error(sd)]

    def pick(spec, kind, default=None):
        if failures:
            raise failures.pop()
        return 1

    monkeypatch.setattr(capture, "pick_device", pick)
    mic = capture.AudioCapture(16000, 4, device="", windows_default=lambda: "Webcam C270")
    asyncio.run(take(1, mic))
    assert sd.devices == [1] and sd.rescans == 1


def test_a_late_consumer_loses_the_oldest_frames(fake_sd) -> None:
    fake_sd(failures=0)
    mic = capture.AudioCapture(16000, 4, device="C270", queue_size=2)
    frames = asyncio.run(take(2, mic))
    assert [int(f[0]) for f in frames] == [1, 2]
    assert mic.overflows == 1


def test_the_stream_status_is_logged_and_the_frame_kept(fake_sd, caplog) -> None:
    sd = fake_sd(failures=0)
    sd.status = "input overflow"
    with caplog.at_level(logging.DEBUG, logger=capture.__name__):
        frames = asyncio.run(take(3))
    assert [int(f[0]) for f in frames] == [0, 1, 2]
    told = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert len(told) == 3 and all("input overflow" in message for message in told)


async def test_closing_the_frames_closes_the_stream(fake_sd) -> None:
    sd = fake_sd(failures=0)
    frames = capture.AudioCapture(16000, 4, device="C270").frames()
    await frames.__anext__()
    assert sd.closed == 0
    await frames.aclose()
    assert sd.closed == 1 and sd.opened == 1 and sd.rescans == 0


def test_a_microphone_is_told_only_once_open_and_logged_with_the_gain_it_set(
    fake_sd, caplog
) -> None:
    fake_sd(failures=1)  # the first open fails: nobody hears of that one
    mic = capture.AudioCapture(16000, 4, device="C270")
    told: list[str] = []
    mic.on_device = lambda name: (told.append(name), mic.set_gain_db(12.0))
    with caplog.at_level(logging.INFO, logger=capture.__name__):
        asyncio.run(take(1, mic))
    assert told == ["Webcam C270"]
    assert any("guadagno +12 dB" in r.getMessage() for r in caplog.records)


def test_a_reopened_stream_goes_on_from_the_same_queue(fake_sd, monkeypatch) -> None:
    """The frame a change of microphone is found on is dropped; the ones behind it, already
    queued, still come out ahead of the new stream's. Those old frames are a known oddity, not
    a wish: drain the queue on purpose and this test changes with it."""
    fake_sd(failures=0)
    monkeypatch.setattr(capture, "FOLLOW_S", 0.0)
    names = iter(["Webcam C270"])
    mic = capture.AudioCapture(16000, 4, device="", windows_default=lambda: next(names, "Cuffie"))
    frames = asyncio.run(take(5, mic))
    assert [int(f[0]) for f in frames] == [1, 2, 0, 1, 2]


def test_a_rescan_that_fails_after_a_change_of_microphone_is_tried_again(
    fake_sd, monkeypatch, caplog
) -> None:
    """That re-scan is inside the try: PortAudio failing there is one more microphone problem.
    Which device it reopens on is not asserted: this failure also moves it to PortAudio's own
    default, though the WASAPI one opened fine (a side effect, not a decision)."""
    sd = fake_sd(failures=0)
    sd.rescan_failures = 1
    monkeypatch.setattr(capture, "FOLLOW_S", 0.0)
    names = iter(["Webcam C270"])
    mic = capture.AudioCapture(16000, 4, device="", windows_default=lambda: next(names, "Cuffie"))
    with caplog.at_level(logging.WARNING, logger=capture.__name__):
        frames = asyncio.run(take(1, mic))
    assert len(frames) == 1 and sd.opened == 2 and sd.rescans == 2
    assert ["Microfono non disponibile" in r.getMessage() for r in caplog.records] == [True]


# -- a re-scan only when needed, and only with Claudio free (19/11 15:52: one while Claudio
# spoke closed PortAudio under the player, and the reply was lost) --


def test_a_listed_windows_microphone_is_followed_without_a_rescan(fake_sd, monkeypatch) -> None:
    """PortAudio already lists the new one: it opens at once, even with Claudio busy, and
    PortAudio is left alone."""
    sd = fake_sd(failures=0)
    monkeypatch.setattr(capture, "match_endpoint", lambda name, kind: 1)
    monkeypatch.setattr(capture, "FOLLOW_S", 0.0)
    names = iter(["Webcam C270"])
    mic = capture.AudioCapture(16000, 4, device="", windows_default=lambda: next(names, "Cuffie"))
    mic.may_switch = lambda: False
    asyncio.run(take(4, mic))
    assert sd.opened == 2 and sd.rescans == 0 and sd.initializes == 0


def test_an_output_that_came_late_is_looked_for_with_its_microphone(fake_sd, monkeypatch) -> None:
    """A monitor switched on after the login: its microphone, the webcam, was listed already,
    the output was not, and only a re-scan makes PortAudio know it."""
    sd = fake_sd(failures=0)
    monkeypatch.setattr(capture, "FOLLOW_S", 0.0)
    listed = {("Webcam", "input"): 1, ("Cuffie", "input"): 2}
    monkeypatch.setattr(capture, "match_endpoint", lambda name, kind: listed.get((name, kind)))
    monkeypatch.setattr(capture, "pick_device", lambda spec, kind, default=None: 1)
    names = iter(["Cuffie", "Webcam"])
    mic = capture.AudioCapture(
        16000,
        4,
        windows_default=lambda: next(names, "Webcam"),
        windows_output=lambda: "Odyssey",
    )
    asyncio.run(take(4, mic))
    assert (sd.opened, sd.rescans) == (2, 1)


def test_an_unlisted_windows_microphone_waits_until_claudio_is_free(
    fake_sd, monkeypatch, caplog
) -> None:
    """Not listed yet (just plugged): the old stream goes on until Claudio is free, then the
    re-scan; the wait is logged once, not at every check."""
    sd = fake_sd(failures=0)
    sd.values = (0, 1, 2, 3, 4, 5)
    monkeypatch.setattr(capture, "FOLLOW_S", 0.0)
    busy = [True]
    names = iter(["Webcam C270"])
    mic = capture.AudioCapture(16000, 4, device="", windows_default=lambda: next(names, "Nuovo"))
    mic.may_switch = lambda: not busy[0]
    seen: list[tuple[int, int]] = []  # (sd.opened, sd.rescans) at every frame

    async def run() -> None:
        async for _ in mic.frames():
            seen.append((sd.opened, sd.rescans))
            busy[0] = len(seen) < 3
            if len(seen) == 5:
                return

    with caplog.at_level(logging.INFO, logger=capture.__name__):
        asyncio.run(run())
    assert seen[:3] == [(1, 0)] * 3  # still on the old stream, PortAudio untouched
    assert sd.opened == 2 and sd.rescans == 1
    told = [r.getMessage() for r in caplog.records]
    assert sum("cambiato" in m for m in told) == 1 and sum("rimandata" in m for m in told) == 1


def test_an_unlisted_windows_microphone_waits_for_claudio_s_sound_to_stop_too(
    fake_sd, monkeypatch, caplog
) -> None:
    """Idle is not enough: the cancel beep is still being written after the window ends and
    idle comes back, and a re-scan then would close PortAudio under that write."""
    sd = fake_sd(failures=0)
    sd.values = (0, 1, 2, 3, 4)
    monkeypatch.setattr(capture, "FOLLOW_S", 0.0)
    names = iter(["Webcam C270"])
    mic = capture.AudioCapture(16000, 4, device="", windows_default=lambda: next(names, "Nuovo"))
    mic.may_rescan = lambda: False  # may_switch stays True: idle, the beep still playing
    with caplog.at_level(logging.INFO, logger=capture.__name__):
        asyncio.run(take(4, mic))
    assert sd.opened == 1 and sd.rescans == 0 and sd.initializes == 0
    told = [r.getMessage() for r in caplog.records]
    assert sum("rimandata: Claudio è occupato" in m for m in told) == 1


def listed_change(fake_sd, monkeypatch) -> tuple[FakeSd, capture.AudioCapture]:
    """Windows moves from the webcam (index 1) to the headset (2), one PortAudio lists: the
    stream reopens on it without a re-scan."""
    sd = fake_sd(failures=0)
    monkeypatch.setattr(capture, "match_endpoint", lambda name, kind: 1)
    monkeypatch.setattr(capture, "FOLLOW_S", 0.0)
    indexes = {"Webcam C270": 1, "Cuffie": 2}
    monkeypatch.setattr(capture, "pick_device", lambda spec, kind, default=None: indexes[default])
    names = iter(["Webcam C270"])
    mic = capture.AudioCapture(16000, 4, device="", windows_default=lambda: next(names, "Cuffie"))
    return sd, mic


def test_a_listed_microphone_that_fails_to_open_is_rescanned_once_free(
    fake_sd, monkeypatch
) -> None:
    """Listed by an index gone stale (unplugged and plugged back in): it fails until a re-scan,
    which waits for Claudio's voice to stop. Meanwhile it is tried again on the old list, never
    on PortAudio's default (MME: more latency); after the re-scan, WASAPI again. No loop."""
    sd, mic = listed_change(fake_sd, monkeypatch)
    stale_until_rescanned(sd, 2)
    quiet = iter([False, False])  # speaking at the first two failures
    mic.may_rescan = lambda: next(quiet, True)
    asyncio.run(take(4, mic))
    assert sd.devices == [1, 2, 2, 2, 2] and sd.rescans == 1


def test_a_stale_index_is_rescanned_back_to_wasapi_not_mme(fake_sd, monkeypatch) -> None:
    """Claudio not speaking: one re-scan and the fresh WASAPI index. PortAudio's default would
    open too, and stay, with its latency, until Windows changes microphone again."""
    sd, mic = listed_change(fake_sd, monkeypatch)
    stale_until_rescanned(sd, 2)
    asyncio.run(take(4, mic))
    assert sd.devices == [1, 2, 2] and sd.rescans == 1


def test_a_microphone_failing_on_a_fresh_list_moves_to_mme(fake_sd, monkeypatch) -> None:
    """After the re-scan the list is fresh: the WASAPI microphone failing again is broken, not
    stale, and PortAudio's default takes over as before."""
    sd, mic = listed_change(fake_sd, monkeypatch)
    sd.bad_devices = {2}

    async def bounded() -> None:
        await asyncio.wait_for(take(4, mic), timeout=1.0)  # never MME: TimeoutError

    asyncio.run(bounded())
    assert sd.devices == [1, 2, 2, None] and sd.rescans == 2


def test_a_lost_microphone_is_not_rescanned_while_claudio_speaks(fake_sd) -> None:
    """A re-scan closes PortAudio under the player: none under Claudio's voice, one as soon as
    it stops."""
    sd = fake_sd(failures=3)
    quiet = iter([False, False, True])
    mic = capture.AudioCapture(16000, 4, device="C270")
    mic.may_switch = lambda: False  # not idle either: only the voice holds a re-scan back
    mic.may_rescan = lambda: next(quiet, True)
    asyncio.run(take(3, mic))
    assert sd.rescans == 1  # before the rescan fix: one per failure


def test_a_microphone_lost_while_claudio_listens_is_rescanned_at_once(fake_sd) -> None:
    """Listening ends only with frames: with the microphone lost it never would, and a re-scan
    waiting for Claudio to be idle left him deaf for good. Not speaking, the re-scan comes at
    the first failed try."""
    sd = fake_sd(failures=0)
    stale_until_rescanned(sd, 1)
    mic = capture.AudioCapture(16000, 4, device="C270")
    mic.may_switch = lambda: False  # listening, and no frame comes to end it

    async def bounded() -> None:
        await asyncio.wait_for(take(1, mic), timeout=1.0)  # deaf for good: TimeoutError

    asyncio.run(bounded())
    assert sd.opened == 2 and sd.rescans == 1


def stale_until_rescanned(sd: FakeSd, *devices: int | None) -> None:
    """`devices` fail to open until PortAudio reads the device list again."""
    sd.bad_devices = set(devices)
    initialize = sd._initialize

    def rescanned() -> None:
        sd.bad_devices.clear()
        initialize()

    sd._initialize = rescanned  # type: ignore[method-assign]


def take_or_error(sd: FakeSd, n: int = 1) -> tuple[list[np.ndarray], Exception | None]:
    """What frames() delivered, and the error that ended it (None: it was still going)."""
    try:
        return asyncio.run(take(n)), None
    except sd.PortAudioError as exc:
        return [], exc


def test_a_failing_terminate_does_not_skip_the_initialize(fake_sd) -> None:
    """PortAudio left uninitialized by an earlier failure makes every _terminate raise: the
    _initialize after it is the only way back, so it must always run."""
    sd = fake_sd(failures=1)
    sd.rescan_failures = 1
    frames, error = take_or_error(sd)
    assert error is None
    assert len(frames) == 1 and sd.initializes == 1


def test_a_failing_initialize_is_tried_again(fake_sd) -> None:
    sd = fake_sd(failures=2)
    sd.initialize_failures = 1
    frames, error = take_or_error(sd)
    assert error is None
    assert len(frames) == 1 and sd.initializes == 2


def test_a_rescan_that_keeps_failing_warns_like_an_unplugged_microphone(
    fake_sd, caplog: pytest.LogCaptureFixture
) -> None:
    sd = fake_sd(failures=65)
    sd.rescan_failures = 65
    sd.initialize_failures = 29  # one more is the limit: the capture ends
    with caplog.at_level(logging.INFO, logger=capture.__name__):
        frames, error = take_or_error(sd, 3)
    assert error is None and len(frames) == 3
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 3  # as with a working re-scan: not one more line per try


def test_a_rescan_that_never_recovers_raises_the_real_error_out_of_frames(
    fake_sd, caplog: pytest.LogCaptureFixture
) -> None:
    """Claudio deaf and mute with a green tray: only a new process can cure it, and the error
    leaving frames() is what makes the supervisor start one."""
    sd = fake_sd(failures=1000)
    sd.initialize_failures = 1000
    with caplog.at_level(logging.WARNING, logger=capture.__name__):
        frames, error = take_or_error(sd)
    assert str(error) == "Error initializing"
    assert frames == [] and sd.initializes == 30
    real = [r.getMessage() for r in caplog.records if "Error initializing" in r.getMessage()]
    assert len(real) == 1


def test_rescans_failing_short_of_the_limit_keep_going_and_a_success_resets_the_count(
    fake_sd,
) -> None:
    sd = fake_sd(failures=30)
    sd.initialize_failures = 29
    mic = capture.AudioCapture(16000, 4, device="C270")
    assert len(asyncio.run(take(1, mic))) == 1
    sd.opened, sd.initialize_failures = 0, 29  # a count not reset would reach the limit at once
    assert len(asyncio.run(take(1, mic))) == 1
    assert sd.initializes == 60


def test_a_terminate_that_always_fails_never_gives_up(fake_sd) -> None:
    """It always raises after a failed _initialize, and the next _initialize may still work."""
    sd = fake_sd(failures=100)
    sd.rescan_failures = 1000
    frames, error = take_or_error(sd)
    assert error is None and len(frames) == 1 and sd.initializes == 100


def test_one_failed_rescan_after_a_long_absence_does_not_give_up(fake_sd) -> None:
    """A microphone unplugged for an hour: its re-scans work, so many retries are no reason."""
    sd = fake_sd(failures=100)
    initialize = sd._initialize

    def fails_once_late() -> None:
        sd.initialize_failures = 1 if sd.initializes == 50 else 0
        initialize()

    sd._initialize = fails_once_late
    frames, error = take_or_error(sd)
    assert error is None and len(frames) == 1 and sd.initializes == 100


# --- RAW microphone (Windows effects off) ---


@pytest.fixture
def wasapi_device(monkeypatch: pytest.MonkeyPatch):
    """sounddevice's device queries say device 1 is a WASAPI one; nothing is opened."""
    import sounddevice as sd

    monkeypatch.setattr(sd, "query_devices", lambda device=None, kind=None: {"hostapi": 0})
    monkeypatch.setattr(sd, "query_hostapis", lambda index=None: {"name": "Windows WASAPI"})


def test_raw_stream_settings_set_the_raw_option(wasapi_device) -> None:
    settings = devices.stream_settings(1, raw=True)
    assert settings._streaminfo.streamOption == devices.RAW_STREAM_OPTION == 1
    assert settings._streaminfo.version == 1  # PortAudio refuses any other value
    assert settings._streaminfo.flags & 0x40  # auto_convert stays on


def test_stream_settings_without_raw_are_unchanged(wasapi_device) -> None:
    settings = devices.stream_settings(1)
    assert settings._streaminfo.streamOption == 0
    assert settings._streaminfo.flags & 0x40


def test_sounddevice_still_has_the_raw_field() -> None:
    """Guard: streamOption is a private field of sounddevice 0.5.6; an upgrade may drop it."""
    import sounddevice as sd

    assert hasattr(sd.WasapiSettings()._streaminfo, "streamOption")


def test_raw_only_for_listed_microphones() -> None:
    names = ["C270"]
    assert devices.has_name("Microfono (Logi C270 HD WebCam) (Windows WASAPI)", names)
    assert devices.has_name("microfono (logi c270 hd webcam)", names)
    assert devices.has_name("Mic (Logi C270 HD WebCam)", ["c270"])
    assert not devices.has_name("Cuffie (Wireless Stereo Headset)", names)
    assert not devices.has_name("Microfono (Logi C270 HD WebCam)", ())


def test_capture_opens_raw_only_the_main_stream(fake_sd, monkeypatch) -> None:
    """The main stream asks for RAW by the microphone's name; the watched ones never do."""
    sd = fake_sd(failures=0)
    monkeypatch.setattr(
        capture, "describe_device", lambda index, kind: "Microfono (Logi C270 HD WebCam)"
    )
    asked: list[tuple[int | None, bool]] = []
    monkeypatch.setattr(
        capture, "stream_settings", lambda index, raw=False: asked.append((index, raw))
    )
    asyncio.run(take(1, capture.AudioCapture(16000, 4, device="C270", raw_names=["c270"])))
    assert asked == [(1, True)]
    assert sd.opened == 1
    asked.clear()
    asyncio.run(take(1, capture.AudioCapture(16000, 4, device="C270")))
    assert asked == [(1, False)]  # no list: no RAW


class ImmediateLoop:
    """Stands in for the event loop: the frame reaches the queue at once."""

    def call_soon_threadsafe(self, fn, *args) -> None:
        fn(*args)


class ZeroCanceller:
    """Cancels everything; remembers the blocks it saw and how many resets it got."""

    def __init__(self) -> None:
        self.seen: list[np.ndarray] = []
        self.resets = 0

    def process(self, block: np.ndarray) -> np.ndarray:
        self.seen.append(block.copy())
        return np.zeros_like(block)

    def reset(self) -> None:
        self.resets += 1


def test_capture_cancels_before_the_gain() -> None:
    canceller = ZeroCanceller()
    mic = capture.AudioCapture(16000, 4, device="C270", gain_db=20.0, canceller=canceller)  # type: ignore[arg-type]
    queue: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=4)
    callback = mic._frame_callback(ImmediateLoop(), queue)  # type: ignore[arg-type]
    callback(np.full((4, 1), 100, np.int16), 4, None, None)
    assert int(canceller.seen[0][0]) == 100  # the canceller got the raw block, not the gained one
    assert not queue.get_nowait().any()  # a gain of 10 on zeros is still zeros


def test_watch_sees_the_microphone_before_cancellation(fake_sd) -> None:
    fake_sd(failures=0)
    canceller = ZeroCanceller()
    mic = capture.AudioCapture(16000, 4, device="auto", canceller=canceller)  # type: ignore[arg-type]
    assert mic.watch is not None
    heard: list[int] = []
    mic.watch.record_in_use = lambda frame: heard.append(int(frame[0]))  # type: ignore[method-assign]
    queue: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=4)
    callback = mic._frame_callback(ImmediateLoop(), queue)  # type: ignore[arg-type]
    callback(np.full((4, 1), 77, np.int16), 4, None, None)
    assert heard == [77]  # the level the watch records is the microphone's, not the silenced one


def test_canceller_resets_on_microphone_change(fake_sd, monkeypatch) -> None:
    sd = fake_sd(failures=0)
    canceller = ZeroCanceller()
    names = ["Webcam C270 (Windows WASAPI)", "Cuffie (Wireless Head) (Windows WASAPI)"]
    # The n-th stream to open is on the n-th microphone (read before it opens: one device
    # per stream is recorded when the stream is built).
    monkeypatch.setattr(
        capture, "describe_device", lambda index, kind: names[min(len(sd.devices), 1)]
    )
    sd.values = (1,)
    mic = capture.AudioCapture(16000, 4, device="C270", canceller=canceller)  # type: ignore[arg-type]

    async def two_opens() -> None:
        async for _ in mic.frames():
            break
        async for _ in mic.frames():  # a new generator: the stream opens again on another one
            break

    asyncio.run(two_opens())
    assert canceller.resets == 1  # not at the first open, once at the change


def test_canceller_does_not_reset_on_the_same_microphone(fake_sd) -> None:
    sd = fake_sd(failures=0)
    canceller = ZeroCanceller()
    sd.values = (1,)
    mic = capture.AudioCapture(16000, 4, device="C270", canceller=canceller)  # type: ignore[arg-type]

    async def two_opens() -> None:
        for _ in range(2):
            async for _ in mic.frames():
                break

    asyncio.run(two_opens())
    assert canceller.resets == 0


def test_canceller_is_reset_before_the_new_stream_opens(fake_sd, monkeypatch) -> None:
    """Only the new microphone's blocks may meet the new AEC3: no block passes in between."""
    sd = fake_sd(failures=0)
    canceller = ZeroCanceller()
    names = ["Webcam C270 (Windows WASAPI)", "Cuffie (Wireless Head) (Windows WASAPI)"]
    monkeypatch.setattr(
        capture, "describe_device", lambda index, kind: names[min(len(sd.devices), 1)]
    )
    sd.values = (1,)
    resets_when_built: list[int] = []
    plain_stream = sd.InputStream

    class Spy(plain_stream):  # type: ignore[valid-type, misc]
        def __init__(self, *args, **kwargs) -> None:
            resets_when_built.append(canceller.resets)
            super().__init__(*args, **kwargs)

    sd.InputStream = Spy
    mic = capture.AudioCapture(16000, 4, device="C270", canceller=canceller)  # type: ignore[arg-type]

    async def two_opens() -> None:
        for _ in range(2):
            async for _ in mic.frames():
                break

    asyncio.run(two_opens())
    assert resets_when_built == [0, 1]  # already reset when the second stream is built


class _NoStreamOption:
    """A WasapiSettings stand-in whose private field cannot be set."""

    __slots__ = ()


class _RefusingStreamOption:
    @property
    def streamOption(self) -> int:
        return 0

    @streamOption.setter
    def streamOption(self, value: int) -> None:
        raise TypeError("read-only")


@pytest.mark.parametrize("info", [_NoStreamOption, _RefusingStreamOption])
def test_stream_settings_without_the_raw_field_log_and_go_on(
    wasapi_device, monkeypatch, caplog: pytest.LogCaptureFixture, info
) -> None:
    import sounddevice as sd

    class Settings:
        def __init__(self, auto_convert: bool = False) -> None:
            self._streaminfo = info()

    monkeypatch.setattr(sd, "WasapiSettings", Settings)
    with caplog.at_level(logging.INFO, logger=devices.__name__):
        settings = devices.stream_settings(1, raw=True)
    assert isinstance(settings, Settings)  # the stream still opens, without RAW
    assert any("RAW" in r.getMessage() for r in caplog.records)


def test_a_refused_raw_stream_reopens_without_raw_for_the_session(
    fake_sd, monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    sd = fake_sd(failures=0)
    sd.refuse_extra = True
    monkeypatch.setattr(
        capture, "describe_device", lambda index, kind: "Microfono (Logi C270 HD WebCam)"
    )
    asked: list[bool] = []

    def settings(index, raw=False):
        asked.append(raw)
        return "RAW" if raw else None

    monkeypatch.setattr(capture, "stream_settings", settings)
    mic = capture.AudioCapture(16000, 4, device="C270", raw_names=["c270"])
    with caplog.at_level(logging.INFO, logger=capture.__name__):
        frames = asyncio.run(take(1, mic))
        assert len(frames) == 1  # not deaf
        asyncio.run(take(1, mic))  # a later open does not ask for RAW again
    assert asked == [True, False, False]
    said = [r.getMessage() for r in caplog.records]
    assert len([m for m in said if "non si apre in modo RAW" in m]) == 1
    assert len([m for m in said if "solo senza il modo RAW" in m]) == 1


def test_an_unplugged_microphone_does_not_lose_its_raw(fake_sd, monkeypatch) -> None:
    """RAW and plain both fail: the webcam is missing, not refusing RAW; plugged in again, it
    opens in RAW."""
    sd = fake_sd(failures=2)
    monkeypatch.setattr(
        capture, "describe_device", lambda index, kind: "Microfono (Logi C270 HD WebCam)"
    )
    asked: list[bool] = []

    def settings(index, raw=False):
        asked.append(raw)
        return "RAW" if raw else None

    monkeypatch.setattr(capture, "stream_settings", settings)
    mic = capture.AudioCapture(16000, 4, device="C270", raw_names=["c270"])
    assert len(asyncio.run(take(1, mic))) == 1
    assert asked == [True, False, True]
    assert sd.opened == 3


def test_the_microphone_property_holds_the_last_description(fake_sd) -> None:
    fake_sd(failures=0)
    mic = capture.AudioCapture(16000, 4, device="C270")
    assert mic.microphone == ""  # nothing opened yet
    asyncio.run(take(1, mic))
    assert mic.microphone == "Webcam C270"


def test_raw_applied_only_when_the_option_went_in(wasapi_device) -> None:
    assert not devices.raw_applied(None)
    assert not devices.raw_applied(devices.stream_settings(1))
    assert devices.raw_applied(devices.stream_settings(1, raw=True))


def test_a_refused_raw_retries_the_same_wasapi_microphone_not_mme(fake_sd, monkeypatch) -> None:
    """Following Windows' microphone, a RAW refusal must not fall back to PortAudio's default
    (MME, with Windows' effects and more latency): the same one opens again without RAW."""
    sd = fake_sd(failures=0)
    sd.refuse_extra = True
    monkeypatch.setattr(
        capture, "describe_device", lambda index, kind: "Microfono (Logi C270 HD WebCam)"
    )
    monkeypatch.setattr(capture, "stream_settings", lambda index, raw=False: "RAW" if raw else None)
    mic = capture.AudioCapture(
        16000,
        4,
        device="",
        raw_names=["c270"],
        windows_default=lambda: "Microfono (Logi C270 HD WebCam)",
    )
    assert len(asyncio.run(take(1, mic))) == 1
    assert sd.devices[:2] == [1, 1]  # not [1, None]: PortAudio's default would be None

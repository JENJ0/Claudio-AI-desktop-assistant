"""AudioPlayer following Windows' default output, with a fake sounddevice stream."""

import sys
import threading
from typing import ClassVar

import numpy as np
import pytest

import claudio.audio.player as player_module
from claudio.audio.player import (
    DUCK_RAMP_S,
    REOPEN_STEP_S,
    REOPEN_WAIT_S,
    START_STEP_S,
    START_WAIT_S,
    AudioPlayer,
)

HEADSET, MONITOR = "Cuffie (Wireless Stereo Headset)", "Odyssey G80SD (NVIDIA High Definition)"
DEVICES = {HEADSET: 5, MONITOR: 7}


class FakeStream:
    opened: ClassVar[list["FakeStream"]] = []

    def __init__(self, device=None, **kwargs) -> None:
        self.device, self.written, self.closed = device, 0, False
        FakeStream.opened.append(self)

    def start(self) -> None: ...

    def write(self, audio: np.ndarray) -> None:
        self.written += len(audio)

    def stop(self) -> None: ...

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_audio(monkeypatch):
    import sounddevice as sd

    FakeStream.opened = []
    monkeypatch.setattr(sd, "OutputStream", FakeStream)
    monkeypatch.setattr(player_module, "describe_device", lambda index, kind: f"device {index}")
    monkeypatch.setattr(player_module, "stream_settings", lambda index: None)
    monkeypatch.setattr(player_module, "match_endpoint", lambda name, kind: DEVICES.get(name))
    monkeypatch.setattr(
        player_module,
        "pick_output",
        lambda spec, name: DEVICES.get(name, 1) if spec == "" else 9,
    )
    return FakeStream


def test_follows_the_windows_default_between_sentences(fake_audio, caplog) -> None:
    current = ["Cuffie (Wireless Stereo Headset)"]
    player = AudioPlayer(22050, windows_default=lambda: current[0])
    player.start()
    player.write(np.zeros(100, np.int16))
    assert [s.device for s in fake_audio.opened] == [5]

    current[0] = "Odyssey G80SD (NVIDIA High Definition)"  # changed in Windows while running
    player.write(np.zeros(100, np.int16))
    assert [s.device for s in fake_audio.opened] == [5, 7]
    assert fake_audio.opened[0].closed and fake_audio.opened[1].written == 100

    current[0] = "Altoparlanti USB (plugged in later)"  # unknown to PortAudio: stay, warn once
    with caplog.at_level("WARNING"):
        player.write(np.zeros(100, np.int16))
        player.write(np.zeros(100, np.int16))
    assert len(fake_audio.opened) == 2 and fake_audio.opened[1].written == 300
    assert sum("riavvia CLAUDIO" in r.getMessage() for r in caplog.records) == 1


def test_configured_device_is_not_moved(fake_audio) -> None:
    asked: list[int] = []

    def windows_default() -> str:
        asked.append(1)
        return "Odyssey G80SD (NVIDIA High Definition)"

    player = AudioPlayer(22050, device="Cuffie", windows_default=windows_default)
    player.start()
    player.write(np.zeros(100, np.int16))
    assert [s.device for s in fake_audio.opened] == [9] and asked == []


def test_unreadable_default_keeps_playing(fake_audio) -> None:
    player = AudioPlayer(22050, windows_default=lambda: None)  # off Windows, or Core Audio failed
    player.write(np.zeros(100, np.int16))
    player.write(np.zeros(100, np.int16))
    assert [s.device for s in fake_audio.opened] == [1] and fake_audio.opened[0].written == 200


def test_wasapi_default_that_does_not_open_falls_back(fake_audio, monkeypatch) -> None:
    import sounddevice as sd

    class Picky(FakeStream):
        def __init__(self, device=None, **kwargs) -> None:
            if device is not None:
                raise sd.PortAudioError("Invalid device")
            super().__init__(device, **kwargs)

    monkeypatch.setattr(sd, "OutputStream", Picky)
    player = AudioPlayer(22050, windows_default=lambda: "Cuffie (Wireless Stereo Headset)")
    player.start()
    player.write(np.zeros(100, np.int16))
    assert [s.device for s in fake_audio.opened] == [None]


# --- the capture re-scanning the devices restarts PortAudio under the player --------------


def not_initialized(*args) -> None:
    """What sounddevice raises between the capture's sd._terminate() and sd._initialize()."""
    import sounddevice as sd

    raise sd.PortAudioError("PortAudio not initialized [PaErrorCode -10000]")


def failing(times: int, then):
    """`then`, except that its first `times` calls find PortAudio not initialized."""
    left = [times]

    def call(*args):
        if left[0] > 0:
            left[0] -= 1
            not_initialized()
        return then(*args)

    return call


def test_portaudio_restarting_under_a_write_is_waited_for(fake_audio, monkeypatch, caplog) -> None:
    # 19/11 15:52:23: the capture re-scanned while the reply was playing
    slept: list[float] = []
    monkeypatch.setattr(player_module.time, "sleep", slept.append)
    player = AudioPlayer(22050, windows_default=lambda: HEADSET)
    player.start()
    fake_audio.opened[0].write = not_initialized  # the re-scan took the open stream away
    monkeypatch.setattr(player_module, "pick_output", failing(2, lambda spec, name: DEVICES[name]))
    samples = np.zeros(100, np.int16)
    with caplog.at_level("WARNING"):
        assert player.write(samples) is True
    assert slept == [REOPEN_STEP_S, REOPEN_STEP_S]
    assert len(fake_audio.opened) == 2 and fake_audio.opened[0].closed
    assert fake_audio.opened[-1].written == len(samples)  # the piece went out on the new stream
    assert sum("riapro il dispositivo" in r.getMessage() for r in caplog.records) == 1


def test_portaudio_that_never_comes_back_raises_after_the_wait(fake_audio, monkeypatch) -> None:
    import sounddevice as sd

    slept: list[float] = []
    monkeypatch.setattr(player_module.time, "sleep", slept.append)
    player = AudioPlayer(22050, windows_default=lambda: HEADSET)
    player.start()
    fake_audio.opened[0].write = not_initialized
    monkeypatch.setattr(player_module, "pick_output", not_initialized)
    with pytest.raises(sd.PortAudioError):
        player.write(np.zeros(100, np.int16))
    assert sum(slept) == pytest.approx(REOPEN_WAIT_S)


def test_the_windows_output_checked_while_portaudio_restarts_is_waited_for(
    fake_audio, monkeypatch
) -> None:
    monkeypatch.setattr(player_module.time, "sleep", lambda s: None)
    current = [HEADSET]
    player = AudioPlayer(22050, windows_default=lambda: current[0])
    player.start()
    current[0] = MONITOR  # changed in Windows: write() looks it up with sd.query_devices()
    monkeypatch.setattr(
        player_module, "match_endpoint", failing(1, lambda name, kind: DEVICES.get(name))
    )
    assert player.write(np.zeros(100, np.int16)) is True
    assert [s.device for s in fake_audio.opened] == [5, 7] and fake_audio.opened[1].written == 100


# --- a reply lowered while a voice talks over it (ducking) fades, never steps -------------

RATE = 10000  # a reply is queued in slices of 1000 samples
STEP = 1 / (DUCK_RAMP_S * RATE)  # the most the gain may move from one sample to the next
TRUNCATION = 2e-4  # int16 samples of 10000: each gain read back is off by less than 1e-4


class Speakers:
    """The stream: keeps every sample it is given."""

    def __init__(self) -> None:
        self.chunks: list[np.ndarray] = []

    def write(self, data: np.ndarray) -> None:
        self.chunks.append(data.copy())

    def audio(self) -> np.ndarray:
        return np.concatenate(self.chunks)


def reply_player(now: list[float] | None = None) -> tuple[AudioPlayer, Speakers]:
    """The clock stands still unless `now` moves it: the stream never runs dry."""
    clock = now if now is not None else [0.0]
    player = AudioPlayer(RATE, device=0, clock=lambda: clock[0])
    speakers = Speakers()
    player._stream = speakers
    return player, speakers


def test_lowering_a_reply_fades_instead_of_stepping() -> None:
    """The volume dropped from 1 to 0.3 (-10.5 dB) at a slice edge when a voice started."""
    player, speakers = reply_player()
    cancel = threading.Event()
    player.write(np.full(1000, 10000, np.int16), cancel=cancel)
    player.gain = 0.3  # a voice starts over the reply
    player.write(np.full(2000, 10000, np.int16), cancel=cancel)
    gains = speakers.audio() / 10000
    assert (gains[:1000] == 1.0).all() and gains[1000] < 1.0  # it starts at the next slice
    assert np.abs(np.diff(gains)).max() <= STEP + TRUNCATION
    down = 1000 + round(0.7 * DUCK_RAMP_S * RATE) + 1  # a swing of 0.7 takes 56 ms
    assert (gains[down:] == 0.3).all()


def test_at_full_volume_a_reply_is_untouched() -> None:
    """Bit for bit, also once a duck is over; and a fade never overflows int16."""
    speech = np.random.default_rng(7).integers(-32768, 32768, 3000).astype(np.int16)
    speech[:2] = (-32768, 32767)
    player, speakers = reply_player()
    cancel = threading.Event()
    player.write(speech, cancel=cancel)
    assert np.array_equal(speakers.audio(), speech)
    player.gain = 0.3
    player.write(speech, cancel=cancel)
    player.gain = 1.0  # "not for me": back up, fading
    player.write(speech, cancel=cancel)
    faded = speakers.audio()[3000:].astype(np.int32)
    original = np.tile(speech, 2).astype(np.int32)
    assert (np.abs(faded) <= np.abs(original)).all() and (faded * original >= 0).all()
    speakers.chunks.clear()
    player.write(speech, cancel=cancel)
    player.gain = 2.0  # never louder than the voice was made
    player.write(speech, cancel=cancel)
    assert np.array_equal(speakers.audio(), np.tile(speech, 2))


def test_beeps_are_never_lowered() -> None:
    player, speakers = reply_player()
    player.gain = 0.3
    beep = np.full(1500, 8000, np.int16)
    player.write(beep)  # no cancel: a beep, in one piece
    assert np.array_equal(speakers.audio(), beep)


@pytest.mark.parametrize(("ramp_s", "pieces"), [(DUCK_RAMP_S, [200] * 4), (0.25, [3000])])
def test_a_fade_goes_on_from_where_the_last_slice_left_it(
    monkeypatch, ramp_s: float, pieces: list[int]
) -> None:
    """Qwen3-TTS hands a sentence over in pieces shorter than the fade; a fade longer than one
    slice carries on in the next. Either way it never starts over nor jumps."""
    monkeypatch.setattr(player_module, "DUCK_RAMP_S", ramp_s)
    player, speakers = reply_player()
    cancel = threading.Event()
    player.write(np.full(300, 10000, np.int16), cancel=cancel)
    player.gain = 0.3
    for n in pieces:
        player.write(np.full(n, 10000, np.int16), cancel=cancel)
    gains = speakers.audio() / 10000
    assert np.abs(np.diff(gains)).max() <= 1 / (ramp_s * RATE) + TRUNCATION
    fading = int(((gains > 0.3) & (gains < 1.0)).sum())
    assert abs(fading - 0.7 * ramp_s * RATE) <= 2 and gains[-1] == 0.3


@pytest.mark.parametrize("gain", [1.0, 0.3])
def test_after_a_silence_the_volume_asked_applies_at_once(gain: float) -> None:
    """A reply cut halfway through a fade never makes the next one start lowered: with
    nothing playing there is no sound for the volume to jump in."""
    now = [0.0]
    player, speakers = reply_player(now)
    cancel = threading.Event()
    player.write(np.full(1000, 10000, np.int16), cancel=cancel)
    player.gain = 0.3
    player.write(np.full(300, 10000, np.int16), cancel=cancel)  # cut on the way down
    player.gain = gain  # full volume for the next reply (speak), or lowered in a pause
    now[0] += 1.0  # what was queued has come out: silence
    speakers.chunks.clear()
    player.write(np.full(1000, 10000, np.int16), cancel=cancel)
    assert (speakers.audio() == int(10000 * gain)).all()


class SlowAudio:
    """Windows just after the login: no output until PortAudio has looked `after` times more."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, after: int) -> None:
        import sounddevice as sd

        self.looks, self.waited, self.initialized = 0, 0.0, True

        def stream(**kwargs) -> FakeStream:
            assert self.initialized
            self.waited += 0.001  # a try takes time too
            if self.looks < after:
                raise sd.PortAudioError("Error querying device -1")
            return FakeStream(**kwargs)

        monkeypatch.setattr(sd, "OutputStream", stream)
        monkeypatch.setattr(sd, "_terminate", lambda: setattr(self, "initialized", False))
        monkeypatch.setattr(sd, "_initialize", self._look)

    def _look(self) -> None:
        self.looks, self.initialized = self.looks + 1, True

    def sleep(self, seconds: float) -> None:
        self.waited += seconds


def test_at_the_login_an_output_not_there_yet_is_waited_for(fake_audio, monkeypatch, caplog):
    caplog.set_level("INFO")
    audio = SlowAudio(monkeypatch, after=3)
    player = AudioPlayer(22050, windows_default=lambda: None)
    player.start_when_there(sleep=audio.sleep, clock=lambda: audio.waited)
    player.write(np.zeros(100, np.int16))
    assert fake_audio.opened[-1].written == 100
    assert audio.waited == pytest.approx(3 * START_STEP_S, abs=0.1)
    assert sum("aspetto" in r.getMessage() for r in caplog.records) == 1  # not one a try


def test_an_output_that_never_comes_is_an_error_like_before(fake_audio, monkeypatch) -> None:
    import sounddevice as sd

    audio = SlowAudio(monkeypatch, after=10**6)
    player = AudioPlayer(22050, windows_default=lambda: None)
    with pytest.raises(sd.PortAudioError):
        player.start_when_there(sleep=audio.sleep, clock=lambda: audio.waited)
    assert audio.waited == pytest.approx(START_WAIT_S, abs=START_STEP_S)


def test_an_output_already_there_is_not_waited_for(fake_audio, monkeypatch) -> None:
    audio = SlowAudio(monkeypatch, after=0)
    AudioPlayer(22050, windows_default=lambda: None).start_when_there(sleep=audio.sleep)
    assert audio.waited < START_STEP_S and not audio.looks


EARLY_SOUNDDEVICE = """
from pathlib import Path

class PortAudioError(Exception): ...

tries = Path(__file__).with_name("tries")
tries.write_text(tries.read_text() + "x" if tries.exists() else "x")
if len(tries.read_text()) < 3:
    raise PortAudioError("Error initializing PortAudio")

class OutputStream:
    def __init__(self, **kwargs): ...
    def start(self): ...
"""


def test_portaudio_that_does_not_even_start_is_waited_for(monkeypatch, tmp_path) -> None:
    """It starts as `sounddevice` is imported, and at the login this is the first import."""
    (tmp_path / "sounddevice.py").write_text(EARLY_SOUNDDEVICE, "utf-8")
    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setattr(player_module, "describe_device", lambda index, kind: "")
    monkeypatch.setattr(player_module, "stream_settings", lambda index: None)
    monkeypatch.setattr(player_module, "pick_output", lambda spec, name: 1)
    slept: list[float] = []
    player = AudioPlayer(22050, windows_default=lambda: None)
    player.start_when_there(sleep=slept.append)
    assert slept == [START_STEP_S] * 2
    monkeypatch.delitem(sys.modules, "sounddevice")


def test_an_output_chosen_by_name_is_waited_for_too(fake_audio, monkeypatch) -> None:
    audio, looks = SlowAudio(monkeypatch, after=0), []

    def pick(spec, name) -> int:
        looks.append(spec)
        if len(looks) < 3:
            raise ValueError("Nessun dispositivo 'Odyssey'")
        return 7

    monkeypatch.setattr(player_module, "pick_output", pick)
    AudioPlayer(22050, device="Odyssey").start_when_there(sleep=audio.sleep)
    assert fake_audio.opened[-1].device == 7 and audio.looks == 2

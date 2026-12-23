"""scripts/prova_m.py: the recording of prova M (echo, TV, answers over the question)."""

from __future__ import annotations

import itertools
import json
import subprocess
import sys
import threading
import time
import types
import wave
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from claudio.audio import capture
from claudio.audio.devices import microphone_key
from claudio.audio.earcons import make_earcons
from claudio.config import PROJECT_ROOT, load_settings
from claudio.safety.confirmation import ASK_LEVEL_2, ASK_LEVEL_3
from claudio.tts.eleven_cache import TakeCache, eleven_profile

SCRIPTS = PROJECT_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import prova_m  # noqa: E402

RATE = 16000
BLOCK = 1280  # 80 ms, as Claudio's capture
BLOCK_S = BLOCK / RATE


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def feed(mic: prova_m.MicLog, clock: Clock, blocks: int, skip: int | None = None) -> None:
    """The capture delivering `blocks` frames in real time; `skip` is lost on the way."""
    for k in range(blocks):
        clock.now += BLOCK_S
        if k != skip:
            mic.add(np.full(BLOCK, k, dtype=np.int16))


class FakePlayer:
    """Blocks in write like AudioPlayer, while the microphone keeps delivering on the same
    clock; queued_s() as AudioPlayer counts it."""

    sample_rate = 24000
    _latency_s = 0.05

    def __init__(self, clock: Clock, mic: prova_m.MicLog, blocks_per_write: list[int]) -> None:
        self.clock = clock
        self.mic = mic
        self.blocks = blocks_per_write
        self.writes: list[tuple[np.ndarray, int | None, threading.Event | None]] = []
        self.ends_at = 0.0

    def write(
        self,
        audio: np.ndarray,
        sample_rate: int | None = None,
        cancel: threading.Event | None = None,
    ) -> bool:
        self.writes.append((audio, sample_rate, cancel))
        rate = sample_rate or self.sample_rate
        self.ends_at = max(self.ends_at, self.clock()) + len(audio) / rate
        feed(self.mic, self.clock, self.blocks.pop(0))
        return True

    def queued_s(self) -> float:
        return max(self.ends_at + self._latency_s - self.clock(), 0.0)


def turn_setup(blocks_per_write: list[int]) -> tuple[prova_m.MicLog, FakePlayer]:
    clock = Clock()
    mic = prova_m.MicLog(RATE, BLOCK, clock)
    feed(mic, clock, 2)  # the part started before the question
    return mic, FakePlayer(clock, mic, blocks_per_write)


QUESTION = np.full(24000, 1000, dtype=np.int16)  # 1 s at 24 kHz
BEEP = make_earcons(24000, 0.25)["wake"]


async def test_play_turn_counts_in_mic_samples() -> None:
    mic, player = turn_setup([10, 1])

    play = await prova_m.play_turn(player, BEEP, QUESTION, mic, text=ASK_LEVEL_2, answer="sì")

    assert play.text == ASK_LEVEL_2
    assert play.answer == "sì"
    assert play.write_at == 2 * BLOCK
    assert play.handed_at == 12 * BLOCK  # the samples received when write returned
    # Read right after the question's write: 1 s from 0.16 s, plus latency, at 0.96 s.
    assert play.queued_s == pytest.approx(0.16 + 1.0 + 0.05 - 0.96)
    assert play.beep_handed_at == 13 * BLOCK
    assert play.beep_queued_s == pytest.approx(player.queued_s())  # nothing moved since
    assert play.latency_s == 0.05


async def test_beep_follows_the_question() -> None:
    mic, player = turn_setup([10, 1])

    await prova_m.play_turn(player, BEEP, QUESTION, mic)

    (question, q_rate, q_cancel), (beep, b_rate, b_cancel) = player.writes
    assert np.array_equal(question, QUESTION)
    assert q_rate == 24000
    assert isinstance(q_cancel, threading.Event)  # sliced like a reply, never cancelled
    assert not q_cancel.is_set()
    assert np.array_equal(beep, make_earcons(player.sample_rate, 0.25)["wake"])
    assert (b_rate, b_cancel) == (None, None)  # whole, as speaker.beep writes it


def test_a_dropped_block_is_a_gap() -> None:
    clock = Clock()
    whole = prova_m.MicLog(RATE, BLOCK, clock)
    feed(whole, clock, 20)
    assert not whole.gaps()
    assert whole.expected == whole.samples == 20 * BLOCK

    clock = Clock()
    dropped = prova_m.MicLog(RATE, BLOCK, clock)
    feed(dropped, clock, 20, skip=10)
    assert dropped.gaps()
    assert dropped.expected - dropped.samples == BLOCK

    clock = Clock()
    overflowed = prova_m.MicLog(RATE, BLOCK, clock)
    feed(overflowed, clock, 20)
    overflowed.overflows = 1
    assert overflowed.gaps()


def test_a_microphone_gone_quiet_before_the_end_is_a_gap() -> None:
    """Every turn after it would be dated by a count that no longer moves."""
    clock = Clock()
    mic = prova_m.MicLog(RATE, BLOCK, clock)
    feed(mic, clock, 20)
    clock.now += 3 * BLOCK_S  # no frame since: the headset dropped out
    mic.stop()

    assert mic.gaps()
    assert mic.expected - mic.samples == 3 * BLOCK


def test_late_frames_are_not_a_gap() -> None:
    """A frame can arrive late (a burst at start, a busy loop), never early; the part may
    end while the next block is still being heard."""
    clock = Clock()
    mic = prova_m.MicLog(RATE, BLOCK, clock)
    clock.now = 2 * BLOCK_S  # the first two frames come together
    mic.add(np.zeros(BLOCK, dtype=np.int16))
    mic.add(np.zeros(BLOCK, dtype=np.int16))
    feed(mic, clock, 17)
    clock.now += BLOCK_S + 0.02  # the last one 20 ms late
    mic.add(np.zeros(BLOCK, dtype=np.int16))
    clock.now += BLOCK_S
    mic.stop()

    assert not mic.gaps()


def test_wav_and_json_round_trip(tmp_path: Path) -> None:
    clock = Clock()
    mic = prova_m.MicLog(RATE, BLOCK, clock)
    feed(mic, clock, 5)
    play = prova_m.Play(
        text=ASK_LEVEL_3,
        answer=None,
        write_at=1280,
        handed_at=20480,
        queued_s=0.31,
        beep_handed_at=21760,
        beep_queued_s=0.18,
        latency_s=0.04,
    )

    prova_m.save_part(
        tmp_path,
        "eco-cuffie",
        mic,
        [play],
        input_name="Microfono (X)",
        output_name="Cuffie (Y)",
        gain_db=9.5,
    )

    with wave.open(str(tmp_path / "eco-cuffie.wav"), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, RATE)
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    assert np.array_equal(pcm, np.concatenate(mic.frames))  # no gain, no gap
    assert json.loads((tmp_path / "eco-cuffie.json").read_text(encoding="utf-8")) == {
        "input": "Microfono (X)",
        "output": "Cuffie (Y)",
        "gain_db": 9.5,
        "rate": RATE,
        "received": 5 * BLOCK,
        "expected": 5 * BLOCK,
        "overflows": 0,
        "peak_dbfs": mic.peak_dbfs,
        "plays": [asdict(play)],
    }


def test_a_part_run_again_keeps_the_previous_take(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """eco-monitor typed instead of eco-cuffie must not cost the user the good take."""

    def save(take: int) -> None:
        clock = Clock()
        mic = prova_m.MicLog(RATE, BLOCK, clock)
        clock.now = BLOCK_S
        mic.add(np.full(BLOCK, take, dtype=np.int16))
        prova_m.save_part(
            tmp_path, "eco-monitor", mic, [], input_name=str(take), output_name="", gain_db=0.0
        )

    for take in (1, 2, 3):
        save(take)

    def taken(name: str) -> tuple[str, int]:
        events = json.loads((tmp_path / f"{name}.json").read_text(encoding="utf-8"))
        with wave.open(str(tmp_path / f"{name}.wav"), "rb") as wav:
            first = int(np.frombuffer(wav.readframes(1), dtype="<i2")[0])
        return events["input"], first

    assert taken("eco-monitor") == ("3", 3)
    assert taken("eco-monitor.prev") == ("2", 2)  # the older .prev is replaced
    assert "eco-monitor.prev.wav" in capsys.readouterr().out

    # A run cut between the WAV and the JSON leaves the WAV alone: the .prev pair must not
    # mix it with the JSON of the take before.
    (tmp_path / "eco-monitor.json").unlink()
    save(4)
    with wave.open(str(tmp_path / "eco-monitor.prev.wav"), "rb") as wav:
        assert int(np.frombuffer(wav.readframes(1), dtype="<i2")[0]) == 3
    assert not (tmp_path / "eco-monitor.prev.json").exists()
    assert taken("eco-monitor") == ("4", 4)


def tone_part(dbfs: float) -> prova_m.MicLog:
    clock = Clock()
    mic = prova_m.MicLog(RATE, BLOCK, clock)
    amplitude = 32768 * 10 ** (dbfs / 20)
    t = np.arange(BLOCK * 10) / RATE
    sine = np.round(amplitude * np.sin(2 * np.pi * 1000 * t)).astype(np.int16)
    for frame in np.split(sine, 10):
        clock.now += BLOCK_S
        mic.add(frame)
    return mic


def test_a_silent_part_warns_and_a_heard_one_does_not(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The dry run of 16/11 recorded a 1 LSB peak: headset off or its gate shut."""
    heard = tone_part(-20.0)
    silent = tone_part(-200.0)  # all zeros
    assert heard.peak_dbfs == pytest.approx(-20.0, abs=0.1)
    assert silent.peak_dbfs == -120.0

    prova_m.report_peak("risposte", heard.peak_dbfs)
    out = capsys.readouterr().out
    assert "Picco del microfono: -20.0 dBFS" in out
    assert "quasi niente" not in out

    # Nobody speaks in the echo and TV parts: the headset's gate may shut on them, a result.
    for part in ("eco-monitor", "tv"):
        prova_m.report_peak(part, silent.peak_dbfs)
        out = capsys.readouterr().out
        assert "quasi niente" in out
        assert "gate" in out and "vai avanti" in out

    # The user speaks in the answers part: silence there is a deaf microphone, never a result.
    prova_m.report_peak("risposte", silent.peak_dbfs)
    out = capsys.readouterr().out
    assert "quasi niente" in out
    assert "gate" not in out and "rifai la parte" in out


class ThreadedSd(types.ModuleType):
    """PortAudio's side of AudioCapture: a thread of its own calls the callback every block,
    whatever the event loop is doing."""

    class PortAudioError(Exception):
        pass

    def __init__(self, block: int, period_s: float) -> None:
        super().__init__("sounddevice")

        class InputStream:
            def __init__(self, callback: Callable[..., None], **kwargs: object) -> None:
                self.callback = callback
                self.closing = threading.Event()
                self.thread = threading.Thread(target=self.run, daemon=True)

            def __enter__(self) -> InputStream:
                self.thread.start()
                return self

            def run(self) -> None:
                due = time.perf_counter()
                for n in itertools.count():
                    due += period_s
                    if self.closing.wait(max(due - time.perf_counter(), 0.0)):
                        return
                    self.callback(np.full((block, 1), n, np.int16), block, None, None)

            def __exit__(self, *exc: object) -> None:
                self.closing.set()
                self.thread.join()

        self.InputStream = InputStream


class SlowPlayer:
    """write blocks its worker thread for as long as the sound lasts, as a full stream does."""

    sample_rate = 24000
    _latency_s = 0.0

    def write(
        self,
        audio: np.ndarray,
        sample_rate: int | None = None,
        cancel: threading.Event | None = None,
    ) -> bool:
        time.sleep(len(audio) / (sample_rate or self.sample_rate))
        return True

    def queued_s(self) -> float:
        return 0.0


async def test_the_microphone_is_read_while_the_question_plays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real AudioCapture over a fake PortAudio thread: while a write blocks for about four
    blocks, every frame still reaches the WAV."""
    monkeypatch.setitem(sys.modules, "sounddevice", ThreadedSd(BLOCK, BLOCK_S))
    monkeypatch.setattr(capture, "pick_device", lambda spec, kind, default=None: 1)
    monkeypatch.setattr(capture, "describe_device", lambda index, kind: "Microfono (finto)")
    monkeypatch.setattr(capture, "stream_settings", lambda index, raw=False: None)
    # A queue of two frames: a loop blocked by one write (four blocks) would drop some.
    microphone = capture.AudioCapture(RATE, BLOCK, prova_m.MICROPHONE, queue_size=2)
    mic = prova_m.MicLog(RATE, BLOCK)
    turns = [prova_m.Turn(ASK_LEVEL_2, None)] * 2
    questions = {ASK_LEVEL_2: np.zeros(7200, dtype=np.int16)}  # 0.3 s at 24 kHz

    plays = await prova_m.record(microphone, mic, SlowPlayer(), BEEP, turns, questions, (0.1, 0.1))
    mic.overflows = microphone.overflows

    assert mic.clock is time.perf_counter  # monotonic ticks in 15.6 ms steps on Windows
    assert len(plays) == 2
    assert all(play.handed_at > play.write_at for play in plays)  # heard during the write
    assert [int(frame[0]) for frame in mic.frames] == list(range(len(mic.frames)))
    assert mic.overflows == 0
    assert not mic.gaps()


def test_run_part_plays_the_wake_beep_on_the_named_microphone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = load_settings(data_dir=tmp_path)
    seen: dict[str, object] = {}

    class Player:
        sample_rate = 24000
        output_name = "Odyssey G80SD (finto)"

        def __init__(self, rate: int, device: str | int) -> None:
            seen["player"] = (rate, device)

        def start(self) -> None:
            pass

        def close(self) -> None:
            pass

    class Capture:
        overflows = 0

        def __init__(self, rate: int, block: int, device: str, gain_db: float) -> None:
            seen["capture"] = (device, gain_db)

    async def record(*args: object) -> list[prova_m.Play]:
        seen["beep"] = args[3]
        return []

    monkeypatch.setattr(prova_m, "AudioPlayer", Player)
    monkeypatch.setattr(prova_m, "AudioCapture", Capture)
    monkeypatch.setattr(prova_m, "record", record)
    monkeypatch.setattr(prova_m, "find_microphone", lambda: 3)
    monkeypatch.setattr(prova_m, "describe_device", lambda index, kind: f"{kind} {index}")
    monkeypatch.setattr(prova_m, "load_question", lambda s, text: np.zeros(10, dtype=np.int16))

    # Nothing heard (no frame): warned, yet the verdict and the exit code stay.
    assert prova_m.run_part(settings, "eco-monitor", tmp_path / "out", 1) == 0
    out = capsys.readouterr().out
    assert "Picco del microfono: -120.0 dBFS" in out
    assert "quasi niente" in out
    assert "senza buchi" in out

    wake = make_earcons(24000, settings.audio.beep_volume)["wake"]
    assert np.array_equal(seen["beep"], wake)
    assert seen["capture"] == ("Wireless Stereo Headset", 0)  # by name, no gain
    assert seen["player"] == (settings.audio.output_sample_rate, settings.audio.output_device)
    saved = json.loads((tmp_path / "out" / "eco-monitor.json").read_text(encoding="utf-8"))
    assert saved["output"] == "Odyssey G80SD (finto)"  # the device the player really opened


def test_load_question_from_the_cache_or_stop(tmp_path: Path) -> None:
    settings = load_settings(data_dir=tmp_path)
    take = np.arange(4800, dtype=np.int16)
    TakeCache(tmp_path / "eleven_cache", eleven_profile(settings.tts)).save(
        ASK_LEVEL_2, take, 24000
    )

    assert np.array_equal(prova_m.load_question(settings, ASK_LEVEL_2), take)
    with pytest.raises(SystemExit, match="--prepara"):
        prova_m.load_question(settings, ASK_LEVEL_3)


def test_the_answers_keep_the_users_order_and_their_question() -> None:
    turns = prova_m.part_turns("risposte")

    assert [t.answer for t in turns] == [
        "sì", "sì", "confermo", "non confermo", "sì", "sì", "confermo", "sì", "non confermo", "sì",
    ]  # fmt: skip
    assert all(t.text == (ASK_LEVEL_2 if t.answer == "sì" else ASK_LEVEL_3) for t in turns)
    echo = prova_m.part_turns("eco-monitor")
    assert [t.text for t in echo] == [ASK_LEVEL_2] * 6 + [ASK_LEVEL_3] * 6
    assert all(t.answer is None for t in echo)
    assert prova_m.part_turns("tv") == []


def test_saved_gain_is_autogains(tmp_path: Path) -> None:
    """The gain AutoGain saved for this microphone, under the key it saves it with."""
    settings = load_settings(data_dir=tmp_path, audio={"auto_gain": True, "input_gain_db": 0.0})
    name = "Microfono (Wireless Stereo Headset) (Windows WASAPI)"
    level = {microphone_key(name): 14.0, "Microfono (C270 HD WEBCAM)": 3.0}
    (tmp_path / "audio_level.json").write_text(json.dumps(level), encoding="utf-8")

    assert prova_m.saved_gain_db(settings, name) == 14.0


def test_script_imports_no_action_or_brain() -> None:
    """In a fresh interpreter: the suite has imported them all already."""
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import prova_m; "
        "bad = ('claudio.actions', 'claudio.brain', 'claudio.pc', 'pywinauto'); "
        "print([m for m in sys.modules if m in bad or m.startswith(tuple(b + '.' for b in bad))])"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, str(SCRIPTS)],
        capture_output=True,
        text=True,
        check=True,
        cwd=PROJECT_ROOT,
    )

    assert done.stdout.strip() == "[]"

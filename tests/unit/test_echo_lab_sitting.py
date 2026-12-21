"""Tests for tools/echo_lab/sitting.py: no audio device is opened and nothing is played. The
captures, the speakers, the process list and the keyboard are fakes."""

import json
import sys
import threading
import wave
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from claudio.config import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from echo_lab import sitting
from echo_lab.sitting import (
    RATE,
    Item,
    Speakers,
    build_playlist,
    choose_microphone,
    claudio_is_running,
    dry_run,
    duck_for_pair,
    ensure_claudio_closed,
    ensure_no_ducking,
    initial_record,
    jack_texts,
    modes_to_open,
    pick_microphone,
    played_track,
    read_answers,
    read_ducking_preference,
    record_echo,
    record_phrases,
    replies_without_text,
    scaled_to_rms,
    sitting_folder_name,
    to_16k_mono,
    total_seconds,
)

BASE_PROCESSES = [(100, "python.exe", ["python", "-m", "pytest"])]


def reply(seconds: float, value: float) -> np.ndarray:
    return np.full(int(seconds * RATE), value, dtype=np.float32)


def small_playlist(seed: int = 1, duck: float = 0.5) -> list[Item]:
    replies = [("uno", reply(0.1, 0.4)), ("due", reply(0.2, 0.2)), (None, reply(0.3, 0.1))]
    beeps = [reply(0.05, 0.3), reply(0.05, 0.6)]
    return build_playlist(replies, beeps, reply(1.0, 0.1), reply(1.0, 0.2), duck, seed)


def of_kind(items: list[Item], kind: str) -> list[Item]:
    return [item for item in items if item.kind == kind]


# --- the playlist ---------------------------------------------------------------------------


def test_playlist_plays_every_reply_full_then_ducked() -> None:
    replies = of_kind(small_playlist(duck=0.5), "reply")

    assert len(replies) == 3 * 4  # each reply: full twice, ducked twice
    for source in {r.source for r in replies}:
        gains = [r.gain for r in replies if r.source == source]
        assert gains == [1.0, 0.5, 1.0, 0.5]
    # one pass = all replies full, then the same replies ducked, in the same order; twice
    order = [r.source for r in replies]
    pass_one, pass_two = order[:6], order[6:]
    assert pass_one == pass_two
    assert pass_one[:3] == pass_one[3:]
    assert [r.gain for r in replies[:6]] == [1.0] * 3 + [0.5] * 3
    # the samples are the audio as played: the gain is already in them
    ducked = next(r for r in replies if r.gain == 0.5 and r.text == "uno")
    assert float(ducked.samples[0]) == pytest.approx(0.2)
    assert [r.text for r in replies if r.source == "reply-2"] == [None] * 4


def test_playlist_is_the_same_for_the_same_seed() -> None:
    many = [(f"r{i}", reply(0.05, 0.1)) for i in range(12)]

    def order(seed: int) -> list[str]:
        items = build_playlist(many, [], reply(0.1, 0.1), reply(0.1, 0.1), 0.3, seed)
        return [i.source for i in of_kind(items, "reply")]

    assert order(7) == order(7)
    assert order(7) != order(8)


def test_playlist_parts_and_silences() -> None:
    items = small_playlist()

    assert items[0].kind == "silence" and items[0].start_s == 0
    assert len(items[0].samples) == 30 * RATE
    assert [i.kind for i in items if i.kind != "silence"] == (
        ["reply"] * 12 + ["beep"] * 2 + ["music", "video"]
    )
    # 0.25 s after every reply, 1 s between beeps, 2 s between the parts
    after_reply = items[items.index(of_kind(items, "reply")[0]) + 1]
    assert (after_reply.kind, len(after_reply.samples)) == ("silence", int(0.25 * RATE))
    first_beep = of_kind(items, "beep")[0]
    between_beeps = items[items.index(first_beep) + 1]
    assert len(between_beeps.samples) == 1 * RATE
    music = of_kind(items, "music")[0]
    assert len(items[items.index(music) - 1].samples) == 2 * RATE
    assert items[-1].kind == "video"
    # every item starts where the one before ends
    for before, after in pairwise(items):
        assert after.start_s == pytest.approx(before.start_s + len(before.samples) / RATE)
    assert total_seconds(items) == pytest.approx(items[-1].start_s + 1.0)


def test_played_track_puts_items_at_their_start() -> None:
    items = [
        Item("silence", "silence", None, 1.0, 0.0, np.zeros(RATE, dtype=np.float32)),
        Item("beep", "beep-0", None, 1.0, 1.0, reply(0.5, 0.25)),
        Item("reply", "reply-0", "x", 0.5, 2.0, reply(0.5, 0.125)),
    ]

    track = played_track(items, 3.0)

    assert track.dtype == np.float32 and len(track) == 3 * RATE
    assert float(np.abs(track[: RATE - 1]).max()) == 0
    assert track[RATE] == pytest.approx(0.25) and track[RATE + RATE // 2 - 1] == pytest.approx(0.25)
    assert track[RATE + RATE // 2] == 0
    assert track[2 * RATE] == pytest.approx(0.125)  # gain already inside, not applied twice
    assert len(played_track(items, 2.25)) == int(2.25 * RATE)  # cut: what is left is dropped


def test_scaled_to_rms_matches_the_level_and_keeps_the_peak_below_one() -> None:
    quiet = np.sin(np.linspace(0, 200, 16000)).astype(np.float32) * 0.01
    scaled, gain = scaled_to_rms(quiet, target_rms=0.05, max_peak=0.98)
    assert float(np.sqrt(np.mean(scaled**2))) == pytest.approx(0.05, rel=1e-3)
    assert gain == pytest.approx(0.05 / float(np.sqrt(np.mean(quiet**2))), rel=1e-3)

    spiky = np.zeros(16000, dtype=np.float32)
    spiky[0] = 0.5
    capped, gain = scaled_to_rms(spiky, target_rms=0.2, max_peak=0.98)
    assert float(np.abs(capped).max()) == pytest.approx(0.98)

    assert scaled_to_rms(np.zeros(10, dtype=np.float32), 0.1, 0.98)[1] == 0.0  # silence: no gain


# --- the duck volume, the processes, the choice of the microphone ----------------------------


def test_duck_follows_the_first_pair_in_use() -> None:
    pairs = [("webcam", "odyssey", 0.15), ("headset", "headset", 0.4)]

    assert (
        duck_for_pair("Microfono (Logi C270 HD WebCam)", "Odyssey G80SD (NVIDIA)", pairs, 0.3)
        == 0.15
    )
    assert (
        duck_for_pair("Microfono (2- Wireless Stereo Headset)", "Headset (2- X)", pairs, 0.3) == 0.4
    )
    assert duck_for_pair("Microfono (Logi C270 HD WebCam)", "Headset (2- X)", pairs, 0.3) == 0.3
    assert duck_for_pair("", "Odyssey", pairs, 0.3) == 0.3


def test_sitting_refuses_while_claudio_runs() -> None:
    running = [*BASE_PROCESSES, (200, "python.exe", ["python", "-m", "claudio"])]

    assert claudio_is_running(running, ignore=set()) is True
    with pytest.raises(SystemExit, match="Claudio"):
        ensure_claudio_closed(running, ignore=set())
    ensure_claudio_closed(BASE_PROCESSES, ignore=set())  # nothing to refuse

    assert claudio_is_running([(300, "python.exe", ["python", "-m", "claudio.app"])], set())
    assert claudio_is_running([(301, "claudio.exe", ["C:\\x\\.venv\\Scripts\\claudio.exe"])], set())
    assert claudio_is_running([(302, "claudio", ["claudio", "--ui"])], set())
    # this process and its parents never count, even if a parent is `uv run claudio`-like
    assert not claudio_is_running([(200, "claudio.exe", ["claudio"])], ignore={200})


def test_an_editor_tool_in_the_project_venv_is_not_claudio() -> None:
    path = r"C:\Users\the user\Desktop\PROGETTI\CLAUDIO\Claudio-AI-desktop-assistant"
    editor = [
        (400, "python.exe", [f"{path}\\.venv\\Scripts\\python.exe", "-m", "mypy.dmypy", "run"]),
        (401, "python.exe", [f"{path}\\.venv\\Scripts\\python.exe", f"{path}\\tools\\x.py"]),
        (402, "node.exe", ["node", f"{path}\\server.js"]),
    ]

    assert claudio_is_running(editor, ignore=set()) is False


def test_choose_microphone_asks_until_the_number_is_valid() -> None:
    names = ["Microfono (A)", "Microfono (B)"]
    answers = iter(["", "x", "3", "2"])
    shown: list[str] = []

    chosen = choose_microphone(names, lambda prompt: next(answers), shown.append)

    assert chosen == "Microfono (B)"
    assert any("1" in line and "Microfono (A)" in line for line in shown)


def test_pick_microphone_uses_the_option_then_claudios_name_then_asks() -> None:
    names = ["Microfono (Logi C270 HD WebCam)", "Microfono (2- Wireless Stereo Headset)"]

    def never(_: str) -> str:
        raise AssertionError("must not ask")

    assert pick_microphone(names[1], "auto", names, never) == names[1]
    assert pick_microphone(None, names[0], names, never) == names[0]
    assert pick_microphone(None, "auto", names, lambda _: "2") == names[1]
    assert pick_microphone(None, "", names, lambda _: "1") == names[0]
    assert pick_microphone(None, 3, names, lambda _: "1") == names[0]
    with pytest.raises(SystemExit, match="Logi"):
        pick_microphone("Microfono (altro)", "auto", names, never)


def test_modes_to_open_follow_the_probe() -> None:
    def entry(raw: bool, aec: bool, communications: bool = True) -> dict[str, Any]:
        def stream(opened: bool, samples: int) -> dict[str, Any]:
            return {"opened": opened, "samples": samples}

        return {
            "name": "m",
            "windows_aec": aec,
            "streams": {
                "default": stream(True, 100),
                "raw": stream(raw, 100 if raw else 0),
                "communications": stream(communications, 100),
            },
        }

    assert modes_to_open(entry(True, True)) == ["default", "raw", "communications", "loopback"]
    assert modes_to_open(entry(False, True)) == ["default", "communications", "loopback"]
    assert modes_to_open(entry(True, False)) == ["default", "raw", "loopback"]
    assert modes_to_open(entry(True, True, communications=False)) == ["default", "raw", "loopback"]
    silent = entry(True, False)
    silent["streams"]["raw"]["samples"] = 0  # opened but nothing came
    assert modes_to_open(silent) == ["default", "loopback"]


def test_answers_file_is_twenty_phrases_from_the_safety_phrases() -> None:
    rows = read_answers(PROJECT_ROOT / "tools" / "echo_lab" / "answers.tsv")
    safety = (PROJECT_ROOT / "scripts" / "safety_phrases.tsv").read_text(encoding="utf-8")
    safety_rows = {tuple(line.split("\t")[:3]) for line in safety.splitlines() if "\t" in line}

    assert len(rows) == 20
    assert [
        sum(group == g for _, _, group in rows) for g in ("yes", "twin", "rewrite", "offtopic")
    ] == [
        8,
        6,
        3,
        3,
    ]
    assert all(row in safety_rows for row in rows)


# --- recording ------------------------------------------------------------------------------


class FakeCapture:
    """Gives `chunk` samples at each read; after `fail_after` reads it raises, like a stream
    that stopped midway."""

    def __init__(self, value: int = 100, fail_after: int | None = None, chunk: int = 160) -> None:
        self.value, self.fail_after, self.chunk = value, fail_after, chunk
        self.reads = 0
        self.started = self.closed = False
        self.started_at = 0.0
        self.converted = False
        self.discontinuities = 0
        self.clock_source = "qpc"
        self._lock = threading.Lock()

    def start(self) -> None:
        self.started = True
        self.started_at = 123.5

    def read(self) -> np.ndarray:
        with self._lock:
            self.reads += 1
            if self.fail_after is not None and self.reads > self.fail_after:
                raise OSError("dispositivo scollegato")
        return np.full(self.chunk, self.value, dtype=np.int16)

    def close(self) -> None:
        self.closed = True


class FakeSpeakers:
    def __init__(self, polls_until_end: int | None) -> None:
        self.polls_until_end = polls_until_end
        self.frames_played = 0
        self.underflows = 0
        self.started = self.stopped = False

    def start(self) -> float:
        self.started = True
        return 50.0

    def finished(self) -> bool:
        if self.polls_until_end is None:
            return False
        self.polls_until_end -= 1
        self.frames_played = RATE // 2
        return self.polls_until_end <= 0

    def stop(self) -> None:
        self.stopped = True


def wav_info(path: Path) -> tuple[int, int, int]:
    with wave.open(str(path), "rb") as wav:
        return wav.getnchannels(), wav.getframerate(), wav.getnframes()


def test_sitting_stops_cleanly_on_stream_error(tmp_path: Path) -> None:
    captures: dict[str, Any] = {
        "default": FakeCapture(),
        "raw": FakeCapture(fail_after=3),
        "loopback": FakeCapture(),
    }
    speakers = FakeSpeakers(polls_until_end=None)  # would play forever: only the error ends it
    track = np.zeros(RATE, dtype=np.float32)

    reason = record_echo(
        captures, speakers, track, [], tmp_path, {"duck": 0.15}, sleep=lambda s: None, poll_s=0.005
    )

    assert reason is not None and "raw" in reason and "dispositivo scollegato" in reason
    assert speakers.started and speakers.stopped
    assert all(c.closed for c in captures.values())
    for name in captures:  # readable WAVs: mono, 16 kHz
        channels, rate, frames = wav_info(tmp_path / f"{name}.wav")
        assert (channels, rate) == (1, RATE) and frames > 0
    assert wav_info(tmp_path / "played.wav")[:2] == (1, RATE)
    sitting_file = json.loads((tmp_path / "seduta.json").read_text(encoding="utf-8"))
    assert sitting_file["stopped_because"] == reason
    assert sitting_file["duck"] == 0.15
    assert sitting_file["tracks"]["default"]["started_at"] == 123.5
    assert sitting_file["output_started_at"] == 50.0


def test_sitting_writes_a_complete_run_without_a_stop_reason(tmp_path: Path) -> None:
    captures: dict[str, Any] = {"default": FakeCapture(), "loopback": FakeCapture()}
    items = [Item("beep", "beep-0", None, 1.0, 0.0, reply(0.5, 0.25))]
    track = played_track(items, 1.0)

    reason = record_echo(
        captures,
        FakeSpeakers(polls_until_end=3),
        track,
        items,
        tmp_path,
        {},
        sleep=lambda s: None,
        poll_s=0.005,
    )

    assert reason is None
    sitting_file = json.loads((tmp_path / "seduta.json").read_text(encoding="utf-8"))
    assert sitting_file["stopped_because"] is None
    assert sitting_file["playlist"] == [
        {
            "kind": "beep",
            "source": "beep-0",
            "text": None,
            "gain": 1.0,
            "start_s": 0.0,
            "length": RATE // 2,
        }
    ]
    assert "samples" not in json.dumps(sitting_file["playlist"])
    assert wav_info(tmp_path / "played.wav")[2] == RATE // 2  # cut to what was really played


def test_a_capture_that_does_not_start_stops_the_sitting(tmp_path: Path) -> None:
    class Refusing(FakeCapture):
        def start(self) -> None:
            raise OSError("avvio della cattura scaduto")

    captures: dict[str, Any] = {"default": FakeCapture(), "raw": Refusing()}
    speakers = FakeSpeakers(polls_until_end=1)

    reason = record_echo(captures, speakers, np.zeros(RATE, dtype=np.float32), [], tmp_path, {})

    assert reason is not None and "raw" in reason
    assert not speakers.started
    assert all(c.closed for c in captures.values())
    assert json.loads((tmp_path / "seduta.json").read_text(encoding="utf-8"))["stopped_because"]


def test_phrases_are_cut_between_the_two_enters(tmp_path: Path) -> None:
    class Counting(FakeCapture):
        """Sample values count up, so a cut shows where it began and ended."""

        def read(self) -> np.ndarray:
            super().read()
            start = self.reads - 1
            return np.arange(start * 10, start * 10 + 10, dtype=np.int16)

    captures: dict[str, Any] = {"default": Counting(), "raw": Counting()}
    lines = [("uno", None), ("due", "yes")]
    typed = iter(["", "", "", ""])  # start, stop, start, stop
    events: list[str] = []

    def keyboard(prompt: str) -> str:
        events.append(prompt)
        return next(typed)

    def sleep(seconds: float) -> None:
        events.append(f"sleep {seconds}")
        threading.Event().wait(0.03)  # lets the reader threads run

    result = record_phrases(
        captures, lines, tmp_path, keyboard, sleep, say=lambda text: None, poll_s=0.005
    )

    assert result is None
    assert "sleep 0.3" in events  # the 0.3 s after the second Enter
    rows = json.loads((tmp_path / "frasi.json").read_text(encoding="utf-8"))
    assert rows == [
        {"number": 1, "text": "uno", "expected": None, "file": "01.wav"},
        {"number": 2, "text": "due", "expected": "yes", "file": "02.wav"},
    ]
    for track in ("default", "raw"):
        for number in ("01", "02"):
            channels, rate, frames = wav_info(tmp_path / "frasi" / track / f"{number}.wav")
            assert (channels, rate) == (1, RATE) and frames > 0
    assert all(c.closed for c in captures.values())


def test_a_phrase_can_be_redone(tmp_path: Path) -> None:
    captures: dict[str, Any] = {"default": FakeCapture()}
    typed = iter(
        ["", "", "r", "", "", "q"]
    )  # phrase 1 done, then "r": the same one again, then quit
    asked: list[str] = []

    def keyboard(prompt: str) -> str:
        asked.append(prompt)
        return next(typed)

    record_phrases(
        captures,
        [("uno", None), ("due", None)],
        tmp_path,
        keyboard,
        lambda s: threading.Event().wait(0.02),
        say=lambda text: None,
        poll_s=0.005,
    )

    rows = json.loads((tmp_path / "frasi.json").read_text(encoding="utf-8"))
    assert [r["number"] for r in rows] == [1]  # done once, redone once, never two rows
    assert sum("«uno»" in p for p in asked) == 2


def test_phrases_stop_when_a_capture_fails(tmp_path: Path) -> None:
    captures: dict[str, Any] = {"default": FakeCapture(fail_after=2)}
    typed = iter(["", ""] * 5)

    def sleep(seconds: float) -> None:
        threading.Event().wait(0.05)

    reason = record_phrases(
        captures,
        [("uno", None)],
        tmp_path,
        lambda p: next(typed),
        sleep,
        say=lambda t: None,
        poll_s=0.005,
    )

    assert reason is not None and "default" in reason


def test_module_has_no_dependence_on_count() -> None:
    source = Path(sitting.__file__).read_text(encoding="utf-8")
    assert "echo_lab.count" not in source and "import count" not in source


def test_jack_texts_come_from_the_takes_table(tmp_path: Path) -> None:
    table = tmp_path / "jack_takes.json"
    table.write_text(
        json.dumps(
            {
                "takes": {
                    "a": {"seed": 1, "text": "Sono pronto.", "wav": "a.wav"},
                    "b": {"seed": 2, "text": "senza file"},  # a seed without a saved WAV
                    "c": {"bad": [3], "wav": "c.wav"},  # no text
                }
            }
        ),
        encoding="utf-8",
    )

    assert jack_texts(table) == {"a.wav": "Sono pronto."}
    assert jack_texts(tmp_path / "missing.json") == {}


# --- the corrections after the final review -------------------------------------------------


class FakeRegistry:
    """Stands in for winreg: one key with at most one value, or no key at all."""

    HKEY_CURRENT_USER = "HKCU"
    KEY_READ = 1

    def __init__(self, value: Any = None, key_exists: bool = True) -> None:
        self.value, self.key_exists = value, key_exists
        self.opened: list[str] = []

    def OpenKey(self, root: str, path: str, reserved: int, access: int) -> "FakeRegistry":
        self.opened.append(f"{root}\\{path}")
        if not self.key_exists:
            raise FileNotFoundError(path)
        return self

    def __enter__(self) -> "FakeRegistry":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def QueryValueEx(self, key: "FakeRegistry", name: str) -> tuple[Any, int]:
        if self.value is None or name != "UserDuckingPreference":
            raise FileNotFoundError(name)
        return self.value, 4


def test_ducking_preference_is_read_only_from_the_right_key() -> None:
    registry = FakeRegistry(3)
    assert read_ducking_preference(registry) == 3
    assert registry.opened == ["HKCU\\Software\\Microsoft\\Multimedia\\Audio"]
    assert read_ducking_preference(FakeRegistry(None)) is None  # value absent
    assert read_ducking_preference(FakeRegistry(key_exists=False)) is None


def test_sitting_refuses_a_communications_track_while_windows_ducks() -> None:
    ensure_no_ducking(["default", "communications", "loopback"], FakeRegistry(3))  # fine
    for registry in (FakeRegistry(1), FakeRegistry(None), FakeRegistry(key_exists=False)):
        with pytest.raises(SystemExit) as stop:
            ensure_no_ducking(["default", "communications"], registry)
        message = str(stop.value)
        assert "mmsys.cpl" in message and "Non fare nulla" in message
        assert "--senza communications" in message
    untouched = FakeRegistry(1)
    ensure_no_ducking(["default", "raw", "loopback"], untouched)  # no communications: no read
    assert untouched.opened == []


def test_a_track_can_be_left_out_of_the_sitting() -> None:
    entry = {
        "windows_aec": True,
        "streams": {
            "raw": {"opened": True, "samples": 100},
            "communications": {"opened": True, "samples": 100},
        },
    }
    assert modes_to_open(entry, ["raw"]) == ["default", "communications", "loopback"]
    assert modes_to_open(entry, ["raw", "communications"]) == ["default", "loopback"]
    help_text = sitting.parser().format_help()
    assert "--senza" in help_text and "--prova" in help_text


def test_dry_run_opens_every_track_and_writes_nothing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    captures: dict[str, Any] = {
        "default": FakeCapture(value=1000),
        "raw": FakeCapture(value=0),
        "loopback": FakeCapture(value=16384),
    }
    lines: list[str] = []
    reason = dry_run(captures, seconds=0.1, say=lines.append, poll_s=0.01)
    assert reason is None
    assert all(c.started and c.closed for c in captures.values())
    assert len(lines) == 3 and all("campioni" in line and "qpc" in line for line in lines)
    assert "-6.0 dBFS" in lines[2] and "—" in lines[1].split("picco")[1]  # silent track: no peak
    assert list(tmp_path.iterdir()) == []  # not a file written


def test_dry_run_reports_a_track_that_does_not_start() -> None:
    class Refusing(FakeCapture):
        def start(self) -> None:
            raise OSError("avvio della cattura scaduto")

    captures: dict[str, Any] = {"default": FakeCapture(), "raw": Refusing()}
    reason = dry_run(captures, seconds=0.05, say=lambda line: None, poll_s=0.01)
    assert reason is not None and "raw" in reason
    assert all(c.closed for c in captures.values())


def test_output_underflows_are_counted_and_saved(tmp_path: Path) -> None:
    class Status:
        def __init__(self, underflow: bool) -> None:
            self.output_underflow = underflow

        def __bool__(self) -> bool:
            return self.output_underflow

    speakers = Speakers(np.zeros(1000, dtype=np.float32))
    outdata = np.zeros((160, 1), dtype=np.float32)
    for status in (Status(False), Status(True), Status(True)):
        speakers._fill(outdata, 160, None, status)
    assert speakers.underflows == 2
    captures: dict[str, Any] = {"default": FakeCapture()}
    fake = FakeSpeakers(polls_until_end=1)
    fake.underflows = 4
    record_echo(captures, fake, np.zeros(RATE, dtype=np.float32), [], tmp_path, {}, lambda s: None)
    saved = json.loads((tmp_path / "seduta.json").read_text(encoding="utf-8"))
    assert saved["output_underflows"] == 4
    assert saved["tracks"]["default"]["clock_source"] == "qpc"


def test_a_python_process_with_a_hidden_command_line_asks_for_enter() -> None:
    hidden = [*BASE_PROCESSES, (500, "pythonw.exe", [])]
    asked: list[str] = []

    def enter(question: str) -> str:
        asked.append(question)
        return ""

    ensure_claudio_closed(hidden, ignore=set(), confirm=enter)
    assert len(asked) == 1 and "amministratore" in asked[0] and "500" in asked[0]
    with pytest.raises(SystemExit):
        ensure_claudio_closed(hidden, ignore=set(), confirm=lambda question: "no")
    ensure_claudio_closed(hidden, ignore={500}, confirm=lambda question: "mai chiamata")


def test_a_long_soundtrack_is_read_only_for_its_first_seconds(tmp_path: Path) -> None:
    import soundfile as sf

    path = tmp_path / "long.wav"
    sf.write(path, np.full(3 * 8000, 0.1, dtype=np.float32), 8000)
    audio = to_16k_mono(path, max_seconds=1.0)
    assert len(audio) == RATE  # 1 s of the 3 s, resampled to 16 kHz
    assert len(to_16k_mono(path)) == 3 * RATE


def test_a_long_soundtrack_is_cut_at_120_seconds_by_load_long_track(tmp_path: Path) -> None:
    import soundfile as sf
    from echo_lab.sitting import TRACK_SECONDS, load_long_track

    path = tmp_path / "long.wav"
    sf.write(path, np.full(130 * 8000, 0.1, dtype=np.float32), 8000)  # 130 s at 8 kHz
    assert len(load_long_track(path, "--musica")) == TRACK_SECONDS * RATE == 120 * RATE


def test_the_folder_name_has_the_seconds_and_cached_replies_without_text_are_counted() -> None:
    from datetime import datetime

    assert sitting_folder_name(datetime(2026, 12, 20, 14, 5, 9)) == "2026-12-20_14-05-09"
    replies = [("uno", reply(0.1, 0.1)), (None, reply(0.1, 0.1)), (None, reply(0.1, 0.1))]
    assert replies_without_text(replies) == 2


def test_the_first_record_says_the_sitting_is_still_running() -> None:
    record = initial_record({"duck": 0.15}, echo=True)
    assert record["stopped_because"] == "in corso" and record["duck"] == 0.15


def test_dry_run_plays_silence_so_the_loopback_gets_packets() -> None:
    # Loopback sends nothing while no stream plays (20/12, the probe): the dry run plays zeros.
    speakers = FakeSpeakers(polls_until_end=None)
    captures: dict[str, Any] = {"default": FakeCapture(), "loopback": FakeCapture()}
    reason = dry_run(captures, speakers=speakers, seconds=0.05, say=lambda line: None, poll_s=0.01)
    assert reason is None
    assert speakers.started and speakers.stopped


def test_dry_run_fails_a_track_that_got_no_samples() -> None:
    captures: dict[str, Any] = {"default": FakeCapture(), "loopback": FakeCapture(chunk=0)}
    reason = dry_run(captures, seconds=0.05, say=lambda line: None, poll_s=0.01)
    assert reason is not None and "loopback" in reason


def test_dry_run_closes_the_captures_when_a_start_fails_unexpectedly() -> None:
    class Broken(FakeCapture):
        def start(self) -> None:
            raise RuntimeError("COM a pezzi")

    captures: dict[str, Any] = {"default": FakeCapture(), "raw": Broken()}
    with pytest.raises(RuntimeError):
        dry_run(captures, seconds=0.05, say=lambda line: None, poll_s=0.01)
    assert all(c.closed for c in captures.values())


def test_a_phrases_only_sitting_is_not_left_running() -> None:
    assert initial_record({"duck": 0.15}, echo=False)["stopped_because"] is None
    assert initial_record({"duck": 0.15}, echo=True)["stopped_because"] == "in corso"


# --- which phrases to read --------------------------------------------------------------------


def test_a_list_replaces_the_sixty_phrases(tmp_path: Path) -> None:
    """The final test's format: `text<TAB>expected answer`, the answer may be missing."""
    file = tmp_path / "lista.tsv"
    file.write_text("Claudio, che ore sono?\n\nsi vede\tunclear\n", encoding="utf-8")
    assert sitting.phrases_to_read(file) == [
        ("Claudio, che ore sono?", None),
        ("si vede", "unclear"),
    ]


def test_without_a_list_the_usual_phrases_are_read(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "frasi.txt").write_text("Apri Chrome.\n", encoding="utf-8")
    (tmp_path / "answers.tsv").write_text("yes\tsì\tyes\n", encoding="utf-8")
    monkeypatch.setattr(sitting, "PHRASES_FILE", tmp_path / "frasi.txt")
    monkeypatch.setattr(sitting, "ANSWERS_FILE", tmp_path / "answers.tsv")
    assert sitting.phrases_to_read(None) == [("Apri Chrome.", None), ("sì", "yes")]


# --- a second microphone, recorded together with the first ------------------------------------

WEBCAM = "Microfono (Logi C270 HD WebCam)"
HEADSET = "Microfono (2- Wireless Stereo Headset)"


def probed(name: str) -> dict[str, Any]:
    stream = {"opened": True, "samples": 100}
    return {
        "name": name,
        "windows_aec": True,
        "streams": {"default": stream, "raw": stream, "communications": stream},
    }


@pytest.fixture
def desk(tmp_path: Path, monkeypatch) -> dict[str, Any]:
    """`main` with two probed microphones, fake captures and a keyboard that presses Enter.
    Gives what was opened, what was asked and the sittings folder."""
    opened: list[tuple[str, str]] = []
    asked: list[str] = []

    def open_fake(microphone: str, mode: str) -> FakeCapture:
        opened.append((microphone, mode))
        return FakeCapture()

    def enter(prompt: str = "") -> str:
        asked.append(prompt)
        return ""

    probe = {"date": "2026-12-20 12:25", "microphones": [probed(WEBCAM), probed(HEADSET)]}
    monkeypatch.setattr(sitting, "running_processes", list)
    monkeypatch.setattr(sitting, "latest_probe", lambda: probe)
    monkeypatch.setattr(sitting, "open_capture", open_fake)
    monkeypatch.setattr(sitting, "default_output_name", lambda: "Altoparlanti (Headset)")
    monkeypatch.setattr(sitting, "communications_output_name", lambda: None)
    monkeypatch.setattr(sitting, "output_volume", lambda: 0.5)
    monkeypatch.setattr(sitting, "microphone_volume", {WEBCAM: 0.94, HEADSET: 1.0}.get)
    monkeypatch.setattr(sitting, "ECHO_FOLDER", tmp_path / "echo")
    monkeypatch.setattr(sitting, "POST_ROLL_S", 0.05)
    monkeypatch.setattr("builtins.input", enter)
    phrases = tmp_path / "lista.tsv"
    phrases.write_text("Apri la posta, Claudio.\n", encoding="utf-8")
    return {"opened": opened, "asked": asked, "folder": tmp_path / "echo", "list": str(phrases)}


def test_two_microphones_record_the_same_reading(desk: dict[str, Any]) -> None:
    phrases = ["--solo-frasi", "--lista", desk["list"]]
    sitting.main([*phrases, "--microfono", HEADSET, "--secondo-microfono", WEBCAM])

    assert desk["opened"] == [
        (HEADSET, "default"),
        (HEADSET, "raw"),
        (WEBCAM, "default"),
        (WEBCAM, "raw"),
    ]
    (folder,) = desk["folder"].iterdir()
    for track in ("default", "raw", "second-default", "second-raw"):
        assert wav_info(folder / "frasi" / track / "01.wav")[2] > 0
    record = json.loads((folder / "seduta.json").read_text(encoding="utf-8"))
    assert (record["microphone"], record["input_volume"]) == (HEADSET, 1.0)
    assert (record["second_microphone"], record["second_input_volume"]) == (WEBCAM, 0.94)


def test_one_microphone_records_as_before(desk: dict[str, Any]) -> None:
    sitting.main(["--solo-frasi", "--lista", desk["list"], "--microfono", WEBCAM])

    assert desk["opened"] == [(WEBCAM, "default"), (WEBCAM, "raw")]
    (folder,) = desk["folder"].iterdir()
    record = json.loads((folder / "seduta.json").read_text(encoding="utf-8"))
    assert record["second_microphone"] is None


def test_the_second_microphone_must_be_another_one(desk: dict[str, Any]) -> None:
    phrases = ["--solo-frasi", "--lista", desk["list"]]
    with pytest.raises(SystemExit, match="stesso microfono"):
        sitting.main([*phrases, "--microfono", WEBCAM, "--secondo-microfono", WEBCAM])
    assert desk["opened"] == []


def test_the_echo_part_alone_refuses_a_second_microphone(desk: dict[str, Any]) -> None:
    echo = ["--solo-eco", "--musica", "a.wav", "--video", "b.wav"]
    with pytest.raises(SystemExit, match="solo alla lettura"):
        sitting.main([*echo, "--microfono", HEADSET, "--secondo-microfono", WEBCAM])
    assert desk["opened"] == []


def test_the_dry_run_opens_the_second_microphone_too(desk: dict[str, Any], monkeypatch) -> None:
    tried: list[str] = []
    monkeypatch.setattr(sitting, "ensure_no_ducking", lambda modes: None)
    monkeypatch.setattr(sitting, "Speakers", lambda track: None)
    monkeypatch.setattr(sitting, "dry_run", lambda captures, speakers: tried.extend(captures))

    phrases = ["--prova", "--lista", desk["list"]]
    sitting.main([*phrases, "--microfono", HEADSET, "--secondo-microfono", WEBCAM])

    assert tried == [
        "default",
        "raw",
        "communications",
        "loopback",
        "second-default",
        "second-raw",
    ]
    assert not desk["folder"].exists()


def test_reading_alone_does_not_speak_of_speakers_or_loopback(
    desk: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """The phrases open no loopback and play nothing: the last line of the headset list wants a
    video on, so the warning to close the browser would be wrong."""
    sitting.main(["--solo-frasi", "--lista", desk["list"], "--microfono", WEBCAM])

    shown = capsys.readouterr().out + " ".join(desk["asked"])
    assert "loopback" not in shown
    assert "casse" not in shown


def test_the_name_list_has_ten_in_the_middle_ten_at_the_end_and_a_silence() -> None:
    phrases = sitting.phrases_to_read(PROJECT_ROOT / "tools" / "echo_lab" / "nome_in_mezzo.tsv")
    texts = [text for text, _ in phrases]
    middle, end, last = texts[:10], texts[10:20], texts[20:]

    assert len(last) == 1 and "zitto" in last[0]
    assert len(set(texts)) == 21
    assert all(text.count("Claudio") == 1 for text in middle + end)
    assert all(text.rstrip(".?!").endswith("Claudio") for text in end)
    # at least two words before the name and two after: the wake word hears it inside the speech
    for text in middle:
        before, after = text.split("Claudio")
        assert len(before.split()) >= 2 and len(after.strip(" ,.?!").split()) >= 2

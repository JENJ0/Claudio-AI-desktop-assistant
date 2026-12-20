"""The recording sitting: one session that records everything the later tools work on.

Run with Claudio closed:
  uv run python tools/echo_lab/sitting.py --musica PATH --video PATH [--solo-eco | --solo-frasi]

Part one (echo): the PC plays a fixed playlist from its speakers (Claudio's cached replies, the
beeps, music, the soundtrack of a video) while the microphone is recorded in several ways and
the output is recorded in loopback. Part two (phrases): the PC is silent and the user reads 60
phrases. Everything goes in samples/echo/<date>_<time>/, outside Git:

  default.wav raw.wav communications.wav loopback.wav   the tracks of part one (mono, 16 kHz)
  played.wav       the signal the speakers played, at 16 kHz, each item at its start
  seduta.json      devices, tracks opened, start times, the playlist (no audio), duck, volume
  frasi/<track>/NN.wav and frasi.json   part two
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
import wave
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from math import gcd
from pathlib import Path, PureWindowsPath
from typing import Any, Literal

import numpy as np

if __package__ in (None, ""):  # started as a file: put tools/ on the path before echo_lab
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from claudio.config import PROJECT_ROOT, load_settings
from echo_lab.probe import peak_dbfs
from echo_lab.wasapi import Capture, StreamMode, open_capture

RATE = 16_000
START_SILENCE_S = 30.0  # the room's noise, and the base of the fourth number
GAP_AFTER_REPLY_S = 0.25
GAP_BETWEEN_BEEPS_S = 1.0
GAP_BETWEEN_PARTS_S = 2.0
PASSES = 2  # each reply is played full and ducked, twice
TRACK_SECONDS = 120  # how much of the music and of the video is played
MAX_PEAK = 0.98
TAIL_S = 1.0  # recording goes on after the last sample: the loopback still hears the tail
POST_ROLL_S = 0.3  # kept after the second Enter of a phrase
POLL_S = 0.02
NO_PHRASE_LEVEL_DBFS = -60.0  # a phrase quieter than this is probably not said into the mic

ECHO_FOLDER = PROJECT_ROOT / "samples" / "echo"
PHRASES_FILE = PROJECT_ROOT / "data" / "stt_testset_v2" / "frasi.txt"
ANSWERS_FILE = Path(__file__).with_name("answers.tsv")
ELEVEN_CACHE = PROJECT_ROOT / "data" / "eleven_cache"
JACK_CACHE = PROJECT_ROOT / "data" / "jack_cache"
JACK_TAKES = PROJECT_ROOT / "data" / "jack_takes.json"
SITTING_FILE = "seduta.json"

Process = tuple[int, str, Sequence[str]]  # (pid, executable name, command line arguments)
Phrase = tuple[str, str | None]  # (text, expected answer or None)


@dataclass(eq=False)
class Item:
    """One thing the speakers play. `samples` is the audio as played: gain already applied,
    float32 in [-1, 1] at 16 kHz."""

    kind: Literal["reply", "beep", "music", "video", "silence"]
    source: str
    text: str | None
    gain: float
    start_s: float
    samples: np.ndarray


# --- the playlist ---------------------------------------------------------------------------


def build_playlist(
    replies: Sequence[tuple[str | None, np.ndarray]],
    beeps: Sequence[np.ndarray],
    music: np.ndarray,
    video: np.ndarray,
    duck: float,
    seed: int,
) -> list[Item]:
    """30 s of silence, then twice: every reply full and then every reply ducked, always in the
    order the seed draws; then the beeps, the music and the video, with a pause between parts.
    The sources are "reply-N" (N: position in `replies`), "beep-N", "music" and "video"."""
    items: list[Item] = []
    position = 0

    def add(
        kind: Literal["reply", "beep", "music", "video", "silence"],
        source: str,
        samples: np.ndarray,
        text: str | None = None,
        gain: float = 1.0,
    ) -> None:
        nonlocal position
        items.append(Item(kind, source, text, gain, position / RATE, samples))
        position += len(samples)

    def pause(seconds: float) -> None:
        add("silence", "silence", np.zeros(round(seconds * RATE), dtype=np.float32))

    order = np.random.default_rng(seed).permutation(len(replies)).tolist()
    pause(START_SILENCE_S)
    for _ in range(PASSES):
        for gain in (1.0, duck):
            for index in order:
                text, audio = replies[index]
                played = (audio * np.float32(gain)).astype(np.float32)
                add("reply", f"reply-{index}", played, text, gain)
                pause(GAP_AFTER_REPLY_S)
    pause(GAP_BETWEEN_PARTS_S)
    for index, beep in enumerate(beeps):
        add("beep", f"beep-{index}", beep.astype(np.float32))
        pause(GAP_BETWEEN_BEEPS_S)
    pause(GAP_BETWEEN_PARTS_S)
    add("music", "music", music.astype(np.float32))
    pause(GAP_BETWEEN_PARTS_S)
    add("video", "video", video.astype(np.float32))
    return items


def total_seconds(items: Sequence[Item]) -> float:
    return sum(len(item.samples) for item in items) / RATE


def played_track(items: Sequence[Item], total_s: float) -> np.ndarray:
    """The signal the speakers play: every item added at its start, as it is (its gain is
    already in the samples), cut or padded with zeros to `total_s`."""
    length = round(total_s * RATE)
    track = np.zeros(length, dtype=np.float32)
    for item in items:
        start = round(item.start_s * RATE)
        end = min(start + len(item.samples), length)
        if start < length:
            track[start:end] += item.samples[: end - start]
    return track


def scaled_to_rms(
    samples: np.ndarray, target_rms: float, max_peak: float
) -> tuple[np.ndarray, float]:
    """`samples` times the gain that gives RMS `target_rms`, lowered if the peak would pass
    `max_peak`. Silence has no gain (0.0)."""
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) if len(samples) else 0.0
    peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
    if rms == 0.0 or peak == 0.0:
        return samples, 0.0
    gain = min(target_rms / rms, max_peak / peak)
    return (samples * np.float32(gain)).astype(np.float32), gain


def item_json(item: Item) -> dict[str, Any]:
    """The playlist entry saved in seduta.json: never the audio (played.wav has it)."""
    return {
        "kind": item.kind,
        "source": item.source,
        "text": item.text,
        "gain": item.gain,
        "start_s": item.start_s,
        "length": len(item.samples),
    }


# --- rules copied from Claudio -------------------------------------------------------------


def duck_for_pair(
    microphone: str, output: str, pairs: Sequence[tuple[str, str, float]], base: float
) -> float:
    """The rule of App._duck_volume: the first pair whose two parts are in the names of the
    microphone and of the output (any case) sets the volume; otherwise `base`."""
    return next(
        (
            volume
            for mic_part, out_part, volume in pairs
            if mic_part.casefold() in microphone.casefold()
            and out_part.casefold() in output.casefold()
        ),
        base,
    )


def _is_claudio(name: str, command_line: Sequence[str]) -> bool:
    """`claudio` or `claudio.exe` as the program, or `-m claudio` / `-m claudio.<module>`.
    Never a word search on the whole command line: the project's folder is called Claudio."""
    if PureWindowsPath(name).stem.casefold() == "claudio":
        return True
    if command_line and PureWindowsPath(command_line[0]).stem.casefold() == "claudio":
        return True
    arguments = [argument.casefold() for argument in command_line]
    return any(
        flag == "-m" and (module == "claudio" or module.startswith("claudio."))
        for flag, module in pairwise(arguments)
    )


def claudio_is_running(processes: Sequence[Process], ignore: set[int]) -> bool:
    return any(_is_claudio(name, args) for pid, name, args in processes if pid not in ignore)


def ensure_claudio_closed(processes: Sequence[Process], ignore: set[int]) -> None:
    if claudio_is_running(processes, ignore):
        raise SystemExit(
            "Claudio è acceso: chiudilo (anche dalla system tray) e rilancia la seduta. "
            "Con Claudio acceso il microfono e le casse non sono liberi."
        )


def running_processes() -> list[Process]:
    import psutil

    found: list[Process] = []
    for process in psutil.process_iter(["pid", "name", "cmdline"]):
        info = process.info
        found.append((info["pid"], info["name"] or "", info["cmdline"] or []))
    return found


def own_and_parent_pids() -> set[int]:
    import psutil

    me = psutil.Process()
    return {me.pid, *(parent.pid for parent in me.parents())}


# --- the microphone and the tracks to open --------------------------------------------------


def choose_microphone(
    names: Sequence[str],
    ask: Callable[[str], str],
    say: Callable[[str], None] = print,
) -> str:
    """Lists the microphones numbered and asks for the number until it is valid."""
    say("Microfoni della sonda:")
    for number, name in enumerate(names, start=1):
        say(f"  {number}. {name}")
    while True:
        answer = ask("Numero del microfono e Invio: ").strip()
        if answer.isdigit() and 1 <= int(answer) <= len(names):
            return names[int(answer) - 1]
        say(f"Scrivi un numero da 1 a {len(names)}.")


def _find_name(name: str, names: Sequence[str]) -> str:
    from claudio.audio.effects import find_endpoint

    return names[list(names).index(find_endpoint(name, {n: n for n in names}))]


def pick_microphone(
    option: str | None,
    claudio_setting: str | int,
    names: Sequence[str],
    ask: Callable[[str], str],
    say: Callable[[str], None] = print,
) -> str:
    """`--microfono` if given; else Claudio's microphone when it is a name; else ask."""
    if option:
        try:
            return _find_name(option, names)
        except LookupError as exc:
            raise SystemExit(
                f"Microfono «{option}» non trovato nella sonda ({exc}). Quelli che ci sono: "
                + "; ".join(names)
            ) from exc
    setting = str(claudio_setting).strip()
    if setting and setting.casefold() != "auto" and not setting.isdigit():
        try:
            return _find_name(setting, names)
        except LookupError:
            say(f"Il microfono di Claudio («{setting}») non è nella sonda: scegline uno.")
    return choose_microphone(names, ask, say)


def modes_to_open(microphone: Mapping[str, Any]) -> list[StreamMode]:
    """default always; raw only if the probe opened it and received samples; communications
    only if Windows has echo cancellation there and the probe opened it; then loopback."""
    streams = microphone.get("streams", {})
    raw = streams.get("raw") or {}
    communications = streams.get("communications") or {}
    modes: list[StreamMode] = ["default"]
    if raw.get("opened") and raw.get("samples", 0) > 0:
        modes.append("raw")
    if microphone.get("windows_aec") and communications.get("opened"):
        modes.append("communications")
    modes.append("loopback")
    return modes


def latest_probe(folder: Path = ECHO_FOLDER) -> dict[str, Any]:
    files = sorted(folder.glob("sonda-*.json"))
    if not files:
        raise SystemExit(
            f"Nessun file della sonda in {folder}: lancia prima "
            "uv run python tools/echo_lab/probe.py"
        )
    try:
        data: dict[str, Any] = json.loads(files[-1].read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"File della sonda illeggibile ({files[-1]}): {exc}") from exc
    return data


# --- phrases and files ----------------------------------------------------------------------


def read_lines(path: Path) -> list[str]:
    """One phrase per line; blank lines and "#" comments are skipped."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]


def read_answers(path: Path) -> list[tuple[str, str, str]]:
    """(expected, phrase, group) for every line of answers.tsv."""
    rows = []
    for line in read_lines(path):
        parts = line.split("\t")
        if len(parts) < 3:
            raise ValueError(f"{path}: riga senza le tre colonne: {line!r}")
        rows.append((parts[0], parts[1], parts[2]))
    return rows


def jack_texts(table: Path = JACK_TAKES) -> dict[str, str]:
    """WAV file name -> the text of the take, from data/jack_takes.json (each entry keeps its
    `wav` and `text`; the text is cut at 120 characters there). A missing or unreadable table
    gives no texts."""
    try:
        takes = json.loads(table.read_text(encoding="utf-8")).get("takes", {})
    except (OSError, ValueError, AttributeError):
        return {}
    return {
        entry["wav"]: entry["text"]
        for entry in takes.values()
        if isinstance(entry, dict) and entry.get("wav") and entry.get("text")
    }


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def merge_json(path: Path, extra: Mapping[str, Any]) -> None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    write_json(path, {**data, **extra})


# --- recording ------------------------------------------------------------------------------


class CaptureThread(threading.Thread):
    """Reads one capture every `poll_s` and hands what came to `sink`. Any failure (the
    stream stopped, the disk is full) is kept in `error` and sets `failed`."""

    def __init__(
        self,
        label: str,
        capture: Capture,
        sink: Callable[[np.ndarray], None],
        failed: threading.Event,
        poll_s: float,
    ) -> None:
        super().__init__(name=f"echo-{label}", daemon=True)
        self.label, self.capture, self.sink = label, capture, sink
        self.failed, self.poll_s = failed, poll_s
        self.error: str | None = None
        self.samples = 0
        self._halt = threading.Event()

    def run(self) -> None:
        try:
            while not self._halt.is_set():
                self._pass()
                self._halt.wait(self.poll_s)
            self._pass()  # what came since the last read
        except Exception as exc:  # any failure of one track stops the whole sitting
            self.error = f"{self.label}: {exc}"
            self.failed.set()

    def _pass(self) -> None:
        chunk = self.capture.read()
        if len(chunk):
            self.samples += len(chunk)
            self.sink(chunk)

    def halt(self) -> None:
        self._halt.set()
        self.join(timeout=5.0)


class Buffer:
    """The audio of one track in memory, with a running sample count to cut phrases from."""

    def __init__(self) -> None:
        self._chunks: list[np.ndarray] = []
        self._lock = threading.Lock()
        self.count = 0

    def add(self, chunk: np.ndarray) -> None:
        with self._lock:
            self._chunks.append(chunk)
            self.count += len(chunk)

    def cut(self, start: int, end: int) -> np.ndarray:
        with self._lock:
            chunks = list(self._chunks)
        everything = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
        return everything[start:end]


def _start_all(captures: Mapping[str, Capture]) -> str | None:
    for name, capture in captures.items():
        try:
            capture.start()
        except OSError as exc:
            return f"la cattura «{name}» non è partita: {exc}"
    return None


def _close_all(captures: Mapping[str, Capture]) -> None:
    for capture in captures.values():
        try:
            capture.close()
        except Exception as exc:  # closing must not hide the reason of the stop
            print(f"Chiusura di una cattura non riuscita: {exc}")


def _track_info(captures: Mapping[str, Capture], threads: Mapping[str, CaptureThread]) -> dict:
    return {
        name: {
            "file": f"{name}.wav",
            "started_at": capture.started_at,
            "converted": capture.converted,
            "discontinuities": capture.discontinuities,
            "samples": threads[name].samples if name in threads else 0,
            "error": threads[name].error if name in threads else None,
        }
        for name, capture in captures.items()
    }


class Speakers:
    """The playlist through one continuous output stream (16 kHz mono) on Windows' default
    output, silences included: the loopback gets packets from start to end."""

    def __init__(self, track: np.ndarray) -> None:
        self._track = track
        self._position = 0
        self._stream: Any = None
        self.frames_played = 0

    def start(self) -> float:
        """Starts the stream; returns the perf_counter taken just before it starts."""
        import sounddevice as sd

        from claudio.audio.devices import WindowsDefaultOutput, pick_output, stream_settings

        index = pick_output("", WindowsDefaultOutput()())
        self._stream = sd.OutputStream(
            samplerate=RATE,
            channels=1,
            dtype="float32",
            device=index,
            extra_settings=stream_settings(index),
            callback=self._fill,
        )
        started = time.perf_counter()
        self._stream.start()
        return started

    def _fill(self, outdata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        piece = self._track[self._position : self._position + frames]
        outdata[: len(piece), 0] = piece
        outdata[len(piece) :, 0] = 0
        self._position += frames
        self.frames_played = min(self._position, len(self._track))

    def finished(self) -> bool:
        return self.frames_played >= len(self._track)

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception as exc:  # the stop reason is already known
                print(f"Chiusura dell'uscita non riuscita: {exc}")


def record_echo(
    captures: Mapping[str, Capture],
    speakers: Speakers,
    track: np.ndarray,
    items: Sequence[Item],
    folder: Path,
    meta: Mapping[str, Any],
    sleep: Callable[[float], None] = time.sleep,
    poll_s: float = POLL_S,
) -> str | None:
    """Part one. Starts the captures, plays `track`, writes every capture to its own WAV from
    its own thread. On the first error (or Ctrl+C) it stops the speakers, closes the captures
    and the files, and writes seduta.json with the reason. Returns the reason, or None."""
    import soundfile as sf

    folder.mkdir(parents=True, exist_ok=True)
    failed = threading.Event()
    files: dict[str, Any] = {}
    threads: dict[str, CaptureThread] = {}
    reason: str | None = None
    output_started: float | None = None
    try:
        reason = _start_all(captures)
        if reason is None:
            for name, capture in captures.items():
                files[name] = sf.SoundFile(folder / f"{name}.wav", "w", RATE, 1, "PCM_16")
                threads[name] = CaptureThread(name, capture, files[name].write, failed, poll_s)
                threads[name].start()
            output_started = speakers.start()
            while not speakers.finished() and not failed.is_set():
                sleep(poll_s)
            if not failed.is_set():
                sleep(TAIL_S)
    except KeyboardInterrupt:
        reason = "interrotta da Ctrl+C"
    except Exception as exc:  # the output or a file did not open
        reason = f"errore: {exc}"
    finally:
        speakers.stop()
        for thread in threads.values():
            thread.halt()
        _close_all(captures)
        for file in files.values():
            file.close()
    reason = reason or next((t.error for t in threads.values() if t.error), None)
    played = min(speakers.frames_played, len(track))
    sf.write(folder / "played.wav", track[:played], RATE, subtype="PCM_16")
    write_json(
        folder / SITTING_FILE,
        {
            **meta,
            "stopped_because": reason,
            "output_started_at": output_started,
            "played_s": played / RATE,
            "tracks": _track_info(captures, threads),
            "playlist": [item_json(item) for item in items],
        },
    )
    return reason


def record_phrases(
    captures: Mapping[str, Capture],
    phrases: Sequence[Phrase],
    folder: Path,
    ask: Callable[[str], str],
    sleep: Callable[[float], None] = time.sleep,
    say: Callable[[str], None] = print,
    poll_s: float = POLL_S,
) -> str | None:
    """Part two. The captures run for the whole part; each phrase keeps what came between the
    two Enters plus 0.3 s, in frasi/<track>/NN.wav; frasi.json has a row per phrase.
    "r" at a prompt goes back to the previous phrase, "q" ends. Returns the reason of a stop
    caused by a failure, or None."""
    import soundfile as sf

    for name in captures:
        (folder / "frasi" / name).mkdir(parents=True, exist_ok=True)
    failed = threading.Event()
    buffers = {name: Buffer() for name in captures}
    threads: dict[str, CaptureThread] = {}
    rows: dict[int, dict[str, Any]] = {}
    reason = _start_all(captures)
    try:
        if reason is None:
            for name, capture in captures.items():
                threads[name] = CaptureThread(name, capture, buffers[name].add, failed, poll_s)
                threads[name].start()
            reason = _read_each_phrase(
                phrases, buffers, failed, threads, folder, rows, ask, sleep, say, sf
            )
    except KeyboardInterrupt:
        reason = "interrotta da Ctrl+C"
    finally:
        for thread in threads.values():
            thread.halt()
        _close_all(captures)
    reason = reason or next((t.error for t in threads.values() if t.error), None)
    merge_json(
        folder / SITTING_FILE,
        {"phrases": {"stopped_because": reason, "tracks": _track_info(captures, threads)}},
    )
    return reason


def _read_each_phrase(
    phrases: Sequence[Phrase],
    buffers: Mapping[str, Buffer],
    failed: threading.Event,
    threads: Mapping[str, CaptureThread],
    folder: Path,
    rows: dict[int, dict[str, Any]],
    ask: Callable[[str], str],
    sleep: Callable[[float], None],
    say: Callable[[str], None],
    sf: Any,
) -> str | None:
    say(
        f"\n{len(phrases)} frasi. Invio = inizia, Invio = fine; "
        '"r" = rifai la precedente, "q" = esci. Il PC deve restare zitto.\n'
    )
    i = 0
    while i < len(phrases):
        text, expected = phrases[i]
        answer = ask(f"[{i + 1:02d}/{len(phrases)}] «{text}»  (Invio e parla) ").strip().lower()
        if answer == "q":
            return None
        if answer == "r":
            i = max(i - 1, 0)
            continue
        marks = {name: buffer.count for name, buffer in buffers.items()}
        ask("        ... registro: Invio quando hai finito ")
        sleep(POST_ROLL_S)
        if failed.is_set():
            return next(t.error for t in threads.values() if t.error)
        levels = []
        for name, buffer in buffers.items():
            audio = buffer.cut(marks[name], buffer.count)
            sf.write(folder / "frasi" / name / f"{i + 1:02d}.wav", audio, RATE, subtype="PCM_16")
            level = peak_dbfs(audio)
            levels.append(f"{name} {'—' if level is None else f'{level:.0f}'} dBFS")
            if level is None or level < NO_PHRASE_LEVEL_DBFS:
                levels[-1] += " (quasi niente: rifalla con «r»)"
        rows[i + 1] = {
            "number": i + 1,
            "text": text,
            "expected": expected,
            "file": f"{i + 1:02d}.wav",
        }
        write_json(folder / "frasi.json", [rows[n] for n in sorted(rows)])
        say("        " + " | ".join(levels))
        i += 1
    say("\nFrasi finite.")
    return None


# --- main -----------------------------------------------------------------------------------


def to_16k_mono(path: Path) -> np.ndarray:
    """float32 mono at 16 kHz from any file soundfile reads. RuntimeError if it cannot."""
    import soundfile as sf
    from scipy.signal import resample_poly

    data, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if rate != RATE:
        divisor = gcd(RATE, rate)
        mono = resample_poly(mono, RATE // divisor, rate // divisor)
    return np.asarray(mono, dtype=np.float32)


def load_long_track(path: Path, label: str) -> np.ndarray:
    """The first 120 s of a music or video soundtrack file, or a clear refusal."""
    try:
        audio = to_16k_mono(path)
    except (RuntimeError, OSError) as exc:
        raise SystemExit(
            f"{label}: non riesco a leggere «{path}» ({exc}). Serve un file audio che "
            "soundfile legge (wav, flac, ogg; l'mp3 solo con libsndfile 1.1 o più nuovo)."
        ) from exc
    if len(audio) == 0:
        raise SystemExit(f"{label}: «{path}» è vuoto.")
    return audio[: TRACK_SECONDS * RATE]


def cached_replies(settings: Any) -> tuple[list[tuple[str | None, np.ndarray]], list[str]]:
    """Claudio's replies in cache: ElevenLabs (text from the fixed lines) and Voice (text from
    jack_takes.json). A file with no text found stays, with text None. Returns the replies
    and, in the same order, the file each one comes from."""
    from claudio.tts.eleven_cache import TakeCache, eleven_profile
    from claudio.tts.fixed import fixed_pieces

    cache = TakeCache(ELEVEN_CACHE, eleven_profile(settings.tts))
    eleven_names = {cache.key(text): text for text in fixed_pieces(settings)}
    jack_names = jack_texts()
    found: list[tuple[str | None, np.ndarray, str]] = []
    for folder, label, texts in (
        (ELEVEN_CACHE, "eleven_cache", {f"{k}.wav": t for k, t in eleven_names.items()}),
        (JACK_CACHE, "jack_cache", jack_names),
    ):
        for wav in sorted(folder.glob("*.wav")):
            try:
                audio = to_16k_mono(wav)
            except (RuntimeError, OSError, wave.Error) as exc:
                print(f"Salto {label}/{wav.name}: non si legge ({exc})")
                continue
            found.append((texts.get(wav.name), audio, f"{label}/{wav.name}"))
    return [(text, audio) for text, audio, _ in found], [source for _, _, source in found]


def default_output_name() -> str:
    from claudio.audio.devices import WindowsDefaultOutput

    return WindowsDefaultOutput()() or ""


def output_volume() -> float | None:
    """Master volume (0-1) of Windows' default output, read with pycaw; None if unreadable."""
    try:
        from comtypes import CLSCTX_ALL
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

        device = AudioUtilities.GetDeviceEnumerator().GetDefaultAudioEndpoint(0, 1)
        interface = device.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        endpoint = interface.QueryInterface(IAudioEndpointVolume)
        return round(float(endpoint.GetMasterVolumeLevelScalar()), 3)
    except Exception as exc:  # a missing volume does not stop the sitting
        print(f"Volume dell'uscita non letto: {exc}")
        return None


def duration_text(seconds: float) -> str:
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} min {rest} s"


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(
        description="Seduta di registrazione: eco dell'audio del PC e frasi lette."
    )
    cli.add_argument("--musica", type=Path, help="file audio di musica (si usano i primi 120 s)")
    cli.add_argument("--video", type=Path, help="colonna sonora di un video parlato (primi 120 s)")
    cli.add_argument("--microfono", help="nome del microfono (come nella sonda)")
    cli.add_argument("--seme", type=int, default=1, help="seme dell'ordine delle risposte")
    part = cli.add_mutually_exclusive_group()
    part.add_argument("--solo-eco", action="store_true", help="solo la parte dell'eco")
    part.add_argument("--solo-frasi", action="store_true", help="solo la lettura delle frasi")
    return cli


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    do_echo, do_phrases = not args.solo_frasi, not args.solo_eco
    if do_echo and not (args.musica and args.video):
        raise SystemExit("Servono --musica e --video (due file audio), salvo con --solo-frasi.")
    ensure_claudio_closed(running_processes(), own_and_parent_pids())

    settings = load_settings()
    probe = latest_probe()
    names = [m["name"] for m in probe["microphones"]]
    microphone = pick_microphone(args.microfono, settings.audio.input_device, names, input)
    entry = next(m for m in probe["microphones"] if m["name"] == microphone)
    modes = modes_to_open(entry)
    output = default_output_name()
    barge = settings.conversation
    duck = duck_for_pair(microphone, output, barge.duck_volume_by_pair, barge.duck_volume)

    items: list[Item] = []
    meta: dict[str, Any] = {}
    if do_echo:
        items, meta = _prepare_echo(settings, args, duck)
    total_s = total_seconds(items)
    print(f"\nMicrofono: {microphone}\nUscita predefinita: {output or '(non letta)'}")
    print(f"Tracce che apro: {', '.join(modes)}\nAbbassamento (duck): {duck}")
    if do_echo:
        print(f"Scaletta: {duration_text(total_s)}")
    if do_phrases:
        print(f"Frasi: {len(read_lines(PHRASES_FILE)) + len(read_answers(ANSWERS_FILE))}")
    if "communications" in modes:
        print("Prima di partire: Suoni → Comunicazioni → «Non fare nulla».")
    input("\nIl PC suonerà dalle casse. Invio per partire, Ctrl+C per annullare. ")

    folder = ECHO_FOLDER / datetime.now().strftime("%Y-%m-%d_%H-%M")
    folder.mkdir(parents=True, exist_ok=True)
    meta.update(
        {
            "date": datetime.now().isoformat(timespec="seconds"),
            "microphone": microphone,
            "output": output,
            "modes": modes,
            "duck": duck,
            "output_volume": output_volume(),
            "seed": args.seme,
            "probe_date": probe.get("date"),
        }
    )
    write_json(folder / SITTING_FILE, {**meta, "stopped_because": None, "playlist": []})
    print(f"Cartella: {folder}")

    if do_echo:
        captures: dict[str, Capture] = {
            mode: open_capture("" if mode == "loopback" else microphone, mode) for mode in modes
        }
        track = played_track(items, total_s)
        reason = record_echo(captures, Speakers(track), track, items, folder, meta)
        if reason:
            print(f"\nSeduta fermata: {reason}")
            return
        print("\nParte dell'eco finita.")
    if do_phrases:
        input("Ora le frasi, a PC zitto. Invio per cominciare. ")
        phrase_modes: list[StreamMode] = [m for m in modes if m in ("default", "raw")]
        captures = {mode: open_capture(microphone, mode) for mode in phrase_modes}
        lines: list[Phrase] = [(text, None) for text in read_lines(PHRASES_FILE)]
        lines += [(text, expected) for expected, text, _ in read_answers(ANSWERS_FILE)]
        reason = record_phrases(dict[str, Capture](captures), lines, folder, input)
        if reason:
            print(f"\nLettura fermata: {reason}")


def _prepare_echo(settings: Any, args: argparse.Namespace, duck: float) -> tuple[list[Item], dict]:
    from claudio.audio.earcons import make_earcons

    replies, reply_files = cached_replies(settings)
    if not replies:
        raise SystemExit("Nessuna risposta in cache (data/eleven_cache, data/jack_cache).")
    earcons = make_earcons(RATE, settings.audio.beep_volume)
    beeps = [sound.astype(np.float32) / 32768.0 for sound in earcons.values()]
    music = load_long_track(args.musica, "--musica")
    video = load_long_track(args.video, "--video")
    rms = [math.sqrt(float(np.mean(audio.astype(np.float64) ** 2))) for _, audio in replies]
    target = float(np.median(rms))
    music, music_gain = scaled_to_rms(music, target, MAX_PEAK)
    video, video_gain = scaled_to_rms(video, target, MAX_PEAK)
    items = build_playlist(replies, beeps, music, video, duck, args.seme)
    meta = {
        "reply_sources": reply_files,
        "beep_names": list(earcons),
        "music": {"file": str(args.musica), "gain": music_gain, "seconds": len(music) / RATE},
        "video": {"file": str(args.video), "gain": video_gain, "seconds": len(video) / RATE},
        "target_rms": target,
    }
    return items, meta


if __name__ == "__main__":
    main()

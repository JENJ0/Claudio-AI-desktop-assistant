"""Prova M (G5 sub-group D): records the microphone, with no gap, while Claudio's question
plays, so that scripts/prova_m_analisi.py can measure offline when the question really stops
sounding, how long its echo lasts, the TV level and 10 real answers said over the question.

  uv run python scripts/prova_m.py --prepara        # once: the level-3 question, if missing
  uv run python scripts/prova_m.py --out data/prova_m/2026-11-17 --parte eco-monitor
  uv run python scripts/prova_m.py --out data/prova_m/2026-11-17 --parte eco-cuffie
  uv run python scripts/prova_m.py --out data/prova_m/2026-11-17 --parte tv
  uv run python scripts/prova_m.py --out data/prova_m/2026-11-17 --parte risposte

Close Claudio first: it would hear the question. The question comes from Claudio's
ElevenLabs cache (data/eleven_cache/) and goes out as Claudio plays it: same player, same
default output, the "wake" beep right after. No key is pressed and no API is called; only
--prepara makes one ElevenLabs request, and only if the level-3 question is not cached yet.
Every part writes <out>/<part>.wav (the microphone as it came: 16 kHz, no gain) and
<out>/<part>.json (the events, in microphone samples from the start of the WAV: the clock
OwnSound counts in)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import logging
import math
import random
import sys
import threading
import time
import wave
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from claudio.audio.capture import AudioCapture
from claudio.audio.devices import describe_device, microphone_key, resolve_device
from claudio.audio.earcons import make_earcons
from claudio.audio.level import AutoGain
from claudio.audio.player import AudioPlayer
from claudio.audio.vad import dbfs
from claudio.config import PROJECT_ROOT, Settings, load_settings
from claudio.safety.confirmation import ASK_LEVEL_2, ASK_LEVEL_3
from claudio.tts.eleven_cache import TakeCache, eleven_profile

MICROPHONE = "Wireless Stereo Headset"  # by name: input_device = "auto" could pick the C270
QUESTION_RATE = 24000  # the ElevenLabs cache holds pcm_24000
PARTS = ("eco-monitor", "eco-cuffie", "tv", "risposte")
ECHO_TURNS = 6  # of each question
# the user's card of 16/11: the answers, in this order, each said over its own question.
ANSWERS = (
    "sì",
    "sì",
    "confermo",
    "non confermo",
    "sì",
    "sì",
    "confermo",
    "sì",
    "non confermo",
    "sì",
)
# The wait before every turn and after the last one, in seconds (min, max). The TV has no
# turns: the wait after them is the whole recording.
GAP_S = {
    "eco-monitor": (4.0, 4.0),
    "eco-cuffie": (4.0, 4.0),
    "tv": (60.0, 60.0),
    "risposte": (4.5, 6.0),
}
FIRST_FRAME_S = 5.0  # the microphone must deliver within this long once opened
# A part whose loudest sample stays below this heard almost nothing (the dry run of 16/11:
# 1 LSB, headset off or its gate shut): worth a warning before the next part.
QUIET_PEAK_DBFS = -70.0


@dataclass(frozen=True)
class Turn:
    text: str  # the question
    answer: str | None  # what the user says over it; None: nobody speaks


@dataclass
class Play:
    text: str
    answer: str | None
    write_at: int  # the question is written
    handed_at: int  # its write returned (OwnSound.ended)
    queued_s: float  # still to come out of the speakers then
    beep_handed_at: int  # the "wake" beep's write returned
    beep_queued_s: float
    latency_s: float  # the output device's own delay, declared when the stream opened


class MicLog:
    """The frames of one part as AudioCapture delivers them, counted in samples (OwnSound's
    clock) and timed: a block lost on the way, or a microphone gone quiet, leaves the count
    short of the time elapsed and would date every event after it wrong."""

    # perf_counter, not monotonic: before Python 3.13 monotonic on Windows is GetTickCount64,
    # 15.6 ms steps, ~39% of the 40 ms margin below (3.13 moved it to QPC). MicLog only
    # compares its own readings.
    def __init__(
        self, rate: int, block: int, clock: Callable[[], float] = time.perf_counter
    ) -> None:
        self.rate = rate
        self.block = block
        self.clock = clock
        self.frames: list[np.ndarray] = []
        self.samples = 0
        self.overflows = 0  # frames AudioCapture dropped: set from it when the part ends
        self._start = math.inf  # when the first sample was heard
        self._last = 0.0  # when the last frame arrived
        self._end = 0.0  # when the part ended (stop)

    def add(self, frame: np.ndarray) -> None:
        self.frames.append(frame)
        self.samples += len(frame)
        self._last = self.clock()
        # A frame can arrive late (a burst at start, a busy loop), never early: the earliest
        # arrival dates the start.
        self._start = min(self._start, self._last - self.samples / self.rate)

    def stop(self) -> None:
        self._end = self.clock()

    def _elapsed(self, until: float) -> int:
        return round((until - self._start) * self.rate) if self.frames else 0

    @property
    def expected(self) -> int:
        """The samples the time elapsed holds, from the first sample to the end of the part:
        up to one block more than received, the block still being heard."""
        return self._elapsed(max(self._end, self._last))

    def gaps(self) -> bool:
        """A lost block leaves a whole block missing at the next frame, a late frame far less:
        half a block (40 ms) tells them apart. After the last frame, one block is the one
        still being heard; more is a microphone gone quiet. Frames AudioCapture dropped are a
        gap as well."""
        lost = self._elapsed(self._last) - self.samples
        # shortcut: a drop shorter than half a block inside PortAudio (e.g. one 10 ms WASAPI
        # period) passes unseen, since AudioCapture logs input_overflow only at DEBUG; count
        # that status in AudioCapture if T2 finds a click or a jump in a part judged whole.
        quiet = self.expected - self._elapsed(self._last)
        return self.overflows > 0 or lost >= self.block / 2 or quiet >= self.block * 1.5

    @property
    def peak_dbfs(self) -> float:
        """The loudest sample, as captured (no gain); -120 for digital silence."""
        loudest = (int(np.abs(frame.astype(np.int32)).max()) for frame in self.frames if len(frame))
        return dbfs((max(loudest, default=0) / 32768) ** 2)


def part_turns(part: str) -> list[Turn]:
    if part == "risposte":
        return [Turn(ASK_LEVEL_2 if answer == "sì" else ASK_LEVEL_3, answer) for answer in ANSWERS]
    if part == "tv":
        return []
    return [Turn(ASK_LEVEL_2, None)] * ECHO_TURNS + [Turn(ASK_LEVEL_3, None)] * ECHO_TURNS


def question_cache(settings: Settings) -> TakeCache:
    """Claudio's own ElevenLabs cache (__main__.make_elevenlabs): same folder, same profile."""
    folder = settings.resolve(settings.data_dir) / "eleven_cache"
    return TakeCache(folder, eleven_profile(settings.tts))


def load_question(settings: Settings, text: str) -> np.ndarray:
    """The question as Claudio says it, int16 at 24 kHz, from the cache only."""
    take = question_cache(settings).load(text, QUESTION_RATE)
    if take is None:
        how = (
            "generala una volta con: uv run python scripts/prova_m.py --prepara"
            if text == ASK_LEVEL_3
            else "la salva Claudio la prima volta che la dice con la voce ElevenLabs"
        )
        raise SystemExit(f"«{text}» non è nella cache di ElevenLabs: {how}")
    return take


def saved_gain_db(settings: Settings, input_name: str) -> float:
    """The boost Claudio would give this microphone (AutoGain's saved one, read the way it
    reads it): only for the JSON, the WAV has none."""
    audio = settings.audio
    if not audio.auto_gain:
        return audio.input_gain_db
    state = settings.resolve(settings.data_dir) / "audio_level.json"
    level = AutoGain(audio.input_gain_db, lambda _db: None, state, audio.input_device)
    level.use(microphone_key(input_name))
    return level.gain_db


async def play_turn(
    player: AudioPlayer,
    beep: np.ndarray,
    question: np.ndarray,
    mic: MicLog,
    *,
    text: str = "",
    answer: str | None = None,
) -> Play:
    """The question as StreamingSpeaker plays it (100 ms slices), then the "wake" beep that
    _listen_for_answer plays right after it. Each is dated when its write returns, with the
    queued_s that app._sound_ended hands OwnSound at that moment."""
    write_at = mic.samples
    await asyncio.to_thread(player.write, question, QUESTION_RATE, threading.Event())
    handed_at, queued_s = mic.samples, player.queued_s()
    await asyncio.to_thread(player.write, beep)
    return Play(
        text=text,
        answer=answer,
        write_at=write_at,
        handed_at=handed_at,
        queued_s=queued_s,
        beep_handed_at=mic.samples,
        beep_queued_s=player.queued_s(),
        latency_s=player._latency_s,  # AudioPlayer keeps it private
    )


async def run_turns(
    player: AudioPlayer,
    beep: np.ndarray,
    turns: list[Turn],
    questions: dict[str, np.ndarray],
    mic: MicLog,
    gap: tuple[float, float],
) -> list[Play]:
    plays = []
    for n, turn in enumerate(turns, 1):
        say = f"alla domanda rispondi «{turn.answer}»" if turn.answer else "nessuno parla"
        print(f"Giro {n}/{len(turns)}: {say}")
        await asyncio.sleep(random.uniform(*gap))
        question = questions[turn.text]
        plays.append(
            await play_turn(player, beep, question, mic, text=turn.text, answer=turn.answer)
        )
    await asyncio.sleep(random.uniform(*gap))  # the last echo, or the last answer
    return plays


async def record(
    capture: AudioCapture,
    mic: MicLog,
    player: AudioPlayer,
    beep: np.ndarray,
    turns: list[Turn],
    questions: dict[str, np.ndarray],
    gap: tuple[float, float],
) -> list[Play]:
    """The microphone is read from before the first turn to after the last wait, while the
    turns play: the questions' writes run in threads, so no frame waits for them."""
    first = asyncio.Event()

    async def read() -> None:
        async for frame in capture.frames():
            mic.add(frame)
            first.set()

    reader = asyncio.create_task(read())
    try:
        try:
            await asyncio.wait_for(first.wait(), FIRST_FRAME_S)
        except TimeoutError:
            raise SystemExit(f"Il microfono «{MICROPHONE}» non manda audio: riprova") from None
        return await run_turns(player, beep, turns, questions, mic, gap)
    finally:
        mic.stop()
        reader.cancel()  # closes the stream: the cancel runs through capture.frames()
        with contextlib.suppress(asyncio.CancelledError):
            await reader


def find_microphone() -> int | None:
    try:
        return resolve_device(MICROPHONE, "input")
    except ValueError:
        raise SystemExit(
            f"Microfono «{MICROPHONE}» non trovato: accendi le cuffie e riprova"
        ) from None


def keep_previous(out: Path, part: str) -> None:
    """A part run again (or the wrong one typed) keeps the take before it as <part>.prev.*;
    an older .prev goes."""
    current = {suffix: out / f"{part}{suffix}" for suffix in (".wav", ".json")}
    if not any(path.exists() for path in current.values()):
        return
    for suffix, path in current.items():
        previous = out / f"{part}.prev{suffix}"
        if path.exists():
            path.replace(previous)
        else:  # a run cut between the two writes: the .prev pair must be one take
            previous.unlink(missing_ok=True)
    print(f"La registrazione precedente di «{part}» resta in {part}.prev.wav e .prev.json")


def report_peak(part: str, peak_dbfs: float) -> None:
    """Said after every part, so a deaf microphone costs one part, not the whole test."""
    print(f"Picco del microfono: {peak_dbfs:.1f} dBFS")
    if peak_dbfs >= QUIET_PEAK_DBFS:
        return
    print(
        "ATTENZIONE: il microfono non ha sentito quasi niente. Le cuffie sono accese, in testa "
        "e col microfono non silenziato?"
    )
    if part == "risposte":  # the user spoke: silence is a deaf microphone, never a result
        print("Qui hai parlato tu: sistema le cuffie e rifai la parte.")
    else:  # nobody spoke: the headset's gate may shut on the echo or the TV
        print(
            "Se sì, può essere il gate delle cuffie che taglia l'eco o la TV: è un risultato, "
            "non un errore: vai avanti e scrivilo alla fine."
        )


def save_part(
    out: Path,
    part: str,
    mic: MicLog,
    plays: list[Play],
    *,
    input_name: str,
    output_name: str,
    gain_db: float,
) -> None:
    keep_previous(out, part)
    pcm = np.concatenate(mic.frames) if mic.frames else np.zeros(0, dtype=np.int16)
    with wave.open(str(out / f"{part}.wav"), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(mic.rate)
        wav.writeframes(pcm.astype("<i2").tobytes())
    events = {
        "input": input_name,
        "output": output_name,
        "gain_db": gain_db,
        "rate": mic.rate,
        "received": mic.samples,
        "expected": mic.expected,
        "overflows": mic.overflows,
        "peak_dbfs": mic.peak_dbfs,
        "plays": [asdict(play) for play in plays],
    }
    text = json.dumps(events, ensure_ascii=False, indent=2)
    (out / f"{part}.json").write_text(text, encoding="utf-8")


def run_part(settings: Settings, part: str, out: Path, limit: int | None) -> int:
    turns = part_turns(part)[:limit]
    questions = {turn.text: load_question(settings, turn.text) for turn in turns}
    out.mkdir(parents=True, exist_ok=True)  # before recording: a bad folder loses nothing
    input_name = describe_device(find_microphone(), "input")
    gain_db = saved_gain_db(settings, input_name)
    print(f"Guadagno salvato di questo microfono: +{gain_db:.1f} dB, solo nel JSON (WAV senza)")
    audio = settings.audio
    capture = AudioCapture(audio.sample_rate, audio.block_size, MICROPHONE, gain_db=0)
    mic = MicLog(audio.sample_rate, audio.block_size)
    player = AudioPlayer(audio.output_sample_rate, audio.output_device)
    player.start()  # open before recording, as Claudio's is from start-up
    try:
        output_name = describe_device(player._index, "output")  # AudioPlayer keeps it private
        beep = make_earcons(player.sample_rate, audio.beep_volume)["wake"]
        print(f"Parte «{part}»: registro...")
        plays = asyncio.run(record(capture, mic, player, beep, turns, questions, GAP_S[part]))
    finally:
        player.close()
    mic.overflows = capture.overflows
    save_part(
        out, part, mic, plays, input_name=input_name, output_name=output_name, gain_db=gain_db
    )
    print(f"Salvati {out / part}.wav e .json: {mic.samples / mic.rate:.1f} s, {len(plays)} giri")
    report_peak(part, mic.peak_dbfs)  # a warning only: the verdict below stays
    if mic.gaps():
        print(
            f"Parte «{part}» DA RIFARE: la registrazione ha buchi (ricevuti {mic.samples} "
            f"campioni su {mic.expected} attesi, {mic.overflows} blocchi scartati)"
        )
        return 1
    print(f"Parte «{part}» registrata senza buchi")
    return 0


class _NoFallback:
    """--prepara wants ElevenLabs or nothing: a failed request must not save a local voice.
    ElevenLabsSynth falls back on `synthesize` when there is no `stream`."""

    sample_rate = QUESTION_RATE

    def synthesize(self, text: str) -> np.ndarray:
        raise SystemExit("ElevenLabs non ha risposto (il motivo è sopra): domanda non generata")


def prepare(settings: Settings) -> None:
    """The level-3 question said once by ElevenLabs the way Claudio asks for it, so that it
    lands in the cache (same folder and profile: Claudio keeps it too). The only network use
    of this script."""
    cache = question_cache(settings)
    if cache.load(ASK_LEVEL_3, QUESTION_RATE) is not None:
        print(f"«{ASK_LEVEL_3}» è già nella cache: niente da fare")
        return
    from claudio.__main__ import make_elevenlabs  # only here: it imports the whole app

    synth = make_elevenlabs(settings, _NoFallback())
    if synth is None:
        raise SystemExit("Senza una ELEVENLABS_API_KEY valida in .env non genero la domanda")
    synth.synthesize(ASK_LEVEL_3)
    if cache.load(ASK_LEVEL_3, QUESTION_RATE) is None:
        raise SystemExit(f"ElevenLabs ha risposto ma «{ASK_LEVEL_3}» non è finita in cache")
    print(f"«{ASK_LEVEL_3}» generata e salvata nella cache")


def at_least_one(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("deve essere almeno 1")
    return number


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):  # «sì» readable also in Git Bash or a file
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--parte", choices=PARTS)
    what.add_argument(
        "--prepara", action="store_true", help=f"genera «{ASK_LEVEL_3}» se non è in cache"
    )
    parser.add_argument("--out", type=Path, help="cartella della prova: data/prova_m/<data>")
    parser.add_argument("--giri", type=at_least_one, help="solo i primi N giri (prova a secco)")
    args = parser.parse_args(argv)
    if args.prepara and (args.out or args.giri):
        parser.error("--prepara non fa altro: niente --out né --giri")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = load_settings()
    if args.prepara:
        prepare(settings)
        return 0
    if args.out is None:
        parser.error("--parte vuole --out")
    out = settings.resolve(args.out).resolve()
    data = settings.resolve(settings.data_dir).resolve()
    if out.is_relative_to(PROJECT_ROOT.resolve()) and not out.is_relative_to(data):
        parser.error("--out va sotto data/: il repo è pubblico e la tua voce non va su git")
    return run_part(settings, args.parte, out, args.giri)


if __name__ == "__main__":
    sys.exit(main())

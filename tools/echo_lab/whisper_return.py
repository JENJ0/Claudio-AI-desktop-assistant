"""How long Whisper takes to come back on the graphics card, and what it frees while away: under
2 s CLAUDIO takes it off the card when he is switched off (the user, 21/12/2026).

    uv run python tools/echo_lab/whisper_return.py <a phrase, 16 kHz WAV>

Two ways: thrown away and loaded again from the disk, or moved to the PC's memory and back.
In a worktree without the models set CLAUDIO_MODELS_DIR first: Whisper would be downloaded."""

import argparse
import gc
import os
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf

if __package__ in (None, ""):  # started as a file: put tools/ on the path before echo_lab
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from claudio.config import load_settings
from claudio.stt.transcriber import WhisperTranscriber
from echo_lab.sitting import ensure_claudio_closed, own_and_parent_pids, running_processes

TIMES = 10
COUNTER = r"\GPU Process Memory(pid_{pid}*)\Dedicated Usage"  # nvidia-smi has none per process


def card_mb() -> float:
    counter = COUNTER.format(pid=os.getpid())
    script = f"((Get-Counter '{counter}').CounterSamples | Measure-Object CookedValue -Sum).Sum"
    command = ["powershell", "-NoProfile", "-Command", script]
    done = subprocess.run(command, capture_output=True, text=True)
    return float(done.stdout or 0) / 2**20  # nothing: the process has no memory on the card


def memory() -> str:
    ram = psutil.Process().memory_info().rss / 2**20
    return f"scheda {card_mb():.0f} MB, RAM {ram:.0f} MB"


def timed(action: Callable[..., object], *arguments: object) -> float:
    began = time.perf_counter()
    action(*arguments)
    return time.perf_counter() - began


def measure(phrase: np.ndarray) -> None:
    """All of it on one worker thread: a CTranslate2 object lives and dies on the same one."""
    settings = load_settings()
    root = settings.resolve(settings.models_dir) / "whisper"

    def load() -> WhisperTranscriber:
        return WhisperTranscriber(settings.stt, root)

    stt = load()
    print(f"Whisper {stt.model_name} su {stt.device}: {memory()}")
    from_disk, first_phrase = [], []
    for _ in range(TIMES):
        stt.transcribe(phrase)
        del stt
        gc.collect()
        away = memory()
        began = time.perf_counter()
        stt = load()  # with its warm-up, as at the start of CLAUDIO
        from_disk.append(time.perf_counter() - began)
        first_phrase.append(timed(stt.transcribe, phrase))
    show("buttato e ricaricato dal disco", from_disk, first_phrase, away)
    model = stt._model.model  # the CTranslate2 one
    from_ram, first_phrase = [], []
    for _ in range(TIMES):
        model.unload_model(to_cpu=True)
        away = memory()
        from_ram.append(timed(model.load_model))
        first_phrase.append(timed(stt.transcribe, phrase))
    show("spostato in RAM e riportato", from_ram, first_phrase, away)


def show(how: str, back: list[float], phrase: list[float], away: str) -> None:
    print(
        f"{how}: ritorno mediana {statistics.median(back):.2f} s, massimo {max(back):.2f} s; "
        f"la prima frase dopo {statistics.median(phrase):.2f} s; mentre è via: {away}"
    )


def main() -> None:
    cli = argparse.ArgumentParser(description="Quanto ci mette Whisper a tornare.")
    cli.add_argument("frase", type=Path, help="una frase, WAV a 16 kHz")
    phrase = sf.read(cli.parse_args().frase, dtype="float32")[0]
    ensure_claudio_closed(running_processes(), own_and_parent_pids())
    with ThreadPoolExecutor(1) as worker:
        worker.submit(measure, phrase).result()


if __name__ == "__main__":
    main()

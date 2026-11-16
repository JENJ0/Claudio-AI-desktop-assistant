"""Keeps a WAV of each request (1.5 s before the wake word, then everything heard after it),
to tune VAD and STT on real audio. Beside it, for a phrase of a window that began deaf, what
the window did not listen to (`<name>.deaf.wav`)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

DEAF_SUFFIX = ".deaf.wav"  # beside a request's WAV: what its window heard while deaf


class UtteranceRecorder:
    def __init__(self, directory: Path, keep: int = 50, sample_rate: int = 16000) -> None:
        self.directory = directory
        self.keep = keep
        self.sample_rate = sample_rate
        directory.mkdir(parents=True, exist_ok=True)

    def __call__(self, audio: np.ndarray, outcome: str) -> str | None:
        if audio.size == 0:
            return None
        name = f"{datetime.now():%Y%m%d-%H%M%S-%f}"[:-3] + f"_{outcome}.wav"
        self._write(self.directory / name, audio)
        wavs = sorted(self.directory.glob("*.wav"))
        requests = [wav for wav in wavs if not wav.name.endswith(DEAF_SUFFIX)]
        for old in requests[: -self.keep]:
            for path in (old, old.with_suffix(".json"), old.with_suffix(DEAF_SUFFIX)):
                path.unlink(missing_ok=True)
        return name

    def note(self, name: str, meta: dict[str, Any]) -> None:
        """What replaying `name` faithfully needs (Whisper's prompt, the gain), beside the WAV."""
        note = (self.directory / name).with_suffix(".json")
        note.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    def save_deaf(self, name: str, audio: np.ndarray) -> None:
        """What the window heard while deaf before the phrase saved as `name`, beside it."""
        self._write((self.directory / name).with_suffix(DEAF_SUFFIX), audio)

    def _write(self, path: Path, audio: np.ndarray) -> None:
        import soundfile as sf

        pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
        sf.write(path, pcm, self.sample_rate)

"""The phrases the user marks as heard wrong ("segna errore"): copied into samples/errori/, out of
Git, where nothing deletes them (the recordings in logs/audio/ make room for the new ones)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from claudio.audio.recorder import write_wav


def save_error(
    folder: Path,
    name: str,
    meta: dict[str, Any],
    wav: Path | None = None,
    audio: np.ndarray | None = None,
) -> None:
    """`<name>.json` with `meta` and, when there is audio, `<name>.wav`: a copy of `wav`, whose
    own note (Whisper's prompt, the gain) joins `meta`, or `audio`."""
    folder.mkdir(parents=True, exist_ok=True)
    if wav is not None and (note := wav.with_suffix(".json")).exists():
        meta = {**meta, **json.loads(note.read_text(encoding="utf-8"))}
    text = json.dumps(meta, ensure_ascii=False, indent=1)
    (folder / f"{name}.json").write_text(text, encoding="utf-8")
    if wav is not None and wav.exists():
        shutil.copyfile(wav, folder / f"{name}.wav")
    elif audio is not None:
        write_wav(folder / f"{name}.wav", audio)

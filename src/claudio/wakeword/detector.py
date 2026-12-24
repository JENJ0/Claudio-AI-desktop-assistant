"""openWakeWord detector (ONNX backend: tflite is not supported on Windows).

Several wake words ("hey claudio", "claudio") share one audio front-end, so each extra
model costs only its small classifier."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from types import ModuleType
from typing import cast

import numpy as np

from claudio.config import WakeWordSettings

log = logging.getLogger(__name__)

FEATURE_MODELS = ("melspectrogram.onnx", "embedding_model.onnx")
NEAR_MISS_FLOOR = 0.15  # default for WakeWordSettings.near_miss_floor
# The models read the features of the last 16 frames, each made from ~0.76 s of audio: 25
# frames of silence (2 s) leave nothing of what came before in what they read.
FLUSH_FRAMES = 25
FLUSH_SEED = 1  # fixed: the same flush every time, so a run can be repeated
_HISS_STD = 10 ** (-70 / 20) * 32768  # RMS -70 dBFS on int16, about 10.4


def room_hiss(samples: int, seed: int = 0) -> np.ndarray:
    """A faint fixed hiss (-70 dBFS) for padding and silent blocks in the measuring scripts and
    for reset()'s flush.

    Digital zeros blind openWakeWord: 3/50 takes heard against 46/50 with a hiss (19/11)."""
    noise = np.random.default_rng(seed).normal(0.0, _HISS_STD, samples)
    return np.round(noise).astype(np.int16)


def find_wakeword_model(model: str, wakeword_dir: Path) -> Path:
    """Accept a path, an exact file name, or a prefix like "hey_jarvis"."""
    candidate = Path(model)
    if candidate.is_file():
        return candidate
    name = model if model.endswith(".onnx") else f"{model}.onnx"
    if (wakeword_dir / name).is_file():
        return wakeword_dir / name
    matches = sorted(wakeword_dir.glob(f"{model}_v*.onnx"))
    if matches:
        return matches[-1]  # highest version
    raise FileNotFoundError(
        f"Modello wake word '{model}' non trovato in {wakeword_dir}. Se lo hai addestrato tu, "
        "copialo lì (scripts/wakeword/README.md); altrimenti esegui: "
        "uv run python scripts/download_models.py"
    )


def _without_training() -> None:
    """openWakeWord imports scikit-learn, 300 files, for a training that CLAUDIO never does: an
    empty module takes the place of that one."""
    name = "openwakeword.custom_verifier_model"
    if name not in sys.modules:
        empty = ModuleType(name)
        empty.train_custom_verifier = None  # type: ignore[attr-defined]
        sys.modules[name] = empty


class OpenWakeWordDetector:
    def __init__(self, settings: WakeWordSettings, wakeword_dir: Path, frame_size: int = 1280):
        _without_training()
        from openwakeword.model import Model

        paths = [find_wakeword_model(m.name, wakeword_dir) for m in settings.models]
        for feature in FEATURE_MODELS:
            if not (wakeword_dir / feature).is_file():
                raise FileNotFoundError(f"Modello {feature} mancante in {wakeword_dir}")
        self._model = Model(
            wakeword_models=[str(p) for p in paths],
            inference_framework="onnx",
            melspec_model_path=str(wakeword_dir / FEATURE_MODELS[0]),
            embedding_model_path=str(wakeword_dir / FEATURE_MODELS[1]),
        )
        # openWakeWord names each model after its file stem (e.g. "hey_jarvis_v0.1").
        self.thresholds = {p.stem: m.threshold for p, m in zip(paths, settings.models, strict=True)}
        # While CLAUDIO is off ("spegniti") the assistant sets `strict`: higher thresholds.
        self._strict = False
        self.strict_thresholds = at_least(self.thresholds, settings.off_threshold)
        self.names = [m.name.replace("_", " ") for m in settings.models]
        # One fixed hiss, a different slice for each flushed frame (reset())
        self._hiss = room_hiss(frame_size * FLUSH_FRAMES, seed=FLUSH_SEED).reshape(
            FLUSH_FRAMES, frame_size
        )
        # Models checked by Whisper on every detection (by openWakeWord's name for them).
        self.confirmed = frozenset(
            p.stem for p, m in zip(paths, settings.models, strict=True) if m.confirm
        )
        # The forced score of the name wakes only these: name -> (name_fit_min, score minimum).
        self.name_fit: dict[str, tuple[float, float]] = {}
        for p, m in zip(paths, settings.models, strict=True):
            if m.name_fit_min is not None:
                self.name_fit[p.stem] = (m.name_fit_min, m.name_fit_score_min)
        near = {k: v for k, v in self.thresholds.items() if k not in self.confirmed}
        self._near_miss = NearMissTracker(near, settings.near_miss_floor)
        # A new Model starts from the same random-noise features as its reset()
        # (AudioFeatures.__init__): flushed the same way, the first frames read only silence.
        self.reset()
        log.info(
            "Wake word: %s", ", ".join(f"{k} (soglia {v:.2f})" for k, v in self.thresholds.items())
        )

    @property
    def strict(self) -> bool:
        return self._strict

    @strict.setter
    def strict(self, value: bool) -> None:
        if value != self._strict:
            log.info(
                "Wake word, soglie %s: %s",
                "da spento" if value else "normali",
                ", ".join(f"{k} {v:.2f}" for k, v in self._active(value).items()),
            )
        self._strict = value

    def _active(self, strict: bool) -> dict[str, float]:
        return self.strict_thresholds if strict else self.thresholds

    def process(self, frame: np.ndarray) -> tuple[str, float] | None:
        # a pair only with timing=True, never asked
        scores = cast(dict[str, float], self._model.predict(frame))
        detection = best_detection(scores, self._active(self._strict))
        self._near_miss.update(scores, detection is not None)
        return detection

    def pop_near_miss(self) -> tuple[str, float] | None:
        miss = self._near_miss.pop()
        if miss is not None:
            name, score = miss
            threshold = self._active(self._strict)[name]  # off: the higher one (30/10)
            log.info("Wake word sotto soglia: %s %.2f (soglia %.2f)", name, score, threshold)
        return miss

    def reset(self) -> None:
        """Forget the last ~2 s of audio so the same wake word cannot fire twice. The model's
        own reset() fills what it reads with the features of 4 s of random noise (openWakeWord
        0.6.0, AudioFeatures.reset): ~0.5 s later that noise woke CLAUDIO on silence (30/10:
        4 false wakes with prewake_ms 480, 19 of 100 quiet stretches). A faint hiss goes in
        after it, so the models read only quiet when the microphone takes over. A hiss, not
        digital zeros: zeros blind "claudio" right after a conversation (23/11, measure W: 9
        takes heard in 50 after zeros, 48 in 50 after the hiss)."""
        self._model.reset()
        for frame in self._hiss:
            self._model.predict(frame)
        self._near_miss.reset()


class NearMissTracker:
    """Peak score of each burst that rose above NEAR_MISS_FLOOR but never fired.

    These are the attempts the wake word did not catch: their scores tell how far to lower
    the threshold."""

    def __init__(self, thresholds: dict[str, float], floor: float = NEAR_MISS_FLOOR) -> None:
        self.thresholds = thresholds
        self.floor = floor
        self.reset()

    def reset(self) -> None:
        self._peak: tuple[str, float] | None = None
        self._ready: tuple[str, float] | None = None
        self._fired = False

    def update(self, scores: dict[str, float], fired: bool) -> None:
        name, score = max(
            ((n, float(scores.get(n, 0.0))) for n in self.thresholds), key=lambda item: item[1]
        )
        if score >= self.floor:
            self._fired = self._fired or fired
            if self._peak is None or score > self._peak[1]:
                self._peak = (name, score)
        elif self._peak is not None:  # burst over
            if not self._fired:
                self._ready = self._peak
            self._peak, self._fired = None, False

    def pop(self) -> tuple[str, float] | None:
        miss, self._ready = self._ready, None
        return miss


def best_detection(
    scores: dict[str, float], thresholds: dict[str, float]
) -> tuple[str, float] | None:
    """The model furthest above its own threshold, if any."""
    best: tuple[str, float] | None = None
    margin = 0.0
    for name, threshold in thresholds.items():
        score = float(scores.get(name, 0.0))
        if score >= threshold and (best is None or score - threshold > margin):
            best, margin = (name, score), score - threshold
    return best


def at_least(thresholds: dict[str, float], floor: float) -> dict[str, float]:
    """No threshold under `floor`."""
    return {name: max(value, floor) for name, value in thresholds.items()}

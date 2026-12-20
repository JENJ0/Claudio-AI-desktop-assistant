"""The offline mix: clean phrases laid over the echo of a recorded sitting.

Every phrase goes over four stretches of echo (the quiet room, Claudio's voice, the music, the
video) at the true levels. The measurement passes the mixtures through the echo cancellers and
through the speech-to-text. All signals are float32 in [-1, 1] at 16 kHz; a sum is never clipped.
"""

import json
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from claudio.config import PROJECT_ROOT, load_settings
from claudio.safety.confirmation import Answer
from echo_lab.align import Delay, estimate_delay, estimate_drift_ppm
from echo_lab.count import Phrase
from echo_lab.sitting import PASSES, RATE, SITTING_FILE, Item, to_16k_mono

Condition = Literal["alone", "claudio", "music", "video"]
Variant = Literal["default", "raw"]
Microphone = Literal["webcam", "headset"]

CONDITIONS: tuple[Condition, ...] = ("alone", "claudio", "music", "video")
AFTER_PHRASE_S = 0.5  # the measurement cuts the phrase's span plus 0.5 s on each side
HISS_DBFS = -70.0  # the room's noise in a headset take: never digital zeros
TOO_LONG = "frase più lunga del tratto di eco"
TESTSETS = (("stt_testset", "v1"), ("stt_testset_v2", "v2"))
ONSET_WINDOW = 512  # 32 ms at 16 kHz
ONSET_RANGE_DB = 25.0  # the voice starts at the first window this close to the loudest one...
ONSET_ABOVE_NOISE_DB = 10.0  # ...and this far above the clip's noise (its 10th percentile)...
ONSET_RUN = 3  # ...for this many windows in a row: a voice lasts, a key click does not
MIC_TRACKS = ("default", "raw")


@dataclass(eq=False)
class CleanPhrase:
    phrase: Phrase
    audio: np.ndarray
    variant: Variant
    microphone: Microphone


@dataclass(eq=False)
class Mixture:
    id: str  # "<variant>:<condition>:<phrase id>"
    phrase: Phrase
    condition: Condition
    variant: Variant
    mic: np.ndarray
    references: dict[str, np.ndarray]  # "loopback" and "played", same length as `mic`
    span: tuple[int, int]  # where the phrase sits inside `mic`, in samples
    reply_text: str | None
    # Per reference, the delay of the microphone behind it with its strength, estimated on this
    # mixture's own warm-up; None where the estimate failed. The measurement trusts it only if
    # it is strong and close to the whole sitting's one, else it uses that one.
    delays: dict[str, Delay | None] = field(default_factory=dict)


@dataclass(eq=False)
class Sitting:
    """Every track is on the timeline of `played`: sample n of each is the sample n handed to
    the output, and all have the length of `played`."""

    folder: Path
    tracks: dict[str, np.ndarray]
    items: list[Item]
    duck: float
    delays: dict[str, Delay | None]  # "<reference>:<track>", from estimate_delay
    # Clock drift in ppm of each captured track against `played` (None: not estimated).
    drifts: dict[str, float | None] = field(default_factory=dict)


@dataclass(frozen=True)
class _Stretch:
    """A piece of echo a phrase can sit on. `ducked_shift` is how many samples later the ducked
    copy of the same reply sequence starts (None: no ducked copy)."""

    start: int
    end: int
    ducked_shift: int | None = None
    replies: tuple[Item, ...] = ()


def _plain_name(name: str) -> str:
    """A file name read from a JSON, which must be a plain name: no folder, no `..`."""
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise ValueError(f"nome di file non valido nel JSON: {name!r}")
    return name


# --- loading the sitting --------------------------------------------------------------------


def _on_timeline(track: np.ndarray, shift: int, length: int) -> np.ndarray:
    """`track` moved so that its sample `shift` becomes sample 0 (a negative shift pads zeros
    first), padded with zeros or cut to `length`."""
    aligned = np.zeros(length, dtype=np.float32)
    if shift >= 0:
        piece = track[shift : shift + length]
        aligned[: len(piece)] = piece
    else:
        piece = track[: max(length + shift, 0)]
        aligned[-shift : -shift + len(piece)] = piece
    return aligned


def load_sitting(folder: Path) -> Sitting:
    """Reads a sitting folder. A capture starts before the output does: it is moved by the
    difference of the two start times. What is left of the delay (the output's latency and the
    air) is what `estimate_delay` measures, for each reference against each microphone track."""
    meta = json.loads((folder / SITTING_FILE).read_text(encoding="utf-8"))
    output_started = meta.get("output_started_at")
    if output_started is None:
        raise ValueError(f"{folder}: the sitting has no output start time")
    played = to_16k_mono(folder / "played.wav")
    tracks = {"played": played}
    for name, info in meta["tracks"].items():
        path = folder / _plain_name(info["file"])
        if not path.exists() or info.get("started_at") is None:
            print(f"Traccia «{name}» assente nella seduta: saltata.")
            continue
        shift = round((output_started - info["started_at"]) * RATE)
        tracks[name] = _on_timeline(to_16k_mono(path), shift, len(played))
    items = []
    for entry in meta["playlist"]:
        start = round(entry["start_s"] * RATE)
        samples = played[start : start + entry["length"]]
        items.append(
            Item(
                entry["kind"],
                entry["source"],
                entry["text"],
                entry["gain"],
                entry["start_s"],
                samples,
            )
        )
    pairs = [
        (reference, mic)
        for reference in ("loopback", "played")
        if reference in tracks
        for mic in MIC_TRACKS
        if mic in tracks
    ]
    if "loopback" in tracks:
        pairs.append(("played", "loopback"))  # the joint of the loopback follows this delay
    delays = {f"{ref}:{mic}": estimate_delay(tracks[ref], tracks[mic], RATE) for ref, mic in pairs}
    drifts = {
        name: estimate_drift_ppm(played, track, RATE)
        for name, track in tracks.items()
        if name != "played"
    }
    return Sitting(folder, tracks, items, float(meta["duck"]), delays, drifts)


# --- loading the clean phrases --------------------------------------------------------------


def _microphone_of(folder_name: str) -> Microphone | None:
    if "C270" in folder_name:
        return "webcam"
    if "Wireless_Stereo_H" in folder_name:
        return "headset"
    return None


def _read(path: Path) -> np.ndarray | None:
    try:
        return to_16k_mono(path)
    except (RuntimeError, OSError) as exc:
        print(f"Frase saltata: «{path}» non si legge ({exc}).")
        return None


def _testset_phrases(data_folder: Path) -> list[CleanPhrase]:
    found: list[CleanPhrase] = []
    for set_name, tag in TESTSETS:
        base = data_folder / set_name
        try:
            lines = (base / "frasi.txt").read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            print(f"Insieme «{set_name}» saltato: frasi.txt non si legge ({exc}).")
            continue
        for folder in sorted(p for p in base.glob("Microfono_*") if p.is_dir()):
            microphone = _microphone_of(folder.name)
            if microphone is None:
                continue
            for wav in sorted(folder.glob("*.wav")):
                if not wav.stem.isdigit() or not 1 <= int(wav.stem) <= len(lines):
                    print(f"Frase saltata: «{wav}» non ha una riga in frasi.txt.")
                    continue
                audio = _read(wav)
                if audio is not None:
                    number = int(wav.stem)
                    phrase = Phrase(f"{tag}-{microphone}-{number:02d}", lines[number - 1], None)
                    found.append(CleanPhrase(phrase, audio, "default", microphone))
    return found


def _sitting_phrases(sitting_folder: Path) -> list[CleanPhrase]:
    try:
        rows = json.loads((sitting_folder / "frasi.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"Frasi della seduta saltate: frasi.json non si legge ({exc}).")
        return []
    found: list[CleanPhrase] = []
    for variant in ("default", "raw"):
        for row in rows:
            audio = _read(sitting_folder / "frasi" / variant / _plain_name(row["file"]))
            if audio is not None:
                expected = Answer(row["expected"]) if row.get("expected") else None
                phrase = Phrase(f"seduta-{variant}-{row['number']:02d}", row["text"], expected)
                found.append(CleanPhrase(phrase, audio, variant, "webcam"))
    return found


def load_clean_phrases(
    sitting_folder: Path | None, data_folder: Path = PROJECT_ROOT / "data"
) -> list[CleanPhrase]:
    """The phrases of the two test sets (variant default; the webcam and the headset) and,
    if given, the ones read during the sitting (webcam; default and raw). What cannot be read
    is skipped with a message."""
    found = _testset_phrases(data_folder)
    if sitting_folder is not None:
        found += _sitting_phrases(sitting_folder)
    return found


# --- the stretches of echo ------------------------------------------------------------------


def _bounds(item: Item) -> tuple[int, int]:
    start = round(item.start_s * RATE)
    return start, start + len(item.samples)


def _reply_passes(items: Sequence[Item]) -> list[_Stretch]:
    """One stretch per full pass: from its first reply (gain 1) to the end of the pause after
    its last. The ducked copy is the same sequence of replies, later by a fixed amount."""
    replies = [i for i, item in enumerate(items) if item.kind == "reply"]
    size = 2 * PASSES  # a full and a ducked sequence, per pass
    if not replies or len(replies) % size:
        return []
    count = len(replies) // size
    stretches = []
    for k in range(PASSES):
        full = replies[2 * k * count : (2 * k + 1) * count]
        ducked = replies[(2 * k + 1) * count : (2 * k + 2) * count]
        start = _bounds(items[full[0]])[0]
        last = full[-1]
        pause = items[last + 1] if last + 1 < len(items) else items[last]
        end = _bounds(pause if pause.kind == "silence" else items[last])[1]
        shift = _bounds(items[ducked[0]])[0] - start
        stretches.append(_Stretch(start, end, shift, tuple(items[i] for i in full)))
    return stretches


def _stretches(items: Sequence[Item]) -> dict[Condition, list[_Stretch]]:
    def of_kind(kind: str, only_first: bool = False) -> list[_Stretch]:
        chosen = [item for item in items if item.kind == kind]
        return [_Stretch(*_bounds(item)) for item in (chosen[:1] if only_first else chosen)]

    return {
        "alone": of_kind("silence", only_first=True),  # the first silence: the room alone
        "claudio": _reply_passes(items),
        "music": of_kind("music"),
        "video": of_kind("video"),
    }


# --- the mix --------------------------------------------------------------------------------


def _hiss(rng: np.random.Generator, length: int) -> np.ndarray:
    return (rng.standard_normal(length) * 10 ** (HISS_DBFS / 20)).astype(np.float32)


def _headset_mixture(clean: CleanPhrase, warm: int, tail: int, rng: np.random.Generator) -> Mixture:
    """A headset take has no echo: the phrase on a faint hiss, references at zero."""
    mic = np.concatenate([_hiss(rng, warm), clean.audio, _hiss(rng, tail)])
    references = {name: np.zeros_like(mic) for name in ("loopback", "played")}
    span = (warm, warm + len(clean.audio))
    return Mixture(
        f"{clean.variant}:alone:{clean.phrase.id}",
        clean.phrase,
        "alone",
        clean.variant,
        mic,
        references,
        span,
        None,
    )


def voice_onset(audio: np.ndarray) -> int:
    """Where the voice starts: the first of ONSET_RUN windows in a row (32 ms each) whose RMS,
    with the mean taken out, is within ONSET_RANGE_DB of the loudest window's and
    ONSET_ABOVE_NOISE_DB above the clip's noise. The RAW track needs all three: no noise
    suppression leaves the noise about 20 dB under the voice, a DC offset and the key clicks.
    0 for a mute clip or one with no quiet part."""
    centred = audio.astype(np.float64) - (float(np.mean(audio)) if len(audio) else 0.0)
    windows = [centred[i : i + ONSET_WINDOW] for i in range(0, len(centred), ONSET_WINDOW)]
    rms = np.array([np.sqrt(np.mean(w**2)) for w in windows])
    if len(rms) == 0 or rms.max() <= 0:
        return 0
    threshold = max(
        rms.max() * 10 ** (-ONSET_RANGE_DB / 20),
        float(np.percentile(rms, 10)) * 10 ** (ONSET_ABOVE_NOISE_DB / 20),
    )
    loud = (rms >= threshold).astype(int)
    runs = np.flatnonzero(np.convolve(loud, np.ones(ONSET_RUN, dtype=int), "valid") == ONSET_RUN)
    first = runs if len(runs) else np.flatnonzero(loud)  # a voice shorter than the run
    return int(first[0]) * ONSET_WINDOW if len(first) else 0


def _window(
    track: np.ndarray, begin: int, end: int, stretch: _Stretch, joint: int, ppm: float = 0.0
) -> np.ndarray:
    """`track[begin:end]`, but from sample `joint` of the window on, the ducked copy. On a
    captured track the copy is later by the shift stretched by the track's clock drift."""
    window = track[begin:end].copy()
    if stretch.ducked_shift is not None:
        shift = round(stretch.ducked_shift * (1 + ppm * 1e-6))
        joint = min(max(joint, 0), len(window))
        piece = track[begin + shift + joint : end + shift]
        window[joint : joint + len(piece)] = piece
    return window


def _delay_samples(sitting: Sitting, key: str, missing: set[str]) -> int:
    delay = sitting.delays.get(key)
    if delay is None:
        missing.add(key)
        return 0
    return delay.samples


def _mixture_delays(
    references: dict[str, np.ndarray], mic: np.ndarray, warm: int
) -> dict[str, Delay | None]:
    """The delay of the microphone behind each reference, on the warm-up of the mixture."""
    return {
        name: estimate_delay(reference[:warm], mic[:warm], RATE)
        for name, reference in references.items()
    }


def _reply_text(stretch: _Stretch, start: int, end: int) -> str | None:
    texts = [
        item.text
        for item in stretch.replies
        if item.text and _bounds(item)[0] < end and _bounds(item)[1] > start
    ]
    return " ".join(texts) or None


def _mix_one(
    sitting: Sitting,
    clean: CleanPhrase,
    condition: Condition,
    stretches: dict[Condition, list[_Stretch]],
    seed: int,
    warmup_s: float,
    barge_samples: int,
    missing: set[str],
) -> Mixture | str:
    """The mixture, or the reason it is skipped."""
    mixture_id = f"{clean.variant}:{condition}:{clean.phrase.id}"
    rng = np.random.default_rng([seed, zlib.crc32(mixture_id.encode())])
    warm = round(warmup_s * RATE)
    tail = round(AFTER_PHRASE_S * RATE)
    length = len(clean.audio)
    if clean.microphone == "headset":
        return _headset_mixture(clean, warm, tail, rng)
    for name in (clean.variant, "loopback", "played"):
        if name not in sitting.tracks:
            return f"traccia «{name}» mancante nella seduta"
    total = len(sitting.tracks["played"])
    fitting = [
        s
        for s in stretches[condition]
        if s.end - s.start >= warm + length + tail and s.end + (s.ducked_shift or 0) <= total
    ]
    if not fitting:
        return TOO_LONG if stretches[condition] else "tratto di eco mancante nella seduta"
    stretch = fitting[int(rng.integers(len(fitting)))]
    phrase_start = int(rng.integers(stretch.start + warm, stretch.end - tail - length + 1))
    begin, end = phrase_start - warm, phrase_start + length + tail
    # The joint, on the timeline of `played`: the barge-in needs 300 ms of *voice*, so it
    # counts from where the voice starts. Each track meets it later by its own delay.
    joint = warm + voice_onset(clean.audio) + barge_samples
    mic_joint = joint + _delay_samples(sitting, f"played:{clean.variant}", missing)
    loop_joint = joint + _delay_samples(sitting, "played:loopback", missing)
    mic = _window(
        sitting.tracks[clean.variant],
        begin,
        end,
        stretch,
        mic_joint,
        sitting.drifts.get(clean.variant) or 0.0,
    )
    mic[warm : warm + length] += clean.audio
    references = {
        "loopback": _window(
            sitting.tracks["loopback"],
            begin,
            end,
            stretch,
            loop_joint,
            sitting.drifts.get("loopback") or 0.0,
        ),
        "played": _window(sitting.tracks["played"], begin, end, stretch, joint),
    }
    text = _reply_text(stretch, phrase_start, phrase_start + length)
    return Mixture(
        mixture_id,
        clean.phrase,
        condition,
        clean.variant,
        mic,
        references,
        (warm, warm + length),
        text if condition == "claudio" else None,
        _mixture_delays(references, mic, warm),
    )


def build_mixtures(
    sitting: Sitting, phrases: Sequence[CleanPhrase], seed: int, warmup_s: float = 5.0
) -> tuple[list[Mixture], list[tuple[str, str]]]:
    """Every phrase over each of the four stretches of echo: the mixtures and, for the ones
    that cannot be made, (id, reason). A window that does not fit its stretch is skipped,
    never cut. Headset phrases go only on the quiet. Same seed, same mixtures."""
    stretches = _stretches(sitting.items)
    barge_samples = round(load_settings().conversation.barge_in_min_speech_ms * RATE / 1000)
    mixtures: list[Mixture] = []
    skipped: list[tuple[str, str]] = []
    missing: set[str] = set()
    for clean in phrases:
        conditions = CONDITIONS[:1] if clean.microphone == "headset" else CONDITIONS
        for condition in conditions:
            result = _mix_one(
                sitting, clean, condition, stretches, seed, warmup_s, barge_samples, missing
            )
            if isinstance(result, str):
                skipped.append((f"{clean.variant}:{condition}:{clean.phrase.id}", result))
            else:
                mixtures.append(result)
    for key in sorted(missing):
        print(f"Avviso: ritardo «{key}» non stimato, il giunto usa 0.")
    return mixtures, skipped

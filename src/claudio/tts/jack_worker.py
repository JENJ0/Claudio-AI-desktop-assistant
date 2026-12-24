"""The Qwen3-TTS voice, as a separate process: Qwen3-TTS (fine-tuned) -> RVC, in blocks of 250 ms
or on the whole sentence.

Run by claudio.tts.jack with the worker venv's interpreter (torch, faster-qwen3-tts and
Applio live there, not in Claudio's venv), so this file imports nothing from claudio but
claudio.tts.loudness, which needs only numpy and scipy:

  worker\\env\\Scripts\\python.exe jack_worker.py --checkpoint ... --rvc-model ... --applio ...

Protocol (the real stdout carries it, nothing else; library prints go to stderr).
Requests, one JSON line each on stdin:
  {"op": "speak", "id": 7, "text": "...", "language": "Italian", "rvc": "blocks", "seed": 8}
                             rvc "blocks": audio as it is generated (first audio ~0.3 s);
                             "sentence": the whole sentence through RVC at once, clearer
                             (WER 6% instead of 10%) but the audio waits for the sentence;
                             "none": Qwen3 alone, no RVC: right stress and melody (the user's
                             A/B, 28/10); --speed is applied by a pitch-keeping time stretch.
                             "seed" (optional, else --seed): the draw of this take
  {"op": "interrupt", "upto": 7}  stops every speak up to id 7, even one in progress
                             (no "upto": every speak received so far)
  {"op": "quit"}
Replies, one JSON line each on stdout:
  {"event": "ready", "sample_rate": 24000, "load_s": 14.2, "vram_mb": 2900}
  {"event": "audio", "id": 7, "bytes": 24000, "raw_lufs": -21.3, ...}   followed by that
                             many bytes of int16 PCM; with --lufs, the take so far as it
                             came out of the model (raw_lufs, raw_peak_dbfs, raw_clipped) and
                             the level guard's gain_db
  {"event": "done", "id": 7, "cancelled": false, "first_ms": 310, "total_ms": 900, "seed": 8,
   "raw_lufs": ...}
  {"event": "error", "id": 7, "message": "..."}
The model is not included: it takes one of your own."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import queue
import sys
import threading
import time
import warnings
from fractions import Fraction
from pathlib import Path
from typing import Any

PROTOCOL_OUT = sys.stdout.buffer
sys.stdout = sys.stderr  # whatever a library prints must not corrupt the protocol

# Run as a script, this folder is first on sys.path, not src/: claudio.tts.loudness (numpy and
# scipy only, no Claudio dependency) is reached through src/.
_SRC = str(Path(__file__).resolve().parents[2])
if _SRC not in sys.path:
    sys.path.append(_SRC)
from claudio.tts.loudness import LevelGuard  # noqa: E402

QWEN_RATE = 24_000
RVC_RATE = 48_000  # Applio's realtime rate
OUT_RATE = 24_000  # what is sent: the player's rate, so nothing is resampled without a filter
BLOCK_S = 0.25
CONTEXT = 480  # Qwen samples of the previous chunk kept to resample a chunk without edge ripple
TAIL_S = 0.15  # speech ends this long after the input: RVC output follows the input by ~70 ms
SENTENCE_RATE = 16_000  # what Applio's offline pipeline takes
SPEAK_TOKENS = 300


def frame_budget(text: str) -> int:
    """Most codec frames (12 a second) Qwen3 may spend on this text.

    Italian runs ~13 characters a second, about one frame a character; 1.5 a character plus 2 s
    leaves room for slow reads, yet a generation that loses the end of the text and
    babbles on stops within a couple of seconds instead of running to a fixed 25 s.
    """
    return min(24 + round(1.5 * len(text)), 2000)


INDEX_RATE = 0.0
PROTECT = 0.33
# Applio's mel pitch scale (rvc/infer/pipeline.py), the one the RVC model was trained on.
F0_MEL_MIN = 1127 * math.log(1 + 50 / 700)
F0_MEL_MAX = 1127 * math.log(1 + 1100 / 700)
OCTAVE_WINDOW = 15  # f0 frames (10 ms each) of the running median an octave error is judged by
GAP_FRAMES = 2  # unvoiced holes this short inside a vowel are filled (they buzz)

_write_lock = threading.Lock()


def emit(header: dict[str, Any], payload: bytes = b"") -> None:
    with _write_lock:
        PROTOCOL_OUT.write(json.dumps(header).encode() + b"\n" + payload)
        PROTOCOL_OUT.flush()


def to_pcm(audio: Any) -> bytes:
    """-1..1 floats to int16 PCM; anything past full scale is cut (the level guard's limiter
    keeps the voice under it, this only catches what is left when it is off)."""
    import numpy as np

    pcm = np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0)
    return (pcm * 32767).astype("<i2").tobytes()


def speed_plan(speed: float, rate_ratio: float = RVC_RATE / QWEN_RATE) -> tuple[int, int, int]:
    """How to change the voice's pace: Qwen3's 24 kHz goes to RVC at its rate / speed (up/down of
    resample_poly), so it plays slower (< 1) or faster, and its pitch moves by the inverse;
    RVC takes it back with f0_up_key semitones (an integer: 0.9 leaves +0.2 semitones).
    `rate_ratio` is RVC's input rate over Qwen3's: 2 for the realtime path (48 kHz), 2/3 for
    the whole-sentence one (16 kHz)."""
    ratio = Fraction(rate_ratio / speed).limit_denominator(50)
    semitones = round(-12 * math.log2(speed))
    return ratio.numerator, ratio.denominator, semitones


def smooth_f0(f0: Any) -> Any:
    """Pitch track cleaned of what makes RVC sound robotic: octave errors (one frame twice
    or half the pitch around it), 1-2 frame unvoiced holes in a vowel, frame-to-frame
    jitter (median of 3). Unvoiced frames (0) stay unvoiced. f0 in Hz, 10 ms frames."""
    import numpy as np
    from scipy.ndimage import median_filter

    f0 = np.nan_to_num(np.asarray(f0, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    f0 = np.where(f0 > 0, f0, 0.0)
    voiced = f0 > 0
    if voiced.sum() < 3:
        return f0
    # holes: an unvoiced run of <= GAP_FRAMES between two voiced frames is interpolated
    idx = np.flatnonzero(voiced)
    for a, b in itertools.pairwise(idx):
        if 1 < b - a <= GAP_FRAMES + 1:
            f0[a + 1 : b] = np.interp(np.arange(a + 1, b), [a, b], [f0[a], f0[b]])
    voiced = f0 > 0
    # octave errors against the running median of the voiced frames around each one
    log_f0 = np.log2(np.where(voiced, f0, 1.0))
    ref = log_f0.copy()
    ref[~voiced] = np.nan
    pad = OCTAVE_WINDOW // 2
    padded = np.pad(ref, pad, constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, OCTAVE_WINDOW)
    with warnings.catch_warnings():  # windows of a pause are all NaN: unused anyway
        warnings.simplefilter("ignore", RuntimeWarning)
        local = np.nanmedian(windows, axis=1)
    off = np.where(voiced, log_f0 - local, 0.0)
    log_f0 -= np.round(np.clip(off, -2, 2)) * (np.abs(off) > 0.75)
    # jitter: median of 3 inside each voiced run (the edges keep their own value)
    smoothed = median_filter(log_f0, size=3, mode="nearest")
    inner = voiced & np.roll(voiced, 1) & np.roll(voiced, -1)
    log_f0 = np.where(inner, smoothed, log_f0)
    return np.where(voiced, 2.0**log_f0, 0.0)


def coarse_f0(f0: Any) -> Any:
    """The 1..255 pitch buckets of the RVC model, as Applio's offline pipeline computes them."""
    import numpy as np

    mel = 1127 * np.log(1 + np.asarray(f0, dtype=np.float64) / 700)
    bucket = (mel - F0_MEL_MIN) * 254 / (F0_MEL_MAX - F0_MEL_MIN) + 1
    return np.clip(np.rint(np.where(mel > 0, bucket, 1)), 1, 255).astype(int)


def fix_realtime_pitch_scale(pipeline: Any) -> bool:
    """Applio 3.7.0's realtime pipeline buckets the pitch with Hz limits (50, 1100) applied
    to mel values, so the model gets a pitch embedding ~6 buckets (~2 semitones) off the
    pitch it actually renders, unlike training: the first sentence of each reply (the only
    one in blocks) can sound strained. Its fcpe/rmvpe paths use these two values only there,
    so setting them to the mel limits gives the training buckets. False if not applicable."""
    if getattr(pipeline, "f0_method", None) not in ("fcpe", "rmvpe"):
        return False
    if not hasattr(pipeline, "f0_min") or not hasattr(pipeline, "f0_max"):
        return False
    pipeline.f0_min, pipeline.f0_max = F0_MEL_MIN, F0_MEL_MAX
    return True


class TimeStretch:
    """Streaming WSOLA: plays audio at `speed` (< 1 slower) and keeps its pitch.

    Without RVC nothing can raise the pitch back after a resample, so the pace is changed
    in time only: frames of N samples are overlap-added every HOP samples of output, each
    taken from around speed * HOP samples further in the input, shifted by up to TOL
    samples to where it best continues the previous frame (no phase clash, no warble).
    """

    N = 1024  # 43 ms at 24 kHz: two pitch periods even for a deep voice
    HOP = N // 2  # periodic Hann at 50% overlap adds up to exactly 1
    TOL = 256

    def __init__(self, speed: float) -> None:
        import numpy as np

        self.np = np
        self.ha = self.HOP * speed
        self.speed = speed
        self.win = np.hanning(self.N + 1)[: self.N].astype(np.float32)
        self.begin()

    def begin(self) -> None:
        np = self.np
        # HOP zeros in front: the first frame's fade-in falls on them, not on the speech.
        self.buf = np.zeros(self.HOP, dtype=np.float32)
        self.base = 0  # input index of buf[0]
        self.n_in = 0
        self.k = 0  # next frame
        self.prev = 0  # input index where the previous frame started
        self.acc = np.zeros(self.N, dtype=np.float32)
        self.skip = self.HOP  # output samples that belong to the zeros in front
        self.n_out = 0

    def _frames(self) -> Any:
        np = self.np
        out = []
        while True:
            a = round(self.k * self.ha)
            nat = self.prev + self.HOP  # where the previous frame naturally goes on
            if max(a + self.TOL, nat) + self.N > self.base + len(self.buf):
                break
            if self.k == 0:
                start = 0
            else:
                lo = max(a - self.TOL, 0)
                seg = self.buf[lo - self.base : a + self.TOL + self.N - self.base]
                tpl = self.buf[nat - self.base : nat + self.N - self.base]
                start = lo + int(np.argmax(np.correlate(seg, tpl, mode="valid")))
            self.acc += self.win * self.buf[start - self.base : start + self.N - self.base]
            out.append(self.acc[: self.HOP].copy())
            self.acc = np.concatenate([self.acc[self.HOP :], np.zeros(self.HOP, dtype=np.float32)])
            self.prev, self.k = start, self.k + 1
            keep = min(self.prev + self.HOP, round(self.k * self.ha) - self.TOL)
            if keep > self.base:
                self.buf, self.base = self.buf[keep - self.base :], keep
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)

    def _emit(self, audio: Any, limit: int | None = None) -> Any:
        cut = min(self.skip, len(audio))
        audio, self.skip = audio[cut:], self.skip - cut
        if limit is not None:
            audio = audio[: max(0, limit - self.n_out)]
        self.n_out += len(audio)
        return audio

    def feed(self, chunk: Any) -> Any:
        chunk = self.np.asarray(chunk, dtype=self.np.float32).reshape(-1)
        self.n_in += len(chunk)
        self.buf = self.np.concatenate([self.buf, chunk])
        return self._emit(self._frames())

    def flush(self) -> Any:
        pad = self.np.zeros(2 * self.N + self.TOL, dtype=self.np.float32)
        self.buf = self.np.concatenate([self.buf, pad])
        return self._emit(self._frames(), limit=round(self.n_in / self.speed))


class RvcNone:
    """Qwen3's voice as it comes out, no RVC; slower or faster with a pitch-keeping stretch.
    Like the converters below: float audio at OUT_RATE in, float audio out (not clipped)."""

    def __init__(self, speed: float = 1.0) -> None:
        self.stretch = TimeStretch(speed) if abs(speed - 1.0) > 1e-3 else None

    def begin(self) -> None:
        if self.stretch:
            self.stretch.begin()

    @staticmethod
    def _audio(audio: Any) -> list[Any]:
        import numpy as np

        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        return [audio] if len(audio) else []

    def feed(self, chunk: Any) -> list[Any]:
        return self._audio(self.stretch.feed(chunk) if self.stretch else chunk)

    def flush(self) -> list[Any]:
        return self._audio(self.stretch.flush()) if self.stretch else []


class RvcStream:
    """Applio's realtime VoiceChanger fed with Qwen3 chunks; yields the converted audio."""

    def __init__(
        self, model_path: Path, applio: Path, speed: float = 1.0, pitch_fix: bool = False
    ) -> None:
        import numpy as np

        os.chdir(applio)  # Applio resolves its assets and logs relative to its own folder
        sys.path.insert(0, str(applio))
        from rvc.realtime.core import (  # pyright: ignore[reportMissingImports]
            AUDIO_SAMPLE_RATE,
            VoiceChanger,
        )

        self.np = np
        zc = AUDIO_SAMPLE_RATE // 100
        self.block = round(BLOCK_S * AUDIO_SAMPLE_RATE / zc) * zc
        self.vc = VoiceChanger(
            block_frame=self.block,
            cross_fade_overlap_size=0.05,
            extra_convert_size=1.0,
            model_path=str(model_path),
            index_path=None,
            f0_method="fcpe",
            embedder_model="contentvec",
            silent_threshold=-60,
        )
        if pitch_fix and not fix_realtime_pitch_scale(self.vc.vc_model.pipeline):
            print("pitch fix: Applio realtime pipeline not as expected, left alone")
        self.up, self.down, semitones = speed_plan(speed)
        self.kw = {
            "index_rate": INDEX_RATE,
            "protect": PROTECT,
            "volume_envelope": 1,
            "f0_up_key": semitones,
        }
        self.vc.warmup(**self.kw)
        self.begin()

    def begin(self) -> None:
        from scipy.signal import butter, sosfilt_zi

        self.sos = butter(8, 0.45, output="sos")  # low-pass at 10.8 kHz before dropping to 24 kHz
        self.zi = sosfilt_zi(self.sos) * 0.0
        self.pending = self.np.zeros(0, dtype=self.np.float32)  # 48 kHz not yet converted
        self.tail = self.np.zeros(0, dtype=self.np.float32)  # last Qwen samples
        self.fed = 0  # 48 kHz samples received
        self.emitted = 0

    def _convert(self, audio: Any, limit: int | None = None) -> Any:
        """One 48 kHz block through RVC; audio at 24 kHz. `limit` cuts the block short."""
        import torch  # pyright: ignore[reportMissingImports]
        from scipy.signal import sosfilt

        np = self.np
        torch.cuda.synchronize()
        out, _volume, _perf = self.vc.on_request(audio, **self.kw)
        out = np.asarray(out, dtype=np.float32)[:limit]
        smooth, self.zi = sosfilt(self.sos, out, zi=self.zi)
        first = -self.emitted % 2  # keep the even samples of the whole stream
        self.emitted += len(out)
        return np.asarray(smooth[first::2], dtype=np.float32)

    def feed(self, chunk: Any) -> list[Any]:
        """One Qwen3 chunk (float32, 24 kHz) in; zero or more converted blocks out."""
        from scipy.signal import resample_poly

        np = self.np
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        joined = np.concatenate([self.tail, chunk])
        wide = resample_poly(joined, self.up, self.down).astype(np.float32)
        wide = wide[len(wide) - round(len(chunk) * self.up / self.down) :]
        self.tail = chunk[-CONTEXT:]
        self.fed += len(wide)
        self.pending = np.concatenate([self.pending, wide])
        blocks = []
        while len(self.pending) >= self.block:
            blocks.append(self._convert(self.pending[: self.block]))
            self.pending = self.pending[self.block :]
        return blocks

    def flush(self) -> list[Any]:
        """Convert what is left (zero-padded), then zeros until the speech has ended."""
        np = self.np
        end = self.fed + int(TAIL_S * RVC_RATE)
        blocks = []
        if len(self.pending):
            pad = np.zeros(self.block - len(self.pending), dtype=np.float32)
            blocks.append(self._convert(np.concatenate([self.pending, pad])))
        self.pending = np.zeros(0, dtype=np.float32)
        while self.emitted < end:
            limit = min(self.block, end - self.emitted)
            blocks.append(self._convert(np.zeros(self.block, dtype=np.float32), limit))
        return blocks


class RvcSentence:
    """Applio's offline converter on a whole sentence: the same model as RvcStream, but it
    sees the sentence at once, so words are not cut at block edges (WER 6% against 10%)."""

    def __init__(
        self, model_path: Path, applio: Path, speed: float = 1.0, pitch_fix: bool = False
    ) -> None:
        import numpy as np

        os.chdir(applio)
        self.pitch_fix = pitch_fix
        if str(applio) not in sys.path:
            sys.path.insert(0, str(applio))
        from rvc.infer.infer import VoiceConverter  # pyright: ignore[reportMissingImports]

        self.np = np
        self.vc = VoiceConverter()
        self.vc.get_vc(str(model_path), 0)
        self.vc.load_hubert("contentvec")
        self.up, self.down, self.semitones = speed_plan(speed, SENTENCE_RATE / QWEN_RATE)
        self._guard_f0()
        self.begin()
        # Loads the f0 model. A quiet voice-like tone, not zeros: on pure silence RMVPE gave
        # NaN pitch and the CUDA embedding asserted (the user's PC, 24/10).
        t = np.arange(QWEN_RATE // 2, dtype=np.float32) / QWEN_RATE
        self._convert(0.1 * np.sin(2 * np.pi * 130 * t).astype(np.float32))

    def _guard_f0(self) -> None:
        """Applio quantizes the pitch with comparisons that NaN slips through, so a NaN f0
        became a huge index into the 256-entry pitch embedding (device-side assert, and the
        CUDA context is lost for good). Unvoiced (0) and bounded pitch only. With pitch_fix
        the track is also cleaned (smooth_f0) before RVC renders it."""
        np = self.np
        get_f0 = self.vc.vc.get_f0

        def safe_get_f0(*args: Any, **kwargs: Any) -> Any:
            coarse, f0 = get_f0(*args, **kwargs)
            if self.pitch_fix:
                f0 = smooth_f0(f0)
                return coarse_f0(f0), f0
            bad = ~np.isfinite(f0)
            f0 = np.where(bad, 0.0, f0)
            coarse = np.where(bad, 1, np.clip(coarse, 1, 255)).astype(int)
            return coarse, f0

        self.vc.vc.get_f0 = safe_get_f0

    def begin(self) -> None:
        self.parts: list[Any] = []

    def feed(self, chunk: Any) -> list[Any]:
        self.parts.append(self.np.asarray(chunk, dtype=self.np.float32).reshape(-1))
        return []

    def flush(self) -> list[Any]:
        if not self.parts:
            return []
        audio, self.parts = self.np.concatenate(self.parts), []
        return [self._convert(audio)]

    def _convert(self, audio: Any) -> Any:
        from math import gcd

        from scipy.signal import resample_poly

        np = self.np
        audio = np.pad(audio, (0, int(TAIL_S * QWEN_RATE)))  # room for the last syllable
        wide = resample_poly(audio, self.up, self.down).astype(np.float32)
        out = self.vc.vc.pipeline(
            model=self.vc.hubert_model,
            net_g=self.vc.net_g,
            sid=0,
            audio=wide,
            pitch=self.semitones,
            f0_method="rmvpe",
            file_index="",
            index_rate=INDEX_RATE,
            pitch_guidance=self.vc.use_f0,
            volume_envelope=1,
            version=self.vc.version,
            protect=PROTECT,
            f0_autotune=False,
            f0_autotune_strength=1,
            proposed_pitch=False,
            proposed_pitch_threshold=155.0,
        )
        rate = int(self.vc.tgt_sr)
        g = gcd(OUT_RATE, rate)
        out = resample_poly(np.asarray(out, dtype=np.float32), OUT_RATE // g, rate // g)
        return np.asarray(out, dtype=np.float32)


class Worker:
    def __init__(self, args: argparse.Namespace) -> None:
        import torch  # pyright: ignore[reportMissingImports]
        from faster_qwen3_tts import FasterQwen3TTS  # pyright: ignore[reportMissingImports]

        self.torch = torch
        t0 = time.perf_counter()
        self.tts = FasterQwen3TTS.from_pretrained(str(args.checkpoint))
        self.temperature = args.temperature
        self.seed: int = args.seed
        self.top_p = args.top_p
        # Every take at one loudness, peaks limited instead of clipped (0 = off): 30/10 the
        # takes went from -28 to -9.5 LUFS, jumps of up to +15.7 dB within a reply.
        self.guard = LevelGuard(OUT_RATE, target=args.lufs) if args.lufs else None
        # Both converters stay loaded (~0.3 GB more): each sentence says which one it wants.
        self.rvc: dict[str, RvcStream | RvcSentence | RvcNone] = {
            "blocks": RvcStream(args.rvc_model, args.applio, args.speed, args.pitch_fix),
            "sentence": RvcSentence(args.rvc_model, args.applio, args.speed, args.pitch_fix),
            "none": RvcNone(args.speed),
        }
        for _ in self.generate("Prova.", "Italian", 60):  # captures the CUDA graph
            pass
        self.load_s = time.perf_counter() - t0
        self.requests: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self.cancelled_upto = -1
        self.latest_id = -1

    def generate(
        self, text: str, language: str, max_tokens: int = SPEAK_TOKENS, seed: int | None = None
    ) -> Any:
        """`seed`: the draw of this take (Claudio picks it per text); None = --seed."""
        seed = self.seed if seed is None else seed
        if seed >= 0:  # the same seed and text give the same take, bit for bit
            self.torch.manual_seed(seed)
        return self.tts.generate_custom_voice_streaming(
            text=text,
            speaker="jack",
            language=language,
            chunk_size=8,
            max_new_tokens=max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
        )

    def vram_mb(self) -> int:
        free, total = self.torch.cuda.mem_get_info()
        return round((total - free) / 2**20)

    def read_stdin(self) -> None:
        """Runs in a thread so that "interrupt" works while a sentence is being spoken."""
        for line in sys.stdin:
            try:
                request = json.loads(line)
            except ValueError:
                continue
            op = request.get("op")
            if op == "interrupt":  # up to the newest sentence the parent knew of when it sent this
                upto = int(request.get("upto", self.latest_id))
                self.cancelled_upto = max(self.cancelled_upto, upto)
            elif op == "speak":
                self.latest_id = int(request["id"])
                self.requests.put(request)
            elif op == "quit":
                break
        self.requests.put(None)  # parent gone or told us to stop

    def speak(self, request: dict[str, Any]) -> None:
        import numpy as np

        rid = int(request["id"])
        t0 = time.perf_counter()
        first_ms: int | None = None
        guard = self.guard
        report: dict[str, Any] = {}

        def send(blocks: list[Any]) -> None:
            nonlocal first_ms
            if not blocks:
                return
            audio = np.concatenate(blocks)
            if not len(audio):
                return
            if guard is not None:
                audio = guard.process(audio)
                report.update(guard.report())
            data = to_pcm(audio)
            if first_ms is None:
                first_ms = round(1000 * (time.perf_counter() - t0))
            emit({"event": "audio", "id": rid, "bytes": len(data), **report}, data)

        cancelled = rid <= self.cancelled_upto
        rvc = self.rvc.get(request.get("rvc", "blocks"), self.rvc["blocks"])
        rvc.begin()
        if guard is not None:
            guard.begin()
        seed = request.get("seed")
        seed = None if seed is None else int(seed)
        if not cancelled:
            for chunk, _rate, _timing in self.generate(
                request["text"],
                request.get("language", "Auto"),
                frame_budget(request["text"]),
                seed,
            ):
                send(rvc.feed(chunk))
                if rid <= self.cancelled_upto:
                    cancelled = True
                    break
        if not cancelled:
            send(rvc.flush())
        emit(
            {
                "event": "done",
                "id": rid,
                "cancelled": cancelled,
                "first_ms": first_ms,
                "total_ms": round(1000 * (time.perf_counter() - t0)),
                "seed": self.seed if seed is None else seed,
                **report,
            }
        )

    def run(self) -> None:
        threading.Thread(target=self.read_stdin, daemon=True).start()
        emit(
            {
                "event": "ready",
                "sample_rate": OUT_RATE,
                "load_s": round(self.load_s, 1),
                "vram_mb": self.vram_mb(),
            }
        )
        while (request := self.requests.get()) is not None:
            try:
                self.speak(request)
            except Exception as exc:  # the parent falls back to another voice for this sentence
                emit({"event": "error", "id": request.get("id"), "message": repr(exc)})


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="fine-tuned Qwen3-TTS folder"
    )
    parser.add_argument("--rvc-model", type=Path, required=True, help="the RVC .pth")
    parser.add_argument("--applio", type=Path, required=True, help="Applio folder (rvc package)")
    parser.add_argument("--speed", type=float, default=1.0, help="pace: < 1 slower")
    parser.add_argument(
        "--temperature", type=float, default=0.9, help="Qwen3 sampling: lower = steadier"
    )
    parser.add_argument(
        "--seed", type=int, default=-1, help="seed set before every piece (-1 = random)"
    )
    parser.add_argument(
        "--top-p", type=float, default=1.0, help="Qwen3 nucleus sampling (1.0 = off)"
    )
    parser.add_argument(
        "--pitch-fix",
        action="store_true",
        help="RVC pitch as in training (blocks) and cleaned of octave errors (sentence)",
    )
    parser.add_argument(
        "--lufs",
        type=float,
        default=0.0,
        help="level guard: every take brought to this loudness, peaks limited (0 = off)",
    )
    args = parser.parse_args()
    for path in (args.checkpoint, args.rvc_model, args.applio):
        if not path.exists():
            sys.exit(f"missing: {path}")
    args.checkpoint, args.rvc_model, args.applio = (
        p.resolve() for p in (args.checkpoint, args.rvc_model, args.applio)
    )
    try:
        Worker(args).run()
    except Exception as exc:
        emit({"event": "error", "id": None, "message": f"startup: {exc!r}"})
        raise


if __name__ == "__main__":
    main()

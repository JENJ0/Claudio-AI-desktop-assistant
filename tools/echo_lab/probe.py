"""Windows probe: for every active microphone and output, what Windows can do and what each
capture mode really gives. Read-only: it plays nothing and changes nothing.

Run with Claudio closed:  uv run python tools/echo_lab/probe.py

Per microphone: does it accept RAW (no effects), which effects Windows applies in each mode,
whether Windows' own echo cancellation is there, and whether each mode (default, raw,
communications) opens, with its peak level and sample count over a few seconds. Per output:
the same for loopback. The JSON it writes decides what the recording sitting captures.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):  # started as a file: put tools/ on the path before echo_lab
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from claudio.audio import effects_windows
from claudio.audio.effects import Reading
from claudio.audio.wasapi import StreamMode, open_capture, output_names
from claudio.config import PROJECT_ROOT, load_settings

WINDOWS_AEC = "{6F64ADBE-8211-11E2-8C70-2C27D7F001FA}"  # ksmedia.h: acoustic echo cancellation
CAPTURE_SECONDS = 2.0
TARGET_RATE = 16_000
SAMPLES_TOLERANCE = 0.25  # a count further than this from the expected one is flagged
SILENCE_FLOOR_DBFS = -120.0  # peak reported for a stream of pure zeros (JSON has no -inf)
POLL_SECONDS = 0.05
DEFAULT_FOLDER = PROJECT_ROOT / "samples" / "echo"

# mode -> (stream category, stream options) for reading the effects
EFFECT_MODES: dict[StreamMode, tuple[int, int]] = {
    "default": (effects_windows.CATEGORY_OTHER, effects_windows.NO_OPTIONS),
    "raw": (effects_windows.CATEGORY_OTHER, effects_windows.RAW_OPTION),
    "communications": (effects_windows.CATEGORY_COMMUNICATIONS, effects_windows.NO_OPTIONS),
}

EffectReader = Callable[[str, int, int], Reading]
StreamProbe = Callable[[str, StreamMode], dict[str, Any]]


def peak_dbfs(samples: np.ndarray) -> float | None:
    if len(samples) == 0:
        return None
    peak = int(np.max(np.abs(samples.astype(np.int32)))) / 32768.0
    return round(20 * math.log10(peak), 1) if peak > 0 else SILENCE_FLOOR_DBFS


def probe_stream(
    endpoint_name: str,
    mode: StreamMode,
    opener: Callable[[str, StreamMode], Any] = open_capture,
    seconds: float = CAPTURE_SECONDS,
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Opens one capture for `seconds` and describes what came. Never raises."""
    result: dict[str, Any] = {
        "opened": False,
        "peak_dbfs": None,
        "converted": False,
        "samples": 0,
        "discontinuities": 0,
        "error": None,
    }
    capture = None
    pieces: list[np.ndarray] = []
    try:
        capture = opener(endpoint_name, mode)
        capture.start()
        result["opened"] = True
        end = clock() + seconds
        while clock() < end:
            sleep(POLL_SECONDS)
            pieces.append(capture.read())
        pieces.append(capture.read())
    except Exception as exc:  # a failing mode is an outcome, the probe goes on
        result["error"] = str(exc) or type(exc).__name__
    finally:
        if capture is not None:
            result["converted"] = bool(capture.converted)
            result["discontinuities"] = int(capture.discontinuities)
            capture.close()
    samples = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.int16)
    result["samples"] = len(samples)
    result["peak_dbfs"] = peak_dbfs(samples)
    return result


def _failed(exc: Exception) -> dict[str, Any]:
    return {
        "opened": False,
        "peak_dbfs": None,
        "converted": False,
        "samples": 0,
        "discontinuities": 0,
        "error": str(exc) or type(exc).__name__,
    }


def _safe_stream(probe: StreamProbe, name: str, mode: StreamMode) -> dict[str, Any]:
    try:
        return probe(name, mode)
    except Exception as exc:
        return _failed(exc)


def probe_microphone(
    name: str,
    raw_supported: bool | None,
    read_effects: EffectReader,
    probe: StreamProbe,
) -> dict[str, Any]:
    effects: dict[str, list[dict[str, Any]]] = {}
    effects_errors: dict[str, str] = {}
    for mode, (category, options) in EFFECT_MODES.items():
        try:
            _, found = read_effects(name, category, options)
            effects[mode] = [{"id": e.guid, "on": e.on} for e in found]
        except Exception as exc:
            effects[mode] = []
            effects_errors[mode] = str(exc) or type(exc).__name__
    microphone: dict[str, Any] = {
        "name": name,
        "raw_supported": raw_supported,
        "effects": effects,
        "windows_aec": any(e["id"] == WINDOWS_AEC for e in effects["communications"]),
        "streams": {mode: _safe_stream(probe, name, mode) for mode in EFFECT_MODES},
    }
    if effects_errors:  # only when something failed: the sitting ignores the key otherwise
        microphone["effects_errors"] = effects_errors
    return microphone


def probe_output(name: str, probe: StreamProbe) -> dict[str, Any]:
    return {"name": name, "streams": {"loopback": _safe_stream(probe, name, "loopback")}}


def build_report(
    now: datetime,
    claudio_microphone: str | int,
    microphones: list[tuple[str, bool | None]],
    outputs: list[str],
    read_effects: EffectReader,
    probe: StreamProbe,
) -> dict[str, Any]:
    return {
        "date": now.strftime("%Y-%m-%d %H:%M"),
        "claudio_microphone": claudio_microphone,
        "microphones": [
            probe_microphone(name, raw, read_effects, probe) for name, raw in microphones
        ],
        "outputs": [probe_output(name, probe) for name in outputs],
    }


def write_report(report: dict[str, Any], now: datetime, folder: Path = DEFAULT_FOLDER) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"sonda-{now.strftime('%Y-%m-%d_%H-%M')}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _yes_no(value: bool | None) -> str:
    return "non lo dice" if value is None else ("sì" if value else "no")


def _stream_line(label: str, stream: dict[str, Any], seconds: float, loopback: bool) -> str:
    if not stream["opened"]:
        return f"    {label}: NON si apre ({stream['error']})"
    peak = "nessun campione" if stream["peak_dbfs"] is None else f"{stream['peak_dbfs']} dBFS"
    rate = "16 kHz convertiti dallo script" if stream["converted"] else "16 kHz di Windows"
    line = (
        f"    {label}: si apre, picco {peak}, {stream['samples']} campioni, {rate}, "
        f"{stream['discontinuities']} discontinuità"
    )
    expected = seconds * TARGET_RATE
    if stream["samples"] == 0 and loopback:
        return line + " (il PC non suonava: non è un errore)"
    if abs(stream["samples"] - expected) > SAMPLES_TOLERANCE * expected:
        line += f"\n    ATTENZIONE {label}: attesi circa {int(expected)} campioni"
    if stream["error"]:
        line += f"\n    ATTENZIONE {label}: si è fermata a metà ({stream['error']})"
    return line


def summarize(report: dict[str, Any], seconds: float = CAPTURE_SECONDS) -> str:
    lines = [
        f"Sonda di Windows, {report['date']}",
        f"Microfono di Claudio: {report['claudio_microphone'] or '(il predefinito di Windows)'}",
    ]
    for mic in report["microphones"]:
        lines += [
            "",
            f"Microfono: {mic['name']}",
            f"  Accetta RAW: {_yes_no(mic['raw_supported'])}; "
            f"cancellazione dell'eco di Windows: {_yes_no(mic['windows_aec'])}",
        ]
        for mode, found in mic["effects"].items():
            on = [e["id"] for e in found if e["on"]]
            lines.append(f"  Effetti in {mode}: {len(found)} presenti, {len(on)} accesi {on}")
        for mode, reason in mic.get("effects_errors", {}).items():
            lines.append(f"  Effetti in {mode} non leggibili: {reason}")
        lines += [_stream_line(m, s, seconds, False) for m, s in mic["streams"].items()]
    for output in report["outputs"]:
        lines += ["", f"Uscita: {output['name']}"]
        lines += [_stream_line(m, s, seconds, True) for m, s in output["streams"].items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Windows probe: RAW, effects, capture modes.")
    parser.add_argument("--seconds", type=float, default=CAPTURE_SECONDS)
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    args = parser.parse_args(argv)
    if args.seconds <= 0:
        parser.error("--seconds deve essere maggiore di zero")
    now = datetime.now()
    try:
        microphones = effects_windows.raw_support()
        outputs = output_names()
    except OSError as exc:
        sys.exit(f"Non riesco a elencare i dispositivi audio: {exc}")

    def stream_probe(name: str, mode: StreamMode) -> dict[str, Any]:
        return probe_stream(name, mode, seconds=args.seconds)

    report = build_report(
        now,
        load_settings().audio.input_device,
        microphones,
        outputs,
        effects_windows.read_mode,
        stream_probe,
    )
    path = write_report(report, now, args.folder)
    print(summarize(report, args.seconds))
    print(f"\nFile scritto: {path}")


if __name__ == "__main__":
    main()

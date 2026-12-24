"""Tests for the Windows effects reader and the echo_lab probe: COM and the audio devices are
replaced by fakes, nothing here opens a device."""

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from claudio.audio import effects_windows
from claudio.audio.effects import Effect
from claudio.config import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "tools"))

from echo_lab import probe

AEC = "{6F64ADBE-8211-11E2-8C70-2C27D7F001FA}"
NOISE = "{6F64ADBF-8211-11E2-8C70-2C27D7F001FA}"


def test_read_uses_category_other_and_no_options(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Any, ...]] = []

    def fake_read_mode(name: str, category: int, options: int) -> tuple[str, list[Effect]]:
        calls.append((name, category, options))
        return name, []

    monkeypatch.setattr(effects_windows, "read_mode", fake_read_mode)
    assert effects_windows._read("Mic") == ("Mic", [])
    assert calls == [("Mic", 0, 0)]


def test_new_constants_match_the_windows_headers() -> None:
    assert effects_windows.CATEGORY_COMMUNICATIONS == 3
    assert effects_windows.RAW_OPTION == 1


class FakeValue:
    def __init__(self, result: Any) -> None:
        self._result = result
        self.cleared = False

    def GetValue(self) -> Any:
        return self._result

    def clear(self) -> None:
        self.cleared = True


class FakeDevice:
    def __init__(self, result: Any) -> None:
        self.value = FakeValue(result)

    def OpenPropertyStore(self, _access: int) -> "FakeDevice":
        return self

    def GetValue(self, _key: object) -> FakeValue:
        return self.value


def test_raw_property_reads_a_boolean_and_clears_it() -> None:
    device = FakeDevice(True)
    assert effects_windows._raw_property(device) is True
    assert device.value.cleared


def test_raw_property_is_none_when_the_device_has_no_value() -> None:
    assert effects_windows._raw_property(FakeDevice("0:?")) is None  # pycaw's empty variant


def test_raw_property_is_none_when_windows_refuses_to_read() -> None:
    class Broken:
        def OpenPropertyStore(self, _access: int) -> None:
            raise OSError("no store")

    assert effects_windows._raw_property(Broken()) is None


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class FakeCapture:
    """16 000 samples per second of a constant level, started or failing as told."""

    def __init__(
        self,
        clock: FakeClock,
        level: int = 3277,
        start_error: str | None = None,
        converted: bool = False,
        discontinuities: int = 0,
        silent: bool = False,
    ) -> None:
        self._clock, self._level, self._start_error = clock, level, start_error
        self._silent = silent
        self.converted, self.discontinuities = converted, discontinuities
        self._last = 0.0
        self.closed = False

    def start(self) -> None:
        if self._start_error:
            raise OSError(self._start_error)
        self._last = self._clock.now

    def read(self) -> np.ndarray:
        if self._silent:
            return np.zeros(0, dtype=np.int16)
        frames = int((self._clock.now - self._last) * 16_000)
        self._last = self._clock.now
        return np.full(frames, self._level, dtype=np.int16)

    def close(self) -> None:
        self.closed = True


def run_stream(capture: FakeCapture, clock: FakeClock) -> dict[str, Any]:
    return probe.probe_stream(
        "Mic", "default", lambda _name, _mode: capture, seconds=2.0, clock=clock, sleep=clock.sleep
    )


def test_probe_stream_reports_peak_samples_and_closes() -> None:
    clock = FakeClock()
    capture = FakeCapture(clock, level=3277, discontinuities=2)  # 3277 / 32768 = -20 dBFS
    result = run_stream(capture, clock)
    assert result["opened"] is True
    assert result["peak_dbfs"] == pytest.approx(-20.0, abs=0.01)
    assert result["samples"] == pytest.approx(32_000, rel=0.05)
    assert result["converted"] is False
    assert result["discontinuities"] == 2
    assert result["error"] is None
    assert capture.closed


def test_probe_stream_without_samples_has_no_peak() -> None:
    clock = FakeClock()
    result = run_stream(FakeCapture(clock, silent=True), clock)
    assert result["opened"] is True
    assert result["peak_dbfs"] is None
    assert result["samples"] == 0


def test_probe_stream_keeps_the_reason_when_it_does_not_open() -> None:
    clock = FakeClock()
    capture = FakeCapture(clock, start_error="errore COM 0x88890008")
    result = run_stream(capture, clock)
    assert result["opened"] is False
    assert result["error"] == "errore COM 0x88890008"
    assert result["samples"] == 0 and result["peak_dbfs"] is None
    assert capture.closed


def effects_by_mode(mode_effects: dict[int, list[Effect]]) -> Any:
    def read_effects(_name: str, category: int, options: int) -> tuple[str, list[Effect]]:
        return "Mic", mode_effects.get(category * 10 + options, [])

    return read_effects


def stream_stub(_name: str, mode: str) -> dict[str, Any]:
    return {"opened": True, "mode": mode}


def test_probe_microphone_reports_effects_per_mode_and_the_windows_echo_canceller() -> None:
    read_effects = effects_by_mode(
        {0: [Effect(NOISE, True)], 1: [], 30: [Effect(AEC, True), Effect(NOISE, False)]}
    )
    result = probe.probe_microphone("Mic", True, read_effects, stream_stub)
    assert result["name"] == "Mic"
    assert result["raw_supported"] is True
    assert result["effects"] == {
        "default": [{"id": NOISE, "on": True}],
        "raw": [],
        "communications": [{"id": AEC, "on": True}, {"id": NOISE, "on": False}],
    }
    assert result["windows_aec"] is True
    assert set(result["streams"]) == {"default", "raw", "communications"}


def test_probe_microphone_without_the_echo_canceller() -> None:
    result = probe.probe_microphone(
        "Mic", None, effects_by_mode({30: [Effect(NOISE, True)]}), stream_stub
    )
    assert result["raw_supported"] is None
    assert result["windows_aec"] is False


def test_probe_reports_a_failed_mode_and_goes_on() -> None:
    def streams(_name: str, mode: str) -> dict[str, Any]:
        if mode == "raw":
            raise OSError("RAW non supportato")
        return {"opened": True}

    def read_effects(_name: str, category: int, options: int) -> tuple[str, list[Effect]]:
        if options == 1:
            raise OSError("effetti non leggibili")
        return "Mic", []

    result = probe.probe_microphone("Mic", False, read_effects, streams)
    assert result["streams"]["raw"]["opened"] is False
    assert "RAW non supportato" in result["streams"]["raw"]["error"]
    assert result["streams"]["default"] == {"opened": True}
    assert result["streams"]["communications"] == {"opened": True}
    assert result["effects"]["raw"] == []
    assert "effetti non leggibili" in result["effects_errors"]["raw"]


def test_probe_output_has_only_the_loopback() -> None:
    result = probe.probe_output("Casse", stream_stub)
    assert result == {
        "name": "Casse",
        "streams": {"loopback": {"opened": True, "mode": "loopback"}},
    }


def test_report_has_the_shape_the_sitting_reads() -> None:
    report = probe.build_report(
        datetime(2026, 12, 20, 9, 5),
        "Mic",
        [("Mic", True), ("Altro", None)],
        ["Casse"],
        effects_by_mode({}),
        stream_stub,
    )
    assert report["date"] == "2026-12-20 09:05"
    assert report["claudio_microphone"] == "Mic"
    assert [m["name"] for m in report["microphones"]] == ["Mic", "Altro"]
    assert [o["name"] for o in report["outputs"]] == ["Casse"]


def test_report_survives_a_device_that_breaks_everything() -> None:
    def broken(_name: str, _mode: str) -> dict[str, Any]:
        raise RuntimeError("boom")

    report = probe.build_report(
        datetime(2026, 12, 20, 9, 5), "", [("Mic", True)], ["Casse"], effects_by_mode({}), broken
    )
    assert report["claudio_microphone"] == ""
    assert report["microphones"][0]["streams"]["default"]["opened"] is False
    assert report["outputs"][0]["streams"]["loopback"]["error"] == "boom"


def test_write_report_names_the_file_after_the_date(tmp_path: Path) -> None:
    folder = tmp_path / "samples" / "echo"
    path = probe.write_report({"date": "x"}, datetime(2026, 12, 20, 9, 5), folder)
    assert path == folder / "sonda-2026-12-20_09-05.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {"date": "x"}


def test_summary_flags_a_sample_count_far_from_the_expected() -> None:
    odd = {"opened": True, "peak_dbfs": -30.0, "converted": False, "samples": 96_000,
           "discontinuities": 0, "error": None}  # fmt: skip
    good = dict(odd, samples=32_000)
    report = {
        "date": "2026-12-20 09:05",
        "claudio_microphone": "Mic",
        "microphones": [
            {"name": "Mic", "raw_supported": True, "windows_aec": False,
             "effects": {"default": [], "raw": [], "communications": []},
             "streams": {"default": good, "raw": odd, "communications": good}},
        ],
        "outputs": [],
    }  # fmt: skip
    text = probe.summarize(report, seconds=2.0)
    assert text.count("ATTENZIONE") == 1
    assert "ATTENZIONE raw" in text


def test_summary_says_a_silent_loopback_is_not_an_error() -> None:
    quiet = {"opened": True, "peak_dbfs": None, "converted": False, "samples": 0,
             "discontinuities": 0, "error": None}  # fmt: skip
    report = {
        "date": "d", "claudio_microphone": "", "microphones": [],
        "outputs": [{"name": "Casse", "streams": {"loopback": quiet}}],
    }  # fmt: skip
    text = probe.summarize(report, seconds=2.0)
    assert "non è un errore" in text
    assert "ATTENZIONE" not in text

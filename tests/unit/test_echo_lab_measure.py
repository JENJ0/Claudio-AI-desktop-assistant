"""Tests for tools/echo_lab/measure.py and the fourth base number in count.py.

Whisper, the wake word, the cancellers and the speech detector are fakes: no model is loaded and
no device is opened. The sittings are synthetic and live in memory.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from claudio.audio.vad import Endpointer
from claudio.config import PROJECT_ROOT, Settings, load_settings
from claudio.router.matcher import CommandMatcher

sys.path.insert(0, str(PROJECT_ROOT / "tools"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from echo_lab import measure
from echo_lab.count import HeardPhrase, Phrase, phantoms
from echo_lab.mix import CleanPhrase, Sitting
from echo_lab.sitting import RATE, Item

import stt_bench

REPLY_TEXT = "Oggi a Torino c'è il sole e fa molto caldo"
LOUD_DBFS = -10.0
EXPECTED_ECHO_DBFS = -24.0


def settings() -> Settings:
    return load_settings()


def item(kind: str, start_s: float, seconds: float, text: str | None = None) -> Item:
    samples = np.zeros(round(seconds * RATE), dtype=np.float32)
    return Item(kind, kind, text, 1.0, start_s, samples)  # type: ignore[arg-type]


def heard(start_s: float, text: str, level: float = LOUD_DBFS, seconds: float = 0.5):
    start = round(start_s * RATE)
    return HeardPhrase(start, start + round(seconds * RATE), text, level)


def scaletta() -> list[Item]:
    """Silence 0-1 s, reply 1-4, silence 4-6, beep 6-6.2, silence 6.2-9, music 9-12 (seconds)."""
    return [
        item("silence", 0.0, 1.0),
        item("reply", 1.0, 3.0, REPLY_TEXT),
        item("silence", 4.0, 2.0),
        item("beep", 6.0, 0.2),
        item("silence", 6.2, 2.8),
        item("music", 9.0, 3.0),
    ]


# --- the fourth base number ------------------------------------------------------------------


def test_phantom_counts_only_non_empty_texts() -> None:
    phrases = [heard(5.0, ""), heard(7.0, "   "), heard(7.5, "boh"), heard(8.0, "ciao")]
    numbers = phantoms(phrases, scaletta(), settings())
    assert numbers.raw == 2
    assert numbers.hours == pytest.approx((3.0 + 0.2 + 3.0) / 3600)  # what is not silence
    assert phantoms([], scaletta(), settings()).raw == 0  # no phrases: zeros, no division


def test_defenses_drop_an_echo_of_the_reply_text() -> None:
    echo = heard(2.0, "a Torino c'è il sole")
    voice = heard(3.0, "apri Chrome")
    numbers = phantoms([echo, voice], scaletta(), settings())
    assert (numbers.raw, numbers.after_defenses) == (2, 1)


def test_defense_by_level_needs_the_pair_level() -> None:
    quiet = heard(2.0, "apri Chrome", level=-30.0)
    loud = heard(3.0, "apri Edge", level=-12.0)
    with_level = phantoms([quiet, loud], scaletta(), settings(), echo_level_dbfs=-24.0)
    assert (with_level.raw, with_level.after_defenses) == (2, 1)  # the quiet one is echo
    without = phantoms([quiet, loud], scaletta(), settings())
    assert without.after_defenses == 2  # no pair, no level rule


def test_tail_after_own_sound_is_deaf() -> None:
    tail_ms = settings().conversation.echo_tail_ms
    assert tail_ms > 0
    inside_reply_tail = heard(4.0 + tail_ms / 2000, "una frase")
    after_reply_tail = heard(4.0 + tail_ms / 1000 + 0.3, "un'altra frase")
    on_the_beep = heard(6.1, "sul bip")
    after_beep_tail = heard(6.2 + tail_ms / 1000 + 0.3, "dopo il bip")
    phrases = [inside_reply_tail, after_reply_tail, on_the_beep, after_beep_tail]
    numbers = phantoms(phrases, scaletta(), settings())
    assert (numbers.raw, numbers.after_defenses) == (4, 2)


def test_defenses_do_not_act_on_music() -> None:
    on_music = [heard(9.5, "apri Chrome", level=-40.0), heard(10.0, "boh")]
    numbers = phantoms(on_music, scaletta(), settings(), echo_level_dbfs=-24.0)
    assert (numbers.raw, numbers.after_defenses) == (2, 2)


def test_wakes_are_carried_into_the_count() -> None:
    assert phantoms([], scaletta(), settings(), wakes=3).wakes == 3


def test_pair_level_follows_the_pair_rule() -> None:
    barge = settings().conversation
    assert barge.echo_level_by_pair  # the shipped pair
    mic_part, out_part, level = barge.echo_level_by_pair[0]
    assert measure.echo_level_for(settings(), f"Mic {mic_part}", f"Out {out_part}") == level
    assert measure.echo_level_for(settings(), "Altro microfono", "Altre casse") is None


# --- the measurement -------------------------------------------------------------------------


def make_sitting(tmp_path: Path) -> Sitting:
    """The playlist of the mix tests (replies full and ducked, twice, a music and a video) with a
    loud burst in the first reply of every track but `communications`."""
    items: list[Item] = []
    position = 0

    def add(kind: str, text: str | None, gain: float, seconds: float) -> None:
        nonlocal position
        samples = np.zeros(round(seconds * RATE), dtype=np.float32)
        items.append(Item(kind, kind, text, gain, position / RATE, samples))  # type: ignore[arg-type]
        position += len(samples)

    add("silence", None, 1.0, 2.0)
    for _ in range(2):
        for gain in (1.0, 0.3):
            for index in (0, 1):
                add("reply", f"risposta {index}", gain, 0.6)
                add("silence", None, 1.0, 0.25)
    add("silence", None, 1.0, 2.0)
    add("music", None, 1.0, 3.0)
    add("silence", None, 1.0, 2.0)
    add("video", None, 1.0, 3.0)
    total = position
    burst = np.zeros(total, dtype=np.float32)
    start = round(2.1 * RATE)
    burst[start : start + 4000] = 0.3  # the echo of the first reply: loud for the fake detector
    tracks = {name: burst.copy() for name in ("default", "raw", "loopback", "played")}
    tracks["communications"] = np.zeros(total, dtype=np.float32)
    delays = {f"{ref}:{mic}": None for ref in ("loopback", "played") for mic in ("default", "raw")}
    return Sitting(tmp_path, tracks, items, 0.3, delays)  # type: ignore[arg-type]


class Subtractor:
    """A fake canceller: the microphone minus the reference."""

    def process(self, mic: np.ndarray, reference: np.ndarray) -> np.ndarray:
        return (mic.astype(np.int32) - reference.astype(np.int32)).astype(np.int16)


class Passthrough:
    def process(self, mic: np.ndarray, reference: np.ndarray) -> np.ndarray:
        return mic


class FakeWake:
    """Fires on any block as loud as a phrase."""

    def process(self, frame: np.ndarray) -> tuple[str, float] | None:
        return ("claudio", 0.9) if np.abs(frame).max() > 3000 else None

    def reset(self) -> None:
        pass


def fake_canceller(name: str, delay_ms: int):
    return Passthrough() if name == "none" else Subtractor()


def phrase_audio(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (0.2 * rng.standard_normal(round(0.3 * RATE))).astype(np.float32)


def clean_phrases() -> list[CleanPhrase]:
    return [
        CleanPhrase(
            Phrase("s1", "Claudio, apri Chrome.", None), phrase_audio(1), "default", "webcam"
        ),
        CleanPhrase(Phrase("s2", "Che ore sono?", None), phrase_audio(2), "default", "webcam"),
        CleanPhrase(Phrase("s3", "Claudio, apri Chrome.", None), phrase_audio(3), "raw", "webcam"),
        CleanPhrase(Phrase("h1", "Che ore sono?", None), phrase_audio(4), "default", "headset"),
    ]


def instruments(matcher: CommandMatcher, fake_vad, vad_settings, text: str):
    """Whisper always writes `text`; the speech detector is the real one over a fake model."""

    def transcribe(audio: np.ndarray, variant: stt_bench.Variant) -> str:
        return text

    return measure.Instruments(
        transcribe=transcribe,
        variant=stt_bench.parse_variant("live"),
        endpointer=Endpointer(fake_vad, vad_settings, RATE),
        wake=FakeWake(),
        matcher=matcher,
        make_canceller=fake_canceller,
    )


def run_measure(tmp_path: Path, matcher, fake_vad, vad_settings) -> measure.Measurement:
    return measure.measure(
        make_sitting(tmp_path),
        clean_phrases(),
        instruments(matcher, fake_vad, vad_settings, "apri chrome"),
        settings(),
        seed=1,
        echo_level_dbfs=EXPECTED_ECHO_DBFS,
        warmup_s=0.2,
        progress=lambda text: None,
    )


def test_report_has_a_row_per_engine_and_variant(tmp_path, matcher, fake_vad, vad_settings) -> None:
    result = run_measure(tmp_path, matcher, fake_vad, vad_settings)
    report = measure.render_markdown(result)
    for engine in ("none", "aec3_loopback", "aec3_played", "webrtc_loopback"):
        assert report.count(f"| {engine} |") == 2  # the default variant and the raw one
    assert "## Variante default" in report and "## Variante raw" in report
    assert "communications" in report  # Windows' own cancellation, in the default table
    assert "Ritardo" in report and "Deriva" in report


def test_engine_that_cancels_the_echo_leaves_no_phantom(
    tmp_path, matcher, fake_vad, vad_settings
) -> None:
    result = run_measure(tmp_path, matcher, fake_vad, vad_settings)
    rows = {(r.variant, r.engine): r for r in result.rows}
    assert rows[("default", "none")].phantoms.raw >= 1  # the burst alone is heard as a phrase
    assert rows[("default", "aec3_loopback")].phantoms.raw == 0
    assert rows[("default", "aec3_loopback")].attenuation_db["reply"] is None or (
        rows[("default", "aec3_loopback")].attenuation_db["reply"] > 20
    )
    # Over the quiet room alone the headset phrase is scored too.
    headset = rows[("default", "none")].numbers["headset:alone"]
    assert headset.commands + headset.claude_total == 1


def test_wakes_lost_and_false_are_counted_per_mixture(
    tmp_path, matcher, fake_vad, vad_settings
) -> None:
    result = run_measure(tmp_path, matcher, fake_vad, vad_settings)
    row = next(r for r in result.rows if r.variant == "default" and r.engine == "none")
    assert row.wake_phrases >= 1  # mixtures whose true text starts with "Claudio"
    assert 0 <= row.wake_lost <= row.wake_phrases
    assert row.wake_false >= 0


def test_json_and_markdown_land_in_the_sitting_folder(
    tmp_path, matcher, fake_vad, vad_settings
) -> None:
    result = run_measure(tmp_path, matcher, fake_vad, vad_settings)
    measure.write_results(result, tmp_path)
    data = json.loads((tmp_path / "risultati.json").read_text(encoding="utf-8"))
    assert {r["engine"] for r in data["rows"]} == {
        "none",
        "aec3_loopback",
        "aec3_played",
        "webrtc_loopback",
    }
    assert (tmp_path / "risultati.md").read_text(encoding="utf-8").startswith("# ")


def test_no_pair_is_said_in_the_report(tmp_path, matcher, fake_vad, vad_settings) -> None:
    result = measure.measure(
        make_sitting(tmp_path),
        clean_phrases(),
        instruments(matcher, fake_vad, vad_settings, "apri chrome"),
        settings(),
        seed=1,
        echo_level_dbfs=None,
        warmup_s=0.2,
        progress=lambda text: None,
    )
    assert "senza coppia" in measure.render_markdown(result).lower()


def test_help_loads_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        measure.main(["--help"])
    assert stop.value.code == 0
    assert "seduta" in capsys.readouterr().out.lower()

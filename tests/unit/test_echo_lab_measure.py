"""Tests for tools/echo_lab/measure.py and the fourth base number in count.py.

Whisper, the wake word, the cancellers and the speech detector are fakes: no model is loaded and
no device is opened. The sittings are synthetic and live in memory.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from claudio.app import ECHO_MARGIN_DB
from claudio.audio.vad import Endpointer
from claudio.config import PROJECT_ROOT, Settings, load_settings
from claudio.router.matcher import CommandMatcher

sys.path.insert(0, str(PROJECT_ROOT / "tools"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from echo_lab import measure
from echo_lab.align import Delay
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
    numbers = phantoms(phrases, scaletta(), settings())["total"]
    assert numbers.raw == 2
    assert numbers.hours == pytest.approx((3.0 + 0.2 + 3.0) / 3600)  # what is not silence
    assert phantoms([], scaletta(), settings())["total"].raw == 0  # no phrases: zeros, no division


def test_defenses_drop_an_echo_of_the_reply_text() -> None:
    echo = heard(2.0, "a Torino c'è il sole")
    voice = heard(3.0, "apri Chrome")
    numbers = phantoms([echo, voice], scaletta(), settings())["total"]
    assert (numbers.raw, numbers.after_defenses) == (2, 1)


def test_defense_by_level_needs_the_pair_level() -> None:
    quiet = heard(2.0, "apri Chrome", level=-30.0)
    loud = heard(3.0, "apri Edge", level=-12.0)
    with_level = phantoms([quiet, loud], scaletta(), settings(), echo_level_dbfs=-24.0)["total"]
    assert (with_level.raw, with_level.after_defenses) == (2, 1)  # the quiet one is echo
    without = phantoms([quiet, loud], scaletta(), settings())["total"]
    assert without.after_defenses == 2  # no pair, no level rule


def test_tail_after_own_sound_is_deaf() -> None:
    tail_ms = settings().conversation.echo_tail_ms
    assert tail_ms > 0
    inside_reply_tail = heard(4.0 + tail_ms / 2000, "una frase")
    after_reply_tail = heard(4.0 + tail_ms / 1000 + 0.3, "un'altra frase")
    on_the_beep = heard(6.1, "sul bip")
    after_beep_tail = heard(6.2 + tail_ms / 1000 + 0.3, "dopo il bip")
    phrases = [inside_reply_tail, after_reply_tail, on_the_beep, after_beep_tail]
    numbers = phantoms(phrases, scaletta(), settings())["total"]
    assert (numbers.raw, numbers.after_defenses) == (4, 2)


def test_defenses_do_not_act_on_music() -> None:
    on_music = [heard(9.5, "apri Chrome", level=-40.0), heard(10.0, "boh")]
    numbers = phantoms(on_music, scaletta(), settings(), echo_level_dbfs=-24.0)["total"]
    assert (numbers.raw, numbers.after_defenses) == (2, 2)


def test_wakes_are_carried_into_the_count() -> None:
    assert phantoms([], scaletta(), settings(), wakes=[100, 200, 300])["total"].wakes == 3


def kinds_playlist() -> list[Item]:
    """Silence 0-1, a full reply 1-3, a ducked one 4-6, a beep 7-7.2, music 8-10 (seconds)."""

    def at(kind: str, start: float, seconds: float, gain: float = 1.0) -> Item:
        samples = np.zeros(round(seconds * RATE), dtype=np.float32)
        return Item(kind, kind, "una risposta", gain, start, samples)  # type: ignore[arg-type]

    return [
        item("silence", 0.0, 1.0),
        at("reply", 1.0, 2.0),
        item("silence", 3.0, 1.0),
        at("reply", 4.0, 2.0, gain=0.3),
        item("silence", 6.0, 1.0),
        at("beep", 7.0, 0.2),
        item("silence", 7.2, 0.8),
        at("music", 8.0, 2.0),
    ]


def test_phantoms_are_counted_per_kind_each_with_its_own_hours() -> None:
    phrases = [heard(5.0, "boh"), heard(5.5, "ciao"), heard(7.1, "bip"), heard(9.0, "musica")]
    counted = phantoms(phrases, kinds_playlist(), settings())
    assert counted["reply_ducked"].raw == 2 and counted["reply_full"].raw == 0
    assert counted["beep"].raw == 1 and counted["music"].raw == 1 and counted["video"].raw == 0
    assert counted["reply_full"].hours == pytest.approx(2.0 / 3600)
    assert counted["reply_ducked"].hours == pytest.approx(2.0 / 3600)
    assert counted["total"].raw == 4
    assert counted["total"].hours == pytest.approx(6.2 / 3600)


def test_a_reply_tail_belongs_to_the_reply() -> None:
    counted = phantoms([heard(3.5, "coda")], kinds_playlist(), settings())
    assert counted["reply_full"].raw == 1


def test_wakes_are_counted_raw_and_after_the_defenses() -> None:
    # In a reply and on a beep Claudio is deaf; on the music it is not.
    wakes = [round(2.0 * RATE), round(7.1 * RATE), round(9.0 * RATE)]
    counted = phantoms([], kinds_playlist(), settings(), wakes=wakes)
    assert (counted["total"].wakes, counted["total"].wakes_after_defenses) == (3, 1)
    assert counted["reply_full"].wakes == 1 and counted["reply_full"].wakes_after_defenses == 0
    assert counted["music"].wakes_after_defenses == 1


def test_the_level_rule_has_claudios_margin() -> None:
    inside = heard(2.0, "apri Chrome", level=-24.0 + ECHO_MARGIN_DB - 0.5)
    outside = heard(2.5, "apri Edge", level=-24.0 + ECHO_MARGIN_DB + 0.5)
    counted = phantoms([inside, outside], kinds_playlist(), settings(), echo_level_dbfs=-24.0)
    assert (counted["total"].raw, counted["total"].after_defenses) == (2, 1)


def test_attenuation_takes_out_the_noise_of_the_first_30_seconds() -> None:
    rng = np.random.default_rng(1)
    total = 32 * RATE
    noise = (0.01 * rng.standard_normal(total)).astype(np.float32)  # power 1e-4
    tone = (0.0141421 * np.sin(np.arange(RATE) * 0.3)).astype(np.float32)  # power 1e-4
    mic = noise.copy()
    mic[30 * RATE : 31 * RATE] += tone
    out = np.zeros(total, dtype=np.float32)
    out[30 * RATE : 31 * RATE] = 0.1 * tone  # power 1e-6
    items = [
        item("silence", 0.0, 30.0),
        Item("reply", "reply", None, 1.0, 30.0, tone),
    ]
    # With the noise taken out: 1e-4 against 1e-6 is 20 dB (23 dB if the noise stayed in).
    assert measure.attenuation_db(mic, out, items, "reply") == pytest.approx(20.0, abs=0.7)


def test_attenuation_is_none_when_nothing_is_left_after_the_noise() -> None:
    total = 31 * RATE
    mic = np.zeros(total, dtype=np.float32)
    mic[: 30 * RATE] = 0.1  # loud before anything plays, quiet during the reply
    out = np.full(total, 0.01, dtype=np.float32)
    items = [item("silence", 0.0, 30.0), item("reply", 30.0, 1.0)]
    assert measure.attenuation_db(mic, out, items, "reply") is None


def test_a_sitting_that_is_not_whole_gives_its_reasons() -> None:
    whole = {
        "stopped_because": None,
        "played_s": 10.0,
        "output_started_at": 100.0,
        "playlist": [{"start_s": 0.0, "length": 10 * RATE}],
        "tracks": {
            "default": {"samples": 11 * RATE, "discontinuities": 0, "started_at": 100.0},
        },
    }
    assert measure.incomplete_reasons(whole) == []
    broken = json.loads(json.dumps(whole))
    broken["stopped_because"] = "in corso"
    broken["played_s"] = 8.0
    broken["tracks"]["default"] |= {"samples": 5 * RATE, "discontinuities": 2}
    text = " | ".join(measure.incomplete_reasons(broken))
    assert "in corso" in text and "scaletta" in text and "discontinuità" in text
    assert "campioni" in text


def test_measure_refuses_a_partial_sitting_unless_forced(tmp_path, monkeypatch, capsys) -> None:
    meta = {"stopped_because": "interrotta da Ctrl+C", "playlist": [], "tracks": {}}
    (tmp_path / "seduta.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(measure, "running_processes", lambda: [])
    with pytest.raises(SystemExit) as stop:
        measure.main([str(tmp_path)])
    assert "incompleta" in str(stop.value) and "Ctrl+C" in str(stop.value)
    assert "--forza" in measure.parser().format_help()


def ramp_sitting(tmp_path: Path, loopback_scales: tuple[float, float]) -> Sitting:
    items = [
        Item("reply", "r", "a", 1.0, 0.0, np.ones(RATE, dtype=np.float32) * 0.1),
        Item("reply", "r", "b", 1.0, 2.0, np.ones(RATE, dtype=np.float32) * 0.1),
    ]
    played = np.zeros(3 * RATE, dtype=np.float32)
    loopback = np.zeros_like(played)
    for item_, scale in zip(items, loopback_scales, strict=True):
        start = round(item_.start_s * RATE)
        played[start : start + RATE] = 0.1
        loopback[start + 20 : start + RATE + 20] = 0.1 * scale  # 20 samples late
    tracks = {"played": played, "loopback": loopback}
    return Sitting(tmp_path, tracks, items, 0.3, {"played:loopback": Delay(20, 0.9)})


def test_a_loopback_ratio_that_moves_is_a_warning(tmp_path: Path) -> None:
    moved = measure.sitting_warnings(ramp_sitting(tmp_path, (1.0, 0.5)))
    assert any("Windows ha toccato il volume" in warning for warning in moved)
    assert measure.sitting_warnings(ramp_sitting(tmp_path, (0.5, 0.5))) == []


def test_drift_and_a_weak_delay_are_warnings(tmp_path: Path) -> None:
    sitting = ramp_sitting(tmp_path, (1.0, 1.0))
    sitting.drifts = {"default": 25.0, "raw": 3.0}
    sitting.delays["played:default"] = Delay(100, 0.1)
    text = " ".join(measure.sitting_warnings(sitting))
    assert "deriva di «default»" in text and "«raw»" not in text
    assert "played:default" in text and "0.10" in text


def test_a_level_far_from_the_test_sets_is_a_warning() -> None:
    def clean(identifier: str, amplitude: float) -> CleanPhrase:
        audio = (amplitude * np.ones(RATE)).astype(np.float32)
        return CleanPhrase(Phrase(identifier, "x", None), audio, "default", "webcam")

    phrases = [
        clean("v1-webcam-01", 0.2),
        clean("v2-webcam-01", 0.2),
        clean("seduta-default-01", 0.05),
    ]
    assert measure.level_difference_db(phrases) == pytest.approx(-12.04, abs=0.1)
    assert measure.level_difference_db(phrases[:2]) is None


def test_the_live_cut_hears_what_the_detector_closes(matcher, fake_vad, vad_settings) -> None:
    ins = instruments(matcher, fake_vad, vad_settings, "apri chrome")
    rng = np.random.default_rng(3)
    signal = np.zeros(3 * RATE, dtype=np.int16)
    burst = (9000 * rng.standard_normal(RATE // 2)).astype(np.int16)
    signal[RATE : RATE + RATE // 2] = burst
    on_it = (RATE, RATE + RATE // 2)
    away = (round(2.2 * RATE), round(2.6 * RATE))
    assert measure.live_text(signal, 1.0, 0.0, on_it, ins) == "apri chrome"
    assert measure.live_text(signal, 1.0, 0.0, away, ins) == ""


def test_every_pair_is_written_before_the_end(tmp_path, matcher, fake_vad, vad_settings) -> None:
    seen: list[measure.Measurement] = []
    result = measure.measure(
        make_sitting(tmp_path),
        clean_phrases(),
        instruments(matcher, fake_vad, vad_settings, "apri chrome"),
        settings(),
        seed=1,
        echo_level_dbfs=EXPECTED_ECHO_DBFS,
        warmup_s=0.2,
        progress=lambda text: None,
        checkpoint=seen.append,
    )
    assert [len(m.rows) for m in seen] == list(range(1, 9))
    assert all(m.partial for m in seen) and not result.partial
    assert "RISULTATI PARZIALI" in measure.render_markdown(seen[0])


def test_both_cuts_and_the_kinds_are_in_the_report(
    tmp_path, matcher, fake_vad, vad_settings
) -> None:
    result = run_measure(tmp_path, matcher, fake_vad, vad_settings)
    row = result.rows[0]
    assert set(row.heard_live) == set(row.heard) and row.numbers_live
    assert set(row.phantoms) == {"total", "reply_full", "reply_ducked", "beep", "music", "video"}
    report = measure.render_markdown(result)
    assert "Taglio esatto e taglio dal vivo" in report and "reply_ducked" in report
    assert "dal vivo" in report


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
    for variant in ("default", "raw"):
        main_table = report.split(f"## Variante {variant}")[1].split("### Quarto numero")[0]
        for engine in ("none", "aec3_loopback", "aec3_played", "webrtc_loopback"):
            assert main_table.count(f"| {engine} |") == 1
    assert "## Variante default" in report and "## Variante raw" in report
    assert "communications" in report  # Windows' own cancellation, in the default table
    assert "Ritardo" in report and "Deriva" in report


def test_engine_that_cancels_the_echo_leaves_no_phantom(
    tmp_path, matcher, fake_vad, vad_settings
) -> None:
    result = run_measure(tmp_path, matcher, fake_vad, vad_settings)
    rows = {(r.variant, r.engine): r for r in result.rows}
    assert (
        rows[("default", "none")].phantoms["total"].raw >= 1
    )  # the burst alone is heard as a phrase
    assert rows[("default", "aec3_loopback")].phantoms["total"].raw == 0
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

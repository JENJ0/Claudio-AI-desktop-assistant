"""Tests for tools/echo_lab/measure.py and the fourth base number in count.py.

Whisper, the wake word, the cancellers and the speech detector are fakes: no model is loaded and
no device is opened. The sittings are synthetic and live in memory.
"""

import json
import sys
import types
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
from echo_lab.mix import CleanPhrase, Mixture, Sitting
from echo_lab.sitting import RATE, TAIL_S, Item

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
    # Every sound and the pause after it (the rule of the kinds); the first silence is nobody's.
    assert numbers.hours == pytest.approx(11.0 / 3600)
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
    assert counted["reply_full"].hours == pytest.approx(3.0 / 3600)  # 2 s and the pause after
    assert counted["reply_ducked"].hours == pytest.approx(3.0 / 3600)
    assert counted["total"].raw == 4
    assert counted["total"].hours == pytest.approx(9.0 / 3600)


def test_the_hours_of_a_kind_include_the_pause_that_follows_its_sound() -> None:
    # A beep is 0.2 s of sound and 0.8 s of pause: a phrase in that pause is counted for the
    # beep, so the hours of the beep must be the whole second, not the 0.2 s.
    counted = phantoms([heard(7.5, "dopo il bip")], kinds_playlist(), settings())
    assert counted["beep"].raw == 1
    assert counted["beep"].hours == pytest.approx(1.0 / 3600)
    kinds = ("reply_full", "reply_ducked", "beep", "music", "video")
    assert sum(counted[k].hours for k in kinds) == pytest.approx(counted["total"].hours)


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


def reply_playlist() -> list[Item]:
    return [item("silence", 0.0, 30.0), item("reply", 30.0, 1.0)]


def test_attenuation_is_missing_when_the_microphone_is_at_the_noise_during_the_reply() -> None:
    # The microphone sits at the room's noise also while the reply plays: nothing to compare.
    # (Without the noise taken out this was a 24 dB ratio.)
    total = 31 * RATE
    mic = np.full(total, 0.125, dtype=np.float32)
    out = np.full(total, 0.0078125, dtype=np.float32)
    assert measure.attenuation_db(mic, out, reply_playlist(), "reply") is None
    assert measure.attenuation_db(mic, out, reply_playlist(), "music") is None  # no such item


def test_attenuation_says_below_the_noise_when_the_echo_is_gone() -> None:
    total = 31 * RATE
    mic = np.full(total, 0.125, dtype=np.float32)
    mic[30 * RATE :] = 0.5  # a clear echo before the canceller
    out = np.full(total, 0.0078125, dtype=np.float32)  # the room's noise, also during the reply
    assert measure.attenuation_db(mic, out, reply_playlist(), "reply") == measure.BELOW_NOISE
    assert measure._db(measure.BELOW_NOISE) == "sotto il rumore"
    assert measure._db(None) == measure.DASH
    assert measure._db(12.34) == "12.3"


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


def whole_meta() -> dict:
    return {
        "stopped_because": None,
        "played_s": 10.0,
        "output_started_at": 100.0,
        "output_underflows": 0,
        "playlist": [{"start_s": 0.0, "length": 10 * RATE}],
        "tracks": {
            "default": {
                "samples": 10 * RATE + TAIL_S * RATE,
                "discontinuities": 0,
                "started_at": 100.0,
            },
        },
    }


def test_the_capture_lead_counts_in_the_expected_samples() -> None:
    # The capture opened 0.5 s before the output: it holds 0.5 s more than played + tail.
    meta = whole_meta()
    meta["tracks"]["default"]["started_at"] = 99.5
    meta["tracks"]["default"]["samples"] = round((0.5 + 10 + TAIL_S) * RATE)
    assert measure.incomplete_reasons(meta) == []
    meta["tracks"]["default"]["samples"] = round((10 + TAIL_S) * RATE)  # the lead is missing
    assert "campioni" in " ".join(measure.incomplete_reasons(meta))


def test_an_output_that_fell_behind_makes_the_sitting_incomplete() -> None:
    meta = whole_meta()
    meta["output_underflows"] = 3
    reasons = measure.incomplete_reasons(meta)
    assert len(reasons) == 1 and "3" in reasons[0] and "indietro" in reasons[0]


def test_a_communications_line_that_is_not_the_output_is_a_warning() -> None:
    same = {"output": "Casse", "communications_output": "Casse"}
    assert measure.communications_warnings(same) == []
    assert measure.communications_warnings({"output": "Casse"}) == []  # an older sitting
    other = measure.communications_warnings({"output": "Casse", "communications_output": "Cuffia"})
    assert len(other) == 1 and "Casse" in other[0] and "Cuffia" in other[0]
    unread = measure.communications_warnings({"output": "Casse", "communications_output": None})
    assert len(unread) == 1 and "non letta" in unread[0]


def refuse_and_force_setup(tmp_path: Path, monkeypatch) -> list:
    meta = {
        "stopped_because": "interrotta da Ctrl+C",
        "playlist": [],
        "tracks": {},
        "output": "Casse",
        "communications_output": "Cuffia",
    }
    (tmp_path / "seduta.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(measure, "running_processes", lambda: [])
    return []


def test_measure_refuses_a_partial_sitting_unless_forced(tmp_path, monkeypatch, capsys) -> None:
    refuse_and_force_setup(tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as stop:
        measure.main([str(tmp_path)])
    assert "incompleta" in str(stop.value) and "Ctrl+C" in str(stop.value)
    assert "--forza" in measure.parser().format_help()


def test_forced_measure_goes_on_with_the_reasons_first(tmp_path, monkeypatch, capsys) -> None:
    refuse_and_force_setup(tmp_path, monkeypatch)
    calls: list[dict] = []
    written: list[Path] = []
    fake_sitting = types.SimpleNamespace(tracks={"played": np.zeros(RATE, dtype=np.float32)})
    phrase = CleanPhrase(Phrase("p", "ciao", None), phrase_audio(1), "default", "webcam")
    monkeypatch.setattr(measure, "load_sitting", lambda folder: fake_sitting)
    monkeypatch.setattr(measure, "load_clean_phrases", lambda folder: [phrase])
    monkeypatch.setattr(measure, "build_instruments", lambda settings: object())
    monkeypatch.setattr(measure, "measure", lambda *a, **k: calls.append(k) or "result")
    monkeypatch.setattr(measure, "write_results", lambda result, folder: written.append(folder))
    measure.main([str(tmp_path), "--forza"])
    assert len(calls) == 1
    notes = " | ".join(calls[0]["notes"])
    assert "Ctrl+C" in notes and "forzata" in notes  # the reasons of the incomplete sitting
    assert "Cuffia" in notes  # and the warning on the Windows line
    assert written == [tmp_path]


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


def test_a_delay_that_could_not_be_estimated_is_a_warning(tmp_path: Path) -> None:
    sitting = ramp_sitting(tmp_path, (1.0, 1.0))
    sitting.delays["played:loopback"] = None
    sitting.delays["loopback:default"] = None
    text = " ".join(measure.sitting_warnings(sitting))
    assert "played:loopback" in text and "loopback:default" in text
    assert text.count("non stimato") == 2


def sitting_phrases_at(sitting_level: float, test_set_level: float) -> list[CleanPhrase]:
    def clean(identifier: str, amplitude: float) -> CleanPhrase:
        audio = (amplitude * phrase_audio(1) / 0.2).astype(np.float32)
        return CleanPhrase(Phrase(identifier, "Che ore sono?", None), audio, "default", "webcam")

    return [
        clean("v1-webcam-01", test_set_level),
        clean("v2-webcam-01", test_set_level),
        clean("seduta-default-01", sitting_level),
    ]


def test_measure_warns_when_the_sitting_phrases_are_far_in_level(
    tmp_path, matcher, fake_vad, vad_settings
) -> None:
    def run(sitting_level: float) -> measure.Measurement:
        return measure.measure(
            make_sitting(tmp_path),
            sitting_phrases_at(sitting_level, 0.2),
            instruments(matcher, fake_vad, vad_settings, "apri chrome"),
            settings(),
            seed=1,
            echo_level_dbfs=EXPECTED_ECHO_DBFS,
            warmup_s=0.2,
            progress=lambda text: None,
        )

    far = run(0.02)  # 20 dB under the test sets
    assert any("dB rispetto a quelle dei test set" in w for w in far.warnings)
    assert not any("dB rispetto a quelle dei test set" in w for w in run(0.2).warnings)


def test_the_voice_onset_of_each_set_is_printed_and_saved(
    tmp_path, matcher, fake_vad, vad_settings
) -> None:
    lead = np.zeros(10240, dtype=np.float32)  # 640 ms before the voice

    def clean(identifier: str, audio: np.ndarray) -> CleanPhrase:
        return CleanPhrase(Phrase(identifier, "ciao", None), audio, "default", "webcam")

    voice = phrase_audio(1)
    phrases = [
        clean("v1-webcam-01", np.concatenate([lead, voice])),
        clean("v1-webcam-02", voice),  # onset 0
        clean("v1-webcam-03", np.concatenate([lead, voice])),
        clean("seduta-default-01", voice),
    ]
    stats = measure.voice_onset_stats(phrases)
    assert stats["v1-webcam"] == measure.OnsetStats(median_ms=640.0, zeros=1, clips=3)
    assert stats["seduta-default"] == measure.OnsetStats(median_ms=0.0, zeros=1, clips=1)
    messages: list[str] = []
    result = measure.measure(
        make_sitting(tmp_path),
        phrases,
        instruments(matcher, fake_vad, vad_settings, "apri chrome"),
        settings(),
        seed=1,
        echo_level_dbfs=None,
        warmup_s=0.2,
        progress=messages.append,
    )
    assert result.voice_onsets == stats
    assert any("v1-webcam" in m and "640" in m and "1/3" in m for m in messages)
    data = json.loads(json.dumps(measure.asdict(result), default=str))
    assert data["voice_onsets"]["v1-webcam"] == {"median_ms": 640.0, "zeros": 1, "clips": 3}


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
    assert measure.live_hearing(signal, 1.0, 0.0, on_it, ins) == ("apri chrome", 0)
    assert measure.live_hearing(signal, 1.0, 0.0, away, ins) == ("", 0)


def test_the_live_cut_closes_a_phrase_still_open_at_the_end_and_counts_it(
    matcher, fake_vad, vad_settings
) -> None:
    # The burst runs to the last sample: the detector has no silence to close it with, only
    # `flush` does. The count of such phrases is what says the live cut is optimistic there.
    ins = instruments(matcher, fake_vad, vad_settings, "apri chrome")
    rng = np.random.default_rng(4)
    signal = np.zeros(2 * RATE, dtype=np.int16)
    signal[RATE:] = (9000 * rng.standard_normal(RATE)).astype(np.int16)
    hearing = measure.live_hearing(signal, 1.0, 0.0, (RATE, 2 * RATE), ins)
    assert hearing.text == "apri chrome" and hearing.flushed == 1


def test_the_live_cut_writes_only_the_phrases_that_touch_the_span(
    matcher, fake_vad, vad_settings
) -> None:
    written: list[int] = []

    def transcribe(audio: np.ndarray, variant: stt_bench.Variant) -> str:
        written.append(len(audio))
        return "apri chrome"

    ins = instruments(matcher, fake_vad, vad_settings, "x")
    ins.transcribe = transcribe
    rng = np.random.default_rng(5)
    signal = np.zeros(5 * RATE, dtype=np.int16)
    for first in (RATE, 3 * RATE):  # two phrases, closed by the silence between and after
        signal[first : first + RATE // 2] = (9000 * rng.standard_normal(RATE // 2)).astype(np.int16)
    hearing = measure.live_hearing(signal, 1.0, 0.0, (RATE, RATE + RATE // 2), ins)
    assert hearing.text == "apri chrome"
    assert len(written) == 1  # the second phrase is closed but never sent to Whisper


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
    default_table = report.split("## Variante default")[1].split("### Quarto numero")[0]
    assert "| differenza di livello default→communications (Windows) |" in default_table
    assert "communications" not in report.split("## Variante raw")[1].split("### Quarto")[0]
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
    reply = rows[("default", "aec3_loopback")].attenuation_db["reply"]
    assert reply == measure.BELOW_NOISE or (isinstance(reply, float) and reply > 20)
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


def bare_mixture(delays: dict[str, Delay | None]) -> Mixture:
    silence = np.zeros(10, dtype=np.float32)
    return Mixture(
        "default:music:p", Phrase("p", "x", None), "music", "default", silence,
        {"loopback": silence, "played": silence}, (0, 10), None, delays,
    )  # fmt: skip


def test_a_mixture_delay_is_used_only_if_strong_and_near_the_global_one() -> None:
    pick = measure._engine_delay_ms
    strong = bare_mixture({"loopback": Delay(640, 0.9)})  # 40 ms
    assert pick(strong, "loopback", None, False, 20.0) == 40  # nothing to compare with
    assert pick(strong, "loopback", 30, False, 20.0) == 40  # 10 ms apart
    assert pick(strong, "loopback", 10, False, 20.0) == 10  # 30 ms apart: the global one
    assert pick(strong, "loopback", 10, False, 70.0) == 40  # a drift allows more
    weak = bare_mixture({"loopback": Delay(640, 0.1)})
    assert pick(weak, "loopback", 30, False, 20.0) == 30  # strength under 0.2: the global one
    assert pick(weak, "loopback", None, False, 20.0) == 0
    assert pick(bare_mixture({"loopback": None}), "loopback", 30, False, 20.0) == 30
    assert pick(strong, "loopback", 30, True, 20.0) == 0  # a headset take has no echo


def test_the_delay_tolerance_grows_with_the_drift_over_the_sitting() -> None:
    assert measure.delay_tolerance_ms(0.0, 1000.0) == pytest.approx(20.0)
    assert measure.delay_tolerance_ms(-50.0, 1000.0) == pytest.approx(70.0)  # 50 ppm · 1000 s


def test_measure_hands_each_mixture_its_own_delay(
    tmp_path, matcher, fake_vad, vad_settings, monkeypatch
) -> None:
    seen: list[tuple[str, int]] = []

    def recording(name: str, delay_ms: int):
        seen.append((name, delay_ms))
        return fake_canceller(name, delay_ms)

    real_build = measure.build_mixtures

    def build(*args, **kwargs):
        mixtures, skipped = real_build(*args, **kwargs)
        for mixture in mixtures:
            mixture.delays = {"loopback": Delay(320, 0.9), "played": Delay(320, 0.9)}  # 20 ms
        return mixtures, skipped

    monkeypatch.setattr(measure, "build_mixtures", build)
    ins = instruments(matcher, fake_vad, vad_settings, "apri chrome")
    ins.make_canceller = recording
    measure.measure(
        make_sitting(tmp_path),
        clean_phrases(),
        ins,
        settings(),
        seed=1,
        echo_level_dbfs=EXPECTED_ECHO_DBFS,
        warmup_s=0.2,
        progress=lambda text: None,
    )
    assert 20 in {delay for name, delay in seen if name == "aec3_loopback"}


def long_sitting(tmp_path: Path) -> Sitting:
    """Silence 5 s, music 85 s. The microphone is 160 samples (10 ms) behind in the first 65 s
    and 480 (30 ms) behind after, so only the early part tells 10 ms."""
    rng = np.random.default_rng(9)
    total = 90 * RATE
    played = (0.1 * rng.standard_normal(total)).astype(np.float32)
    played[: 5 * RATE] = 0
    mic = np.zeros_like(played)
    cut = 65 * RATE
    mic[160:cut] = played[: cut - 160]
    mic[cut + 480 :] = played[cut : total - 480]
    items = [item("silence", 0.0, 5.0), item("music", 5.0, 85.0)]
    tracks = {"played": played, "loopback": played, "default": mic}
    return Sitting(tmp_path, tracks, items, 0.3, {"played:default": Delay(800, 0.9)})


def test_the_echo_alone_uses_the_delay_of_the_first_60_seconds_with_sound(tmp_path: Path) -> None:
    sitting = long_sitting(tmp_path)  # the whole-sitting delay (800 samples) is wrong on purpose
    assert measure.echo_only_delay_ms(sitting, "played", "default", 50) == 10
    sitting.tracks["default"] = np.zeros_like(sitting.tracks["played"])  # no echo found
    assert measure.echo_only_delay_ms(sitting, "played", "default", 50) == 50  # the global one


def test_measure_hands_the_echo_alone_the_early_delay(
    tmp_path, matcher, fake_vad, vad_settings, monkeypatch
) -> None:
    handed: list[int] = []
    real = measure._echo_only_through

    def spy(*args, **kwargs):
        handed.append(args[-1])
        return real(*args, **kwargs)

    monkeypatch.setattr(measure, "_echo_only_through", spy)
    sitting = long_sitting(tmp_path)
    sitting.tracks["raw"] = sitting.tracks["default"]
    measure.measure(
        sitting,
        [CleanPhrase(Phrase("s", "x", None), phrase_audio(1), "default", "webcam")],
        instruments(matcher, fake_vad, vad_settings, "apri chrome"),
        settings(),
        seed=1,
        echo_level_dbfs=None,
        warmup_s=0.2,
        progress=lambda text: None,
    )
    assert handed and set(handed) == {10}  # not the 50 ms of the whole sitting


def test_the_phrases_closed_by_flush_are_counted_per_condition(
    tmp_path, matcher, fake_vad, vad_settings, monkeypatch
) -> None:
    monkeypatch.setattr(
        measure, "live_hearing", lambda *args, **kwargs: measure.LiveHearing("apri chrome", 1)
    )
    result = run_measure(tmp_path, matcher, fake_vad, vad_settings)
    row = next(r for r in result.rows if r.variant == "default" and r.engine == "none")
    wanted = {c: sum(f":{c}:" in key for key in row.heard) for c in measure.CONDITIONS}
    assert row.live_flushed == wanted and sum(wanted.values()) > 0
    measure.write_results(result, tmp_path)
    data = json.loads((tmp_path / "risultati.json").read_text(encoding="utf-8"))
    first = data["rows"][0]
    assert first["live_flushed"] == {
        c: sum(f":{c}:" in key for key in first["heard"]) for c in wanted
    }
    report = (tmp_path / "risultati.md").read_text(encoding="utf-8")
    assert "chiuse da `flush`" in report and "ottimista" in report


def test_help_loads_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        measure.main(["--help"])
    assert stop.value.code == 0
    assert "seduta" in capsys.readouterr().out.lower()

"""Tests for tools/echo_lab/mix.py: sittings are built in tmp_path from synthetic signals."""

import json
import sys
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf

from claudio.config import PROJECT_ROOT, load_settings
from claudio.safety.confirmation import Answer

sys.path.insert(0, str(PROJECT_ROOT / "tools"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from echo_lab.count import Phrase
from echo_lab.mix import (
    CleanPhrase,
    Mixture,
    Sitting,
    build_mixtures,
    load_clean_phrases,
    load_sitting,
)
from echo_lab.sitting import RATE, Item, item_json

STEP = 2**-18  # a ramp of multiples of STEP is exact in float32: a sample tells its position
SCALES = {"default": 1.0, "raw": 0.5, "loopback": 0.25, "played": 0.125}
WARMUP_S = 0.2
DUCK_SHIFT = round(1.7 * RATE)  # first ducked reply minus first full reply in make_items


def make_items() -> list[Item]:
    items: list[Item] = []
    position = 0

    def add(kind: str, source: str, text: str | None, gain: float, seconds: float) -> None:
        nonlocal position
        samples = np.zeros(round(seconds * RATE), dtype=np.float32)
        items.append(Item(kind, source, text, gain, position / RATE, samples))  # type: ignore[arg-type]
        position += len(samples)

    add("silence", "silence", None, 1.0, 2.0)
    for _ in range(2):
        for gain in (1.0, 0.3):
            for index in (0, 1):
                add("reply", f"reply-{index}", f"risposta {index}", gain, 0.6)
                add("silence", "silence", None, 1.0, 0.25)
    add("silence", "silence", None, 1.0, 2.0)
    add("music", "music", None, 1.0, 3.0)
    add("silence", "silence", None, 1.0, 2.0)
    add("video", "video", None, 1.0, 3.0)
    return items


def make_sitting(tmp_path: Path, with_raw: bool = True) -> Sitting:
    items = make_items()
    total = sum(len(item.samples) for item in items)
    ramp = (np.arange(total) * STEP).astype(np.float32)
    tracks = {name: (ramp * np.float32(scale)) for name, scale in SCALES.items()}
    if not with_raw:
        del tracks["raw"]
    return Sitting(tmp_path, tracks, items, 0.3, {})


def phrase_audio(seconds: float = 0.3, seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (0.1 * rng.standard_normal(round(seconds * RATE))).astype(np.float32)


def clean(
    audio: np.ndarray | None = None,
    variant: Literal["default", "raw"] = "default",
    microphone: Literal["webcam", "headset"] = "webcam",
    phrase_id: str = "p1",
) -> CleanPhrase:
    audio = phrase_audio() if audio is None else audio
    return CleanPhrase(Phrase(phrase_id, "ciao", None), audio, variant, microphone)


def start_of(samples: np.ndarray, scale: float) -> int:
    return round(float(samples[0]) / scale / STEP)


def echo_of(mixture: Mixture, phrase: CleanPhrase) -> np.ndarray:
    echo = mixture.mic.copy()
    echo[mixture.span[0] : mixture.span[1]] -= phrase.audio
    return echo


def by_condition(mixtures: list[Mixture], condition: str) -> list[Mixture]:
    return [m for m in mixtures if m.condition == condition]


def test_mix_is_the_sum_of_echo_and_phrase(tmp_path: Path) -> None:
    sitting = make_sitting(tmp_path)
    phrase = clean()
    mixtures, skipped = build_mixtures(sitting, [phrase], seed=1, warmup_s=WARMUP_S)
    assert skipped == []
    assert [m.condition for m in mixtures] == ["alone", "claudio", "music", "video"]
    warm = round(WARMUP_S * RATE)
    for mixture in by_condition(mixtures, "alone") + by_condition(mixtures, "music"):
        assert mixture.id == f"default:{mixture.condition}:p1"
        assert mixture.span == (warm, warm + len(phrase.audio))
        echo = echo_of(mixture, phrase)
        begin = start_of(echo, SCALES["default"])
        expected = sitting.tracks["default"][begin : begin + len(echo)]
        np.testing.assert_allclose(echo, expected, atol=1e-5)
        for name in ("loopback", "played"):
            reference = mixture.references[name]
            first = start_of(reference, SCALES[name])
            assert first == begin  # the references are cut at the same place
            np.testing.assert_array_equal(
                reference, sitting.tracks[name][first : first + len(reference)]
            )
        assert len(mixture.mic) == len(echo) == warm + len(phrase.audio) + round(0.5 * RATE)


def test_splice_switches_to_ducked_after_min_speech(tmp_path: Path) -> None:
    sitting = make_sitting(tmp_path)
    phrase = clean()
    mixtures, _ = build_mixtures(sitting, [phrase], seed=3, warmup_s=WARMUP_S)
    mixture = by_condition(mixtures, "claudio")[0]
    barge = round(load_settings().conversation.barge_in_min_speech_ms * RATE / 1000)
    warm = round(WARMUP_S * RATE)
    joint = warm + barge
    echo = echo_of(mixture, phrase)
    begin = start_of(echo, SCALES["default"])
    for name, mic_track in (
        ("default", echo),
        ("loopback", mixture.references["loopback"]),
        ("played", mixture.references["played"]),
    ):
        track = sitting.tracks[name]
        assert start_of(mic_track, SCALES[name]) == begin
        end = begin + len(mic_track)
        tolerance = 1e-5 if name == "default" else 0.0
        np.testing.assert_allclose(mic_track[:joint], track[begin : begin + joint], atol=tolerance)
        np.testing.assert_allclose(
            mic_track[joint:],
            track[begin + DUCK_SHIFT + joint : end + DUCK_SHIFT],
            atol=tolerance,
        )
    assert mixture.reply_text is not None
    assert "risposta" in mixture.reply_text
    assert by_condition(mixtures, "alone")[0].reply_text is None


def test_mix_never_runs_past_the_echo(tmp_path: Path) -> None:
    sitting = make_sitting(tmp_path)
    total = len(sitting.tracks["played"])
    # a phrase that does not fit anywhere is skipped, with the reason, never cut
    long_phrase = clean(audio=phrase_audio(seconds=5.0), phrase_id="long")
    mixtures, skipped = build_mixtures(sitting, [long_phrase], seed=1, warmup_s=WARMUP_S)
    assert mixtures == []
    assert sorted(i for i, _ in skipped) == sorted(
        f"default:{c}:long" for c in ("alone", "claudio", "music", "video")
    )
    assert all(reason == "frase più lunga del tratto di eco" for _, reason in skipped)
    # whatever the seed, the window stays in its stretch
    stretches = {
        "alone": (0, 2.0),
        "music": (2.0 + 6.8 + 2.0, 3.0),
        "video": (2.0 + 6.8 + 2.0 + 5.0, 3.0),
    }
    for seed in range(30):
        mixtures, skipped = build_mixtures(sitting, [clean()], seed=seed, warmup_s=WARMUP_S)
        assert skipped == []
        for mixture in mixtures:
            begin = start_of(mixture.references["played"], SCALES["played"])
            end = begin + len(mixture.mic)
            if mixture.condition in stretches:
                first, seconds = stretches[mixture.condition]
                assert begin >= round(first * RATE)
                assert end <= round((first + seconds) * RATE)
            else:
                assert begin >= round(2.0 * RATE)
                assert end + DUCK_SHIFT <= total


def test_same_seed_same_mixtures(tmp_path: Path) -> None:
    sitting = make_sitting(tmp_path)
    phrases = [clean(phrase_id="a"), clean(audio=phrase_audio(seed=9), phrase_id="b")]
    first, _ = build_mixtures(sitting, phrases, seed=7, warmup_s=WARMUP_S)
    second, _ = build_mixtures(sitting, phrases, seed=7, warmup_s=WARMUP_S)
    other, _ = build_mixtures(sitting, phrases, seed=8, warmup_s=WARMUP_S)
    assert [m.id for m in first] == [m.id for m in second]
    for one, two in zip(first, second, strict=True):
        np.testing.assert_array_equal(one.mic, two.mic)
        assert one.span == two.span
    assert any(not np.array_equal(a.mic, b.mic) for a, b in zip(first, other, strict=True))


def test_raw_phrases_use_the_raw_track_or_are_skipped(tmp_path: Path) -> None:
    sitting = make_sitting(tmp_path)
    mixtures, _ = build_mixtures(sitting, [clean(variant="raw")], seed=1, warmup_s=WARMUP_S)
    alone = by_condition(mixtures, "alone")[0]
    assert alone.id == "raw:alone:p1"
    assert abs(float(split_echo(alone)[0]) / SCALES["raw"] / STEP % 1) < 1e-3
    without_raw = make_sitting(tmp_path, with_raw=False)
    mixtures, skipped = build_mixtures(
        without_raw, [clean(variant="raw")], seed=1, warmup_s=WARMUP_S
    )
    assert mixtures == []
    assert len(skipped) == 4
    assert all("raw" in reason for _, reason in skipped)


def split_echo(mixture: Mixture) -> np.ndarray:
    return mixture.mic[: mixture.span[0]]  # the warm-up part: echo only


def test_headset_phrase_is_alone_on_a_hiss_never_zeros(tmp_path: Path) -> None:
    sitting = make_sitting(tmp_path)
    phrase = clean(microphone="headset", phrase_id="h1")
    mixtures, skipped = build_mixtures(sitting, [phrase], seed=1, warmup_s=WARMUP_S)
    assert skipped == []
    assert [m.condition for m in mixtures] == ["alone"]
    mixture = mixtures[0]
    warm = round(WARMUP_S * RATE)
    start, end = mixture.span
    assert (start, end) == (warm, warm + len(phrase.audio))
    np.testing.assert_array_equal(mixture.mic[start:end], phrase.audio)
    hiss = np.concatenate([mixture.mic[:start], mixture.mic[end:]])
    assert np.count_nonzero(hiss) == len(hiss)  # no digital zero
    level = 20 * np.log10(np.sqrt(np.mean(hiss.astype(np.float64) ** 2)))
    assert abs(level - -70.0) < 1.0
    assert len(mixture.mic) - end == round(0.5 * RATE)
    for name in ("loopback", "played"):
        assert len(mixture.references[name]) == len(mixture.mic)
        assert not mixture.references[name].any()


def write_sitting_files(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """A sitting on disk: the output starts 0.01 s after `default` and 0.02 s before `raw`."""
    rng = np.random.default_rng(2)
    played = (0.1 * rng.standard_normal(3 * RATE)).astype(np.float32)
    delay = 500
    aligned = np.zeros_like(played)
    aligned[delay:] = 0.5 * played[:-delay]
    default = np.concatenate([(0.05 * rng.standard_normal(160)).astype(np.float32), aligned])
    raw = (0.05 * rng.standard_normal(len(played))).astype(np.float32)
    items = make_items()[:2]
    items[1] = Item("reply", "reply-0", "ciao", 1.0, 1.0, played[RATE : 2 * RATE])
    sf.write(folder / "played.wav", played, RATE, subtype="FLOAT")
    sf.write(folder / "loopback.wav", played, RATE, subtype="FLOAT")
    sf.write(folder / "default.wav", default, RATE, subtype="FLOAT")
    sf.write(folder / "raw.wav", raw, RATE, subtype="FLOAT")
    meta = {
        "duck": 0.3,
        "output_started_at": 100.0,
        "modes": ["default", "raw", "loopback"],
        "tracks": {
            "loopback": {"file": "loopback.wav", "started_at": 100.0},
            "default": {"file": "default.wav", "started_at": 99.99},
            "raw": {"file": "raw.wav", "started_at": 100.02},
        },
        "playlist": [item_json(item) for item in items],
    }
    (folder / "seduta.json").write_text(json.dumps(meta), encoding="utf-8")
    return played, default


def test_load_sitting_puts_every_track_on_the_played_timeline(tmp_path: Path) -> None:
    played, default = write_sitting_files(tmp_path)
    sitting = load_sitting(tmp_path)
    assert sitting.duck == 0.3
    length = len(played)
    assert set(sitting.tracks) == {"played", "loopback", "default", "raw"}
    assert all(len(track) == length for track in sitting.tracks.values())
    np.testing.assert_array_equal(sitting.tracks["played"], played)
    np.testing.assert_array_equal(sitting.tracks["default"][:100], default[160:260])
    raw = sitting.tracks["raw"]
    assert not raw[:320].any()  # the capture started 0.02 s late: zeros first
    assert raw[320:].any()
    assert [item.kind for item in sitting.items] == ["silence", "reply"]
    np.testing.assert_array_equal(sitting.items[1].samples, played[RATE : 2 * RATE])
    delay = sitting.delays["played:default"]
    assert delay is not None
    assert abs(delay.samples - 500) <= 1
    assert set(sitting.delays) == {
        "loopback:default",
        "loopback:raw",
        "played:default",
        "played:raw",
    }


def write_wav(path: Path, audio: np.ndarray, rate: int = RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, rate, subtype="PCM_16")


def test_load_clean_phrases_reads_the_testsets_and_the_sitting(tmp_path: Path) -> None:
    data = tmp_path / "data"
    tone = phrase_audio(0.2)
    (data / "stt_testset").mkdir(parents=True)
    (data / "stt_testset" / "frasi.txt").write_text("uno\ndue\n", encoding="utf-8")
    write_wav(data / "stt_testset" / "Microfono_Logi_C270_HD_WebCam" / "01.wav", tone)
    write_wav(data / "stt_testset" / "Microfono_Wireless_Stereo_Head" / "02.wav", tone)
    write_wav(data / "stt_testset" / "Microfono_Altro" / "01.wav", tone)  # unknown: skipped
    (data / "stt_testset_v2").mkdir()
    (data / "stt_testset_v2" / "frasi.txt").write_text("a\nb\nc\n", encoding="utf-8")
    write_wav(data / "stt_testset_v2" / "Microfono_2-_Wireless_Stereo_H" / "03.wav", tone)
    write_wav(data / "stt_testset_v2" / "Microfono_Logi_C270_HD_WebCam" / "02.wav", tone, 48_000)
    (data / "stt_testset_v2" / "Microfono_Logi_C270_HD_WebCam" / "03.wav").write_bytes(b"junk")
    sitting = tmp_path / "seduta"
    write_wav(sitting / "frasi" / "default" / "01.wav", tone)
    write_wav(sitting / "frasi" / "raw" / "01.wav", tone)
    (sitting / "frasi.json").write_text(
        json.dumps([{"number": 1, "text": "sì certo", "expected": "yes", "file": "01.wav"}]),
        encoding="utf-8",
    )
    found = {p.phrase.id: p for p in load_clean_phrases(sitting, data)}
    assert set(found) == {
        "v1-webcam-01",
        "v1-headset-02",
        "v2-headset-03",
        "v2-webcam-02",
        "seduta-default-01",
        "seduta-raw-01",
    }
    assert found["v1-headset-02"].microphone == "headset"
    assert found["v1-headset-02"].phrase.text == "due"
    assert found["v1-webcam-01"].variant == "default"
    assert found["v1-webcam-01"].phrase.expected_answer is None
    assert abs(len(found["v2-webcam-02"].audio) - len(tone) / 3) <= 1  # 48 kHz to 16 kHz
    assert found["seduta-raw-01"].variant == "raw"
    assert found["seduta-raw-01"].phrase.expected_answer is Answer.YES
    assert found["seduta-raw-01"].microphone == "webcam"
    assert len(load_clean_phrases(None, data)) == 4

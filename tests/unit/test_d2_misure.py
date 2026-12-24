"""scripts/d2_misure.py: the measures of G5 D2's Task 0, on synthetic numbers."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from claudio.config import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import d2_misure as dm

BLOCK = 1280


def tone(count: int, dbfs: float) -> np.ndarray:
    """`count` frames of a 1 kHz sine at `dbfs` RMS (whole periods: exact levels)."""
    t = np.arange(count * BLOCK) / 16000
    return np.round(np.sqrt(2) * 10 ** (dbfs / 20) * 32768 * np.sin(2 * np.pi * 1000 * t))


def test_heard_reads_voice_and_floor(tmp_path: Path) -> None:
    """Voice = the loudest 32 ms, floor = the 10th percentile of the 80 ms frames."""
    wav = tmp_path / "01.wav"
    frames = (tone(2, -70.0), tone(6, -50.0), tone(2, -20.0))  # the median frame is at -50
    sf.write(wav, np.concatenate(frames).astype(np.int16), 16000)

    heard = dm.heard(wav)

    assert (heard.voice, heard.floor, heard.clean) == pytest.approx((-20.0, -70.0, 50.0), abs=0.1)


def test_the_voice_rule_is_the_5th_percentile_less_6_db() -> None:
    voices = [float(v) for v in range(-50, -30)]  # p5 = -50 + 0.05 * 19

    assert dm.voice_rule(voices) == pytest.approx(-49.05 - 6.0)


def test_voice_spans_count_2_s_with_3_frames_of_voice() -> None:
    """R1's «another microphone heard a voice»: 25 frames (2 s) with 3 at or over VOICE_DBFS."""
    levels = [-50.0] * 30 + [-34.0] * 3 + [-50.0] * 2

    assert dm.voice_spans(levels, -34.0) == (3, 11)  # the spans from frame 8, 9 and 10
    assert dm.voice_spans(levels, -33.9) == (0, 11)
    assert dm.dead_runs([-95.0, -95.0, -50.0, -91.0, -89.0, -100.0]) == [2, 1, 1]


def test_the_echo_min_is_the_time_to_come_within_3_db_of_the_whole_question() -> None:
    """From the reply's write: two frames of room, the echo rising, its loudest at -55 in the
    fifth frame; -58 in the fourth is within 3 dB already (at the edge): 4 frames, 320 ms."""
    levels = [-90.0, -90.0, -70.0, -58.0, -55.0, -60.0]

    assert dm.echo_min_ms(levels, -55.0) == 320
    assert dm.echo_min_ms(levels, -50.0) == 480  # never within: all the frames


def heard(voice: float, floor: float) -> dm.Heard:
    return dm.Heard(voice, floor, [])


def test_switch_counts_need_both_margins() -> None:
    """(headset, webcam) per phrase: leaving needs the other louder by CLEARER_DB and cleaner
    by CLEANER_DB, both."""
    pairs = [
        (heard(-20.0, -70.0), heard(-35.0, -60.0)),  # headset louder and cleaner
        (heard(-30.0, -60.0), heard(-27.0, -70.0)),  # webcam 3 dB louder, 13 dB cleaner
    ]

    assert dm.switch_counts(pairs, 3.0, 10.0) == (1, 1)
    assert dm.switch_counts(pairs, 4.0, 10.0) == (0, 1)
    assert dm.switch_counts(pairs, 3.0, 14.0) == (0, 1)
    assert not dm.valid(pairs, 3.0, 10.0, 1)
    assert dm.valid(pairs, 4.0, 10.0, 1)


def test_dead_counts_only_while_the_other_hears_voice() -> None:
    """R1 of T3: 2 s (25 frames) under -90 dBFS and 3 frames of voice on the other; a headset
    silent while the webcam hears only the room is not dead (caso 1)."""
    dead = [-100.0] * 25
    voice = [-60.0] * 22 + [-30.0] * 3
    room = [-60.0] * 25

    assert dm.dead_while_voice(dead, voice, -40.0)
    assert not dm.dead_while_voice(dead, room, -40.0)
    assert not dm.dead_while_voice([-100.0] * 24 + [-80.0], voice, -40.0)


def test_an_answer_over_the_reply_is_told_from_one_after_the_handover() -> None:
    """Between «Conferma richiesta» and the reply's metrics line the barge-in judged while the
    question played; after it, before the window's transcription, the phrase was still going.
    Only yes and no count, once each (two log lines per phrase)."""
    at = datetime(2026, 11, 16, 21, 20)
    rows = [
        (at, "Conferma richiesta (livello 2): close_window"),
        (at, "La mia voce nel microfono, la ignoro: 'Confermo.'"),
        (at, "Sentito mentre parlo, non è per me: 'Confermo.'"),
        (at, "Sentito mentre parlo, non è per me: 'Che ore sono?'"),
        (at, "Latenza udibile=2820.5 ms"),
        (at, "Sentito mentre parlo, non è per me: 'No.'"),
        (at, "Trascritto: 'Confermo.'"),
        (at, "Sentito mentre parlo, non è per me: 'Sì.'"),
    ]

    (episode,) = dm.episodes(rows)

    assert dm.answers_in(episode.during, episode.level) == ["Confermo."]
    assert dm.answers_in(episode.after, episode.level) == ["No."]


def test_r1_wants_3_frames_of_voice_within_2_s() -> None:
    """R1 of T3: 3 frames at or over VOICE_DBFS inside one 2 s span, not across the phrase; a
    phrase shorter than 2 s is one span."""
    spread = [-34.0] + [-60.0] * 19 + [-34.0] + [-60.0] * 19 + [-34.0]  # 20 frames apart
    close = [-60.0] * 30 + [-34.0] * 3 + [-60.0] * 8

    assert not dm.r1_voice(spread, -34.0)
    assert dm.r1_voice(close, -34.0)
    assert dm.r1_voice([-34.0] * 3 + [-60.0] * 7, -34.0)

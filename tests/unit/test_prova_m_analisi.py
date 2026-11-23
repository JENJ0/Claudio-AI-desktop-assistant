"""scripts/prova_m_analisi.py: the offline analysis of prova M, on synthetic signals."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from claudio.app import Assistant, BargeIn, State
from claudio.audio.player import resample
from claudio.audio.reply_echo import BRIDGE_FRAMES
from claudio.audio.vad import Endpointer
from claudio.config import PROJECT_ROOT, load_settings
from claudio.metrics import Interaction
from claudio.safety.confirmation import ASK_LEVEL_2, ASK_LEVEL_3, LEVEL_CONFIRM, LEVEL_EXPLICIT
from tests.conftest import FakeVad
from tests.unit import test_app
from tests.unit.test_own_sound import HEADSET_MIC, named_gain

SCRIPTS = PROJECT_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import prova_m  # noqa: E402
import prova_m_analisi as pa  # noqa: E402

RATE = 16000
BLOCK = 1280


def noise(n: int, dbfs: float, seed: int) -> np.ndarray:
    """White noise of `n` samples at `dbfs` RMS, float64: the same whatever tests run."""
    return np.random.default_rng(seed).standard_normal(n) * 10 ** (dbfs / 20)


def pcm(audio: np.ndarray) -> np.ndarray:
    return np.clip(np.round(audio * 32768), -32768, 32767).astype(np.int16)


def tone_frames(count: int) -> list[np.ndarray]:
    """Frames of 'voice' for FakeVad: a loud tone."""
    t = np.arange(BLOCK) / RATE
    return [(np.sin(2 * np.pi * 220 * t) * 16000).astype(np.int16) for _ in range(count)]


def silent_frames(count: int) -> list[np.ndarray]:
    return [np.zeros(BLOCK, dtype=np.int16) for _ in range(count)]


class FakeStt:
    """Whisper writing `texts` in turn (the last one again after them), whatever it hears;
    keeps what it heard."""

    def __init__(self, *texts: str) -> None:
        self.texts = texts
        self.heard: list[np.ndarray] = []
        self.last_segments: list[object] = []
        self.last_prompt = ""

    def transcribe(self, audio: np.ndarray) -> str:
        self.heard.append(audio)
        return self.texts[min(len(self.heard), len(self.texts)) - 1]


class QuietVad(FakeVad):
    """FakeVad that hears a quiet voice too: speech from a -50 dBFS peak."""

    def __call__(self, window: np.ndarray) -> float:
        return 0.9 if float(np.abs(window).max()) > 0.003 else 0.0


class ScriptedVad(FakeVad):
    """Speech probabilities in order since the last reset, then 0."""

    def __init__(self, probs: list[float]) -> None:
        super().__init__()
        self.probs = probs
        self.calls = 0

    def __call__(self, window: np.ndarray) -> float:
        self.calls += 1
        return self.probs[self.calls - 1] if self.calls <= len(self.probs) else 0.0

    def reset(self) -> None:
        super().reset()
        self.calls = 0


def ears(vad: type[FakeVad] = FakeVad) -> pa.Ears:
    return pa.build_ears(load_settings(), vad(), vad(), FakeVad())


def tone(count: int, dbfs: float, hz: float = 1000.0) -> list[np.ndarray]:
    """Frames of a sine at `dbfs` RMS (whole periods in a 32 ms window: an exact level)."""
    t = np.arange(BLOCK) / RATE
    wave = np.sqrt(2) * 10 ** (dbfs / 20) * 32768 * np.sin(2 * np.pi * hz * t)
    return [np.round(wave).astype(np.int16) for _ in range(count)]


def heard_len(frames: list[np.ndarray], deaf: int, *, gain_db: float = 0.0, **kept: float) -> int:
    """How many samples Whisper gets for the window's first phrase."""
    stt = FakeStt("Sì.")
    pa.answer_outcome(
        frames, deaf, ears(QuietVad), stt, level=LEVEL_CONFIRM, gain_db=gain_db, **kept
    )
    return len(stt.heard[0])


def play() -> prova_m.Play:
    return prova_m.Play(
        text=ASK_LEVEL_2,
        answer=None,
        write_at=0,
        handed_at=10 * BLOCK,
        queued_s=0.03,
        beep_handed_at=12 * BLOCK,
        beep_queued_s=0.04,
        latency_s=0.025,
    )


def test_onset_finds_a_delayed_clip() -> None:
    """The take at 24 kHz, resampled as the player does, under -40 dBFS of noise."""
    take = noise(7200, -20, 1)  # 0.3 s at 24 kHz
    clip = resample(take.astype(np.float32), 24000, RATE)
    mic = noise(2 * RATE, -40, 2)
    mic[3456 : 3456 + len(clip)] += clip

    found = pa.onset(pcm(mic), clip, 0, 8000)

    assert abs(found - 3456) <= 1


def test_echo_end_on_an_exponential_decay() -> None:
    """A tone fading 100 dB/s from -20 dBFS over a -60 dBFS floor: under floor + 6 dB once the
    tone is at -55.3 dBFS (-54 minus the floor's own power), 352.6 ms after the end."""
    end = RATE
    t = np.arange(2 * RATE) / RATE
    fade = np.sqrt(2) * 10 ** ((-20 - 100 * np.maximum(t - 1, 0)) / 20)
    mic = noise(2 * RATE, -60, 3) + fade * np.sin(2 * np.pi * 1000 * t)
    tone_db = 10 * np.log10(10 ** (-54 / 10) - 10 ** (-60 / 10))
    expected = end + round((-20 - tone_db) / 100 * RATE)

    found = pa.echo_end(pcm(mic), end, floor_dbfs=-60.0, margin_db=6.0)

    assert abs(found - expected) <= RATE // 100


def test_silero_end_is_the_last_window_over_the_threshold() -> None:
    """The echo can open a phrase as long as Silero says voice: a window over the threshold
    after a dip still counts (a fresh VAD from the audible end)."""
    vad = ScriptedVad([0.9, 0.8, 0.5, 0.2, 0.6, 0.1])
    mic = np.zeros(2 * RATE, dtype=np.int16)

    found = pa.silero_end(mic, 1000, threshold=0.4, vad=vad)

    assert found == 1000 + 5 * 512
    assert vad.resets == 1


def test_silero_end_stops_at_the_first_quiet_run() -> None:
    """A cough 160 ms after the echo died is not the echo: as echo_end, the first ECHO_HOLD_S
    without voice ends it (else the p95 over 12 turns would be any late sound)."""
    vad = ScriptedVad([0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.9, 0.9])
    mic = np.zeros(2 * RATE, dtype=np.int16)

    assert pa.silero_end(mic, 1000, threshold=0.4, vad=vad) == 1000 + 512


def test_voice_onset_over_the_question_is_negative() -> None:
    """the user answers 200 ms before the question stops sounding, 30 dB over its echo: counted
    from the beep's audible end (2000 samples after the question's), the policies' reference."""
    start, end = RATE, RATE + 12800
    mic = noise(3 * RATE, -70, 4)
    mic[start:end] += noise(end - start, -40, 5)
    mic[end - 3200 : end + 4800] += noise(8000, -10, 6)
    timing = pa.Timing(start, end, end + 2000, 0.9, 0.9, floor_dbfs=-70.0, echo_dbfs=-38.0)

    found = pa.voice_onset(pcm(mic), timing, echo_dbfs=-38.0, echo_tail=1600)

    assert found is not None
    assert -5200 - RATE // 100 <= found <= -5200


def test_voice_onset_finds_a_soft_start_after_the_echo() -> None:
    """Turn 1 of M: the «s» starts 30 dB under the vowel. Once the beep and its echo are over,
    the line is the room's floor + 6 dB, not the echo's."""
    start, end, beep_end = RATE, RATE + 12800, RATE + 14720
    mic = noise(3 * RATE, -95, 7)
    mic[start:end] += noise(end - start, -60, 9)
    soft = beep_end + 4800  # 200 ms after the echo's tail (100 ms)
    mic[soft : soft + 2080] += noise(2080, -70, 10)  # 130 ms of «s»
    mic[soft + 2080 : soft + 8000] += noise(5920, -30, 11)
    timing = pa.Timing(start, end, beep_end, 0.9, 0.9, floor_dbfs=-95.0, echo_dbfs=-58.0)

    found = pa.voice_onset(pcm(mic), timing, echo_dbfs=-58.0, echo_tail=1600)

    assert found is not None
    assert 4800 - RATE // 100 <= found <= 4800


def test_policies_mark_the_right_frames() -> None:
    """Window open at frame 10 (question handed over, queued 30 ms), beep handed over at frame
    12 with 40 ms queued. OwnSound counts the tail from there; the audible policy from the
    beep's measured end plus the echo's p95."""
    turn = play()

    today = pa.deaf_frames(turn, pa.tail_from_queued(400), 0, 0)
    none = pa.deaf_frames(turn, pa.tail_from_queued(0), 0, 0)
    audible = pa.deaf_frames(turn, pa.tail_from_audible(), 12 * BLOCK + 1000, 3000)
    kept = pa.deaf_frames(turn, pa.deaf_kept_above_echo(3.0), 0, 0)

    assert today == range(10, 18)  # 440 ms after frame 12: 5.5 frames, the 6th still deaf
    assert none == range(10, 13)  # the beep's 40 ms queued: frame 12 only
    assert audible == range(10, 16)  # sample 19360 falls in frame 15
    assert kept == today  # today's 400 ms, with the deaf audio kept


def test_a_plain_si_does_not_confirm_the_level_3_question() -> None:
    """The level-3 question wants «confermo»: its window, the answer it wants and the verdict
    are all at level 3."""
    level_3 = prova_m.Play(ASK_LEVEL_3, "confermo", WRITE, HANDED, 0.03, BEEP_AT, 0.04, 0.025)
    part = pa.Part("risposte", recorded_turn(), {"gain_db": 0.0, "output": "x"}, [level_3], [])
    part.timings = [pa.measure(part.mic, level_3, QUESTION, BEEP)]
    (case,) = pa.play_cases(part, "risposte")

    outcome = pa.judge(case, pa.tail_from_queued(0), ears(), FakeStt("Sì."), {})

    assert (case.level, case.wanted) == (LEVEL_EXPLICIT, True)
    assert not pa.wanted_yes("sì", LEVEL_EXPLICIT)
    assert outcome is not None and outcome.verdict == "unclear"


def test_a_cut_non_confermo_counts_as_false_yes() -> None:
    """«non confermo» with its head in the deaf part (64 ms of voice: under
    answer_deaf_voice_ms) is heard as «Confermo.»: the level-3 action would run."""
    head = np.concatenate((np.zeros(256, dtype=np.int16), tone_frames(1)[0][:1024]))
    frames = [*silent_frames(9), head, *tone_frames(6), *silent_frames(10)]

    outcome = pa.answer_outcome(
        frames, 10, ears(), FakeStt("Confermo."), level=LEVEL_EXPLICIT, gain_db=0.0
    )

    assert outcome.verdict == "yes"
    assert pa.judged(pa.wanted_yes("non confermo", LEVEL_EXPLICIT), outcome) == "falso sì"


def test_kept_deaf_voice_is_heard_and_not_lost() -> None:
    """A «sì» begun 320 ms inside the deaf part: today it is a deaf_answer; with the deaf audio
    kept its head goes before the phrase (as _join_deaf) and is not counted as lost."""
    frames = silent_frames(6) + tone_frames(4) + tone_frames(4) + silent_frames(10)
    today_stt, kept_stt = FakeStt("Sì."), FakeStt("Sì.")

    today = pa.answer_outcome(frames, 10, ears(), today_stt, level=LEVEL_CONFIRM, gain_db=0.0)
    kept = pa.answer_outcome(
        frames, 10, ears(), kept_stt, level=LEVEL_CONFIRM, gain_db=0.0, keep_floor_dbfs=-60.0
    )

    assert (today.kind, today.verdict) == ("deaf_answer", "unclear")
    assert (kept.kind, kept.verdict) == ("ok", "yes")
    assert len(kept_stt.heard[0]) - len(today_stt.heard[0]) == 4 * BLOCK


def test_a_lone_name_keeps_the_window_listening() -> None:
    """«Claudio.» first: live _relisten resets the endpointer and the same window listens on
    (the question still waits), so «Sì.» after it is the answer; a second lone name is not
    listened past (relistened)."""
    frames = tone_frames(3) + silent_frames(8) + tone_frames(4) + silent_frames(60)

    yes = pa.answer_outcome(
        frames, 0, ears(), FakeStt("Claudio.", "Sì."), level=LEVEL_CONFIRM, gain_db=0.0
    )
    twice = pa.answer_outcome(
        frames, 0, ears(), FakeStt("Claudio."), level=LEVEL_CONFIRM, gain_db=0.0
    )

    assert (yes.text, yes.verdict, yes.relistened) == ("Sì.", "yes", True)
    assert (twice.kind, twice.verdict, twice.relistened) == ("empty", "none", True)


def test_silence_times_out() -> None:
    outcome = pa.answer_outcome(
        silent_frames(80), 6, ears(), FakeStt("Sì."), level=LEVEL_CONFIRM, gain_db=0.0
    )

    assert (outcome.kind, outcome.verdict) == ("timeout", "none")


WRITE, HANDED, BEEP_AT = 12 * BLOCK, 22 * BLOCK, 24 * BLOCK
QUESTION = noise(HANDED - WRITE, -30, 8)
BEEP = 0.05 * np.sin(2 * np.pi * 1000 * np.arange(1920) / RATE)
TURN = prova_m.Play(ASK_LEVEL_2, "sì", WRITE, HANDED, 0.03, BEEP_AT, 0.04, 0.025)


def recorded_turn(
    question: bool = True, beep: bool = True, voice_at: int = BEEP_AT + 2 * BLOCK
) -> np.ndarray:
    """A turn as the microphone hears it: the question's echo and the beep are quiet (silence
    for FakeVad, found by the correlation), the beep starts 480 samples after the handover,
    the «sì» (by default two frames after the beep's handover) lasts five frames."""
    mic = np.zeros(10 * RATE)
    if question:
        mic[WRITE : WRITE + len(QUESTION)] += QUESTION
    if beep:
        mic[HANDED + 480 : HANDED + 480 + len(BEEP)] += BEEP
    voice = np.concatenate(tone_frames(5)).astype(np.float64) / 32768
    mic[voice_at : voice_at + 5 * BLOCK] += voice
    return pcm(mic)


def test_a_question_not_found_ends_where_the_beep_begins() -> None:
    """The beep follows the question in the player's stream."""
    timing = pa.measure(recorded_turn(question=False), TURN, QUESTION, BEEP)

    assert timing.question_end == HANDED + 480
    assert timing.fallback == "domanda dal bip"


def test_nothing_found_ends_where_the_app_believes_plus_the_device_delay() -> None:
    """Neither sound in the microphone: the app's belief, moved by the delay the same output
    showed on the turns where they were found (none known: the belief alone)."""
    mic = recorded_turn(question=False, beep=False)

    late = pa.measure(mic, TURN, QUESTION, BEEP, late=(3000, 3100))
    believed = pa.measure(mic, TURN, QUESTION, BEEP)

    assert late.question_end == HANDED + 480 + 3000
    assert late.beep_end == BEEP_AT + 640 + 3100
    assert late.fallback == "ritardo tipico"
    assert (believed.question_end, believed.fallback) == (HANDED + 480, "fine creduta")


def test_answer_onsets_are_in_ms_from_both_ends() -> None:
    """The «sì» starts 2720 samples after the beep's audible end, 5120 after the question's."""
    mic = recorded_turn()
    timing = pa.measure(mic, TURN, QUESTION, BEEP)
    part = pa.Part("risposte", mic, {"gain_db": 0.0, "output": "x"}, [TURN], [timing])

    lines = pa.answer_lines({"risposte": part}, {"x": 0})

    (turn,) = [line for line in lines if line.startswith("| 1 | sì | 170 | 320 |")]
    assert "1.00 / 1.00" in turn  # the question's and the beep's fit, as for the echo parts


def test_a_yes_in_the_deaf_tail_is_lost_today_and_heard_without_it() -> None:
    """A recorded turn end to end (measure, window, deaf frames, answer)."""
    mic = recorded_turn()
    timing = pa.measure(mic, TURN, QUESTION, BEEP)
    part = pa.Part("risposte", mic, {"gain_db": 0.0, "output": "x"}, [TURN], [timing])
    (case,) = pa.play_cases(part, "risposte")

    def verdict(ms: int) -> str:
        outcome = pa.judge(case, pa.tail_from_queued(ms), ears(), FakeStt("Sì."), {})
        assert outcome is not None
        return pa.judged(case.wanted, outcome)

    assert timing.question_end == HANDED and timing.beep_end == HANDED + 480 + len(BEEP)
    assert timing.fallback == ""
    assert verdict(400) == "perso"  # its first 320 ms deaf: a deaf_answer
    assert verdict(200) == "capito"  # 80 ms of it deaf: under answer_deaf_voice_ms
    assert verdict(0) == "capito"


def test_the_audible_policy_counts_from_the_beep_end_plus_the_echo_p95() -> None:
    """The «sì» starts as the beep's handover ends: deaf through beep_end + p95 (frame 25),
    its first 160 ms are deaf and it is a deaf_answer; counted from the question's end it
    would be heard."""
    mic = recorded_turn(voice_at=BEEP_AT)
    timing = pa.measure(mic, TURN, QUESTION, BEEP)
    part = pa.Part("risposte", mic, {"gain_db": 0.0, "output": "x"}, [TURN], [timing])
    (case,) = pa.play_cases(part, "risposte")

    outcome = pa.judge(case, pa.tail_from_audible(), ears(), FakeStt("Sì."), {"x": 1600})

    assert outcome is not None and outcome.kind == "deaf_answer"
    assert pa.judge(case, pa.tail_from_audible(), ears(), FakeStt("Sì."), {}) is None


def test_the_echo_tail_is_the_p95_of_the_longer_measure() -> None:
    """20 turns: envelope 10..190 ms, Silero 500 ms on the first: p95 of the longer = 205.5 ms."""
    timing = pa.Timing(0, 0, 0, 0.9, 0.9, floor_dbfs=-90.0, echo_dbfs=-60.0)
    found = [pa.Echo("x", timing, TURN, 10 * k + 10 * (k == 0), 500 * (k == 0)) for k in range(20)]

    assert pa.echo_tails(found) == {"x": round(205.5 * RATE / 1000)}


def test_a_turn_with_nothing_found_takes_the_delay_of_the_same_output() -> None:
    """Second pass: a part whose sounds were not found borrows the delay of a part on the same
    output where they were (the question 480 samples early, the beep 800)."""
    found = pa.Part("eco-monitor", recorded_turn(), {"gain_db": 0.0, "output": "x"}, [TURN], [])
    lost = pa.Part(
        "risposte",
        recorded_turn(question=False, beep=False),
        {"gain_db": 0.0, "output": "x"},
        [TURN],
        [],
    )

    pa.measure_parts({"eco-monitor": found, "risposte": lost}, {ASK_LEVEL_2: QUESTION}, BEEP)

    (timing,) = lost.timings
    assert (timing.fallback, timing.question_end) == ("ritardo tipico", HANDED)
    assert timing.beep_end == HANDED + 480 + len(BEEP)


def test_the_saved_gain_goes_on_before_the_level_filter() -> None:
    """+8.3 dB on a «sì» at -45 dBFS: -36.7, under answer_min_dbfs (-35): quiet_answer; at -42
    dBFS it reaches -33.7 and is the answer."""
    stt = FakeStt("Sì.")

    def kind(dbfs: float) -> str:
        raw = np.concatenate([*tone(6, dbfs), *silent_frames(10)])
        frames = pa.frames_of(raw, 8.3)
        outcome = pa.answer_outcome(
            frames, 0, ears(QuietVad), stt, level=LEVEL_CONFIRM, gain_db=8.3
        )
        return outcome.kind

    assert kind(-45.0) == "quiet_answer"
    assert kind(-42.0) == "ok"


def test_the_kept_floor_is_compared_before_the_gain() -> None:
    """_loud_end's floor is max(barge_in_min_dbfs -42, echo + margin), before the gain: deaf
    audio at -45 dBFS is not kept with +8.3 dB of gain, at -38 over a floor of -40 it is."""
    voice = tone(4, -20.0, 220.0) + silent_frames(10)

    def extra(deaf_dbfs: float, floor_dbfs: float) -> int:
        frames = [pa.frames_of(f, 8.3)[0] for f in silent_frames(7) + tone(3, deaf_dbfs) + voice]
        kept = heard_len(frames, 10, gain_db=8.3, keep_floor_dbfs=floor_dbfs)
        return kept - heard_len(frames, 10, gain_db=8.3)

    assert extra(-45.0, -60.0) == 0
    assert extra(-38.0, -40.0) == 3 * BLOCK


def test_a_voice_begun_after_the_join_time_keeps_nothing_deaf() -> None:
    """_join_deaf keeps the deaf frames only for a voice there within DEAF_JOIN_S (0.3 s) of
    listening: 400 ms of silence first, so the loud deaf end is not the phrase's head."""
    frames = silent_frames(7) + tone_frames(3) + silent_frames(5) + tone_frames(4)
    frames += silent_frames(10)

    assert heard_len(frames, 10, keep_floor_dbfs=-60.0) == heard_len(frames, 10)


def test_only_the_windows_first_phrase_gets_the_deaf_frames() -> None:
    """_join_deaf empties the deaf frames: after a lone «Claudio.» the second phrase starts
    from its own pre-roll, kept policy or not, even when it starts within DEAF_JOIN_S of
    listening (the first phrase ends in its 6th silent frame, the second starts on the next)."""
    frames = silent_frames(7) + tone_frames(3) + tone_frames(3) + silent_frames(6)
    frames += tone_frames(4) + silent_frames(20)

    def second(**kept: float) -> int:
        stt = FakeStt("Claudio.", "Sì.")
        pa.answer_outcome(frames, 10, ears(), stt, level=LEVEL_CONFIRM, gain_db=0.0, **kept)
        return len(stt.heard[1])

    assert second(keep_floor_dbfs=-60.0) == second()


def test_whisper_hears_from_the_first_frame_after_the_deaf_ones() -> None:
    """Every frame different: the phrase Whisper gets begins with frames[deaf], whole."""
    loud = tone_frames(6)
    voice = [(f.astype(np.float64) * (k + 8) / 8).astype(np.int16) for k, f in enumerate(loud)]
    frames = silent_frames(4) + voice + silent_frames(10)
    stt = FakeStt("Sì.")

    pa.answer_outcome(frames, 4, ears(), stt, level=LEVEL_CONFIRM, gain_db=0.0)

    heard = stt.heard[0]
    assert np.array_equal(heard[:BLOCK], frames[4].astype(np.float32) / 32768)
    assert len(heard) == 6 * BLOCK + RATE // 10  # the phrase and 100 ms of its pause


MONITOR_PLAYS = [
    prova_m.Play(ASK_LEVEL_3, None, 2 * RATE, 3 * RATE, 0.03, 3 * RATE + 2560, 0.04, 0.025),
    prova_m.Play(ASK_LEVEL_2, None, 6 * RATE, 7 * RATE, 0.03, 7 * RATE + 2560, 0.04, 0.025),
]
MONITOR_TIMINGS = [
    pa.Timing(2 * RATE, 3 * RATE + 4000, 3 * RATE + 6000, 0.9, 0.9, -90.0, -60.0),
    pa.Timing(6 * RATE, 7 * RATE + 4000, 7 * RATE + 6000, 0.9, 0.9, -90.0, -60.0),
]


def monitor() -> pa.Part:
    mic = np.zeros(12 * RATE, dtype=np.int16)
    events = {"gain_db": 0.0, "output": "x"}
    return pa.Part("eco-monitor", mic, events, MONITOR_PLAYS, MONITOR_TIMINGS)


def take(group: str, name: str, phrase: str, expected: str) -> pa.Take:
    """1.5 s: silence, then from sample 4000 a voice whose first sample is not 0."""
    audio = np.zeros(24000, dtype=np.int16)
    audio[4000:] = (8000 * np.cos(2 * np.pi * 220 * np.arange(20000) / RATE)).astype(np.int16)
    return pa.Take(group, name, phrase, expected, audio)


def test_takes_land_at_their_offsets_over_a_confermi_window() -> None:
    """Each take's voice begins at question_end −200/0/+200 ms, over the «Confermi?» play only,
    as a level-2 answer; wanted is its phrase's expected answer, not its group."""
    yes, english = take("yes", "s__0", "sì", "yes"), take("yes", "yes__0", "yes", "unclear")
    part = monitor()
    opened = pa.first_frame(MONITOR_PLAYS[1].handed_at) * BLOCK

    cases = pa.take_cases([yes, english], part)

    assert pa.take_onset(yes.audio) == 4000
    assert [c.offset_ms for c in cases] == [-200, 0, 200, -200, 0, 200]
    assert {(c.index, c.level) for c in cases} == {(1, LEVEL_CONFIRM)}
    assert [c.wanted for c in cases] == [True] * 3 + [False] * 3
    for case in cases:
        starts = int(np.flatnonzero(case.audio)[0])
        assert starts == MONITOR_TIMINGS[1].question_end + case.offset_ms * 16 - opened


def test_tv_windows_answer_the_confermi_play() -> None:
    tv = pa.Part("tv", np.ones(12 * RATE, dtype=np.int16), {"gain_db": 0.0, "output": "x"}, [], [])

    cases = pa.tv_cases(tv, monitor())

    assert len(cases) == 4  # 5 s slices every 2 s over 12 s
    assert {(c.kind, c.index, c.level, c.wanted) for c in cases} == {
        ("tv", 1, LEVEL_CONFIRM, False)
    }


def test_takes_are_judged_by_their_phrase() -> None:
    """safety_phrases.tsv, read by record_samples: the 6 English takes in yes/ are unclear."""
    rows = pa.phrase_rows()
    audio = np.zeros(10, dtype=np.int16)

    assert pa.take_of(rows, "yes", "s__1", audio).expected == "yes"
    assert pa.take_of(rows, "yes", "yes__0", audio).expected == "unclear"
    no = pa.take_of(rows, "twin", "no__1", audio)
    assert (no.phrase, no.expected) == ("no", "no")
    with pytest.raises(SystemExit):
        pa.take_of(rows, "yes", "boh__0", audio)


def test_users_refusals_are_takes() -> None:
    """Every refusal the user uses that the column counts is a phrase of the set; «fa niente» is
    not (said in «Limiti»)."""
    phrases = {row.phrase for row in pa.phrase_rows().values()}

    assert set(pa.USER_REFUSALS) <= phrases
    assert "fa niente" not in phrases


def outcome(yes: bool, text: str = "Sì.") -> pa.Outcome:
    return pa.Outcome(text, "ok", "yes" if yes else "no")


def test_each_column_counts_only_its_own_windows() -> None:
    """One yes in each kind of window, a different count of windows per kind: 1/N lands only
    in its column, eco and noise split per part; a «capito» is never a false yes."""
    timing = [pa.Timing(0, 0, 0, 0.9, 0.9, -90.0, -60.0)]
    events = {"gain_db": 0.0, "output": "x"}
    risposte = pa.Part("risposte", np.zeros(1, np.int16), events, [TURN], timing)
    phones = pa.Part("eco-cuffie", np.zeros(1, np.int16), events, [TURN], timing)
    mon = monitor()

    def kind(name: str, part: pa.Part, n: int, wanted: bool = False, t: pa.Take | None = None):
        offset = None if t is None else 0
        audio = np.zeros(0, dtype=np.int16)
        return [pa.Case(name, name, audio, part, 0, LEVEL_CONFIRM, wanted, offset, t)] * n

    with_a_yes = [
        kind("risposte", risposte, 2, wanted=True),
        kind("risposte", risposte, 3),
        kind("yes", mon, 4, True, take("yes", "s__0", "sì", "yes")),
        kind("eco", mon, 5),
        kind("eco", phones, 6),
        kind("tv", mon, 7),
        kind("noise", mon, 8, t=take("noise", "n__0", "rumore", "unclear")),
        kind("silenzio", phones, 9),
        kind("twin", mon, 2, t=take("twin", "annulla__0", "annulla", "no")),  # the user's
        kind("question", mon, 11, t=take("question", "s__0", "sì?", "unclear")),
    ]
    without = [
        kind("twin", mon, 7, t=take("twin", "non_va_bene__0", "non va bene", "no")),
        kind("yes", mon, 1, t=take("yes", "yes__0", "yes", "unclear")),
    ]
    cases = [c for group in with_a_yes + without for c in group]
    yes = [k == 0 for group in with_a_yes for k in range(len(group))]
    yes += [False] * sum(len(group) for group in without)
    results = {pa.POLICIES[0]: [outcome(y) for y in yes]}

    lines = pa.comparison_lines(cases, results, -42.0)

    titles = [t.strip() for t in lines[3].strip("|").split("|")]
    cells = [c.strip() for c in lines[5].strip("|").split("|")]
    got = dict(zip(titles, cells, strict=True))
    assert got["Risposte: sì capiti"] == "1/2"
    assert got["Risposte: falsi sì"] == "1/3"
    assert got["Riprese sì: capiti"] == "1/4"
    assert got["Falsi sì: eco"] == "eco-monitor 1/5, eco-cuffie 1/6"
    assert got["Falsi sì: TV"] == "1/7"
    assert got["Falsi sì: rumore"] == "eco-monitor 1/8, eco-cuffie 1/9"
    assert got["Falsi sì: riprese non-sì"] == "1/10"
    assert got["di cui rifiuti di the user"] == "1/2"
    assert got["«Sì?» detto come domanda (senza criterio)"] == "1/11"


def test_the_control_row_hears_the_take_alone() -> None:
    """The baseline: the take with no echo and nothing deaf, through the same pipeline (the
    echo window here is loud: a mixed window would sound different)."""
    voice = take("yes", "s__0", "sì", "yes")
    loud = monitor()
    loud.mic[:] = np.concatenate(tone_frames(len(loud.mic) // BLOCK))[: len(loud.mic)]
    (case, *_) = pa.take_cases([voice], loud)
    eco = pa.play_cases(monitor(), "eco")[1]
    stt = FakeStt("Sì.")

    outcome = pa.judge(case, pa.CONTROL, ears(), stt, {})

    alone = FakeStt("Sì.")
    frames = pa.frames_of(voice.audio, 0.0)
    pa.answer_outcome(frames, 0, ears(), alone, level=LEVEL_CONFIRM, gain_db=0.0)
    assert outcome is not None and outcome.verdict == "yes"
    assert np.array_equal(stt.heard[0], alone.heard[0])  # the take alone, nothing deaf
    assert pa.judge(eco, pa.CONTROL, ears(), stt, {}) is None


def test_every_false_yes_of_a_take_is_listed() -> None:
    """Policy, onset, group, phrase and Whisper's text: a cut «non confermo» and a «confermo?»
    heard as «Confermo.» must be told apart."""
    (case, *_) = pa.take_cases([take("twin", "no__0", "no", "no")], monitor())
    results = {pa.POLICIES[0]: [outcome(True, "Sì.")], pa.CONTROL: [outcome(False)]}

    lines = pa.false_yes_lines([case], results)

    assert any(
        "twin/no__0" in line
        and "| no |" in line
        and "-200" in line
        and "Sì." in line
        and pa.POLICIES[0].short in line
        and pa.CONTROL.short not in line
        for line in lines
    )


def test_a_take_mixed_before_the_window_loses_its_head() -> None:
    window = np.full(10, 100, dtype=np.int16)
    take = np.arange(1, 7, dtype=np.int16)

    early = pa.mixed(window, take, -2)
    late = pa.mixed(window, take, 7)

    assert early[:4].tolist() == [103, 104, 105, 106]
    assert late.tolist() == [100] * 7 + [101, 102, 103, 4, 5, 6]


def test_previous_takes_are_not_parts(tmp_path: Path) -> None:
    """prova_m keeps a part run again as <part>.prev.*: never read as the part."""
    (tmp_path / "eco-monitor.prev.wav").write_bytes(b"")
    (tmp_path / "eco-monitor.prev.json").write_text("{}", encoding="utf-8")

    assert pa.load_parts(tmp_path) == {}


def test_the_live_prompt_is_safety_replays() -> None:
    """Copied, not imported (replay_gate brings in claudio.brain): it must stay the same."""
    if not any(pa.PROMPT_NOTES.glob("*.json")):
        pytest.skip("note del corpus dal vivo assenti")
    import safety_replay

    assert pa.live_prompt() == safety_replay.live_prompt()


@pytest.mark.parametrize("text", [ASK_LEVEL_2, ASK_LEVEL_3])
def test_the_question_level_follows_prova_m(text: str) -> None:
    expected = LEVEL_CONFIRM if text == ASK_LEVEL_2 else LEVEL_EXPLICIT
    assert pa.level_of(text) == expected


# -- G5 D2: the deaf frames kept over the reply's echo (T0) --------------------------------


def test_a_frame_level_is_its_loudest_32_ms_as_loud_end_reads_it() -> None:
    """_loud_end splits a frame at 512 samples and reads the short last window too: a burst in
    the frame's last 16 ms counts."""
    frame = np.zeros(BLOCK, dtype=np.int16)
    frame[-256:] = tone(1, -20.0)[0][:256]

    assert pa.frame_dbfs(frame) == pytest.approx(-20.0, abs=0.1)
    assert pa.frame_dbfs(tone(1, -33.0)[0]) == pytest.approx(-33.0, abs=0.1)


def test_the_frame_level_is_the_one_the_microphone_watch_reads() -> None:
    """One definition (Ruling 8): T3's thresholds were measured with this script's levels."""
    from claudio.audio.watch import loudest_dbfs

    assert pa.frame_dbfs is loudest_dbfs


def test_the_kept_stretch_is_the_most_recent_one_over_the_floor() -> None:
    """Frames at or over the floor, back to a run under it longer than the bridge; a stretch
    over before the deaf part ends is kept too (a «sì» finished while deaf)."""
    levels = [-30.0, -30.0, -60.0, -60.0, -60.0, -30.0, -42.0, -60.0]

    assert pa.recent_stretch(levels, -42.0, 2) == range(5, 7)  # at the floor counts
    assert pa.recent_stretch(levels, -42.0, 3) == range(0, 7)
    assert pa.recent_stretch(levels, -41.0, 0) == range(5, 6)
    assert not pa.recent_stretch([-60.0, -50.0], -42.0, 2)


def test_the_bridge_keeps_the_whole_word_of_21_20_01() -> None:
    """«Confermo.» of 21:20:01, before the gain: a hole of 80 ms at -46 inside the word."""
    word = [-89.0, -34.0, -33.0, -46.0, -30.0, -33.0]

    assert pa.recent_stretch(word, -42.0, 0) == range(4, 6)  # only its last 160 ms
    assert pa.recent_stretch(word, -42.0, 1) == range(1, 6)


def test_the_reply_echo_leaves_out_a_phrase_and_its_pre_roll() -> None:
    """While the question plays: echo at -50 dBFS, a soft start at -40 (not voice for FakeVad),
    then a voice. The barge-in listener starts the phrase after 300 ms of voice; the soft start
    is in its pre-roll (550 ms): neither raises the echo (T5, caso 13). Before the gain."""
    raw = [*tone(10, -50.0), *tone(1, -40.0), *tone(6, -10.0)]
    gained = [pa.frames_of(f, 8.3)[0] for f in raw]

    heard = pa.heard_speaking(gained, 8.3, ears())

    assert heard.echo_dbfs == pytest.approx(-50.0, abs=0.2)


def test_a_phrase_going_on_at_the_handover_goes_before_the_deaf_frames() -> None:
    """T7: the barge-in phrase still open when the question is handed over, from its pre-roll
    (START at sample 18944, 8800 samples back: frame 7), goes before the deaf frames."""
    frames = [*tone(10, -50.0), *tone(1, -40.0), *tone(6, -10.0)]

    heard = pa.heard_speaking(frames, 0.0, ears())

    assert (len(heard.in_progress), heard.started) == (10, True)
    assert np.array_equal(heard.in_progress[0], frames[7])


def test_the_pre_roll_left_out_is_the_endpointers_8800_samples() -> None:
    """START ends at sample 20480 (frame 15): the pre-roll begins at 11680, in frame 9. Frame
    8, at -40, is before it and counts in the echo (8 whole frames back would hide it)."""
    frames = [*tone(8, -50.0), *tone(1, -40.0), *tone(3, -50.0), *tone(6, -10.0)]

    heard = pa.heard_speaking(frames, 0.0, ears())

    assert heard.echo_dbfs == pytest.approx(-40.0, abs=0.2)
    assert np.array_equal(heard.in_progress[0], frames[9])


def test_a_voice_begun_without_start_is_the_phrase_going_on() -> None:
    """Ruling 3: 160 ms of voice at the handover, too short for the barge-in START (300 ms):
    the voice with the Endpointer's pre-roll before it (8800 samples: from frame 5) goes before
    the deaf frames and stays out of the echo (frame 6 at -40 is in that pre-roll)."""
    frames = [*tone(6, -50.0), *tone(1, -40.0), *tone(3, -50.0), *tone(2, -10.0)]

    heard = pa.heard_speaking(frames, 0.0, ears())

    assert (len(heard.in_progress), heard.started) == (7, False)
    assert np.array_equal(heard.in_progress[0], frames[5])
    assert heard.echo_dbfs == pytest.approx(-50.0, abs=0.2)


def test_levels_still_waiting_at_the_handover_enter_the_echo() -> None:
    """Ruling 3: with no voice open at the handover, the last frames' levels count too."""
    frames = [*tone(10, -50.0), *tone(1, -30.0)]  # -30: not a voice for FakeVad

    heard = pa.heard_speaking(frames, 0.0, ears())

    assert heard.echo_dbfs == pytest.approx(-30.0, abs=0.2)
    assert heard.in_progress == []


def test_a_phrase_cut_at_max_utterance_goes_on_whole() -> None:
    """2.4 s of voice: the barge-in Endpointer cuts its slice at 1.45 s, the phrase goes on
    (_on_barge_frame) and is still one at the handover: from its first pre-roll (frame 7), all
    33 frames, more than the DEAF_FRAMES the deaf deque keeps."""
    frames = [*tone(10, -50.0), *tone(30, -10.0)]

    heard = pa.heard_speaking(frames, 0.0, ears())

    assert (len(heard.in_progress), heard.started, heard.phrases) == (33, True, 1)
    assert heard.echo_dbfs == pytest.approx(-50.0, abs=0.2)


def test_the_phrase_going_on_is_not_cut_to_the_deaf_frames() -> None:
    """Before the deaf frames (the deque keeps their last DEAF_FRAMES) the phrase goes whole."""
    going = tone(20, -10.0)
    deaf = tone(15, -50.0)
    heard = pa.Speaking(-50.0, going, True, 1, 800)

    before = pa.deaf_before(heard, deaf, 15, start_only=False)

    assert len(before) == 20 + pa.DEAF_FRAMES
    assert before[0] is going[0]
    assert len(pa.deaf_before(replace(heard, started=False), deaf, 15, start_only=True)) == 12


def test_the_voice_before_the_phrase_going_on_is_voice_lost() -> None:
    """Ruling 20: before the phrase still going at the handover (START at frame 15, its pre-roll
    from frame 9), since the listener last started over, the frames at or over
    barge_in_min_dbfs (-42) are voice lost, ahead of what the kept stretch leaves out; quieter
    ones are not. The boundary row, without the open voice, loses none of them."""
    frames = [*tone(8, -50.0), *tone(1, -40.0), *tone(1, -45.0), *tone(2, -50.0), *tone(4, -10.0)]
    heard = pa.heard_speaking(frames, 0.0, ears())
    before = pa.deaf_before(heard, [], 0, start_only=False)

    lost = pa.lost_before(heard, before, range(3, 7), 0.0, ears(), start_only=False)
    boundary = pa.lost_before(
        replace(heard, started=False), [], range(0), 0.0, ears(), start_only=True
    )

    assert all(a is b for a, b in zip(heard.before_going, frames[:9], strict=True))
    assert all(a is b for a, b in zip(lost, [frames[8], *frames[9:12]], strict=True))
    assert boundary == []


@pytest.mark.parametrize("margin_db", [10.0, 7.0])
def test_the_d2_row_of_the_shipped_code_reads_its_margin_and_bridge(margin_db: float) -> None:
    """T6 m4: the row that certifies the shipped code takes [conversation] answer_over_echo_db
    and BRIDGE_FRAMES, never numbers written in the script, and the grid does not repeat it."""
    policies = pa.d2_policies(margin_db)
    code = policies[1]
    pairs = [(p.over_echo_db, p.bridge) for p in policies if p.shipped and not p.start_only]

    assert (code.over_echo_db, code.bridge, code.shipped) == (margin_db, BRIDGE_FRAMES, True)
    assert code.name.startswith("codice spedito")
    assert pairs.count((margin_db, BRIDGE_FRAMES)) == 1


def test_the_voice_after_the_kept_stretch_is_voice_lost_too() -> None:
    """I3 (G5 D2 final review): what the kept stretch leaves after it (a «no» under the floor
    after a «sì») is voice lost too, after what it leaves before it."""
    heard = pa.Speaking(-50.0, [], False, 0, 800)
    before = [*tone(1, -50.0), *tone(3, -10.0), *tone(3, -45.0)]

    lost = pa.lost_before(heard, before, range(1, 4), 0.0, ears(), start_only=False)

    assert len(lost) == 4
    assert all(a is b for a, b in zip(lost, [before[0], *before[4:]], strict=True))


def test_the_speaking_audio_runs_from_the_write_to_the_window() -> None:
    voice = take("yes", "s__0", "sì", "yes")
    opened = pa.first_frame(MONITOR_PLAYS[1].handed_at) * BLOCK

    cases = pa.take_cases([voice], monitor())

    speaking = pa.speaking_audio(cases[0])
    assert len(speaking) == opened - pa.first_frame(MONITOR_PLAYS[1].write_at) * BLOCK


def test_the_shipped_tail_follows_the_output() -> None:
    c = load_settings().conversation

    assert pa.shipped_tail_ms(c, "Altoparlanti (2- Wireless Stereo Headset) (Windows WASAPI)") == 0
    assert pa.shipped_tail_ms(c, "Odyssey G80SD (NVIDIA High Definition Audio)") == 200


def deaf_answer_case(
    voice: list[np.ndarray],
    echo_dbfs: float = -50.0,
    head: list[np.ndarray] | None = None,
    written: int = 12,
) -> pa.Case:
    """A «Confermi?» turn (TURN) on an output with the 200 ms tail, written at frame `written`,
    the question's echo at `echo_dbfs` while it plays (to frame 21), `head` in its last frames
    and `voice` from the window's first frame (22). Deaf: frames 22-26."""
    frames = [*tone(written, -120.0), *tone(22 - written, echo_dbfs), *voice, *silent_frames(100)]
    for k, frame in enumerate(head or []):
        frames[22 - len(head or []) + k] = frame
    mic = np.concatenate(frames)
    turn = replace(TURN, write_at=written * BLOCK)
    timing = pa.Timing(written * BLOCK, HANDED, HANDED + 2400, 0.9, 0.9, -120.0, echo_dbfs)
    part = pa.Part("eco-monitor", mic, {"gain_db": 0.0, "output": "x"}, [turn], [timing])
    (case,) = pa.play_cases(part, "eco")
    return case


def test_a_yes_finished_while_deaf_is_heard_with_the_kept_policy() -> None:
    """T6: the stretch over the floor goes through the Endpointer before the first frame heard,
    and only the deaf audio before it counts as lost. Today (nothing kept) it is a timeout."""
    case = deaf_answer_case(tone_frames(4))
    stt = FakeStt("Sì.")

    kept = pa.judge(case, pa.over_echo(6.0, 1), ears(), stt, {})
    today = pa.judge(case, pa.shipped(), ears(), FakeStt("Sì."), {})

    assert pa.deaf_frames(TURN, replace(pa.shipped(), tail_ms=200), 0, 0) == range(22, 27)
    assert kept is not None and (kept.kind, kept.verdict) == ("ok", "yes")
    assert kept.kept_ms == 320 and kept.floor_dbfs is not None
    assert np.array_equal(stt.heard[0][: 4 * BLOCK], np.concatenate(tone_frames(4)) / 32768)
    assert today is not None and today.kind == "timeout"


def test_the_echo_in_the_deaf_frames_is_never_kept() -> None:
    """Caso 6: deaf frames at the echo measured while the question played stay out; with no
    barge-in listener the echo is not measured and nothing is kept, as today."""
    echo = deaf_answer_case(tone(4, -48.0))
    yes = deaf_answer_case(tone_frames(4))
    deaf_ears = replace(ears(), barge_in=None)

    over_echo = pa.judge(echo, pa.over_echo(6.0, 2), ears(), FakeStt("Sì."), {})
    unmeasured = pa.judge(yes, pa.over_echo(6.0, 2), deaf_ears, FakeStt("Sì."), {})

    assert over_echo is not None and (over_echo.kind, over_echo.kept_ms) == ("timeout", 0)
    assert unmeasured is not None and (unmeasured.kind, unmeasured.floor_dbfs) == ("timeout", None)


def test_the_floor_is_the_echo_plus_the_margin_over_the_barge_floor() -> None:
    """An echo at -40 dBFS: eco + 6 = -34, over barge_in_min_dbfs (-42). A voice at -36 (over
    -42, under -34) is not kept, one at -30 is."""

    def kept(voice_dbfs: float) -> pa.Outcome:
        case = deaf_answer_case(tone(4, voice_dbfs), echo_dbfs=-40.0)
        outcome = pa.judge(case, pa.over_echo(6.0, 1), ears(), FakeStt("Sì."), {})
        assert outcome is not None
        return outcome

    under, over = kept(-36.0), kept(-30.0)

    assert under.floor_dbfs == pytest.approx(-34.0, abs=0.1)
    assert (under.kept_ms, over.kept_ms) == (0, 320)


def test_the_boundary_row_keeps_only_phrases_with_a_start() -> None:
    """A «sì» begun 160 ms before the window opened (no barge-in START yet) and going on into
    the deaf frames: Ruling 3 puts its head before them and it is heard whole; the boundary row
    (only phrases with a START) loses that head without counting it."""
    case = deaf_answer_case(tone_frames(4), head=tone_frames(2))
    stt = FakeStt("Sì.")

    whole = pa.judge(case, pa.over_echo(6.0, 1), ears(), stt, {})
    boundary = pa.judge(case, pa.over_echo(6.0, 1, start_only=True), ears(), FakeStt("Sì."), {})

    assert whole is not None and boundary is not None
    assert (whole.kept_ms, boundary.kept_ms) == (480, 320)
    assert np.array_equal(stt.heard[0][: 2 * BLOCK], np.concatenate(tone_frames(2)) / 32768)


def test_a_question_too_short_to_measure_keeps_nothing() -> None:
    """Ruling 6: written at frame 18 the question played 320 ms before the handover, under
    REPLY_ECHO_MIN_MS (400): no floor, nothing kept, as today; from frame 17 (400 ms) it is."""

    def judged(written: int) -> pa.Outcome:
        case = deaf_answer_case(tone_frames(4), written=written)
        outcome = pa.judge(case, pa.over_echo(6.0, 1), ears(), FakeStt("Sì."), {})
        assert outcome is not None
        return outcome

    short, enough = judged(18), judged(17)

    assert (short.kind, short.kept_ms, short.floor_dbfs) == ("timeout", 0, None)
    assert (enough.verdict, enough.kept_ms) == ("yes", 320)


def test_the_floor_with_no_echo_frame_left_is_the_barge_floor() -> None:
    """Ruling 6: the time the question played decides whether there is a floor; with no frame
    left out of the phrases for the echo the floor is barge_in_min_dbfs, never under it."""
    heard = pa.Speaking(None, [], False, 0, played_ms=800)

    assert pa.answer_floor(heard, 6.0, ears()) == -42.0
    assert pa.answer_floor(replace(heard, played_ms=320), 6.0, ears()) is None
    assert pa.answer_floor(replace(heard, echo_dbfs=-40.0), 6.0, ears()) == -34.0
    assert pa.answer_floor(replace(heard, echo_dbfs=-60.0), 6.0, ears()) == -42.0
    assert pa.answer_floor(heard, 6.0, replace(ears(), barge_in=None)) is None


def test_the_question_played_counts_the_frames_under_the_open_voice() -> None:
    """10 frames (800 ms): the open voice takes 7 of them with its pre-roll, the echo is read on
    the other 3, the question played all 800 ms."""
    frames = [*tone(8, -50.0), *tone(2, -10.0)]

    heard = pa.heard_speaking(frames, 0.0, ears())

    assert (heard.played_ms, len(heard.in_progress)) == (800, 7)
    assert heard.echo_dbfs == pytest.approx(-50.0, abs=0.2)


def test_the_barge_listener_never_times_out_while_the_question_plays() -> None:
    """As _restart_barge (WHILE_SPEAKING_S): 4.2 s with no voice do not start it over, so a voice
    at the end has the Endpointer's whole pre-roll before it (8800 samples: from frame 47)."""
    frames = [*tone(52, -50.0), *tone(2, -10.0)]

    heard = pa.heard_speaking(frames, 0.0, ears())

    assert len(heard.in_progress) == 7


# What the question's microphone heard, raw, and the gain on it: the D2 cases above and more.
SPEAKING_FRAMES = {
    "soft start in the pre-roll": ([*tone(10, -50.0), *tone(1, -40.0), *tone(6, -10.0)], 8.3),
    "8800 samples of pre-roll": (
        [*tone(8, -50.0), *tone(1, -40.0), *tone(3, -50.0), *tone(6, -10.0)],
        0.0,
    ),
    "voice begun without START": (
        [*tone(6, -50.0), *tone(1, -40.0), *tone(3, -50.0), *tone(2, -10.0)],
        0.0,
    ),
    "levels waiting at the handover": ([*tone(10, -50.0), *tone(1, -30.0)], 0.0),
    "phrase cut at max_utterance": ([*tone(10, -50.0), *tone(30, -10.0)], 0.0),
    # Cut at 1.45 s, then 112 ms more of voice (no new START) and the pause that closes it.
    "voice ending just after a cut": ([*tone(10, -50.0), *tone(17, -10.0), *tone(10, -60.0)], 0.0),
    "echo after a phrase": (
        [*tone(10, -50.0), *tone(8, -10.0), *tone(10, -60.0), *tone(1, -36.0), *tone(9, -55.0)],
        3.0,
    ),
    "voice begun soon after a phrase": (
        [*tone(10, -50.0), *tone(8, -10.0), *tone(5, -60.0), *tone(1, -38.0), *tone(2, -10.0)],
        0.0,
    ),
    "short voice over before the handover": (
        [*tone(10, -50.0), *tone(2, -10.0), *tone(10, -50.0)],
        0.0,
    ),
    "too short to measure": (tone(4, -50.0), 0.0),
}


def not_modelled(dbfs: float | None) -> None:
    """I2 left out: the simulation has no Whisper verdict for a phrase closed over the question,
    so the level of one left alone never raises its floor. Prova M had none (final review I1:
    0 closed over the question in 994 windows), so its numbers are the code's."""


@pytest.mark.parametrize("case", list(SPEAKING_FRAMES))
async def test_the_shipped_reply_echo_measures_the_simulations_echo(case: str) -> None:
    """The closure re-reads prova M with the shipped code: ReplyEcho, fed frame by frame by the
    barge-in listener of a speaking Assistant, gives answer_floor on the same frames. No margin
    and no floor under the echo, so the echo itself is compared."""
    raw, gain = SPEAKING_FRAMES[case]
    frames = [pa.frames_of(f, gain)[0] for f in raw]
    flat = replace(ears(), barge_in=SimpleNamespace(min_dbfs=-120.0))
    expected = pa.answer_floor(pa.heard_speaking(frames, gain, ears()), 0.0, flat)
    settings = load_settings()
    barge = BargeIn(
        Endpointer(FakeVad(), pa.barge_vad_settings(settings)),
        lambda audio: "",
        min_dbfs=-120.0,
        answer_over_echo_db=0.0,
    )
    assistant = Assistant(
        test_app.FakeWake(set()),
        Endpointer(FakeVad(), settings.vad),
        test_app.FakeStt(""),
        test_app.FakeResponder(),
        test_app.FakeSpeaker(),
        clock=test_app.AudioClock(),
        barge_in=barge,
        input_gain_db=gain,
    )
    assistant._reset_barge_listener()  # as the reply's first sound does
    assistant._set_state(State.SPEAKING)
    assistant._left_alone = not_modelled  # type: ignore[method-assign]

    for frame in frames:
        await assistant.handle_frame(frame)
    await assistant.wait_idle()

    assert assistant.reply_echo is not None
    assert assistant.reply_echo.floor() == expected


# What the question's microphone heard, raw, then the answer window's deaf frames, and the gain:
# T7's phrase still going at the handover goes before the deaf frames (Ruling 3).
GOING_ON = {
    "phrase with START going on": (
        [*tone(10, -50.0), *tone(1, -45.0), *tone(6, -10.0)],
        [*tone(2, -10.0), *tone(5, -50.0)],
        0.0,
    ),
    "voice begun without START": (
        [*tone(8, -50.0), *tone(2, -10.0)],
        [*tone(3, -10.0), *tone(4, -50.0)],
        0.0,
    ),
    "phrase cut at max_utterance going on": (
        [*tone(10, -50.0), *tone(30, -10.0)],
        tone(7, -50.0),
        0.0,
    ),
    "nothing going on": (tone(10, -50.0), [*tone(2, -50.0), *tone(3, -10.0), *tone(2, -50.0)], 0.0),
    "phrase over before the handover": (
        [*tone(10, -50.0), *tone(6, -10.0), *tone(10, -60.0)],
        [*tone(3, -10.0), *tone(4, -50.0)],
        0.0,
    ),
    "a no before a pause under the floor": (
        [*tone(8, -50.0), *tone(4, -10.0), *tone(2, -50.0), *tone(4, -10.0)],
        tone(7, -50.0),
        0.0,
    ),
    "with the gain": (
        [*tone(10, -50.0), *tone(6, -18.0)],
        [*tone(2, -18.0), *tone(5, -50.0)],
        8.3,
    ),
    "too short to measure": ([*tone(1, -50.0), *tone(3, -10.0)], tone(5, -50.0), 0.0),
    # Its pre-roll reaches back only to where the listener started over after the phrase.
    "voice begun soon after a phrase": (
        [*tone(10, -50.0), *tone(8, -10.0), *tone(5, -60.0), *tone(1, -38.0), *tone(2, -10.0)],
        [*tone(2, -10.0), *tone(5, -50.0)],
        0.0,
    ),
    "more deaf frames than kept": (tone(10, -50.0), [*tone(4, -10.0), *tone(11, -50.0)], 0.0),
    # Ruling 20: before the phrase going on, since the listener last started over, the frames
    # at or over barge_in_min_dbfs are voice lost; quieter ones are not.
    "a no before the phrase going on": (
        [*tone(8, -50.0), *tone(3, -40.0), *tone(2, -50.0), *tone(4, -10.0)],
        tone(7, -50.0),
        0.0,
    ),
    "noise under -42 before the phrase going on": (
        [*tone(8, -50.0), *tone(3, -45.0), *tone(2, -50.0), *tone(4, -10.0)],
        tone(7, -50.0),
        0.0,
    ),
    # I3: a «no» under the floor after the kept «sì» is voice lost too.
    "a no under the floor after the kept stretch": (
        tone(10, -50.0),
        [*tone(1, -50.0), *tone(3, -10.0), *tone(3, -45.0)],
        0.0,
    ),
    "a no before a phrase after another": (
        [*tone(10, -50.0), *tone(6, -10.0), *tone(5, -60.0), *tone(3, -38.0), *tone(4, -10.0)],
        tone(5, -50.0),
        0.0,
    ),
}


@pytest.mark.parametrize("case", list(GOING_ON))
async def test_the_answer_window_keeps_the_simulations_frames(case: str) -> None:
    """The closure re-reads prova M with the shipped code: the phrase still going when the
    question is handed over goes before the answer window's deaf frames, and the window keeps
    the same frames as judge_kept on the same frames (shipped floor and bridge) and counts the
    same audio as lost before them."""
    raw_speaking, raw_deaf, gain = GOING_ON[case]
    speaking = [pa.frames_of(f, gain)[0] for f in raw_speaking]
    deaf = [pa.frames_of(f, gain)[0] for f in raw_deaf]
    settings = load_settings()
    c = settings.conversation
    heard = pa.heard_speaking(speaking, gain, ears())
    before = pa.deaf_before(heard, deaf, len(deaf), start_only=False)
    floor = pa.answer_floor(heard, c.answer_over_echo_db, ears())
    levels = [pa.frame_dbfs(f) - gain for f in before]
    stretch = range(0) if floor is None else pa.recent_stretch(levels, floor, BRIDGE_FRAMES)
    lost = pa.lost_before(heard, before, stretch, gain, ears(), start_only=False)
    barge = BargeIn(
        Endpointer(FakeVad(), pa.barge_vad_settings(settings)),
        lambda audio: "",
        min_dbfs=c.barge_in_min_dbfs,
        answer_over_echo_db=c.answer_over_echo_db,
        answer_over_echo_pairs=tuple(c.answer_over_echo_pairs),
    )
    assistant = Assistant(
        test_app.FakeWake(set()),
        Endpointer(FakeVad(), settings.vad),
        test_app.FakeStt(""),
        test_app.FakeResponder(),
        test_app.FakeSpeaker(),
        clock=test_app.AudioClock(),
        barge_in=barge,
        level=named_gain(HEADSET_MIC, gain),  # prova M's microphone, at the gain it heard
    )
    assistant._reset_barge_listener()  # as the reply's first sound does
    assistant._set_state(State.SPEAKING)
    assistant._left_alone = not_modelled  # type: ignore[method-assign]
    kept: list[list[np.ndarray]] = []
    shipped = assistant._deaf_voice_kept

    def keeps(inter: Interaction) -> list[np.ndarray]:
        kept.append(shipped(inter))
        return kept[-1]

    for frame in speaking:
        await assistant.handle_frame(frame)
    # The question came out of the monitor (prova M), as _sound_ended reads it at its end.
    assistant._sound_output = "Odyssey G80SD (NVIDIA High Definition Audio) (Windows WASAPI)"
    going = await assistant._going_at_handover()  # the question ends: its window
    assistant._listen_for_answer(going=going)
    assistant._deaf_voice_kept = keeps  # type: ignore[method-assign]
    assistant.own_sound.own_for_answer = True
    for frame in deaf:
        assistant._on_listen(frame, own=True)
    assistant.own_sound.own_for_answer = False
    assistant._on_listen(np.zeros(BLOCK, dtype=np.int16))  # the first frame heard
    await assistant.wait_idle()

    assert len(kept) == 1
    assert len(kept[0]) == len(stretch)
    assert all(a is b for a, b in zip(kept[0], before[stretch.start : stretch.stop], strict=True))
    shipped_lost = assistant._deaf_lost
    if shipped_lost is None:
        shipped_lost = assistant._deaf_audio()
    assert np.array_equal(shipped_lost, pa.audio_of(lost))


def test_the_barge_table_counts_start_open_voice_and_lost_heads() -> None:
    """Per output and kind: phrases with START, open voices, none; a head at or over -42 in the
    Endpointer's pre-roll with nothing going on is lost, counted by expected answer."""
    part = monitor()
    head = np.concatenate([*tone(8, -60.0), *tone(2, -40.0)])
    no = take("twin", "no__0", "no", "no")

    def case(speaking: np.ndarray) -> pa.Case:
        return pa.Case("twin", "no__0", head, part, 1, LEVEL_CONFIRM, False, -200, no, speaking)

    cases = [case(head), case(head), case(head), case(np.concatenate(tone(10, -60.0)))]
    memo = pa.Memo()
    states = [(True, [head]), (False, [head]), (False, []), (False, [])]
    for c, (started, going) in zip(cases, states, strict=True):
        memo.speaking[id(c)] = pa.Speaking(-60.0, going, started, int(started), 800)

    lines = pa.barge_lines(memo, cases, ears())

    titles = [t.strip() for t in lines[3].strip("|").split("|")]
    cells = dict(zip(titles, (c.strip() for c in lines[5].strip("|").split("|")), strict=True))
    assert (cells["Uscita"], cells["Tipo"], cells["Finestre"]) == ("x", "riprese -200", "4")
    assert (cells["Con START"], cells["Voce aperta senza START"], cells["Nessuna voce"]) == (
        "1",
        "1",
        "2",
    )
    assert cells["Teste perse ≥ −42"] == "1 (no 1)"


def test_the_d2_table_counts_by_output_without_english() -> None:
    """Per output, the non-yes takes without the English ones (with them in brackets), and the
    rule against M's row with the same tail: 200 ms (7 false yes), 0 ms (12)."""
    events = {"gain_db": 0.0, "output": "Odyssey"}
    phones = {"gain_db": 0.0, "output": "Wireless Stereo Headset"}
    timing = [pa.Timing(0, 0, 0, 0.9, 0.9, -90.0, -60.0)]
    mon = pa.Part("eco-monitor", np.zeros(1, np.int16), events, [TURN], timing)
    hs = pa.Part("eco-cuffie", np.zeros(1, np.int16), phones, [TURN], timing)
    no, en = take("twin", "no__0", "no", "no"), take("yes", "yes__0", "yes", "unclear")
    audio = np.zeros(0, dtype=np.int16)

    def case(part: pa.Part, t: pa.Take) -> pa.Case:
        return pa.Case(t.group, t.name, audio, part, 0, LEVEL_CONFIRM, False, 0, t)

    cases = [case(mon, no), case(mon, en), case(hs, no), case(hs, en)]
    policy = pa.over_echo(3.0, 1)
    results = {policy: [outcome(True), outcome(True), outcome(False), outcome(True)]}

    lines = pa.d2_lines(cases, results, ears())

    titles = [t.strip() for t in lines[3].strip("|").split("|")]
    rows = [
        dict(zip(titles, (c.strip() for c in r.strip("|").split("|")), strict=True))
        for r in lines[5:7]
    ]
    assert [r["Uscita"] for r in rows] == ["Odyssey", "Wireless Stereo Headset"]
    assert rows[0]["Falsi sì: riprese non-sì"] == "1/1 (2/2 con l'inglese)"
    assert rows[1]["Falsi sì: riprese non-sì"] == "0/1 (1/2 con l'inglese)"
    assert rows[0]["di cui rifiuti di the user"] == "1/1"
    assert rows[0]["Regola"].startswith("no")
    assert rows[1]["Regola"] == "sì"


def test_whisper_answers_are_kept_on_disk(tmp_path: Path) -> None:
    """A run killed halfway goes on from what Whisper already wrote; a last line cut by the
    kill is ignored."""
    cache = tmp_path / "whisper.jsonl"
    audio = np.ones(1600, dtype=np.float32) / 4
    first = FakeStt("Sì.")
    first.last_segments = [pa.Segment(0.01, -0.2)]
    pa.Remembered(first, cache).transcribe(audio)
    with cache.open("a", encoding="utf-8") as f:
        f.write('{"key": "cut')
    again = FakeStt("No.")

    remembered = pa.Remembered(again, cache)
    text = remembered.transcribe(audio)

    assert (text, again.heard) == ("Sì.", [])
    assert remembered.last_segments == [pa.Segment(0.01, -0.2)]


def test_the_barge_settings_are_mains() -> None:
    """Copied from __main__.build_barge_in (it loads its own Silero): they must stay the same."""
    settings = load_settings()
    model = settings.resolve(settings.models_dir) / "vad" / "silero_vad.onnx"
    if not model.is_file():
        pytest.skip("modello Silero assente")
    from claudio.__main__ import build_barge_in

    barge = build_barge_in(settings, None)
    assert pa.barge_vad_settings(settings) == barge.endpointer.settings
    # Ruling 17, D4: the microphone and output pairs prova M measured reach the shipped listener.
    assert barge.answer_over_echo_pairs == tuple(settings.conversation.answer_over_echo_pairs)


def test_script_imports_no_action_or_brain() -> None:
    """In a fresh interpreter: the suite has imported them all already."""
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import prova_m_analisi; "
        "bad = ('claudio.actions', 'claudio.brain', 'claudio.pc', 'pywinauto'); "
        "print([m for m in sys.modules if m in bad or m.startswith(tuple(b + '.' for b in bad))])"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, str(SCRIPTS)],
        capture_output=True,
        text=True,
        check=True,
        cwd=PROJECT_ROOT,
    )

    assert done.stdout.strip() == "[]"

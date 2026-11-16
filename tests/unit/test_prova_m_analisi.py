"""scripts/prova_m_analisi.py: the offline analysis of prova M, on synthetic signals."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from claudio.audio.player import resample
from claudio.config import PROJECT_ROOT, load_settings
from claudio.safety.confirmation import ASK_LEVEL_2, ASK_LEVEL_3, LEVEL_CONFIRM, LEVEL_EXPLICIT
from tests.conftest import FakeVad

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
    return pa.build_ears(load_settings(), vad(), vad())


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

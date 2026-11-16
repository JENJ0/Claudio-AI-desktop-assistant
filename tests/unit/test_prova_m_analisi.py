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


def ears() -> pa.Ears:
    return pa.build_ears(load_settings(), FakeVad(), FakeVad())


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


def recorded_turn(question: bool = True, beep: bool = True) -> np.ndarray:
    """A turn as the microphone hears it: the question's echo and the beep are quiet (silence
    for FakeVad, found by the correlation), the beep starts 480 samples after the handover,
    the «sì» two frames after the beep's handover, for five frames."""
    mic = np.zeros(10 * RATE)
    if question:
        mic[WRITE : WRITE + len(QUESTION)] += QUESTION
    if beep:
        mic[HANDED + 480 : HANDED + 480 + len(BEEP)] += BEEP
    voice = np.concatenate(tone_frames(5)).astype(np.float64) / 32768
    mic[BEEP_AT + 2 * BLOCK : BEEP_AT + 7 * BLOCK] += voice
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

    assert any(line.startswith("| 1 | sì | 170 | 320 |") for line in lines)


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

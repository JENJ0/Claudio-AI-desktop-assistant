import sys
import textwrap
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from claudio.tts.jack import JackSynth, WorkerError
from claudio.tts.voice_check import TakeVerdict

# A stand-in for jack_worker.py: same protocol, no GPU. MODE picks how it misbehaves.
FAKE_WORKER = textwrap.dedent(
    """
    import json, sys, time
    mode = sys.argv[1]
    out = sys.stdout.buffer
    def emit(header, payload=b""):
        out.write(json.dumps(header).encode() + b"\\n" + payload); out.flush()
    if mode == "no_start":
        sys.exit(1)
    if mode == "bad_ready":
        emit({"event": "error", "id": None, "message": "startup: no GPU"})
        sys.exit(1)
    if mode == "slow_start":
        time.sleep(30)
    emit({"event": "ready", "sample_rate": 24000, "load_s": 1.5, "vram_mb": 2900})
    cancelled = -1
    for line in sys.stdin:
        req = json.loads(line)
        if req["op"] == "quit":
            break
        if req["op"] == "interrupt":
            cancelled = 10**9
            continue
        rid = req["id"]
        if mode == "die":
            sys.exit(1)
        if mode == "hang":
            time.sleep(30)
        if mode == "error":
            emit({"event": "error", "id": rid, "message": "boom"})
            continue
        if mode == "cut":  # one piece of audio, then the worker dies
            emit({"event": "audio", "id": rid, "bytes": 2}, b"\\x01\\x00")
            sys.exit(1)
        if mode == "stale":  # a leftover of an earlier sentence arrives first
            emit({"event": "audio", "id": rid - 1, "bytes": 4}, b"\\x07\\x00\\x07\\x00")
        if mode == "unknown":  # an event this Claudio does not know about
            emit({"event": "progress", "id": rid})
        if mode == "cancelled":  # interrupted after some audio
            emit({"event": "audio", "id": rid, "bytes": 2}, b"\\x01\\x00")
            emit({"event": "done", "id": rid, "cancelled": True, "first_ms": 5})
            continue
        for k in range(3):
            if k and mode.startswith("slow"):
                time.sleep(0.5)
            pcm = (np_k := bytes([k + 1, 0])) * (9600 if mode == "slow_big" else 100)
            emit({"event": "audio", "id": rid, "bytes": len(pcm)}, pcm)
        emit({"event": "done", "id": rid, "cancelled": False, "first_ms": 5, "total_ms": 9})
    """
)


class FakeFallback:
    sample_rate = 22050

    def __init__(self) -> None:
        self.texts: list[str] = []

    def synthesize(self, text: str) -> np.ndarray:
        self.texts.append(text)
        return np.full(50, 9, dtype=np.int16)


def make(tmp_path: Path, mode: str, **kwargs) -> tuple[JackSynth, FakeFallback]:
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE_WORKER.replace("(np_k := bytes([k + 1, 0]))", "bytes([k + 1, 0])"))
    fallback = FakeFallback()
    return JackSynth([sys.executable, str(script), mode], fallback, **kwargs), fallback


@pytest.fixture
def synths():
    made: list[JackSynth] = []
    yield made
    for synth in made:
        synth.close()


def test_speaks_through_the_worker(tmp_path, synths) -> None:
    synth, fallback = make(tmp_path, "ok", startup_timeout_s=10)
    synths.append(synth)
    synth.start()
    assert (synth.sample_rate, synth.load_s, synth.vram_mb) == (24000, 1.5, 2900)
    audio = synth.synthesize("Ciao.")
    assert audio.dtype == np.int16
    assert len(audio) == 300
    assert audio[0] == 1 and audio[100] == 2 and audio[200] == 3  # chunks in order
    assert synth.sample_rate == 24000
    assert fallback.texts == []


def test_ignores_audio_of_an_earlier_sentence(tmp_path, synths) -> None:
    synth, _ = make(tmp_path, "stale", startup_timeout_s=10)
    synths.append(synth)
    synth.start()
    assert len(synth.synthesize("Ciao.")) == 300


@pytest.mark.parametrize("mode", ["no_start", "bad_ready"])
def test_start_fails_when_the_worker_does_not_come_up(tmp_path, synths, mode) -> None:
    synth, _ = make(tmp_path, mode, startup_timeout_s=10)
    synths.append(synth)
    with pytest.raises(WorkerError):
        synth.start()
    assert not synth.alive()


def test_start_times_out(tmp_path, synths) -> None:
    synth, _ = make(tmp_path, "slow_start", startup_timeout_s=0.5)
    synths.append(synth)
    with pytest.raises(WorkerError):
        synth.start()
    assert not synth.alive()


def test_missing_interpreter_is_a_worker_error() -> None:
    synth = JackSynth(["/nonexistent/python", "worker.py"], FakeFallback())
    with pytest.raises(WorkerError):
        synth.start()


@pytest.mark.parametrize("mode", ["die", "hang", "error"])
def test_falls_back_for_the_sentence_when_the_worker_fails(tmp_path, synths, mode) -> None:
    synth, fallback = make(tmp_path, mode, startup_timeout_s=10, sentence_timeout_s=0.5)
    synths.append(synth)
    synth.start()
    audio = synth.synthesize("Ciao.")
    assert fallback.texts == ["Ciao."]
    assert len(audio) == 50 and audio[0] == 9
    assert synth.sample_rate == 22050  # the rate of the voice that actually spoke
    time.sleep(0.3)  # the restart runs in the background and must not break anything


def test_restarts_the_worker_after_a_failure(tmp_path, synths) -> None:
    synth, fallback = make(tmp_path, "die", startup_timeout_s=10, sentence_timeout_s=2)
    synths.append(synth)
    synth.start()
    synth.synthesize("uno")
    assert fallback.texts == ["uno"]
    deadline = time.monotonic() + 10
    while not synth.alive() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert synth.alive()  # "die" mode dies on the next sentence, but it is back up


def test_cancel_without_a_worker_is_harmless(tmp_path) -> None:
    synth, _ = make(tmp_path, "ok")
    synth.cancel()


def test_cancel_reaches_a_running_worker(tmp_path, synths) -> None:
    synth, _ = make(tmp_path, "ok", startup_timeout_s=10)
    synths.append(synth)
    synth.start()
    synth.cancel()
    assert len(synth.synthesize("Ciao.")) == 300  # the fake only notes it; the protocol holds


def test_a_late_cancel_never_stops_a_newer_sentence(tmp_path, synths) -> None:
    """An abandoned stream closed after the next sentence was asked for cancels only its own
    (25/10: the answer after a takeover was silent)."""
    synth, _ = make(tmp_path, "ok", startup_timeout_s=10)
    synths.append(synth)
    synth.start()
    sent: list[dict] = []
    original = synth._send
    synth._send = lambda message, proc=None: (sent.append(message), original(message, proc))[1]
    old = synth.stream("Una storia lunga.")
    next(old)  # playing, then cut by a new request
    assert len(synth.synthesize("Sono le 20 e 5.")) == 300
    old.close()  # garbage collected late
    interrupts = [m for m in sent if m["op"] == "interrupt"]
    speaks = [m["id"] for m in sent if m["op"] == "speak"]
    assert interrupts == [{"op": "interrupt", "upto": speaks[0]}] and speaks[1] > speaks[0]
    synth.cancel()
    assert sent[-1] == {"op": "interrupt", "upto": speaks[1]}


def test_build_synth_falls_back_when_the_worker_is_missing(monkeypatch, tmp_path) -> None:
    from claudio import __main__ as entry
    from claudio.config import Settings

    fallback = FakeFallback()
    monkeypatch.setattr(entry, "build_base_synth", lambda settings: (fallback, "Fallback"))
    settings = Settings(models_dir=tmp_path, tts={"engine": "jack"})
    synth, name = entry.build_synth(settings)
    assert synth is fallback and name == "Fallback"


def test_build_synth_wraps_the_fallback_when_the_worker_starts(monkeypatch, tmp_path) -> None:
    from claudio import __main__ as entry
    from claudio.config import Settings
    from claudio.tts import jack

    fallback = FakeFallback()
    monkeypatch.setattr(entry, "build_base_synth", lambda settings: (fallback, "Fallback"))
    monkeypatch.setattr(jack.JackSynth, "start", lambda self: None)
    settings = Settings(models_dir=tmp_path, tts={"engine": "jack"})
    synth, name = entry.build_synth(settings)
    assert isinstance(synth, jack.JackSynth) and synth.fallback is fallback
    assert name == "Qwen3-TTS (fallback Fallback)"
    assert synth.command[2:4] == [
        "--checkpoint",
        str(tmp_path / "voices/jack/ft/1.7B-calmo/checkpoint-epoch-7"),
    ]


def test_stream_yields_the_chunks_as_they_come(tmp_path, synths) -> None:
    synth, fallback = make(tmp_path, "ok", startup_timeout_s=10)
    synths.append(synth)
    synth.start()
    pieces = list(synth.stream("Ciao."))
    assert [int(p[0]) for p in pieces] == [1, 2, 3]
    assert all(p.flags.writeable for p in pieces)  # never the read-only view of the bytes
    assert synth.last_first_ms == 5 and synth.last_total_ms == 9
    assert fallback.texts == []


def test_a_worker_that_fails_after_some_audio_is_not_repeated_by_the_fallback(
    tmp_path, synths
) -> None:
    synth, fallback = make(tmp_path, "cut", startup_timeout_s=10, sentence_timeout_s=1)
    synths.append(synth)
    synth.start()
    pieces = list(synth.stream("Ciao."))
    assert len(pieces) == 1 and fallback.texts == []


def test_digits_reach_the_worker_as_italian_words(tmp_path, synths) -> None:
    synth, _ = make(tmp_path, "ok", startup_timeout_s=10, sentence_timeout_s=2)
    synths.append(synth)
    synth.start()
    sent: list[dict] = []
    original = synth._send
    synth._send = lambda message, proc=None: (sent.append(message), original(message, proc))[1]
    synth.synthesize("Sono le 20 e 13.")
    assert [m["text"] for m in sent if m["op"] == "speak"] == ["Sono le venti e tredici."]
    assert [m["language"] for m in sent if m["op"] == "speak"] == ["Italian"]


def test_no_module_next_to_the_worker_shadows_the_standard_library() -> None:
    """jack_worker.py runs as a script, so its folder comes first on sys.path: a tts/numbers.py
    once hid the standard `numbers` and the worker died at import (Claudio fell back to Kokoro)."""
    tts = Path(__file__).parents[2] / "src" / "claudio" / "tts"
    shadowing = sorted(
        p.name
        for p in tts.iterdir()
        if (p.suffix == ".py" or (p.is_dir() and (p / "__init__.py").exists()))
        and p.stem in sys.stdlib_module_names
    )
    assert shadowing == []


# --- background start: Claudio listens while the worker loads ------------------------------


def started_in_background(synth: JackSynth) -> list[WorkerError | None]:
    done: list[WorkerError | None] = []
    synth.start_in_background(done.append)
    return done


def test_background_start_does_not_block_and_the_first_sentence_waits(tmp_path, synths) -> None:
    synth, fallback = make(tmp_path, "ok", startup_timeout_s=10, first_wait_s=10)
    synths.append(synth)
    done = started_in_background(synth)
    assert synth.starting  # returned at once
    assert len(synth.synthesize("Ciao.")) == 300  # waited for Qwen3-TTS instead of the fallback
    assert fallback.texts == [] and done == [None] and not synth.starting


def test_a_sentence_does_not_wait_longer_than_first_wait_s(tmp_path, synths) -> None:
    synth, fallback = make(tmp_path, "slow_start", startup_timeout_s=10, first_wait_s=0.2)
    synths.append(synth)
    started_in_background(synth)
    start = time.monotonic()
    synth.synthesize("Ciao.")
    assert time.monotonic() - start < 2
    assert fallback.texts == ["Ciao."]
    assert synth.starting  # the worker keeps loading


def test_background_start_failure_is_reported_and_not_retried(tmp_path, synths) -> None:
    synth, fallback = make(tmp_path, "bad_ready", startup_timeout_s=10, first_wait_s=10)
    synths.append(synth)
    done = started_in_background(synth)
    assert synth.wait_started(10)
    assert len(done) == 1 and isinstance(done[0], WorkerError)
    synth.synthesize("Ciao.")
    assert fallback.texts == ["Ciao."]
    time.sleep(0.3)
    assert not synth.alive() and synth._proc is None  # no restart of a broken install


def test_basta_while_waiting_for_jack_says_nothing(tmp_path, synths) -> None:
    synth, fallback = make(tmp_path, "slow_start", startup_timeout_s=10, first_wait_s=10)
    synths.append(synth)
    started_in_background(synth)
    threading.Timer(0.2, synth.cancel).start()
    start = time.monotonic()
    assert len(synth.synthesize("Ciao.")) == 0
    assert time.monotonic() - start < 2 and fallback.texts == []


def test_symbols_and_acronyms_reach_the_worker_as_italian_words(tmp_path, synths) -> None:
    synth, _ = make(tmp_path, "ok", startup_timeout_s=10, sentence_timeout_s=2)
    synths.append(synth)
    synth.start()
    sent: list[dict] = []
    original = synth._send
    synth._send = lambda message, proc=None: (sent.append(message), original(message, proc))[1]
    synth.synthesize("Il **PC** è al 50%! 😎")
    assert [m["text"] for m in sent if m["op"] == "speak"] == ["Il pi ci è al cinquanta per cento!"]


def test_language_and_rvc_mode_reach_the_worker(tmp_path, synths) -> None:
    synth, _ = make(tmp_path, "ok", startup_timeout_s=10, sentence_timeout_s=2)
    assert synth.language == "Italian"  # never "Auto": it drifted to other accents
    synth.rvc = "sentence"
    synths.append(synth)
    synth.start()
    sent: list[dict] = []
    original = synth._send
    synth._send = lambda message, proc=None: (sent.append(message), original(message, proc))[1]
    synth.synthesize("Ciao.")
    (speak,) = [m for m in sent if m["op"] == "speak"]
    assert speak["language"] == "Italian" and speak["rvc"] == "sentence"


def test_auto_rvc_streams_a_reply_opening_and_converts_the_rest_whole(tmp_path, synths) -> None:
    from claudio.tts import jack

    synth, _ = make(tmp_path, "ok", startup_timeout_s=10, sentence_timeout_s=2)
    synth.rvc = "auto"
    synths.append(synth)
    synth.start()
    sent: list[dict] = []
    original = synth._send
    synth._send = lambda message, proc=None: (sent.append(message), original(message, proc))[1]
    synth.synthesize("Prima frase.")
    synth.synthesize("Seconda frase.")  # right after: the first one is still playing
    synth._last_done -= jack.REPLY_GAP_S + 1  # a pause: the next sentence opens a new reply
    synth.synthesize("Nuova risposta.")
    modes = [m["rvc"] for m in sent if m["op"] == "speak"]
    assert modes == ["blocks", "sentence", "blocks"]


def test_worker_command_takes_the_settings_and_overrides(tmp_path) -> None:
    from claudio.config import TtsSettings
    from claudio.tts.jack import worker_command

    tts = TtsSettings(jack_temperature=0.7, jack_speed=0.9)
    command = worker_command(tmp_path, tts, jack_checkpoint=Path("ck3"))
    assert command[1].endswith("jack_worker.py")
    assert command[command.index("--checkpoint") + 1] == str(tmp_path / "ck3")
    assert command[command.index("--temperature") + 1] == "0.7"
    assert command[command.index("--speed") + 1] == "0.9"
    assert command[command.index("--seed") + 1] == "7"  # one timbre between replies
    assert command[command.index("--top-p") + 1] == "0.9"


def test_every_piece_said_goes_to_the_voice_monitor(tmp_path, synths) -> None:
    class Monitor:
        def __init__(self) -> None:
            self.checked: list[tuple[str, int, int]] = []

        def check(self, text: str, audio: np.ndarray, rate: int, raw=None, spoken=None) -> None:
            self.checked.append((text, len(audio), rate, spoken))

    monitor = Monitor()
    synth, _ = make(tmp_path, "ok", monitor=monitor)
    synths.append(synth)
    synth.start()
    synth.synthesize("Ciao capo, sono le 9.")
    # the whole piece, once, with the words as Qwen3-TTS read them (its pace is judged on those)
    assert monitor.checked == [("Ciao capo, sono le 9.", 300, 24000, "Ciao capo, sono le nove.")]


FAKE_APPLIO = textwrap.dedent(
    """
    import numpy as np
    from scipy.signal import resample_poly

    class Pipeline:
        def get_f0(self, x, p_len, *args):
            f0 = np.full(p_len, np.nan)  # what RMVPE gave on silence
            return np.full(p_len, -(2**62)), f0

        def pipeline(self, *, audio, pitch, f0_method, **kwargs):
            coarse, f0 = self.get_f0(audio, 4)
            self.pitch_seen.append((coarse.tolist(), f0.tolist()))
            self.calls.append((len(audio), pitch, f0_method))
            return resample_poly(audio, 2, 1)  # 16 kHz in, 32 kHz out like the RVC model

    class VoiceConverter:
        def __init__(self):
            self.vc = Pipeline()
            self.vc.calls = []
            self.vc.pitch_seen = []
            self.tgt_sr = 32000
            self.hubert_model = self.net_g = self.use_f0 = self.version = None

        def get_vc(self, path, sid):
            self.model = path

        def load_hubert(self, name):
            self.embedder = name
    """
)


class FakeJudge:
    """Every take good or bad without listening to it; notes what it was asked to judge."""

    def __init__(self, good: bool = True) -> None:
        self.good = good
        self.asked: list[tuple[int, bool]] = []  # samples, whole take or not

    def judge(self, audio, rate, spoken, raw=None, complete=True) -> TakeVerdict:
        self.asked.append((len(audio), complete))
        return TakeVerdict([] if self.good else ["finta"], None)


def judged(tmp_path, synths, mode: str, plays_for: float, good: bool = True, **kwargs):
    """A later piece: what plays before it lasts `plays_for` seconds. Seeds from 7."""
    judge = FakeJudge(good)
    synth, fallback = make(tmp_path, mode, judge=judge, seed=7, startup_timeout_s=10, **kwargs)
    synths.append(synth)
    synth.start()
    sent: list[dict] = []
    original = synth._send
    synth._send = lambda message, proc=None: (sent.append(message), original(message, proc))[1]
    synth._horizon = time.monotonic() + plays_for
    return synth, judge, sent, fallback


def test_a_take_cancelled_by_the_worker_is_dropped_and_not_tried_again(tmp_path, synths) -> None:
    synth, judge, sent, fallback = judged(tmp_path, synths, "cancelled", plays_for=10)
    assert list(synth.stream("Ciao.")) == []  # what was held is not played
    assert judge.asked == [] and fallback.texts == []
    assert [m["op"] for m in sent] == ["speak"]  # it ended: no second seed, no interrupt
    assert synth.last_first_ms == 5 and synth.last_total_ms == 0


def test_an_unknown_event_is_ignored(tmp_path, synths) -> None:
    synth, fallback = make(tmp_path, "unknown", startup_timeout_s=10)
    synths.append(synth)
    synth.start()
    assert len(synth.synthesize("Ciao.")) == 300 and fallback.texts == []


def test_a_later_piece_too_short_for_the_early_look_is_judged_only_whole(tmp_path, synths) -> None:
    synth, judge, _, _ = judged(tmp_path, synths, "ok", plays_for=10)
    assert [int(p[0]) for p in synth.stream("Ciao.")] == [1, 2, 3]  # 100 samples each
    assert judge.asked == [(300, True)]


@pytest.mark.parametrize(
    "plays_for",
    [1.3, 1.8],  # chunks at 0, 0.5, 1 s; 0.4 s from the end it goes, 1 s from it no more takes
    ids=["let_go_before_the_end_of_what_plays", "whole_but_no_time_for_another"],
)
def test_a_bad_take_with_no_time_left_for_another_is_played_to_its_end(
    tmp_path, synths, plays_for
) -> None:
    synth, judge, sent, _ = judged(tmp_path, synths, "slow", plays_for, good=False)
    assert [int(p[0]) for p in synth.stream("Ciao.")] == [1, 2, 3]
    assert judge.asked == [(300, True)]
    assert [m["seed"] for m in sent if m["op"] == "speak"] == [7]
    assert [m for m in sent if m["op"] == "interrupt"] == []


def test_a_bad_early_look_with_no_time_left_for_another_is_played_to_its_end(
    tmp_path, synths
) -> None:
    """Time for another take when it began, none by the time it is looked at (0.5 s later)."""
    synth, judge, sent, _ = judged(tmp_path, synths, "slow_big", plays_for=1.3, good=False)
    assert [int(p[0]) for p in synth.stream("Ciao.")] == [1, 2, 3]
    assert judge.asked == [(19_200, False), (28_800, True)]
    assert [m["seed"] for m in sent if m["op"] == "speak"] == [7]


def test_closing_a_take_during_its_last_release_stops_nothing(tmp_path, synths) -> None:
    """The worker has already said "done": there is nothing left for it to stop."""
    synth, _, sent, _ = judged(tmp_path, synths, "ok", plays_for=10)
    stream = synth.stream("Ciao.")
    assert int(next(stream)[0]) == 1  # held until the take was whole
    stream.close()
    assert [m["op"] for m in sent] == ["speak"]


def test_audio_restarts_the_timeout_of_a_sentence(tmp_path, synths) -> None:
    """A reply in one piece can last longer than the timeout: only silence fails."""
    synth, fallback = make(tmp_path, "slow", startup_timeout_s=10, sentence_timeout_s=0.8)
    synths.append(synth)
    synth.start()  # 1 s of chunks, 0.5 s apart
    assert [int(p[0]) for p in synth.stream("Ciao.")] == [1, 2, 3]
    assert fallback.texts == []


def test_a_cancel_while_a_request_leaves_covers_it(tmp_path, synths) -> None:
    """cancel() comes from another thread and reads _next_id: up to date before the send."""
    synth, _ = make(tmp_path, "ok", startup_timeout_s=10)
    synths.append(synth)
    synth.start()
    sent: list[dict] = []
    original = synth._send

    def send(message, proc=None):
        sent.append(message)
        if message["op"] == "speak":
            synth.cancel()
        return original(message, proc)

    synth._send = send
    synth.synthesize("Ciao.")
    assert sent[1] == {"op": "interrupt", "upto": sent[0]["id"]}


def test_generate_take_passes_on_a_worker_error(tmp_path, synths) -> None:
    synth, fallback = make(tmp_path, "error", startup_timeout_s=10)
    synths.append(synth)
    synth.start()
    with pytest.raises(WorkerError):
        synth.generate_take("Ciao.", 5)
    assert fallback.texts == []  # a saved take is Qwen3-TTS's, or nothing


def test_whole_sentence_rvc_converts_once_at_the_end(tmp_path, monkeypatch) -> None:
    """RvcSentence with a stand-in for Applio: nothing until flush(), then the sentence
    stretched by 1/speed (+ the tail), at 24 kHz, with the pitch raised back."""
    applio = tmp_path / "Applio"
    (applio / "rvc" / "infer").mkdir(parents=True)
    (applio / "rvc" / "__init__.py").write_text("")
    (applio / "rvc" / "infer" / "__init__.py").write_text("")
    (applio / "rvc" / "infer" / "infer.py").write_text(FAKE_APPLIO)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in [m for m in sys.modules if m == "rvc" or m.startswith("rvc.")]:
        monkeypatch.delitem(sys.modules, name)
    saved = sys.stdout
    try:
        from claudio.tts.jack_worker import QWEN_RATE, TAIL_S, RvcSentence
    finally:
        sys.stdout = saved  # the worker sends its prints to stderr when imported
    rvc = RvcSentence(tmp_path / "jack.pth", applio, speed=0.9)
    rvc.vc.vc.calls.clear()  # the warm-up call
    assert rvc.feed(np.zeros(QWEN_RATE // 2, dtype=np.float32)) == []
    assert rvc.feed(np.zeros(QWEN_RATE // 2, dtype=np.float32)) == []
    (audio,) = rvc.flush()  # float audio: the worker's level guard makes it PCM
    assert len(rvc.vc.vc.calls) == 1
    _length, pitch, method = rvc.vc.vc.calls[0]
    assert pitch == 2 and method == "rmvpe"
    expected = (1 + TAIL_S) / 0.9 * 24_000
    assert audio.dtype == np.float32 and abs(len(audio) - expected) < 50
    assert rvc.flush() == []  # nothing left
    # A NaN pitch is unvoiced, never an index outside the 256-entry pitch embedding.
    assert rvc.vc.vc.pitch_seen[-1] == ([1, 1, 1, 1], [0.0, 0.0, 0.0, 0.0])


# -- on demand and idle close -----------------------------------------------------------------


def wait_alive(synth: JackSynth, timeout: float = 10) -> bool:
    deadline = time.monotonic() + timeout
    while not synth.alive() and time.monotonic() < deadline:
        time.sleep(0.05)
    return synth.alive()


def test_a_worker_never_started_loads_on_first_need_and_the_reply_stays_with_the_fallback(
    tmp_path, synths
) -> None:
    synth, fallback = make(tmp_path, "ok", startup_timeout_s=10, first_wait_s=30)
    synths.append(synth)
    synth.begin_reply()
    synth.synthesize("uno")  # never started: the fallback says it, the worker starts loading
    assert fallback.texts == ["uno"] and (synth.starting or synth.alive())
    synth.synthesize("due")  # same reply, worker maybe ready: still the fallback (no voice switch)
    assert fallback.texts == ["uno", "due"]
    assert wait_alive(synth)
    synth.begin_reply()
    assert len(synth.synthesize("tre")) == 300 and fallback.texts == ["uno", "due"]


def test_on_demand_does_not_make_the_sentence_wait(tmp_path, synths) -> None:
    synth, fallback = make(tmp_path, "slow_start", startup_timeout_s=60, first_wait_s=30)
    synths.append(synth)
    start = time.monotonic()
    synth.synthesize("uno")
    synth.synthesize("due")
    assert time.monotonic() - start < 1 and fallback.texts == ["uno", "due"]


def test_on_demand_waits_for_room_on_the_card(tmp_path, synths) -> None:
    synth, fallback = make(tmp_path, "ok", startup_timeout_s=10)
    synths.append(synth)
    synth.can_start = lambda: False
    synth.synthesize("uno")
    assert fallback.texts == ["uno"] and synth._proc is None
    assert synth._restart_at > time.monotonic()  # tried again only after the cooldown


def test_a_broken_install_on_demand_is_not_retried_every_sentence(tmp_path, synths, caplog) -> None:
    synth, fallback = make(tmp_path, "bad_ready", startup_timeout_s=10)
    synths.append(synth)
    synth.synthesize("uno")
    assert synth.wait_started(10)
    synth.synthesize("due")
    time.sleep(0.3)
    assert fallback.texts == ["uno", "due"] and synth._proc is None
    assert synth._restart_at == float("inf") and not synth.starting  # no new attempt
    assert "Worker Qwen3-TTS su richiesta non partito" in caplog.text  # and the reason is logged


def test_rearm_lets_a_given_up_worker_load_again_at_the_next_need(tmp_path, synths, caplog) -> None:
    synth, fallback = make(tmp_path, "bad_ready", startup_timeout_s=10)
    synths.append(synth)
    starts: list[bool] = []
    original = synth.start_in_background

    def counting(*args, **kwargs):
        starts.append(True)
        return original(*args, **kwargs)

    synth.start_in_background = counting  # type: ignore[method-assign]
    synth.synthesize("uno")
    assert synth.wait_started(10)
    assert synth._restart_at == float("inf") and len(starts) == 1
    caplog.set_level("INFO")
    synth.rearm()
    assert "ElevenLabs di nuovo a posto: al prossimo guasto riprovo a caricare" in caplog.text
    synth.begin_reply()
    synth.synthesize("due")
    assert len(starts) == 2  # a new load started
    assert fallback.texts == ["uno", "due"]  # and the sentence went to the fallback


def test_rearm_does_nothing_to_a_live_or_loading_worker_or_one_waiting_its_pause(
    tmp_path, synths
) -> None:
    live, _ = make(tmp_path, "ok", startup_timeout_s=10)
    synths.append(live)
    live.start()
    live._restart_at = float("inf")
    live.rearm()
    assert live._restart_at == float("inf") and live._wanted

    loading, _ = make(tmp_path, "slow_start", startup_timeout_s=60)
    synths.append(loading)
    started_in_background(loading)
    loading._restart_at = float("inf")
    loading.rearm()
    assert loading._restart_at == float("inf")  # _wanted depends on the start thread's timing

    paused, _ = make(tmp_path, "ok", startup_timeout_s=10)
    synths.append(paused)
    until = time.monotonic() + 30
    paused._restart_at = until
    paused._wanted = True
    paused.rearm()
    assert paused._restart_at == until and paused._wanted


def test_close_if_idle_waits_idle_s_from_the_last_audio(tmp_path, synths) -> None:
    synth, _ = make(tmp_path, "ok", startup_timeout_s=10)
    synths.append(synth)
    synth.start()
    synth._active_at -= 61  # idle since ready: only the audio below makes it "just spoke"
    synth.synthesize("Ciao.")
    assert not synth.close_if_idle(60)  # it just spoke
    synth._active_at -= 61
    assert synth.close_if_idle(60)
    assert not synth.alive()


def test_close_if_idle_counts_from_ready_when_jack_never_spoke(tmp_path, synths) -> None:
    synth, _ = make(tmp_path, "ok", startup_timeout_s=10)
    synths.append(synth)
    synth._active_at -= 10**6  # only the update at ready makes it recent
    synth.start()
    assert not synth.close_if_idle(60)  # ready just now: the count starts here


def test_close_if_idle_never_closes_a_loading_worker_and_zero_means_never(tmp_path, synths) -> None:
    synth, _ = make(tmp_path, "slow_start", startup_timeout_s=60)
    synths.append(synth)
    started_in_background(synth)
    assert not synth.close_if_idle(0.001)
    ok, _ = make(tmp_path, "ok", startup_timeout_s=10)
    synths.append(ok)
    ok.start()
    ok._active_at -= 10**6
    assert not ok.close_if_idle(0)


def test_after_an_idle_close_the_next_need_loads_on_demand_and_is_not_killed(
    tmp_path, synths
) -> None:
    synth, fallback = make(tmp_path, "ok", startup_timeout_s=10)
    synths.append(synth)
    synth.start()
    synth._active_at -= 61
    assert synth.close_if_idle(60)
    synth.begin_reply()
    synth.synthesize("uno")  # right after the close: on demand again, reply in the fallback
    synth.synthesize("due")
    assert fallback.texts == ["uno", "due"]
    assert wait_alive(synth)
    time.sleep(3.5)  # longer than close()'s wait: the old close must not kill the new worker
    assert synth.alive()


# -- reviewer's extra tests (G12 final review) -------------------------------------------------


def test_close_if_idle_without_a_live_worker_does_nothing(tmp_path, synths, caplog) -> None:
    synth, _ = make(tmp_path, "ok", startup_timeout_s=10)
    synths.append(synth)
    synth._active_at -= 10**6
    with caplog.at_level("INFO"):
        assert not synth.close_if_idle(60)  # never started: the normal case with ElevenLabs
    assert "Worker Qwen3-TTS chiuso" not in caplog.text


def test_after_an_idle_close_a_reply_begun_in_the_fallback_ends_in_it(tmp_path, synths) -> None:
    synth, fallback = make(tmp_path, "ok", startup_timeout_s=10)
    synths.append(synth)
    synth.start()
    synth._active_at -= 61
    assert synth.close_if_idle(60)
    synth.begin_reply()
    synth.synthesize("uno")
    assert wait_alive(synth)
    synth.synthesize("due")  # Qwen3-TTS ready halfway: the reply keeps the fallback's voice
    assert fallback.texts == ["uno", "due"]


def test_on_demand_on_a_full_card_asks_the_card_once_per_cooldown(tmp_path, synths) -> None:
    synth, fallback = make(tmp_path, "ok", startup_timeout_s=10)
    synths.append(synth)
    asked: list[int] = []
    synth.can_start = lambda: asked.append(1) or False
    synth.synthesize("uno")
    synth.synthesize("due")
    assert asked == [1] and fallback.texts == ["uno", "due"]


def test_a_started_worker_that_dies_is_restarted_not_loaded_on_demand(tmp_path, synths) -> None:
    synth, fallback = make(tmp_path, "die", startup_timeout_s=10, sentence_timeout_s=2)
    synths.append(synth)
    synth.start()
    synth.synthesize("uno")  # engine "jack" as before G12: the restart path, not on demand
    assert fallback.texts == ["uno"] and not synth._loading_reply


def test_close_if_idle_takes_the_worker_at_once_and_stops_it_elsewhere(
    tmp_path, synths, monkeypatch
) -> None:
    import claudio.tts.jack as jack_module

    synth, _ = make(tmp_path, "ok", startup_timeout_s=10)
    synths.append(synth)
    synth.start()
    old = synth._proc
    later: list[tuple] = []

    class Deferred:  # the stop's thread, run by hand below
        def __init__(self, target, args=(), **kwargs) -> None:
            later.append((target, args))

        def start(self) -> None:
            pass

    synth._active_at -= 61
    monkeypatch.setattr(jack_module.threading, "Thread", Deferred)
    assert synth.close_if_idle(60)
    monkeypatch.undo()
    assert synth._proc is None  # taken now: a worker started next is never the one stopped
    ((target, args),) = later  # and stopped on another thread, not on the voice's
    target(*args)
    assert old is not None and old.poll() is not None

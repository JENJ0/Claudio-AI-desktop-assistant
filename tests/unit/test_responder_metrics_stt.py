import json
import re

import numpy as np
import pytest

from claudio.metrics import Interaction, MetricsWriter, percentile, summarize
from claudio.router.actions import ActionContext, ActionRunner
from claudio.router.responder import LocalResponder
from claudio.stt.transcriber import is_hallucination


def make_responder(matcher, fail=False) -> LocalResponder:
    def boom(_args):
        raise OSError("no chrome")

    ctx = ActionContext(
        run=boom if fail else (lambda a: None), open_path=lambda p: None, press_key=lambda k: None
    )
    return LocalResponder(matcher, ActionRunner(ctx))


async def collect(stream) -> list[str]:
    return [c async for c in stream]


async def test_responder_known_unknown_and_error(matcher) -> None:
    r = make_responder(matcher)
    assert await collect(r.respond("Apri Chrome.")) == ["Apro Chrome."]
    assert r.last_route["command"] == "open_chrome"
    assert await collect(r.respond("prenota un volo")) == ["Questo non lo so ancora fare."]
    assert r.last_route == {"route": "unknown"}
    r = make_responder(matcher, fail=True)
    assert await collect(r.respond("apri chrome")) == ["Non ci sono riuscito."]
    assert r.last_route["error"] is True


async def test_the_unknown_and_error_replies_come_from_the_settings(matcher) -> None:
    ctx = ActionContext(run=lambda a: None, open_path=lambda p: None, press_key=lambda k: None)
    r = LocalResponder(matcher, ActionRunner(ctx), unknown_reply="Non so.")
    assert await collect(r.respond("prenota un volo")) == ["Non so."]


def test_interaction_metrics(tmp_path) -> None:
    times = iter([0.0, 0.5, 2.0, 2.4, 2.7, 2.72, 2.85])
    inter = Interaction(clock=lambda: next(times))
    for stage in (
        "wake",
        "speech_start",
        "speech_end",
        "endpoint",
        "stt_done",
        "first_text",
        "first_audio",
    ):
        inter.mark(stage)
    inter.mark("wake")  # ignored: first occurrence wins
    s = inter.summary()
    assert s["m1_ms"] == 850.0 and s["m2_ms"] == 2850.0
    assert s["vad_wait_ms"] == 400.0 and s["stt_ms"] == 300.0
    row = MetricsWriter(tmp_path / "m.jsonl").write(inter)
    assert json.loads((tmp_path / "m.jsonl").read_text(encoding="utf-8"))["m1_ms"] == row["m1_ms"]


def test_percentile_and_summary() -> None:
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([10, 20], 90) == pytest.approx(19)
    rows = [{"m1_ms": v} for v in (100, 200, 300, None)]
    assert summarize(rows, ("m1_ms",))["m1_ms"] == {"n": 3, "median": 200, "p90": 280}
    with pytest.raises(ValueError):
        percentile([], 50)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Sottotitoli creati dalla comunità Amara.org", True),
        ("Grazie per la visione!", True),
        ("...", True),
        ("Apri Chrome.", False),
        ("Grazie", False),
    ],
)
def test_hallucination_filter(text: str, expected: bool) -> None:
    assert is_hallucination(text) is expected


def test_prompt_echo_is_hallucination() -> None:
    prompt = "Claudio, apri Chrome, apri la cartella Download, Documenti, Esplora file."
    assert is_hallucination("apri Chrome, apri la cartella Download, Documenti", prompt)
    assert not is_hallucination("apri Chrome", prompt)


@pytest.mark.parametrize(
    ("text", "expected"),
    [("Buon appetito!", True), ("Ciao a tutti.", True), ("Ciao a tutti, apri Chrome", False)],
)
def test_short_hallucinations_only_as_whole_text(text: str, expected: bool) -> None:
    assert is_hallucination(text) is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [  # the webcam's unclear requests (29/10)
        ("Grazie a tutti. Grazie a tutti. Grazie a tutti.", True),
        ("Grazie a tutti, grazie a tutti, grazie a tutti.", True),
        ("grazie a tutti grazie a tutti", True),
        ("Grazie. Grazie a tutti.", True),
        ("Grazie a tutti per aver guardato il video.", True),
        ("Grazie, grazie.", False),  # the user thanking
        ("Grazie mille.", False),
        ("Basta, basta!", False),
        ("Grazie a tutti, apri Chrome.", False),
        ("Bye bye.", True),  # itself a repetition
        ("Bye bye, bye bye.", True),
        ("Grazie per aver guardato il video.", True),
        ("Scrivi nel blocco note: grazie per aver guardato il video", False),  # dictation
    ],
)
def test_invented_endings_also_repeated_or_after_a_thanks(text: str, expected: bool) -> None:
    assert is_hallucination(text) is expected


def test_every_end_of_the_shipped_prompt_is_heard_again_without_it() -> None:
    """On unclear audio Whisper repeats the end of its prompt ("Basta, grazie." for "Claudio,
    chiudi il Blocco note", 29/10), and the prompt ends in a command ("poi alza il volume"):
    every end of 2+ words is caught as an echo, so it is transcribed again, never run."""
    from claudio.config import DEFAULT_CONFIG, load_settings
    from claudio.stt.transcriber import ECHO_END_WORDS, is_prompt_echo

    prompt = load_settings(DEFAULT_CONFIG).stt.initial_prompt
    assert prompt
    words = re.split(r"(?<=[.?!])\s+", prompt.strip())[-1].split()
    assert len(words) > ECHO_END_WORDS
    for start in range(len(words) - ECHO_END_WORDS + 1):
        end = " ".join(words[start:])
        assert is_prompt_echo(end, prompt) and is_hallucination(end, prompt), end


def test_a_piece_of_the_prompt_is_transcribed_again_without_it() -> None:
    """ "Poi alza il volume." on unclear audio is the prompt repeated; without the prompt
    Whisper writes what was said. The same request really said stays."""
    import numpy as np

    from claudio.config import SttSettings

    class EchoingWhisper(FakeWhisper):
        def __init__(self, without: str) -> None:
            super().__init__()
            self.without, self.prompts = without, []

        def transcribe(self, audio, **kwargs):
            self.prompts.append(kwargs["initial_prompt"])
            self.text = " Poi alza il volume." if kwargs["initial_prompt"] else self.without
            return super().transcribe(audio, **kwargs)

    stt = make_stt()
    stt.settings = SttSettings(initial_prompt="Ehi Claudio. Apri Chrome, poi alza il volume.")
    speech = (np.sin(np.arange(16000) / 5) * 0.1).astype(np.float32)
    stt._model = EchoingWhisper(" Chiudi il blocco note.")
    assert stt.transcribe(speech) == "Chiudi il blocco note."
    assert stt._model.prompts == ["Ehi Claudio. Apri Chrome, poi alza il volume.", None]
    stt._model = EchoingWhisper(" Poi alza il volume.")  # really said
    assert stt.transcribe(speech) == "Poi alza il volume."
    stt._model = EchoingWhisper(" Grazie a tutti.")
    assert stt.transcribe(speech) == ""  # the second pass is filtered too


def test_last_prompt_is_the_request_prompt_not_the_quick_one() -> None:
    import numpy as np

    from claudio.config import SttSettings

    stt = make_stt()
    stt.vocabulary = lambda: "Cartelle: Tesi."
    stt.settings = SttSettings(initial_prompt="Apri Chrome.")
    speech = (np.sin(np.arange(16000) / 5) * 0.1).astype(np.float32)
    stt._model.text = " Chiudi il blocco note."  # not a piece of the prompt: one pass
    stt.transcribe(speech)
    assert stt.last_prompt == "Cartelle: Tesi. Apri Chrome."
    stt.transcribe(speech, quick=True)  # the wake word's second look must not replace it
    assert stt.last_prompt == "Cartelle: Tesi. Apri Chrome."
    stt.transcribe(np.zeros(16000, dtype=np.float32))  # silence: no pass at all
    assert stt.last_prompt == ""
    stt._model.text = " Apri Chrome."  # Whisper echoed the prompt: the real pass had none
    stt.transcribe(speech)
    assert stt.last_prompt == ""


def test_an_ordinary_request_takes_one_pass() -> None:
    import numpy as np

    from claudio.config import SttSettings

    stt = make_stt()
    stt.settings = SttSettings(initial_prompt="Apri Chrome, poi alza il volume.")
    speech = (np.sin(np.arange(16000) / 5) * 0.1).astype(np.float32)
    stt._model.text = " Claudio, alza il volume."
    assert stt.transcribe(speech) == "Claudio, alza il volume." and stt._model.calls == 1


class FakeWhisper:
    def __init__(self, text: str = " Apri Chrome.") -> None:
        self.calls, self.text = 0, text
        # hear_name() windows and encodes the audio first: only the shapes matter here
        self.feature_extractor = lambda audio: np.zeros((80, 100), np.float32)
        self.feature_extractor.nb_max_frames = 3000

    def encode(self, features):
        return features

    def transcribe(self, audio, **kwargs):
        from faster_whisper.transcribe import get_compression_ratio

        self.calls += 1
        self.kwargs = kwargs
        fields = {"text": self.text, "no_speech_prob": 0.01, "avg_logprob": -0.2}
        seg = type("Seg", (), {**fields, "compression_ratio": get_compression_ratio(self.text)})()
        return iter([seg]), None


def make_stt():
    from claudio.config import SttSettings
    from claudio.stt.transcriber import WhisperTranscriber

    stt = WhisperTranscriber.__new__(WhisperTranscriber)
    stt.settings = SttSettings()
    stt._encoded, stt._reused, stt.last_prompt = None, 0, ""
    stt._model = FakeWhisper()
    return stt


@pytest.mark.parametrize(
    ("seconds", "tokens"), [(1, 80), (8, 80), (15, None), (30, None), (60, None)]
)
def test_a_long_request_has_room_for_all_its_words(seconds: int, tokens: int | None) -> None:
    """23/12: 30 s of speech came out as the words of the first 15, and nothing said so."""
    import numpy as np

    stt = make_stt()
    stt.transcribe((np.sin(np.arange(16000 * seconds) / 5) * 0.1).astype(np.float32))
    assert stt._model.kwargs["max_new_tokens"] == tokens


@pytest.mark.parametrize(("seconds", "longest"), [(2, 90), (20, 448)])
def test_the_other_transcriptions_have_as_much_room(seconds: int, longest: int) -> None:
    """Claude reads them when Whisper is unsure: without their end they are another request."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    import numpy as np

    stt = make_stt()
    stt.vocabulary = None
    stt._model = MagicMock(max_length=448)
    stt._model.get_prompt.return_value = [0] * 10
    stt._model.model.generate.return_value = [SimpleNamespace(sequences_ids=[])]
    with (
        patch("faster_whisper.tokenizer.Tokenizer"),
        patch("faster_whisper.transcribe.pad_or_trim"),
    ):
        stt.candidates(np.full(16000 * seconds, 0.1, dtype=np.float32))
    assert stt._model.model.generate.call_args.kwargs["max_length"] == longest


def test_silence_never_reaches_whisper() -> None:
    import numpy as np

    stt = make_stt()
    assert stt.transcribe(np.zeros(16000, dtype=np.float32)) == ""
    assert stt.transcribe(np.zeros(0, dtype=np.float32)) == ""
    assert stt._model.calls == 0
    speech = (np.sin(np.arange(16000) / 5) * 0.1).astype(np.float32)
    assert stt.transcribe(speech) == "Apri Chrome."
    assert stt._model.calls == 1


def test_repetition_loops_are_dropped() -> None:
    import numpy as np

    stt = make_stt()
    speech = (np.sin(np.arange(16000) / 5) * 0.1).astype(np.float32)
    stt._model.text = " " + ", ".join(["Ciao"] * 40)
    assert stt.transcribe(speech) == ""
    assert stt._model.kwargs["max_new_tokens"] <= 100  # a loop stops early anyway
    stt._model.text = " No, no, no, apri Chrome."  # a few repeats are fine
    assert stt.transcribe(speech) == "No, no, no, apri Chrome."


def _heard_with_voice(text: str, voice_ms: int | None, limit: float = 10.0) -> str:
    """What transcribe() gives for `text` when the audio holds `voice_ms` of voice."""
    import numpy as np

    stt = make_stt()
    stt.settings = stt.settings.model_copy(update={"max_words_per_s": limit})
    stt._model.text = text
    if voice_ms is not None:
        stt.voice_meter = lambda audio: voice_ms
    return stt.transcribe((np.sin(np.arange(16000) / 5) * 0.1).astype(np.float32))


def test_words_faster_than_anyone_speaks_are_invented() -> None:
    """21/12: a noise of 0.1-0.4 s became "Ehi Claudio, che ore sono?", the prompt's first words,
    and a local command is never judged by the noise filter."""
    invented = "Ehi Claudio, che ore sono?"
    assert _heard_with_voice(invented, 320) == ""  # 15.6 words a second
    assert _heard_with_voice(invented, 0) == ""  # no voice at all
    assert _heard_with_voice(invented, 704) == invented  # 7.1, as the fastest real phrase


@pytest.mark.parametrize("text", ["Apri Chrome.", "Certo che sì.", "Va bene ma no."])
def test_short_texts_are_never_too_fast(text: str) -> None:
    """Said fast, a real answer of 3 or 4 words can hold 96-384 ms of measured voice: the 145
    safety takes lost a "certo che sì" at 3 words or more (21/12)."""
    assert _heard_with_voice(text, 96) == text


def test_the_speed_rule_can_be_off() -> None:
    assert _heard_with_voice("Ehi Claudio, che ore sono?", 32, limit=0) != ""
    assert _heard_with_voice("Ehi Claudio, che ore sono?", None) != ""  # nothing measures it


def test_whisper_starts_offline_when_downloaded(monkeypatch, tmp_path) -> None:
    import faster_whisper

    from claudio.config import SttSettings
    from claudio.stt.transcriber import WhisperTranscriber

    calls: list[dict] = []

    class Model:
        def __init__(self, name, **kwargs) -> None:
            calls.append({"name": name, **kwargs})
            if kwargs.get("local_files_only") and name == "small":
                raise FileNotFoundError("not downloaded")

        def transcribe(self, audio, **kwargs):
            return iter([]), None

    monkeypatch.setattr(faster_whisper, "WhisperModel", Model)
    stt = WhisperTranscriber(SttSettings(device="cpu", fallback_model="base"), tmp_path)
    assert stt.model_name == "base"
    assert [c.get("local_files_only") for c in calls] == [True]  # no request to the Hub
    calls.clear()
    WhisperTranscriber(SttSettings(device="cpu", fallback_model="small"), tmp_path)
    assert [c.get("local_files_only") for c in calls] == [True, None]  # not cached: download


def test_quick_mode_is_a_short_look_with_the_shipped_prompt() -> None:
    """The wake word's second chance: the shipped prompt (30/10: a lone "Claudio" came out
    "Grazie." without it) and few tokens."""
    import numpy as np

    from claudio.config import SttSettings

    stt = make_stt()
    stt.settings = SttSettings(initial_prompt="Hey Claudio.")
    speech = (np.sin(np.arange(16000) / 5) * 0.1).astype(np.float32)
    assert stt.transcribe(speech, quick=True) == "Apri Chrome."
    kwargs = stt._model.kwargs
    assert kwargs["initial_prompt"] == "Hey Claudio." and kwargs["max_new_tokens"] == 24


def test_whisper_always_gets_italian() -> None:
    import numpy as np

    stt = make_stt()
    speech = (np.sin(np.arange(16000) / 5) * 0.1).astype(np.float32)
    assert stt.transcribe(speech) == "Apri Chrome."
    assert stt._model.kwargs["language"] == "it" and stt._reused == 0


def test_english_hallucinations_are_dropped() -> None:
    assert is_hallucination("Thanks for watching!") and is_hallucination("you")


def test_the_names_on_the_pc_come_before_the_sentences() -> None:
    """26/10: "Tesi" heard as "desi": the folder names go in the prompt, never in the quick
    look of the wake word (noise must not become a folder name), which has the sentences."""
    import numpy as np

    from claudio.config import SttSettings

    stt = make_stt()
    stt.settings = SttSettings(initial_prompt="Ehi Claudio, che ore sono?")
    stt.vocabulary = lambda: "Cartelle: Tesi, PSS."
    speech = (np.sin(np.arange(16000) / 5) * 0.1).astype(np.float32)
    stt._model.text = " Apri la cartella Tesi."
    assert stt.transcribe(speech) == "Apri la cartella Tesi."
    prompt = stt._model.kwargs["initial_prompt"]
    assert prompt == "Cartelle: Tesi, PSS. Ehi Claudio, che ore sono?"
    stt.transcribe(speech, quick=True)
    assert stt._model.kwargs["initial_prompt"] == "Ehi Claudio, che ore sono?"
    stt.vocabulary = None
    assert stt.prompt() == "Ehi Claudio, che ore sono?"


@pytest.mark.parametrize(
    ("answers", "waits", "expected"),
    [
        ("Claudio, conferma.", True, "Claudio, conferma."),
        ("Claudio, conferma.", False, "Claudio, chiuditi."),
        ("", True, "Claudio, chiuditi."),  # no sentences of their own: one text for all
    ],
)
def test_an_answer_is_heard_with_its_own_sentences(
    answers: str, waits: bool, expected: str
) -> None:
    """Each pass that may hear a yes: the request's, the closed list's, the phrase said over the
    question (quick)."""
    import numpy as np

    from claudio.config import SttSettings

    stt = make_stt()
    stt.settings = SttSettings(initial_prompt="Claudio, chiuditi.", answer_prompt=answers)
    stt.awaits_answer = lambda: waits
    speech = (np.sin(np.arange(16000) / 5) * 0.1).astype(np.float32)
    stt.transcribe(speech)
    assert stt._model.kwargs["initial_prompt"] == stt.last_prompt == expected
    stt.transcribe(speech, quick=True)
    assert stt._model.kwargs["initial_prompt"] == expected
    assert stt.prompt() == expected


def test_from_log_groups_latency_by_path(tmp_path, capsys) -> None:
    import sys

    from claudio.config import PROJECT_ROOT

    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    import benchmark_latency

    def row(route: str, audible: float | None, m1: float) -> dict:
        return {"outcome": "ok", "route": route, "audible_ms": audible, "m1_ms": m1}

    rows = [
        row("local", 300.0, 250.0),
        row("confirmed", 500.0, 450.0),
        row("claude", 1200.0, 1100.0),
        row("claude", None, 900.0),  # written before audible_ms existed
    ]
    log = tmp_path / "metrics.jsonl"
    log.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    benchmark_latency.from_log(log)
    out = capsys.readouterr().out
    audible = {line.split()[0]: line for line in out.splitlines() if " audible_ms " in line}
    assert "300.0" in audible["locale"]
    assert "500.0" in audible["conferma"]
    assert "n=1" in audible["Claude"] and "1200.0" in audible["Claude"]  # the old row is skipped
    assert any(
        line.split()[:2] == ["Claude", "m1_ms"] and "n=2" in line for line in out.splitlines()
    )


class EncodingWhisper(FakeWhisper):
    """Says each of `texts` in turn, and asks the encoder for the audio's window as faster-whisper
    does; the encoder calls that really reach it are counted."""

    def __init__(self, texts: list[str]) -> None:
        super().__init__()
        self.texts, self.encoded = list(texts), []

    def encode(self, features):
        self.encoded.append(object())
        return self.encoded[-1]

    def transcribe(self, audio, **kwargs):
        from faster_whisper.audio import pad_or_trim

        self.text = self.texts.pop(0)
        self.encode(pad_or_trim(self.feature_extractor(audio)[:, :99]))  # the hook, when set
        return super().transcribe(audio, **kwargs)


def test_hear_name_asked_again_without_the_prompt_encodes_once() -> None:
    """The first look is a piece of the prompt: the second, without it, must reuse the encoder
    pass, and the scorer must work on that same pass."""
    from claudio.config import SttSettings

    prompt = "Claudio, apri la calcolatrice e il blocco note"
    stt = make_stt()
    stt.settings = SttSettings(initial_prompt=prompt)
    model = stt._model = EncodingWhisper([prompt, "Claudio."])
    scored = []
    stt._fit = lambda encoded, words: scored.append(encoded) or []
    speech = (np.sin(np.arange(16000) / 5) * 0.1).astype(np.float32)

    heard = stt.hear_name(speech)
    heard.fit(["Claudio."])

    assert heard.text == "Claudio."
    assert model.kwargs["initial_prompt"] is None  # the second pass had no prompt
    assert len(model.encoded) == 1  # one encoder pass for the whole call
    assert scored == model.encoded  # and the scorer works on that one


@pytest.mark.parametrize("text", ["Claudio, vai in pausa", "vai in pausa", "svegliati"])
async def test_pause_phrases_are_ordinary_requests(matcher, text: str) -> None:
    """The pause is gone (19/12): no local command matches, the phrase goes to the fallback."""
    r = make_responder(matcher)
    assert await collect(r.respond(text)) == ["Questo non lo so ancora fare."]
    assert r.last_route == {"route": "unknown"}
    assert not hasattr(r.actions.system, "paused")
    assert await collect(r.respond("apri chrome")) == ["Apro Chrome."]  # still on

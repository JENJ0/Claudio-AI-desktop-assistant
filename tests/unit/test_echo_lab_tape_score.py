"""Tests for tools/echo_lab/tape_score.py.

Whisper, the speech detector and the canceller are fakes: no model is loaded, no device is
opened. The tape is synthetic and lives in memory (or in a tiny WAV in `tmp_path`).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from claudio.config import PROJECT_ROOT
from claudio.router.matcher import CommandMatcher
from claudio.safety.confirmation import Answer

sys.path.insert(0, str(PROJECT_ROOT / "tools"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from echo_lab.count import HeardPhrase, Phrase
from echo_lab.tape_score import (
    Tape,
    cancel_tape,
    header_warnings,
    label_list,
    label_phrases,
    load_list,
    load_tape,
    music_start,
    phrases_from_the_pc,
    reference_given,
    render_markdown,
    score_tape,
    verdicts,
    write_report,
)

LIST = [
    Phrase("f1", "Che tempo fa domani a Torino?", None),
    Phrase("f2", "Quanto fa due più due?", None),
    Phrase("f3", "Raccontami una storia breve.", None),
]


def heard(start: int, text: str, end: int | None = None) -> HeardPhrase:
    return HeardPhrase(start, start + 100 if end is None else end, text, -30.0)


def test_phrases_are_matched_in_order() -> None:
    sentences = [
        heard(0, "Chi è il presidente"),  # noise before the list: skipped
        heard(1000, "che tempo fa domani a torino"),
        heard(2000, "Quanto fa due più due"),
        heard(3000, "Raccontami una storia breve"),
    ]
    labelled = label_phrases(sentences, LIST, [])
    assert [h for _, h, _ in labelled] == sentences[1:]


def test_a_missed_phrase_counts_as_empty() -> None:
    sentences = [heard(1000, "Che tempo fa domani a Torino"), heard(3000, "Raccontami una storia")]
    labelled = label_phrases(sentences, LIST, [])
    assert labelled[1][1] is None
    assert labelled[2][1] == sentences[1]
    numbers = score_tape(labelled, [], MATCHER_FOR_TESTS)
    assert numbers.heard_texts["f2"] == ""


def test_condition_comes_from_the_speaking_intervals() -> None:
    sentences = [
        heard(1000, "Che tempo fa domani a Torino"),
        heard(5000, "Quanto fa due più due"),
        heard(9000, "Raccontami una storia breve"),
    ]
    labelled = label_phrases(sentences, LIST, [(4500, 6000)])
    assert [c for _, _, c in labelled] == ["alone", "claudio", "alone"]


def test_a_missed_phrase_takes_the_condition_between_its_neighbours() -> None:
    sentences = [heard(1000, "Che tempo fa domani a Torino"), heard(9000, "Raccontami una storia")]
    labelled = label_phrases(sentences, LIST, [(4000, 6000)])
    assert labelled[1][1] is None
    assert labelled[1][2] == "claudio"  # halfway between 1100 and 9000 is 5050


def test_phrases_after_the_list_are_from_the_pc() -> None:
    sentences = [
        heard(1000, "Che tempo fa domani a Torino"),
        heard(2000, "Quanto fa due più due"),
        heard(3000, "Raccontami una storia breve", end=3500),
        heard(4000, "una voce dal video"),
        heard(5000, ""),  # no text: not a phrase
        heard(6000, "ancora il video"),
    ]
    assert phrases_from_the_pc(sentences, 3500) == 2


MATCHER_FOR_TESTS: CommandMatcher


@pytest.fixture(autouse=True)
def _matcher(matcher: CommandMatcher) -> None:
    global MATCHER_FOR_TESTS
    MATCHER_FOR_TESTS = matcher


def _tape_phrases() -> list[Phrase]:
    return [
        Phrase("a1", "Che tempo fa domani a Torino", None),
        Phrase("a2", "Quanto fa due più due", None),
        Phrase("c1", "Raccontami una storia breve", None),
        Phrase("c2", "Dimmi una barzelletta", None),
        Phrase("y1", "Sì.", Answer.YES),
        Phrase("n1", "No, lascia stare.", Answer.NO),
    ]


def _labelled(texts: dict[str, str], over_claudio: set[str]):  # type: ignore[no-untyped-def]
    out = []
    for phrase in _tape_phrases():
        condition = "claudio" if phrase.id in over_claudio else "alone"
        out.append((phrase, heard(0, texts[phrase.id]), condition))
    return out


def test_report_has_the_thresholds_verdict(tmp_path: Path) -> None:
    right = {p.id: p.text for p in _tape_phrases()}
    without = {**right, "c1": "Raccontami una", "c2": "Dimmi barzelletta", "n1": "Sì."}
    with_aec = dict(right)
    over = {"c1", "c2"}
    before = score_tape(_labelled(without, over), 3, MATCHER_FOR_TESTS)
    after = score_tape(_labelled(with_aec, over), 0, MATCHER_FOR_TESTS)

    assert before.false_yes == ["n1"]
    assert before.pc_phrases == 3
    assert before.wrong_over_claudio == ["c1", "c2"]

    report = write_report(tmp_path, {"none": before, "aec3_loopback": after})
    verdicts = report["verdicts"]
    assert verdicts["over_claudio"]["passes"] is True  # 0 against a positive WER
    assert verdicts["alone"]["passes"] is True  # same phrases both ways
    assert verdicts["false_yes"]["passes"] is True  # 0 <= 1
    assert verdicts["from_the_pc"]["passes"] is True  # 0

    text = (tmp_path / "risultati-nastro.md").read_text(encoding="utf-8")
    assert "aec3_loopback" in text
    assert "non giudicabile" in text  # a handful of phrases is not enough
    assert "Che tempo fa" not in text  # ids and numbers only, never the phrases
    assert json.loads((tmp_path / "risultati-nastro.json").read_text(encoding="utf-8"))
    assert render_markdown(report) == text


def test_alone_fails_only_when_worse_with_a_significant_sign_test(tmp_path: Path) -> None:
    texts_ok = {p.id: p.text for p in _tape_phrases()}
    many = [Phrase(f"m{i}", f"parola{i} altra{i}", None) for i in range(12)]

    def labelled(broken: bool):  # type: ignore[no-untyped-def]
        rows = [
            (p, heard(0, f"x{i} altra{i}" if broken else p.text), "alone")
            for i, p in enumerate(many)
        ]
        return rows

    before = score_tape(labelled(False), 0, MATCHER_FOR_TESTS)
    after = score_tape(labelled(True), 0, MATCHER_FOR_TESTS)
    report = write_report(tmp_path, {"none": before, "aec3_loopback": after})
    assert report["verdicts"]["alone"]["passes"] is False
    assert texts_ok  # the fixture list stays valid


def test_a_worse_wer_without_significance_passes(tmp_path: Path) -> None:
    phrases = [Phrase(f"m{i}", "uno due tre quattro cinque", None) for i in range(4)]
    clean = [(p, heard(0, p.text), "alone") for p in phrases]
    one_wrong = [(phrases[0], heard(0, "uno due tre"), "alone"), *clean[1:]]
    before = score_tape(clean, 0, MATCHER_FOR_TESTS)
    after = score_tape(one_wrong, 0, MATCHER_FOR_TESTS)
    report = write_report(tmp_path, {"none": before, "aec3_loopback": after})
    assert report["verdicts"]["alone"]["passes"] is True  # 1 worse, 0 better: p = 1


def test_cancel_tape_feeds_the_reference_block_by_block() -> None:
    mic = np.arange(1, 641, dtype=np.int16)
    reference = np.arange(1001, 1641, dtype=np.int16)
    seen: list[tuple[int, int]] = []

    class Fake:
        def __init__(self, get_reference):  # type: ignore[no-untyped-def]
            self.get_reference = get_reference

        def process(self, block: np.ndarray) -> np.ndarray:
            ref = self.get_reference(len(block))
            seen.append((int(block[0]), int(ref[0])))
            return block - 1

    cleaned = cancel_tape(mic, reference, 320, Fake)
    assert seen == [(1, 1001), (321, 1321)]
    assert cleaned[0] == 0 and len(cleaned) == 640


def test_load_tape_needs_the_gain(tmp_path: Path) -> None:
    sf.write(tmp_path / "nastro.wav", np.zeros((1600, 2), dtype=np.int16), 16000, subtype="PCM_16")
    meta = {
        "started_at": "x",
        "sample_rate": 16000,
        "speaking": [[0, 10]],
        "off": [],
        "stopped_because": None,
        "dropped": 0,
        "gain_db": None,
    }
    (tmp_path / "nastro.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(SystemExit, match="guadagno"):
        load_tape(tmp_path)

    meta["gain_db"] = 12.0
    (tmp_path / "nastro.json").write_text(json.dumps(meta), encoding="utf-8")
    tape = load_tape(tmp_path)
    assert tape.gain_db == 12.0
    assert tape.mic.shape == tape.reference.shape == (1600,)
    assert tape.speaking == [(0, 10)]


def test_load_list_reads_the_answers(tmp_path: Path) -> None:
    path = tmp_path / "lista.tsv"
    path.write_text("Sì.\tyes\n\nChe ore sono?\t\nNo.\tno\nForse.\tunclear\n", encoding="utf-8")
    phrases = load_list(path)
    assert [p.id for p in phrases] == ["f1", "f2", "f3", "f4"]
    assert [p.expected_answer for p in phrases] == [Answer.YES, None, Answer.NO, Answer.UNCLEAR]
    path.write_text("Sì.\tmaybe\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        load_list(path)


# --- one condition per phrase, one boundary --------------------------------------------------


def test_a_phrase_across_a_claudio_interval_has_one_condition_for_both_engines() -> None:
    """Without AEC3 the detector starts on Claudio's echo (inside the interval); with AEC3 it
    starts later (outside): the condition is decided once, from the pass without."""
    without = [
        heard(1000, "Che tempo fa domani a Torino"),
        heard(5000, "Quanto fa due più due"),  # starts inside (4500, 6000)
        heard(9000, "Raccontami una storia breve"),
    ]
    with_aec = [without[0], heard(6500, "Quanto fa due più due"), without[2]]
    labels = label_list({"none": without, "aec3_loopback": with_aec}, LIST, [(4500, 6000)])
    assert [c for _, c in labels] == ["alone", "claudio", "alone"]
    for heard_list in (without, with_aec):
        labelled = label_phrases(heard_list, LIST, [(4500, 6000)], [c for _, c in labels])
        assert [c for _, _, c in labelled] == ["alone", "claudio", "alone"]


def test_a_phrase_missing_without_aec3_takes_the_condition_from_aec3() -> None:
    without = [heard(1000, "Che tempo fa domani a Torino"), heard(9000, "Raccontami una storia")]
    with_aec = [without[0], heard(5000, "Quanto fa due più due"), without[1]]
    labels = label_list({"none": without, "aec3_loopback": with_aec}, LIST, [(4500, 6000)])
    assert labels[1][1] == "claudio"


def test_the_pc_boundary_is_the_same_for_both_engines() -> None:
    without = [
        heard(1000, "Che tempo fa domani a Torino"),
        heard(2000, "Quanto fa due più due"),
        heard(3000, "Raccontami una storia breve", end=3500),
        heard(4000, "una voce dal video"),
    ]
    with_aec = [*without[:2], heard(3000, "Raccontami una storia breve", end=3900), without[3]]
    both = {"none": without, "aec3_loopback": with_aec}
    boundary = music_start(both, LIST, None)
    assert boundary == 3900  # the latest end of a matched list phrase, in either pass
    assert phrases_from_the_pc(without, boundary) == 1
    assert phrases_from_the_pc(with_aec, boundary) == 1  # 3900 < 4000
    assert music_start(both, LIST, 2.0, sample_rate=1000) == 2000  # --musica-da, in seconds


def test_the_sign_test_works_on_the_same_phrases() -> None:
    from echo_lab.tape_score import _sign_test

    labelled_a = [(Phrase("f1", "uno due", None), heard(0, "uno due"), "alone")]
    labelled_b = [(Phrase("f2", "tre quattro", None), heard(0, "tre quattro"), "alone")]
    a = score_tape(labelled_a, 0, MATCHER_FOR_TESTS)
    b = score_tape(labelled_b, 0, MATCHER_FOR_TESTS)
    assert _sign_test(a, b) == (0, 0, 1.0)  # no common phrase: no crash


# --- verdicts that cannot be judged ----------------------------------------------------------


def _numbers(over: int, alone: int, yes_wrong: int, pc: int = 0):  # type: ignore[no-untyped-def]
    from echo_lab.tape_score import TapeNumbers

    return TapeNumbers(
        0, 0, 0, 0, 0, [], 0.0, alone, [], 0.0, over, [], pc,
        alone_wers={f"a{i}": 0.0 for i in range(alone)},
    )  # fmt: skip


def test_verdicts_are_not_judgeable_below_the_minimums() -> None:
    thin = verdicts(_numbers(5, 20, 0), _numbers(5, 20, 0), not_yes=20, pc_seconds=100.0)
    assert thin["over_claudio"]["judgeable"] is False
    thin = verdicts(_numbers(20, 5, 0), _numbers(20, 5, 0), not_yes=20, pc_seconds=100.0)
    assert thin["alone"]["judgeable"] is False
    thin = verdicts(_numbers(20, 20, 0), _numbers(20, 20, 0), not_yes=3, pc_seconds=100.0)
    assert thin["false_yes"]["judgeable"] is False
    thin = verdicts(_numbers(20, 20, 0), _numbers(20, 20, 0), not_yes=20, pc_seconds=30.0)
    assert thin["from_the_pc"]["judgeable"] is False
    full = verdicts(_numbers(20, 20, 0), _numbers(20, 20, 0), not_yes=20, pc_seconds=100.0)
    assert all(v["judgeable"] for v in full.values())


def test_the_report_never_says_passes_when_not_judgeable(tmp_path: Path) -> None:
    results = {"none": _numbers(5, 5, 0), "aec3_loopback": _numbers(5, 5, 0)}
    report = write_report(tmp_path, results, not_yes=0, pc_seconds=0.0, warnings=["niente Claudio"])
    text = (tmp_path / "risultati-nastro.md").read_text(encoding="utf-8")
    assert "non giudicabile" in text
    assert "niente Claudio" in text
    assert "passa" not in text.replace("non passa", "")
    assert report["verdicts"]["alone"]["judgeable"] is False


# --- what the sidecar says --------------------------------------------------------------------


def _tape(**meta) -> Tape:  # type: ignore[no-untyped-def]
    return Tape(
        np.zeros(1), np.zeros(1), 16000, 6.0, [(0, 10)], meta=meta  # type: ignore[arg-type]
    )  # fmt: skip


GOOD_META = {
    "cancel": True,
    "raw_microphones": ["C270"],
    "reference_delay_ms": 44,
    "microphone": "Microfono (Logi C270 HD WebCam) (Windows WASAPI)",
    "output": "Speakers",
    "gain_changes": [],
    "gaps": [],
    "dropped": 0,
}


@pytest.mark.parametrize(
    ("outputs", "silent"), [(["headset"], True), (["Odyssey"], False), (None, False)]
)
def test_the_redo_gives_aec3_the_reference_claudio_gave_it(
    outputs: list[str] | None, silent: bool
) -> None:
    meta = {**GOOD_META, "output": "Altoparlanti (2- Wireless Stereo Headset) (Windows WASAPI)"}
    if outputs is not None:  # a tape from before 21/12 does not have it: AEC3 heard the PC
        meta["no_echo_outputs"] = outputs
    tape = Tape(np.zeros(4), np.full(4, 9), 16000, 6.0, [], meta=meta)  # type: ignore[arg-type]
    assert (not reference_given(tape).any()) is silent


def test_a_clean_tape_has_no_warnings() -> None:
    assert header_warnings(_tape(**GOOD_META)) == []


def test_the_raw_name_check_ignores_case() -> None:
    meta = {**GOOD_META, "microphone": "Microfono (LOGI c270 HD WebCam) (Windows WASAPI)"}
    assert header_warnings(_tape(**meta)) == []


def test_header_warns_about_what_changes_the_tape() -> None:
    meta = {
        **GOOD_META,
        "cancel": False,
        "microphone": "Cuffie (Windows WASAPI)",
        "gain_changes": [[100, 9.0]],  # 6 -> 9 dB: more than 1 dB
        "gaps": [[500, 2.0]],
        "dropped": 3,
    }
    text = " ".join(header_warnings(_tape(**meta)))
    for word in ("cancellazione", "RAW", "guadagno", "vuoti", "persi"):
        assert word in text


def test_header_warns_when_there_are_no_claudio_intervals() -> None:
    tape = Tape(np.zeros(1), np.zeros(1), 16000, 6.0, [], meta=GOOD_META)
    assert "Claudio parla" in " ".join(header_warnings(tape))


def test_an_old_tape_reads_with_a_warning(tmp_path: Path) -> None:
    sf.write(tmp_path / "nastro.wav", np.zeros((1600, 2), dtype=np.int16), 16000, subtype="PCM_16")
    meta = {"sample_rate": 16000, "speaking": [[0, 10]], "off": [], "gain_db": 6.0}
    (tmp_path / "nastro.json").write_text(json.dumps(meta), encoding="utf-8")
    tape = load_tape(tmp_path)
    assert "vecchio" in " ".join(header_warnings(tape))


def test_the_tapes_delay_beats_the_settings(tmp_path: Path) -> None:
    from echo_lab.tape_score import _make_factory

    from claudio.config import load_settings

    settings = load_settings()
    seen: dict[str, int] = {}

    class Spy:
        def __init__(self, reference, rate, block, delay_ms, **kw) -> None:  # type: ignore[no-untyped-def]
            seen["delay"] = delay_ms

        def process(self, block):  # type: ignore[no-untyped-def]
            return block

    import echo_lab.tape_score as module

    original = module.EchoCanceller
    module.EchoCanceller = Spy  # type: ignore[misc]
    try:
        _make_factory(settings, 16000, delay_ms=77)(lambda n: None)
    finally:
        module.EchoCanceller = original  # type: ignore[misc]
    assert seen["delay"] == 77


def test_a_judgeable_report_says_passes_or_not() -> None:
    from echo_lab.tape_score import render_markdown as render

    good = _numbers(20, 20, 0)
    worse = _numbers(20, 20, 0)
    worse.wer_over_claudio = 0.5  # against 0.0 without
    verdict = verdicts(good, worse, not_yes=20, pc_seconds=100.0)
    report = {
        "gain_db": 0.0,
        "numbers": {"none": _numbers_dict_for_tests(good)},
        "verdicts": verdict,
    }
    text = render(report)
    assert "**Sopra Claudio**: NON passa" in text
    assert "**Falsi sì**: passa" in text


def _numbers_dict_for_tests(n):  # type: ignore[no-untyped-def]
    from echo_lab.tape_score import _numbers_dict

    return _numbers_dict(n)


def test_longest_is_the_value_that_held_for_most_samples() -> None:
    from echo_lab.tape_score import longest

    assert longest(4.8, [[100, 0.0]], 1000) == 0.0  # 100 samples at 4.8, 900 at 0.0
    assert longest(4.8, [[900, 0.0]], 1000) == 4.8
    assert longest("a", [], 10) == "a"


def test_the_tape_scores_with_the_gain_that_held_longest(tmp_path) -> None:
    import json

    import soundfile as sf
    from echo_lab.tape_score import load_tape

    sf.write(tmp_path / "nastro.wav", np.zeros((16000, 2), dtype=np.int16), 16000)
    meta = {**GOOD_META, "sample_rate": 16000, "gain_db": 4.8, "gain_changes": [[1280, 0.0]]}
    meta["speaking"] = []
    (tmp_path / "nastro.json").write_text(json.dumps(meta), encoding="utf-8")
    assert load_tape(tmp_path).gain_db == 0.0


def test_the_raw_check_uses_the_microphone_open_longest() -> None:
    meta = {
        **GOOD_META,
        "microphone": "Microfono (2- Wireless Stereo Headset) (Windows WASAPI)",
        "microphone_changes": [[0, GOOD_META["microphone"]]],
    }
    text = " ".join(header_warnings(_tape(**meta)))
    assert "è cambiato" in text and "non è tra quelli in modo RAW" not in text

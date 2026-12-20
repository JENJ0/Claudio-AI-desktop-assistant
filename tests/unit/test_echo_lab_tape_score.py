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
    cancel_tape,
    label_phrases,
    load_list,
    load_tape,
    phrases_from_the_pc,
    render_markdown,
    score_tape,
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
    labelled = label_phrases(sentences, LIST, [])
    assert phrases_from_the_pc(sentences, labelled) == 2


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
    assert "passa" in text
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

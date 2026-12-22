"""Tests for tools/echo_lab/name_anywhere.py: how the names are counted, on made-up
transcriptions. No model is loaded."""

import sys

from claudio.config import PROJECT_ROOT, load_settings

sys.path.insert(0, str(PROJECT_ROOT / "tools"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from echo_lab.count import HeardPhrase, Phrase
from echo_lab.name_anywhere import NameCount, count_names, read_aloud, without_name


def heard(*texts: str) -> list[HeardPhrase]:
    return [HeardPhrase(i * 100, i * 100 + 50, text, -20.0) for i, text in enumerate(texts)]


def test_a_name_nobody_said_is_false_and_one_said_and_written_is_true() -> None:
    phrases = heard("Apri Chrome, Claudio.", "Ehi Claudio, che ore sono?", "e poi piove", "")
    count = count_names(phrases, lambda start, end: start == 0)
    assert count == NameCount(true_names=1, false_names=1, phrases=4)


def test_a_name_said_but_not_written_counts_for_nothing() -> None:
    assert count_names(heard("Apri Chrome, l'audio."), lambda start, end: True).true_names == 0


def test_on_a_tape_the_name_was_said_only_where_he_read_it() -> None:
    read = [Phrase("f1", "Claudio, che ore sono?", None), Phrase("f2", "sì", None)]
    phrases = heard("Ehi Claudio, raccontami una storia breve.", "Claudio, che ore sono?", "Sì.")
    assert count_names(phrases, read_aloud(phrases, read)) == NameCount(1, 1, 3)


def test_a_line_read_again_later_or_after_other_words_was_said_too() -> None:
    """22/12: matched in order, one missed line made all the ones after it "invented"."""
    read = [
        Phrase("f1", "Claudio, raccontami la storia del Colosseo.", None),
        Phrase("f2", "Claudio, che ore sono?", None),
        Phrase("f3", "Claudio, chiudi la finestra.", None),
    ]
    phrases = heard(
        "Claudio, che ore sono?",
        "Claudio raccontami la storia del Colosseo.",
        "La finestra è ancora lì, intatta. Claudio, chiude la finestra.",
        "Ehi Claudio.",
    )
    assert count_names(phrases, read_aloud(phrases, read)) == NameCount(3, 1, 4)


def test_the_second_prompt_is_todays_one_without_the_sentences_that_say_the_name() -> None:
    today = load_settings().stt.initial_prompt
    assert "Claudio" in today
    assert without_name(today) == "Apri Chrome e la cartella Download, poi alza il volume."

import pytest

from claudio.router.normalizer import (
    extract_number,
    heard_wake_word,
    normalize,
    only_wake_words,
    split_at_wake_word,
    strip_accents,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Apri Chrome!", "apri chrome"),
        ("Claudio, apri il Blocco note, per favore.", "apri blocco note"),
        ("Che giorno è oggi?", "che giorno e oggi"),
        ("Volume giù", "volume giu"),
        ("Togli l'audio", "togli audio"),
        (
            "Claudia, apri Chrome",
            "apri chrome",
        ),  # the models may wake on it: not part of the command
        ("Potresti aprire la calcolatrice?", "apri calcolatrice"),
        ("Ehi, mi apri i Download?", "apri download"),
        ("Hi Claudio, muto", "muto"),
        ("Hey Jarvis, che ore sono?", "che ore sono"),  # wake word said in the same breath
        ("Ehi Giarvis apri la calcolatrice", "apri calcolatrice"),
        ("Hey Clodio, alza il volume", "alza volume"),
        ("E il jarviso che ore sono.", "che ore sono"),  # a fast "hey jarvis", mangled
        ("Ejci Arvis, che ore sono.", "che ore sono"),
        ("E i Jarvis che ore sono.", "che ore sono"),
        ("Apri la calcolatrice, Jarvis", "apri calcolatrice"),
        ("Svegliati, Claudio.", "svegliati"),  # a command before the name is kept
        ("Apri Chrome, Claudio", "apri chrome"),
        ("Scusa Claudio, apri la calcolatrice", "apri calcolatrice"),
        ("   ", ""),
    ],
)
def test_normalize(text: str, expected: str) -> None:
    assert normalize(text) == expected


def test_normalize_keep_fillers() -> None:
    assert normalize("Grazie per la visione!", drop_fillers=False) == "grazie per la visione"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hey Jarvis.", True),
        ("Claudio!", True),
        ("Ehi Giarvis", True),
        ("Hey Jarvis, apri Chrome", False),
        ("E il Jarvis.", True),
        ("Okay Claudio", True),
        ("Ejci Arvis.", True),
        ("Svegliati, Claudio.", False),
        ("Audio", False),
        ("Claudia", True),
        ("", False),
    ],
)
def test_only_wake_words(text: str, expected: bool) -> None:
    assert only_wake_words(text) is expected


def test_strip_accents() -> None:
    assert strip_accents("perché più là è") == "perche piu la e"


@pytest.mark.parametrize(
    ("text", "rest", "number"),
    [
        ("alza volume di 10", "alza volume", 10),
        ("alza volume tre volte", "alza volume", 3),
        ("abbassa volume", "abbassa volume", None),
    ],
)
def test_extract_number(text: str, rest: str, number: int | None) -> None:
    assert extract_number(text) == (rest, number)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hey Claudio", True),
        ("Claudio, che ore sono?", True),
        ("ok clodio", True),
        ("e il giarvis", True),
        ("Ehi.", False),
        ("Hey", False),
        ("Claudia, mi apri la porta?", True),  # the wake word models may wake on it, so may Whisper
        ("alza l'audio", False),
        ("il gatto dorme sul divano", False),
        ("", False),
    ],
)
def test_heard_wake_word_is_the_name_itself(text: str, expected: bool) -> None:
    assert heard_wake_word(text) is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Ciao anche a te. Ehi Claudio.", ("Ciao anche a te.", "Ehi Claudio.")),
        ("Claudio, che ore sono?", ("", "Claudio, che ore sono?")),
        (
            "Sono io, Claudio Rossi, il vicino di casa. Ciao.",
            ("Sono io,", "Claudio Rossi, il vicino di casa. Ciao."),
        ),
        ("Ok, hey Claudio apri chrome", ("Ok,", "hey Claudio apri chrome")),
        ("che ore sono", ("", "che ore sono")),
        ("Ehi!", ("", "Ehi!")),  # a greeting alone is not the name
    ],
)
def test_split_at_wake_word(text: str, expected: tuple[str, str]) -> None:
    assert split_at_wake_word(text) == expected

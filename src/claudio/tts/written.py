"""A written reply as the voice says it. Claude writes the way one writes (75.767, 14:35, 50%,
Program.cs, C#): the chat shows that, and the voice gets these words instead. Short whole numbers
stay digits: the online voice reads them right, and knows "un file" from "uno"."""

from __future__ import annotations

import re
from collections.abc import Sequence

from claudio.tts.number_words import int_to_words

_ALONE = {
    "==": "uguale a",
    "!=": "diverso da",
    ">=": "maggiore o uguale a",
    "<=": "minore o uguale a",
    ">": "maggiore di",
    "<": "minore di",
    "=": "uguale",
    "+": "più",
    "&": "e",
    "&&": "e",
    "||": "o",
    "%": "per cento",
    "€": "euro",
    "$": "dollari",
    "£": "sterline",
    "km/h": "chilometri orari",
}
_UNITS = {
    "KB": "kilobyte",
    "MB": "mega",
    "GB": "giga",
    "TB": "tera",
    "MHz": "megahertz",
    "GHz": "gigahertz",
    "ms": "millisecondi",
    "mm": "millimetri",
    "cm": "centimetri",
    "km": "chilometri",
    "kg": "chili",
}
_MONTHS = [
    "gennaio",
    "febbraio",
    "marzo",
    "aprile",
    "maggio",
    "giugno",
    "luglio",
    "agosto",
    "settembre",
    "ottobre",
    "novembre",
    "dicembre",
]

_LINK = re.compile(r"://|^www\.")
_ENDS = re.compile(r"^(.*?)([.,;:!?…]*)$", re.DOTALL)
_MONEY_FIRST = re.compile(r"([€$£])(\d+(?:[.,]\d+)*)")
_UNIT = re.compile(rf"(?<=\d)(km/h|[%€$£]|{'|'.join(_UNITS)})(?!\w)")
_DATE = re.compile(r"(?<![\w/])(\d{1,2})/(0?[1-9]|1[0-2])/(\d{4})(?![\w/])")
_TIME = re.compile(r"(?<![\w:])(\d{1,2}):([0-5]\d)(?![\w:])")
_THOUSANDS = re.compile(r"(?<![\w.,])([1-9]\d{0,2}(?:\.\d{3})+|[1-9]\d{4,5})(?!\w|\.\d)")
_DECIMALS = re.compile(r"(?<=\w),(0*)(\d*)(?!\w)")
_CALL = re.compile(r"\w[(\[]|[)\]]\w")  # brackets of code, not of the sentence
_BRACKETS = re.compile(r"\?(?=[)\]}])|[()\[\]{}]")
_DOT = re.compile(
    r"(?<=[A-Za-z0-9_])\.(?=[A-Za-z_]{2}|\d)"  # Program.cs, 3.12
    r"|(?<=[A-Za-z_]{2})\.(?=[A-Za-z_])"  # main.c
    r"|(?<![\w.])\.(?=[A-Za-z]{2})"  # .env
)
_HUMP = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def _date(match: re.Match[str]) -> str:
    return f"{match[1]} {_MONTHS[int(match[2]) - 1]} {match[3]}"


def _time(match: re.Match[str]) -> str:
    minutes = int(match[2])
    return f"{int(match[1])} e {minutes}" if minutes else match[1]


def _decimals(match: re.Match[str]) -> str:
    return " ".join([" virgola", *["zero"] * len(match[1]), match[2]]).rstrip()


def _split_name(word: str) -> str:
    """ "RemoveEmptyEntries" is three words; "WhatsApp" and "PowerShell" are names."""
    return _HUMP.sub(" ", word) if len(_HUMP.findall(word)) >= 2 else word


def _say(word: str, before: str) -> str:
    """`word` as it is said after the written word `before`."""
    if _LINK.search(word):
        return word
    core, end = _ENDS.fullmatch(word).groups()  # type: ignore[union-attr]  # it always matches
    if core in _ALONE:
        return _ALONE[core] + end
    # "1 km": the voice says a whole number and its unit together better than any table.
    if core in _UNITS and before[-1:].isdigit() and before != "1":
        return _UNITS[core] + end
    said = _MONEY_FIRST.sub(r"\2\1", word)
    said = _UNIT.sub(lambda m: " " + (_ALONE.get(m[1]) or _UNITS[m[1]]), said)
    said = re.sub(r"(?<=\d)°C?(?!\w)", " gradi", said)
    said = re.sub(r"^[-−](?=\d)", "meno ", said)
    said = _DATE.sub(_date, said)
    said = _TIME.sub(_time, said)
    said = _THOUSANDS.sub(lambda m: int_to_words(int(m[1].replace(".", ""))), said)
    said = _DECIMALS.sub(lambda m: _decimals(m) if m[1] or m[2] else m[0], said)
    for sign, name in (("+", "più"), ("=", "uguale"), ("[x×]", "per")):
        pattern = sign if sign.startswith("[") else re.escape(sign)
        said = re.sub(rf"(?<=\d){pattern}(?=\d)", f" {name} ", said)
    said = re.sub(r"\b([CF])#", r"\1 sharp", said)
    if _CALL.search(said):
        said = re.sub(r"\s+(?=[,;:.!?])", "", _BRACKETS.sub(" ", said))
    said = _DOT.sub(" punto ", said)
    said = re.sub(r"(?<=[^\W_])_+(?=[^\W_])", " ", said)
    return " ".join(map(_split_name, said.split())) or word


def say_words(words: Sequence[str]) -> list[str]:
    """What is said for each written word, never empty: the word lit on the screen follows it."""
    return [_say(word, before) for before, word in zip(["", *words], words, strict=False)]


def spoken(text: str) -> str:
    """The whole text as it is said; unchanged, spaces included, if there is nothing to say
    in another way."""
    words = text.split()
    said = say_words(words)
    return text if said == words else " ".join(said)

"""Text as the Qwen3-TTS voice should read it: the fine-tuned Qwen3 learned from spoken Italian, so
symbols, acronyms, Markdown and emoji are guessed (often in another language). They become
plain Italian words first, mark_stress writes the accent on the words stressed before the
second-to-last syllable ("accènditi"), then digits_to_words_it spells the numbers."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping

from claudio.tts.loanwords import UnknownWords
from claudio.tts.number_words import digits_to_words_it
from claudio.tts.stress_it import StressLexicon, mark_stress, words_of

# Loaded once on import (~0.1 s, when the Qwen3-TTS worker is made), not on a reply's first piece.
STRESS = StressLexicon.load()
UNKNOWN = UnknownWords()  # English words outside [tts.jack_words], logged once each

# Italian letter names, for acronyms read letter by letter ("PDF" -> "pi di effe").
_LETTERS = {
    "A": "a",
    "B": "bi",
    "C": "ci",
    "D": "di",
    "E": "e",
    "F": "effe",
    "G": "gi",
    "H": "acca",
    "I": "i",
    "J": "i lunga",
    "K": "cappa",
    "L": "elle",
    "M": "emme",
    "N": "enne",
    "O": "o",
    "P": "pi",
    "Q": "cu",
    "R": "erre",
    "S": "esse",
    "T": "ti",
    "U": "u",
    "V": "vu",
    "W": "doppia vu",
    "X": "ics",
    "Y": "ipsilon",
    "Z": "zeta",
}
# Acronyms said as words, or that a vowel rule would get wrong.
_ACRONYMS = {
    "OK": "okay",
    "AI": "a i",
    "IA": "i a",
    "USB": "u esse bi",
    "CPU": "ci pi u",
    "GPU": "gi pi u",
    "RAM": "ram",
    "WIFI": "uaifai",
    "UE": "u e",
    "USA": "usa",
    "ONU": "onu",
    "NASA": "nasa",
    "FIAT": "fiat",
    "IVA": "iva",
}
_SYMBOLS = [
    (re.compile(r"\s*%"), " per cento"),
    (re.compile(r"\s*‰"), " per mille"),
    (re.compile(r"\s*°\s*C\b"), " gradi"),
    (re.compile(r"\s*°"), " gradi"),
    (re.compile(r"\bkm/h\b"), "chilometri orari"),
    (re.compile(r"\s*&\s*"), " e "),
    (re.compile(r"(?<=\d)\s*\+\s*(?=\d)"), " più "),
    (re.compile(r"(?<=\d)\s*=\s*(?=\d)"), " uguale "),
    (re.compile(r"(?<=\d)\s*[x×]\s*(?=\d)"), " per "),
    (re.compile(r"(?<=\d)\s*/\s*(?=\d)"), " su "),
    (re.compile(r"…"), "..."),
    (re.compile(r"[–—]"), ", "),
]
# "€ 5" / "5 €" / "$5": the number first, then the currency word.
_CURRENCY_BEFORE = re.compile(r"([€$£])\s*(\d+(?:[.,]\d+)?)")
_CURRENCY_AFTER = re.compile(r"(\d)\s*([€$£])")
_CURRENCY = {"€": "euro", "$": "dollari", "£": "sterline"}
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_URL = re.compile(r"https?://\S+|www\.\S+")
_MARKDOWN = re.compile(r"\*\*|__|`+|^\s{0,3}#{1,6}\s+|^\s*[-*•]\s+", re.MULTILINE)
_EMPHASIS = re.compile(r"(?<!\w)[*_](\S[^*_]*?)[*_](?!\w)")
_CAPS = re.compile(r"\b[A-Z][A-Z0-9]+\b")
# A capital vowel with an apostrophe is an accent typed without the key: "UNIVERSITA'".
_APOSTROPHE_ACCENT = re.compile(r"(?<=[A-Za-z])([AEIOUaeiou])'(?![A-Za-zÀ-ÿ])")
_ACCENTED = dict(zip("AEIOUaeiou", "àèìòùàèìòù", strict=True))
# Sentences glued without a space ("Cerco il nome.Nessuna"): the voice runs them together.
_GLUED = re.compile(r"(?<=[a-zà-ÿ])([.!?])(?=[A-ZÀ-Ý])")
_VOWELS = set("AEIOU")
_SPACES = re.compile(r"[ \t]{2,}")
_PLOSIVES = frozenset("dtpkbg")
_VOWEL_LETTERS = frozenset("aeiouàèéìíòóùú")
# What may follow the last word of a sentence: closing quotes, Markdown, then . ! ? or the end.
_SENTENCE_END = re.compile(r"[\s\"'»”)*_`]*(?:[.!?…]+(?:\s|$)|$)")


def _strip_emoji(text: str) -> str:
    return "".join(
        ch
        for ch in text
        if unicodedata.category(ch) not in ("So", "Sk", "Cs", "Co") and ch not in "‍️︎"
    )


def _caps(match: re.Match[str]) -> str:
    """An acronym is spelled; a shouted word ("BASTA") is just lowered."""
    word = match.group(0)
    if word in _ACRONYMS:
        return _ACRONYMS[word]
    letters = [c for c in word if c.isalpha()]
    if len(letters) <= 4 and not _VOWELS.intersection(letters):  # PDF, HTML, TV
        return " ".join(_LETTERS.get(c, c) for c in word)
    return word.lower()


def closed(respelling: str) -> str:
    """A respelling that ends in a vowel and d, t, p, k, b or g, with that consonant doubled:
    at the end of a sentence "Apro clòd." was heard "clado" 2 times in 5, "clòdd." never
    (A/B of 31/10, the user's choice 3a). In the middle of a sentence it was always right."""
    if len(respelling) > 1 and respelling[-1] in _PLOSIVES and respelling[-2] in _VOWEL_LETTERS:
        return respelling + respelling[-1]
    return respelling


def respell(text: str, words: Mapping[str, str]) -> str:
    """Whole words (any case) written the way the voice says them right: "file" -> "fàil".
    The keys are matched as written, so "PC" also catches "pc" and "Pc". At the end of a
    sentence the respelling is closed (see closed)."""
    if not words:
        return text
    lookup = {key.lower(): value for key, value in words.items()}
    pattern = re.compile(
        r"(?<![\w-])("
        + "|".join(re.escape(k) for k in sorted(lookup, key=len, reverse=True))
        + r")(?![\w-])",
        re.IGNORECASE,
    )

    def replace(match: re.Match[str]) -> str:
        value = lookup[match.group(0).lower()]
        return closed(value) if _SENTENCE_END.match(text, match.end()) else value

    return pattern.sub(replace, text)


def to_spoken_it(
    text: str, words: Mapping[str, str] | None = None, stress: StressLexicon = STRESS
) -> str:
    """ "Il **PC** è al 50%! 😎" -> "Il pi ci è al cinquanta per cento!"
    `words`: respellings applied first (see respell), e.g. [tts] jack_words; they win over
    `stress`, the accents written on the sdrucciole ("accenditi" -> "accènditi")."""
    words = words or {}
    text = respell(text, words)
    table = words_of([*words, *words.values(), *map(closed, words.values())])
    text = _LINK.sub(r"\1", text)
    text = _URL.sub("il link", text)
    text = _MARKDOWN.sub("", text)
    text = _EMPHASIS.sub(r"\1", text)
    text = _CURRENCY_BEFORE.sub(lambda m: f"{m.group(2)} {_CURRENCY[m.group(1)]}", text)
    text = _CURRENCY_AFTER.sub(lambda m: f"{m.group(1)} {_CURRENCY[m.group(2)]}", text)
    for pattern, replacement in _SYMBOLS:
        text = pattern.sub(replacement, text)
    text = _strip_emoji(text)  # after the symbols: "°" is a symbol to Unicode too
    text = _GLUED.sub(r"\1 ", text)
    UNKNOWN.note(text, table)  # before acronyms are spelled: "PDF" is not a word to respell
    text = _CAPS.sub(_caps, text)
    text = _APOSTROPHE_ACCENT.sub(lambda m: _ACCENTED[m.group(1)], text)
    # Before the numbers become words: "tredici", "dodici" are words Qwen3-TTS says every day.
    text = mark_stress(text, stress, leave=table)
    text = digits_to_words_it(text)
    return _SPACES.sub(" ", text).strip()

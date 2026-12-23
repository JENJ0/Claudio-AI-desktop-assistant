"""Text normalisation shared by command phrases and transcriptions (Italian)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# Wake words (and how Whisper may spell them) heard at the start of a phrase said in one breath.
WAKE_WORDS = ("claudio", "jarvis")
GREETINGS = {"hey", "ehi", "ei", "hei", "ehy", "hi"}
# Close to "claudio" and still not it. "Claudia" is not here on purpose: the wake word models no
# longer refuse it (refusing it taught them to refuse "Claudio" too), so the router drops it
# like any other spelling.
NOT_WAKE_WORDS = {"audio"}
WAKE_SEARCH = 3  # Whisper writes a fast "hey" as "e", "e il", "e i": the name can be 3rd


@dataclass(frozen=True)
class Rules:
    """What the commands can do without: articles, courtesy words, verb forms."""

    articles: frozenset[str]
    fillers: frozenset[str]
    polite: tuple[str, ...]  # multi-word courtesy phrases, removed first
    verb_forms: dict[str, str]  # polite/infinitive forms -> the imperative in commands.toml
    numbers: dict[str, int]
    number_affixes: tuple[str, str]  # what may come before and after a number (regex)
    number_pattern: re.Pattern[str] = field(init=False)

    def __post_init__(self) -> None:
        prefix, suffix = self.number_affixes
        words = "|".join(self.numbers)
        pattern = re.compile(rf"\b{prefix}(\d+|{words})\b{suffix}")
        object.__setattr__(self, "number_pattern", pattern)


IT_NUMBERS = {
    "uno": 1,
    "due": 2,
    "tre": 3,
    "quattro": 4,
    "cinque": 5,
    "sei": 6,
    "sette": 7,
    "otto": 8,
    "nove": 9,
    "dieci": 10,
    "quindici": 15,
    "venti": 20,
    "trenta": 30,
    "cinquanta": 50,
}
RULES = Rules(
    articles=frozenset({"il", "lo", "la", "i", "gli", "le", "l", "un", "uno", "una", "un'"}),
    fillers=frozenset(
        {
            "claudio",
            "jarvis",
            "hey",
            "hei",
            "ehi",
            "ei",
            "ok",
            "okay",
            "allora",
            "senti",
            "dai",
            "adesso",
            "puoi",
            "potresti",
            "riesci",
            "a",
            "mi",
            "grazie",
            "prego",
            "subito",
            "scusa",
            "scusami",
        }
    ),
    polite=("per favore", "per piacere", "per cortesia", "se puoi", "gentilmente"),
    verb_forms={
        "aprire": "apri",
        "aprimi": "apri",
        "apra": "apri",
        "aprilo": "apri",
        "alzare": "alza",
        "alzami": "alza",
        "abbassare": "abbassa",
        "abbassami": "abbassa",
        "avviare": "avvia",
        "avviami": "avvia",
        "lanciare": "lancia",
        "togliere": "togli",
        "aumentare": "aumenta",
        "diminuire": "diminuisci",
        "mostrare": "mostra",
        "mostrami": "mostra",
        "dirmi": "dimmi",
        "silenziare": "silenzia",
        "metterti": "mettiti",
        "spegnerti": "spegniti",
    },
    numbers=IT_NUMBERS,
    number_affixes=(r"(?:di\s+)?", r"(?:\s+volte)?"),  # "alza il volume di 10", "tre volte"
)
NOT = "non"
_NON_WORD = re.compile(r"[^a-z0-9]+")
_FILLERS = RULES.fillers
# What ends a clause as Whisper writes it. Not ":": "scrivi: basta" says what to write.
_CLAUSE_END = re.compile(r"[.,;!?…]+")


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def normalize(text: str, drop_fillers: bool = True) -> str:
    """Lowercase, no accents or punctuation; optionally drop articles and courtesy words."""
    text = strip_accents(text.lower())
    text = _NON_WORD.sub(" ", text).strip()
    if not drop_fillers:
        return " ".join(text.split())
    for phrase in RULES.polite:
        text = re.sub(rf"\b{phrase}\b", " ", text)
    words = [RULES.verb_forms.get(w, w) for w in strip_wake_words(text.split())]
    return " ".join(w for w in words if w not in RULES.articles and w not in RULES.fillers)


def loses_not(heard: str, command: str) -> bool:
    """`heard` has a "non" that `command` has not: it asks for something else, however close the
    two are ("non aprire la cartella download" is 92 from its command)."""
    return NOT in _bare(heard) and NOT not in _bare(command)


def _bare(text: str) -> list[str]:
    return normalize(text, drop_fillers=False).split()


def is_wake_word(word: str) -> bool:
    """'jarvis', 'giarvis', 'clodio'...: close enough to a wake word, and not a real word."""
    from rapidfuzz import fuzz

    if word in GREETINGS or word in WAKE_WORDS:
        return True
    return word not in NOT_WAKE_WORDS and max(fuzz.ratio(word, w) for w in WAKE_WORDS) >= 75


def _before_wake_word(word: str) -> bool:
    """What may come before the wake word: a greeting, what Whisper makes of a fast "hey"
    ("e", "il", "hai", "ejci") or a courtesy word ("ok", "allora", "scusa")."""
    from rapidfuzz.distance import Levenshtein

    if word in GREETINGS or len(word) <= 3 or word in _FILLERS:
        return True
    return min(Levenshtein.distance(word, greeting) for greeting in GREETINGS) <= 2


def strip_wake_words(words: list[str]) -> list[str]:
    """Drop the wake phrase at the start ("ehi giarvis apri chrome" -> "apri chrome"), also
    when Whisper mangled the greeting before it ("e il jarviso che ore sono"). After a
    command the name is not a start: "spegniti claudio" keeps "spegniti"."""
    start = 0
    for i, word in enumerate(words[:WAKE_SEARCH]):
        if word in GREETINGS or not is_wake_word(word):
            continue
        if all(_before_wake_word(w) for w in words[start:i]):
            start = i + 1
    while start < len(words) and is_wake_word(words[start]):
        start += 1
    return words[start:]


def only_wake_words(text: str) -> bool:
    """True when the transcript is just the wake word: the command is still to come."""
    words = normalize(text, drop_fillers=False).split()
    return bool(words) and not strip_wake_words(words)


def heard_wake_word(text: str) -> bool:
    """True when the transcript has the wake word itself, anywhere ("hey claudio", "ok
    claudio che ore sono"); a lone greeting or "audio" is not it."""
    words = normalize(text, drop_fillers=False).split()
    return any(w not in GREETINGS and is_wake_word(w) for w in words)


def says_name(text: str) -> bool:
    """The name itself, spelled right, anywhere: what a phrase at rest is looked for. Whisper
    writes a name really said as "claudio" (316 times of 316, 22/12); `is_wake_word` also takes
    "Claude" and "Claudia", harmless only at the start of a phrase."""
    return WAKE_WORDS[0] in normalize(text, drop_fillers=False).split()


def request_after_name(text: str) -> str:
    """What follows the last name that opens a clause, as written ("Domani piove. Claudio, che
    ore sono?" -> "che ore sono?"); "" when there is none: "ho detto a Claudio di aprire Chrome"
    talks about him."""
    tokens = text.split()
    for i in range(len(tokens) - 1, -1, -1):
        if not says_name(tokens[i]):
            continue
        before = tokens[i - 1] if i else ""
        greeted = normalize(before, drop_fillers=False) in GREETINGS
        rest = " ".join(tokens[i + 1 :]).lstrip(" ,.;:!-")
        if rest and (not before or greeted or _CLAUSE_END.search(before[-1])):
            return rest
    return ""


def said_in(question: str, heard: str) -> bool:
    """The last sentence of `question` is among the words `heard`."""
    last = re.split(r"(?<=[.!?])\s+", question.strip())[-1]
    return f" {normalize(last, drop_fillers=False)} " in f" {normalize(heard, drop_fillers=False)} "


def after_wake_word(text: str) -> str:
    """What was said after the last time the name was (the new request in "Certo. Claudio, che
    ore sono"), as written; "" when the name ends the phrase."""
    tokens = text.split()
    for i in range(len(tokens) - 1, -1, -1):
        word = normalize(tokens[i], drop_fillers=False)
        if word and word not in GREETINGS and is_wake_word(word):
            return " ".join(tokens[i + 1 :]).strip(" ,.;:!-")
    return ""


def split_at_wake_word(text: str) -> tuple[str, str]:
    """The phrase as written, cut where the first name begins: what came before it, and the name
    with the rest. The greetings right before the name go with it ("Ciao. Ehi Claudio" ->
    "Ciao." and "Ehi Claudio"); without the name, ("", text)."""
    tokens = text.split()
    for i, token in enumerate(tokens):
        word = normalize(token, drop_fillers=False)
        if word and word not in GREETINGS and is_wake_word(word):
            while i > 0 and normalize(tokens[i - 1], drop_fillers=False) in GREETINGS:
                i -= 1
            return " ".join(tokens[:i]), " ".join(tokens[i:])
    return "", text


# Not "ho detto a Claudio di aprire Chrome": that tells somebody else what was said.
_I_SAID = re.compile(
    r"\W*(?:ti\s+)?ho\s+detto\b(?!\s+(?:a|al|alla)\b)[\s,:]*(?:di\s+)?", re.IGNORECASE
)


def after_i_said(text: str) -> str:
    """What is said again ("Ho detto: chiuditi", "Claudio, ti ho detto di chiudere la finestra"),
    as written; "" when the phrase does not begin so, but for the name."""
    said = _I_SAID.match(text)
    if said is None and not split_at_wake_word(text)[0]:
        text = after_wake_word(text)
        said = _I_SAID.match(text)
    return text[said.end() :].strip(" ,.;:!-") if said else ""


def last_clauses(text: str) -> list[str]:
    """How the end of a phrase said to Claudio may read, whatever punctuation Whisper wrote ("No,
    Claudio, non parlare. Claudio, stop.", "no claudio non parlare claudio stop"): what follows
    the last mention of the name, or the last punctuation. None for a question, without the name,
    or when nothing is said after it ("stop alla musica, Claudio"). "e basta" and "e poi basta"
    are how a request ends, and stay part of it."""
    if text.rstrip().endswith("?"):
        return []
    words = normalize(text, drop_fillers=False).split()
    named = [i for i, w in enumerate(words) if w not in GREETINGS and is_wake_word(w)]
    said = " ".join(words[named[-1] + 1 :]) if named else ""
    if not normalize(said):
        return []
    pieces = [piece for piece in _CLAUSE_END.split(text) if normalize(piece)]
    return [said, *pieces[-1:]]


def extract_number(norm_text: str) -> tuple[str, int | None]:
    """Remove the first number ("di 10", "tre volte") from normalised text and return it."""
    m = RULES.number_pattern.search(norm_text)
    if not m:
        return norm_text, None
    raw = m.group(1)
    value = int(raw) if raw.isdigit() else RULES.numbers[raw]
    rest = (norm_text[: m.start()] + " " + norm_text[m.end() :]).split()
    return " ".join(rest), value

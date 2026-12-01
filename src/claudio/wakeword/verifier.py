"""Second check on a wake: did the person really say the name?

The wake word model fires on phrases that start like "Hey Claudio": "Hey, ciao, come stai?"
scored 0.98. Whisper already gets the audio before the detection (the wake word included),
so the transcript tells whether the name was there. A wake is kept when the name is among the
first words, or when the request is a known local command anyway (said fast, the name often
comes out clipped: "e ore sono"). A rejected wake ends in silence, not "non ho capito", and
never reaches the LLM: a false alarm then costs nothing."""

from __future__ import annotations

from claudio.router.normalizer import GREETINGS, WAKE_SEARCH, is_wake_word, normalize

# Words before the name that still count as "at the start": greetings, a fast "hey" split by
# Whisper ("e il claudio"), "ok", "scusa".
VERIFY_WORDS = WAKE_SEARCH + 1


def name_at_start(text: str) -> bool:
    """True when one of the first words is the wake word ("ehi claudio", "ok clodio apri")."""
    words = normalize(text, drop_fillers=False).split()[:VERIFY_WORDS]
    return any(w not in GREETINGS and is_wake_word(w) for w in words)


def wake_confirmed(text: str, matched_command: bool) -> bool:
    """Keep the wake when the name was heard at the start or the request is a local command.
    An empty transcript is not judged here: the caller already handles silence."""
    return not text.strip() or matched_command or name_at_start(text)


# What Whisper writes for a lone word it did not get (the user's logs, 26/10: "Claudio" at 0.9).
UNCLEAR = frozenset({"", "grazie", "grazie mille", "thank you"})


def unclear(text: str) -> bool:
    """Whisper heard nothing usable: silence, a filtered hallucination or a lone "Grazie."."""
    return normalize(text, drop_fillers=False) in UNCLEAR


# What Whisper makes of a "Claudio" with a soft or cut "C" (the user's logs, 25-26/10): "l'audio",
# "audio", "fraudio". Two edits away at most: "radio" and "studio" (three) are not the name.
CLIPPED_MAX_EDITS = 2
CLIPPED_LEAD = frozenset(
    {
        "l",  # "l'audio"
        "e",  # "e l'audio" (a fast "hey")
        "la",  # 19/11 15:52:04, claudio 0.50: Whisper wrote "La audio..." for the name
    }
)


def clipped_name(text: str) -> bool:
    """True when the transcript starts with something close to the name ("L'audio?", "Fraudio.",
    "l'audio apri..."): a cut-off name can only be at the start of the audio Whisper gets."""
    return _after_clipped_name(text) is not None


def after_clipped_name(
    text: str, max_edits: int = CLIPPED_MAX_EDITS, not_names: frozenset[str] = frozenset()
) -> str:
    """The words after a clipped name at the start, normalized ("Audio, alsa il volu" -> "alsa
    il volu"): what to compare with the commands. "" when there is no clipped name."""
    return " ".join(_after_clipped_name(text, max_edits, not_names) or [])


def _after_clipped_name(
    text: str, max_edits: int = CLIPPED_MAX_EDITS, not_names: frozenset[str] = frozenset()
) -> list[str] | None:
    from rapidfuzz.distance import Levenshtein

    words = normalize(text, drop_fillers=False).split()
    while words and (words[0] in GREETINGS or words[0] in CLIPPED_LEAD):
        words = words[1:]
    # a word next to a phrase opener ("chiudo" for "chiudi") is a verb, not a cut-off name
    if (
        words
        and Levenshtein.distance(words[0], "claudio") <= max_edits
        and all(Levenshtein.distance(words[0], opener) > 1 for opener in not_names)
    ):
        return words[1:]
    return None

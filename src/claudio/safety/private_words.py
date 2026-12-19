"""The one rule for a private word, shared by the window rules (pc/privacy.py) and the spoken
questions (safety/confirmation.py). Its own module: the questions must not import claudio.pc."""

from __future__ import annotations

from collections.abc import Sequence


def has_private_word(text: str, words: Sequence[str]) -> bool:
    """True when one of the configured words is in `text`, whatever the case."""
    folded = text.casefold()
    return any(word.casefold() in folded for word in words)

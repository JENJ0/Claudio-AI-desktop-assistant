"""Does a reply promise a PC action in the first person? Plain patterns can be wrong: used to log
it, and to leave out an announcement only where the question says the action itself."""

from __future__ import annotations

import re

from claudio.safety.confirmation import Answer, parse_answer

# shortcut: plain patterns; a first-person story ("Ho aperto la porta del castello") and
# "salvo" (except) cannot be told apart. Upgrade only if the logged false positives hurt.
_PRESENT = (
    r"apro|scrivo|chiudo|cerco(?!\s+di\b)|avvio|lancio|sposto|cancello|premo|digito|copio"
    r"|incollo|salvo|eseguo"
)
_CLITIC = r"(?:(?:mi|ti|ci|vi|me|te|ce|ve|gli)?(?:lo|la|li|le|ne)|mi|ti|ci|vi)?"
_PAST = (
    r"ho\s+(?:(?:già|appena|anche|subito)\s+)?"
    r"(?:apert|scritt|chius|cercat|avviat|lanciat|spostat|cancellat|premut|digitat|copiat"
    r"|incollat|salvat|eseguit)[oaie]"
)
_PROGRESSIVE = (
    r"sto\s+(?:aprendo|scrivendo|chiudendo|cercando|avviando|lanciando|spostando|cancellando"
    rf"|premendo|digitando|copiando|incollando|salvando|eseguendo){_CLITIC}"
)
_INFINITIVE = (
    r"(?:apr|scriv|chiud|cerc|avvi|lanci|spost|cancell|prem|digit|copi|incoll|salv|esegu)"
    rf"(?:ire|ere|are|ir|er|ar){_CLITIC}"
)
_INTENTION = rf"(?:dovrei|devo|vado\s+a|vado\s+ad|sto\s+per|vorrei)\s+{_INFINITIVE}"
_NOW = re.compile(rf"\b(?:{_PRESENT}|{_PROGRESSIVE}|{_INTENTION})\b", re.IGNORECASE)
_DONE = re.compile(rf"\b{_PAST}\b", re.IGNORECASE)
_NOT = re.compile(r"\bnon\b", re.IGNORECASE)
_SENTENCE = re.compile(r"(?:[^.!?\n]|[.!?](?=\w))+[.!?]*")  # the dot of "chrome.py" ends nothing


def promises_action(text: str, ran: bool = False) -> bool:
    """True when a sentence says "I open/write/..." (now, done or about to). A sentence with
    "non" before the verb, or a question, does not count. `ran`: a tool already ran in this
    request, so "Ho aperto..." is the closing sentence, not a promise; only present and
    intention forms still count."""
    patterns = (_NOW,) if ran else (_NOW, _DONE)
    for sentence in _SENTENCE.findall(text):
        if "?" in sentence:
            continue
        for pattern in patterns:
            found = pattern.search(sentence)
            if found and not _NOT.search(sentence[: found.start()]):
                return True
    return False


def without_promises(text: str) -> str:
    """`text` without what announces an action, also as a question ("Lo chiudo?"). What comes
    before it in the same sentence stays ("Perdi le modifiche: chiudo Word.")."""
    sentences = [s.strip() for s in _SENTENCE.findall(text)]
    kept = [_before_the_promise(s) for s in sentences]
    if kept != sentences:  # "Sì. Chiudo Chrome.": no yes of Claudio's before his own question
        kept = [s for s in kept if parse_answer(s) is not Answer.YES]
    return " ".join(s for s in kept if s)


def _before_the_promise(sentence: str) -> str:
    while promises_action(sentence.replace("?", "."), ran=True):
        cut = max(sentence.rfind(mark) for mark in ",;:")
        if cut < 0:
            return ""
        sentence = sentence[:cut].rstrip() + "."
    return sentence

"""Key combinations as Claude writes them ("ctrl+shift+t", "page_down") and as pywinauto's
`send_keys` wants them ("^+t", "{PGDN}"). Pure functions: tested on any OS."""

from __future__ import annotations

import re
from collections.abc import Sequence

MODIFIERS = {"ctrl": "^", "control": "^", "alt": "%", "shift": "+", "win": "win"}
MODIFIER_ORDER = ("ctrl", "alt", "shift", "win")
# Canonical name -> send_keys code. Letters and digits are sent as themselves.
NAMED = {
    "enter": "{ENTER}",
    "tab": "{TAB}",
    "escape": "{ESC}",
    "space": "{SPACE}",
    "backspace": "{BACKSPACE}",
    "delete": "{DELETE}",
    "insert": "{INSERT}",
    "up": "{UP}",
    "down": "{DOWN}",
    "left": "{LEFT}",
    "right": "{RIGHT}",
    "home": "{HOME}",
    "end": "{END}",
    "page_up": "{PGUP}",
    "page_down": "{PGDN}",
    "plus": "{+}",
    "minus": "-",
    "print_screen": "{PRTSC}",
    **{f"f{n}": f"{{F{n}}}" for n in range(1, 13)},
}
ALIASES = {
    "esc": "escape",
    "return": "enter",
    "invio": "enter",
    "del": "delete",
    "canc": "delete",
    "pgup": "page_up",
    "pageup": "page_up",
    "pgdn": "page_down",
    "pagedown": "page_down",
    "pag_su": "page_up",
    "pag_giu": "page_down",
    "spazio": "space",
    "su": "up",
    "giu": "down",
    "sinistra": "left",
    "destra": "right",
    "+": "plus",
    "-": "minus",
    "windows": "win",
    "cmd": "win",
    "control": "ctrl",
    "maiusc": "shift",
}
_SPECIAL = set("+^%~(){}[]")  # send_keys syntax: typed literally only inside braces
MAX_COMBOS = 10
RUN_A_LINE = frozenset({"ctrl+m", "ctrl+j", "ctrl+v", "ctrl+shift+v", "shift+insert"})


class BadKey(ValueError):
    """A key name Claudio does not know: nothing is pressed."""


def canonical(combo: str) -> str:
    """ "Shift+Ctrl+T" -> "ctrl+shift+t"; "ctrl++" -> "ctrl+plus". Raises BadKey."""
    if not isinstance(combo, str):  # Claude's arguments are only JSON: [1] reaches here
        raise BadKey(f"not a key: {combo!r}")
    raw = re.sub(r"\s*\+\s*", "+", combo.strip().lower()).replace(" ", "_")
    if not raw:
        raise BadKey("empty key")
    if raw.endswith("++"):  # "ctrl++": the plus key itself
        parts = [*raw[:-2].split("+"), "plus"] if raw != "++" else ["plus"]
    else:
        parts = raw.split("+") if raw != "+" else ["plus"]
    parts = [ALIASES.get(p, p) for p in parts if p]
    mods = [p for p in parts if p in MODIFIERS]
    keys = [p for p in parts if p not in MODIFIERS]
    if len(keys) > 1:
        raise BadKey(f"one key per combination: {combo!r}")
    for key in keys:
        if key not in NAMED and not (len(key) == 1 and key.isalnum() and key.isascii()):
            raise BadKey(f"unknown key: {key!r}")
    if not keys and mods != ["win"]:  # a lone modifier does nothing (except the Start menu)
        raise BadKey(f"a modifier needs a key: {combo!r}")
    ordered = [m for m in MODIFIER_ORDER if m in mods]
    return "+".join(ordered + keys)


def to_send_keys(combo: str) -> str:
    """A canonical combination in pywinauto's `send_keys` syntax."""
    parts = combo.split("+")
    key = parts[-1] if parts[-1] not in MODIFIERS else ""
    mods = [p for p in parts if p in MODIFIERS]
    code = NAMED.get(key, key)
    prefix = "".join(MODIFIERS[m] for m in mods if m != "win")
    sent = prefix + code
    if "win" in mods:
        sent = "{VK_LWIN down}" + sent + "{VK_LWIN up}"
    return sent


def parse_combos(keys: list[str]) -> list[str]:
    """Claude's list of combinations, canonical. Raises BadKey on a bad or too long list."""
    if not keys:
        raise BadKey("no keys")
    if len(keys) > MAX_COMBOS:
        raise BadKey(f"at most {MAX_COMBOS} combinations")
    return [canonical(k) for k in keys]


def sends(combo: str) -> bool:
    """A canonical combination that can send what is written: Enter, alone or with Ctrl or Alt
    (Shift+Enter is a new line), Space (it presses the button in focus) and Alt with a letter or
    a digit (Alt+S in Outlook)."""
    *mods, key = combo.split("+")
    if key == "enter":
        return "shift" not in mods
    return key == "space" or ("alt" in mods and len(key) == 1)


def runs_a_line(combo: str) -> bool:
    """A canonical combination that can run what is written in a terminal: Enter (cmd runs on
    Shift+Enter too), its control codes, and a paste, which may hold a new line."""
    return combo.split("+")[-1] == "enter" or combo in RUN_A_LINE


def escape_text(text: str) -> str:
    """Text typed as-is: send_keys' special characters wrapped in braces, new lines as Enter."""
    out = []
    for ch in text.replace("\r\n", "\n"):
        if ch in _SPECIAL:
            out.append("{" + ch + "}")
        elif ch == "\n":
            out.append("{ENTER}")
        elif ch == "\t":
            out.append("{TAB}")
        else:
            out.append(ch)
    return "".join(out)


# What a combination does, as the question says it: the user wants no names of keys (23/12).
DOES = {
    "enter": "do l'invio",
    "ctrl+enter": "do l'invio",
    "shift+enter": "vado a capo",
    "tab": "passo al campo dopo",
    "shift+tab": "torno al campo prima",
    "delete": "cancello quello che è selezionato",
    "shift+delete": "cancello per sempre quello che è selezionato",
    "backspace": "cancello all'indietro",
    "ctrl+s": "salvo",
    "ctrl+z": "annullo l'ultima modifica",
    "ctrl+y": "rifaccio l'ultima modifica",
    "ctrl+shift+z": "rifaccio l'ultima modifica",
    "ctrl+c": "copio quello che è selezionato",
    "ctrl+x": "taglio quello che è selezionato",
    "ctrl+v": "incollo",
    "ctrl+shift+v": "incollo",
    "shift+insert": "incollo",
    "ctrl+f": "apro la ricerca",
    "ctrl+n": "apro qualcosa di nuovo",
    "ctrl+p": "stampo",
    "f5": "ricarico la pagina",
    "alt+left": "torno alla pagina prima",
    "alt+right": "vado alla pagina dopo",
    "ctrl+t": "apro una scheda nuova",
    "ctrl+tab": "cambio scheda",
    "ctrl+shift+tab": "cambio scheda",
    "ctrl+w": "chiudo la scheda",
    "ctrl+f4": "chiudo la scheda",
    "alt+f4": "chiudo la finestra",
    "alt+tab": "passo a un'altra finestra",
    "win": "apro il menu Start",
}
SELECT_ALL = "seleziono tutto"
# After one of these the keys go somewhere else: the question says "lì", not the title of before.
_LEAVES = frozenset(
    {"ctrl+t", "ctrl+tab", "ctrl+shift+tab", "ctrl+w", "ctrl+f4", "alt+f4", "alt+tab", "win"}
)
_NOWHERE = frozenset({"alt+tab", "win"})  # not done in the window in front
# Right after a selection: what happens to it.
_TO_SELECTED = {
    "delete": "{it} cancello",
    "backspace": "{it} cancello",
    "shift+delete": "{it} cancello per sempre",
    "ctrl+x": "{it} taglio",
    "ctrl+c": "{it} copio",
    "ctrl+v": "incollo al suo posto",
}
_MOVES = frozenset({"up", "down", "left", "right", "home", "end", "page_up", "page_down"})
# Said by nobody: they move the cursor, leave a menu or change the zoom.
_SILENT = frozenset({"escape", "ctrl+plus", "ctrl+minus", "ctrl+0"})
_SPOKEN = {
    "ctrl": "control",
    "shift": "maiuscolo",
    "win": "Windows",
    "plus": "più",
    "minus": "meno",
    "space": "spazio",
    "enter": "invio",
    "delete": "canc",
}


def is_silent(combo: str) -> bool:
    *mods, key = combo.split("+")
    return combo in _SILENT or (key in _MOVES and set(mods) <= {"ctrl"})


def _selects(combo: str) -> bool:
    *mods, key = combo.split("+")
    return key in _MOVES and "shift" in mods and set(mods) <= {"ctrl", "shift"}


def _by_name(combo: str) -> str:
    """A combination with no sentence of its own is the only one said by name: "la scorciatoia
    control maiuscolo T"."""
    words = [_SPOKEN.get(part, part.replace("_", " ")) for part in combo.split("+")]
    name = " ".join(
        w.upper() if len(w) == 1 or (w[0] == "f" and w[1:].isdigit()) else w for w in words
    )
    return f"uso {'la scorciatoia' if len(words) > 1 else 'il tasto'} {name}"


def said(combos: Sequence[str], place: str, files: bool = False) -> tuple[str, bool]:
    """What canonical `combos`, pressed in the window called `place` ("in YouTube", or "lì"), do:
    "cambio scheda in YouTube e do l'invio lì". Also whether what follows goes somewhere else.
    `files`: in a folder's window a selection is of files."""
    does: list[str] = []
    times: list[int] = []
    leaves_at: int | None = None  # the first phrase after which the keys go somewhere else
    nowhere = False
    it = ""  # "lo", "li": something was selected just now
    for combo in combos:
        if is_silent(combo):
            it = ""
            continue
        if _selects(combo) or combo == "ctrl+a":
            whole = combo == "ctrl+a"
            phrase = SELECT_ALL if whole else f"seleziono {'dei file' if files else 'del testo'}"
            again = bool(does) and does[-1] == phrase
            it = "li" if files and not whole else "lo"
            if again:
                continue
        elif it and combo in _TO_SELECTED:
            phrase, it = _TO_SELECTED[combo].format(it=it), ""
        else:
            phrase, it = DOES.get(combo) or _by_name(combo), ""
        if does and does[-1] == phrase:
            times[-1] += 1
            continue
        does.append(phrase)
        times.append(1)
        if combo in _LEAVES and leaves_at is None:
            leaves_at, nowhere = len(does) - 1, combo in _NOWHERE
    if not does:
        return f"sposto il cursore {place}", False
    does = [d if n == 1 else f"{d} {n} volte" for d, n in zip(does, times, strict=True)]
    # The place goes after the last thing done in it.
    last = len(does) - 1 if leaves_at is None else leaves_at - nowhere
    if last >= 0:
        does[last] += f" {place}"
    if leaves_at is not None and leaves_at < len(does) - 1:
        does[-1] += " lì"
    return " e ".join(p for p in (", ".join(does[:-1]), does[-1]) if p), leaves_at is not None

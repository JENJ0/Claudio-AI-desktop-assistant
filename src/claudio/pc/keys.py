"""Key combinations as Claude writes them ("ctrl+shift+t", "page_down") and as pywinauto's
`send_keys` wants them ("^+t", "{PGDN}"). Pure functions: tested on any OS."""

from __future__ import annotations

import enum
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
RUN_A_LINE = frozenset(
    {"ctrl+m", "ctrl+j", "ctrl+o", "ctrl+v", "ctrl+shift+v", "shift+insert"}
)  # Ctrl+O: in bash
PASTES = frozenset({"ctrl+v", "ctrl+shift+v", "shift+insert"})
TABS = frozenset({"tab", "shift+tab"})  # they take the next key to another field or button
# They close the window too, when it is its last tab; Alt+Space opens the menu with "close" in it.
MAY_CLOSE = frozenset({"ctrl+w", "ctrl+f4", "ctrl+shift+w", "ctrl+q", "alt+space"})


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
    (Shift+Enter is a new line), its control codes, Space (it presses the button in focus) and
    Alt with a letter or a digit (Alt+S in Outlook)."""
    *mods, key = combo.split("+")
    if key == "enter":
        return "shift" not in mods
    return key == "space" or ("alt" in mods and len(key) == 1) or combo in ("ctrl+m", "ctrl+j")


def runs_a_line(combo: str) -> bool:
    """A canonical combination that can run what is written in a terminal: Enter (cmd runs on
    Shift+Enter too), its control codes, and a paste, which may hold a new line."""
    return combo.split("+")[-1] == "enter" or combo in RUN_A_LINE


def enters_a_line(combo: str) -> bool:
    """One that runs in a terminal the line written there: a paste only may."""
    return runs_a_line(combo) and combo not in PASTES


def opens_or_runs(combo: str) -> bool:
    """A canonical combination that in Explorer, Run or the Start menu opens what is selected or
    runs what is written: Enter, with any other key, its control codes, and Space, which presses
    the button in focus (with Alt or Windows it opens a menu or changes the language)."""
    *mods, key = combo.split("+")
    if key == "space":
        return not {"alt", "win"} & set(mods)
    return key == "enter" or combo in ("ctrl+m", "ctrl+j")


def deletes(combo: str) -> bool:
    """A canonical combination that deletes or cuts, where the cursor is (Ctrl+D: a mail, in
    Outlook)."""
    return combo.split("+")[-1] in ("delete", "backspace") or combo in ("ctrl+x", "ctrl+d")


def leaves_window(combo: str) -> bool:
    """A canonical combination after which another window is in front, and nobody knows which.
    Windows+Up only makes the same one wider; with another arrow it may go away."""
    *mods, key = combo.split("+")
    return (
        combo == "alt+f4"
        or ("win" in (*mods, key) and combo != "win+up")
        or (key == "tab" and "alt" in mods)
        or (key == "escape" and bool(mods))
    )


def runs_a_line_elsewhere(combos: Sequence[str]) -> bool:
    """One of `combos` can run a line in a window that those before it brought in front."""
    left = False
    for combo in combos:
        if left and (runs_a_line(combo) or opens_or_runs(combo)):
            return True
        left = left or leaves_window(combo) or combo in MAY_CLOSE
    return False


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


class Place(enum.Enum):
    """The kind of window the keys go to, when it changes what they do."""

    OTHER = 0
    FOLDER = 1  # and Run, which is Explorer's too
    TERMINAL = 2
    START = 3  # the menu and its search
    UNKNOWN = 4  # it may be any of the others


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
# In a folder's window, and in a terminal, the same key does another thing.
_IN_A_FOLDER = {
    "backspace": "salgo di una cartella",
    "alt+up": "salgo di una cartella",
}
_RECALLS = "richiamo un comando di prima"
_IN_A_TERMINAL = {
    "ctrl+c": "interrompo il comando in corso",
    "tab": "completo il comando",
    "ctrl+p": _RECALLS,
}
# Said whatever came before: a key pressed in another reply may be missing from the question.
_RUNS_THE_LINE = "eseguo quello che è scritto sulla riga"
_BY_PLACE = {Place.FOLDER: _IN_A_FOLDER, Place.TERMINAL: _IN_A_TERMINAL}
SELECT_ALL = "seleziono tutto"
# After one of these what follows goes somewhere else: not to the title of before. So it is after
# every combination with no sentence, whose effect nobody knows.
_THERE = "lì"
_LEAVES = {
    **dict.fromkeys(("ctrl+t", "ctrl+tab", "ctrl+shift+tab", "ctrl+n", "alt+tab"), _THERE),
    **dict.fromkeys(("alt+left", "alt+right", "alt+up"), _THERE),
    **dict.fromkeys(("ctrl+w", "ctrl+f4"), "nella scheda che resta"),
    "alt+f4": "nella finestra che resta",
}
# There an Enter opens a file, or runs what the address bar, Run or the search holds.
_OPENS_OR_RUNS = "apro quello che è selezionato o eseguo quello che è scritto"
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
_SILENT = frozenset({"escape", "ctrl+plus", "ctrl+minus", "ctrl+0"})  # and the zoom
_SPOKEN = {
    "ctrl": "control",
    "shift": "maiuscolo",
    "win": "Windows",
    "plus": "più",
    "minus": "meno",
    "space": "spazio",
    "enter": "invio",
    "delete": "canc",
    "up": "freccia su",
    "down": "freccia giù",
    "left": "freccia sinistra",
    "right": "freccia destra",
}


def shows_another_page(combo: str, where: Place) -> bool:
    """After it the same window may show another tab, page or folder: its title is of before."""
    if leaves_window(combo) or is_silent(combo) or _selects(combo) or combo == "ctrl+a":
        return False
    return _opens(combo, where) or combo in _LEAVES or not _own(combo, where)


def _opens(combo: str, where: Place) -> bool:
    """Another folder, or a program, is in front after it."""
    return (where in (Place.FOLDER, Place.START) and opens_or_runs(combo)) or (
        where is Place.FOLDER and combo == "backspace"
    )


def _own(combo: str, where: Place) -> str:
    """Its sentence in that kind of window, "" when it has none."""
    if where in (Place.FOLDER, Place.START) and opens_or_runs(combo):
        return _OPENS_OR_RUNS
    if where is Place.TERMINAL and enters_a_line(combo):
        return _RUNS_THE_LINE
    return _BY_PLACE.get(where, {}).get(combo) or DOES.get(combo, "")


def is_silent(combo: str) -> bool:
    """It only moves the cursor, leaves a menu or changes the zoom."""
    *mods, key = combo.split("+")
    return combo in _SILENT or (key in _MOVES and set(mods) <= {"ctrl"})


def _moved(combo: str, where: Place) -> str:
    """A silent key said after all, for the key that follows it; "" for the zoom."""
    if combo == "escape":
        return "esco dal riquadro aperto"
    if where is Place.TERMINAL and combo in ("up", "down"):
        return _RECALLS
    return "sposto il cursore" if combo.split("+")[-1] in _MOVES else ""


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


def said(
    combos: Sequence[str],
    place: str,
    where: Place = Place.OTHER,
    more: bool = False,
    deleting: bool = False,
) -> tuple[str, str]:
    """What canonical `combos`, pressed in the window called `place` ("in YouTube"), do: "cambio
    scheda in YouTube e do l'invio lì". Also what to call the place that is in front afterwards,
    "" when it is still that one. `place` "": the user knows it already. Where a key can run or open
    something (a terminal, a folder, Start, a window nobody knows) a move of the cursor is said
    before whatever follows it, which acts where the cursor is: not before a selection, nor at the
    end unless there is `more`. Elsewhere only when it undoes a selection, or something is deleted
    or cut after it, by these keys or by those that follow them (`deleting`) (the user, 23/12)."""
    does: list[str] = []
    times: list[int] = []
    at: list[str | None] = []  # where each is done: "" in `place`, None nowhere to be said
    after = ""
    moves: list[str] = []  # silent keys since the last one that was said
    it = ""  # "lo", "li": something was selected just now
    unselected = False  # and then the cursor moved

    def add(phrase: str, there: str | None, counted: bool = True) -> None:
        if does and does[-1] == phrase:
            times[-1] += counted
            return
        does.append(phrase)
        times.append(1)
        at.append(there)

    def say_moves(then: Sequence[str], but_selecting: bool = False) -> None:
        nonlocal unselected
        if where is not Place.OTHER or unselected or deleting or any(map(deletes, then)):
            for phrase in dict.fromkeys(_moved(m, where) for m in moves):
                if phrase and (not but_selecting or phrase == _RECALLS):
                    add(phrase, after, counted=False)
        moves.clear()
        unselected = False

    for i, combo in enumerate(combos):
        if is_silent(combo):
            moves.append(combo)
            unselected = unselected or bool(it)
            it = ""
            continue
        selecting = _selects(combo) or combo == "ctrl+a"
        say_moves(combos[i:], but_selecting=selecting)
        if selecting:
            files = where is Place.FOLDER and combo != "ctrl+a"
            it = "li" if files else "lo"
            some = f"seleziono {'dei file' if files else 'del testo'}"
            add(SELECT_ALL if combo == "ctrl+a" else some, after, counted=False)
            continue
        own = _own(combo, where)
        if it and combo in _TO_SELECTED:
            own = _TO_SELECTED[combo].format(it=it)
        it = ""
        nowhere = leaves_window(combo) and combo != "alt+f4"
        if combo == "alt+f4" and after == _LEAVES[combo]:
            another = does[-1:] and does[-1].startswith("chiudo anche")
            own, nowhere = f"chiudo anche quella {'dopo' if another else 'che resta'}", True
        add(own or _by_name(combo), None if nowhere else after)
        after = _LEAVES.get(combo, _THERE if _opens(combo, where) or nowhere or not own else after)
        if leaves_window(combo):
            where = Place.UNKNOWN
    if more:
        say_moves(())
    if not does:
        return "", ""
    does = [d if n == 1 else f"{d} {n} volte" for d, n in zip(does, times, strict=True)]
    if place and "" in at:  # the place goes after the last thing done in it
        does[len(at) - 1 - at[::-1].index("")] += f" {place}"
    if at[-1]:
        does[-1] += f" {at[-1]}"
    joined = " ed " if does[-1].startswith("e") else " e "
    return joined.join(p for p in (", ".join(does[:-1]), does[-1]) if p), after

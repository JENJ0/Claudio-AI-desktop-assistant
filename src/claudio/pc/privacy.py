"""What counts as private: pure rules, no Windows calls. A window is private when its title or
program holds one of the configured words (password managers, secret files) or when it is a
Chrome incognito window, which Windows gives no sign of in the title: the mark is a node name
of the window's UI Automation tree."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from itertools import islice
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # tools.py imports this module: the type alone is needed here
    from claudio.pc.tools import Window

# Chrome names the window's third node "... - Google Chrome (In incognito)" (English:
# "(Incognito)"); the closing parenthesis keeps a page titled "Incognito mode explained" out.
INCOGNITO_MARK = "incognito)"
INCOGNITO_TIMEOUT_S = 0.5
INCOGNITO_NODES = 10  # the mark is in the first nodes; a normal window's 60 nodes cost 218 ms
INCOGNITO_PROCESSES = frozenset({"chrome.exe"})


def is_private(window: Window, words: Sequence[str]) -> bool:
    """True for an incognito window, or when a word is in its title or program name."""
    if window.incognito:
        return True
    title = f"{window.title} {window.process}".casefold()
    return any(word.casefold() in title for word in words)


def incognito_in(
    names: Iterable[str],
    clock: Callable[[], float] = time.monotonic,
    timeout_s: float = INCOGNITO_TIMEOUT_S,
    max_nodes: int = INCOGNITO_NODES,
) -> bool:
    """True when one of the first `max_nodes` node names carries the incognito mark.
    A walk that fails or outlasts `timeout_s` counts as incognito: when in doubt, private."""
    started: float | None = None
    try:
        for name in islice(names, max_nodes):
            now = clock()
            if started is None:
                started = now
            elif now - started > timeout_s:
                return True
            if name.casefold().rstrip().endswith(INCOGNITO_MARK):
                return True
    except Exception:
        return True
    return False

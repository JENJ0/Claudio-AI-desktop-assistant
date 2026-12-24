"""What counts as private: pure rules, no Windows calls. A window is private when its title or
program holds one of the configured words (password managers, secret files) or when it is a
Chrome incognito window, which Windows gives no sign of in the title: the mark is a node name
of the window's UI Automation tree."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import TYPE_CHECKING, Any

from claudio.safety.private_words import has_private_word

if TYPE_CHECKING:  # tools.py imports this module: the type alone is needed here
    from claudio.pc.tools import Window

# Chrome names the window's third node "... - Google Chrome (In incognito)" (English:
# "(Incognito)"); the closing parenthesis keeps a page titled "Incognito mode explained" out.
INCOGNITO_MARK = "incognito)"
INCOGNITO_TIMEOUT_S = 0.5
INCOGNITO_NODES = 10  # the mark is in the first nodes; a normal window's 60 nodes cost 218 ms
INCOGNITO_PROCESSES = frozenset({"chrome.exe"})

# left, top, right, bottom in physical pixels, on the virtual screen
Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Layer:
    """A window on screen with the rectangle it covers; `click_through` for transparent overlays."""

    window: Window
    box: Box
    click_through: bool = False


def is_private(window: Window, words: Sequence[str]) -> bool:
    """True for an incognito window, or when a word is in its title or program name."""
    if window.incognito:
        return True
    return has_private_word(f"{window.title} {window.process}", words)


def incognito_in(
    names: Iterable[str],
    clock: Callable[[], float] = time.monotonic,
    timeout_s: float = INCOGNITO_TIMEOUT_S,
    max_nodes: int = INCOGNITO_NODES,
) -> bool:
    """True when one of the first `max_nodes` node names carries the incognito mark.
    A walk that fails or outlasts `timeout_s` counts as incognito: when in doubt, private."""
    started = clock()  # before the first node: the first read counts against the limit too
    try:
        for name in islice(names, max_nodes):
            if clock() - started > timeout_s:
                return True
            if name.casefold().rstrip().endswith(INCOGNITO_MARK):
                return True
    except Exception:
        return True
    return False


def boxes_to_hide(
    layers: Sequence[Layer], target: Window | None, private: Callable[[Window], bool]
) -> list[Box]:
    """`layers` run front to back. Whole screen (`target` None): the private windows. A window's
    shot: everything in front of `target`, but a click-through overlay only when it is private.
    shortcut: menus and dialogs of the same app above it are covered too, upgrade (owned windows
    shown) if the user needs them."""
    if target is not None and all(layer.window.handle != target.handle for layer in layers):
        raise ValueError("the target window is not among the layers")
    boxes: list[Box] = []
    for layer in layers:
        if target is not None and layer.window.handle == target.handle:
            break
        if private(layer.window) or (target is not None and not layer.click_through):
            boxes.append(layer.box)
    return boxes


def touching(boxes: Sequence[Box], area: Box) -> list[Box]:
    """The boxes that share at least one pixel with `area` (a box that only touches its edge
    does not)."""
    left, top, right, bottom = area
    return [b for b in boxes if b[0] < right and b[2] > left and b[1] < bottom and b[3] > top]


def black_out(image: Any, boxes: Sequence[Box], origin: tuple[int, int]) -> Any:
    """A copy of the PIL `image` with black rectangles; `boxes` are in screen coordinates and
    `origin` is the screen position of the image's top left corner. Clipped at the edges."""
    from PIL import ImageDraw

    result = image.copy()
    draw = ImageDraw.Draw(result)
    ox, oy = origin
    for left, top, right, bottom in boxes:
        # Pillow includes the end pixel of a rectangle: the box ends one pixel before `right`.
        draw.rectangle((left - ox, top - oy, right - ox - 1, bottom - oy - 1), fill="black")
    return result

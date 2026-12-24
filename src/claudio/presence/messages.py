"""What Claudio tells the graphics: one JSON object a line, on its standard input. A line it
does not understand is skipped, so an older graphics never stops a newer Claudio."""

from __future__ import annotations

import json
import logging
import math
import queue
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, TypeVar

from claudio.presence.mood import STATES
from claudio.presence.palette import PALETTES
from claudio.presence.shape import SHAPES

log = logging.getLogger(__name__)

T = TypeVar("T")

SIZES = ("hidden", "small", "normal", "big")  # of the bar, one step apart
WIDTHS = (25, 55)  # of the wide bar, the least and the most: percent of the screen's width
HEIGHTS = (25, 88)  # of the panel under it, of the screen's height: the taskbar stays in sight


@dataclass(frozen=True)
class StateIs:
    state: str
    text: str = ""  # words for the bar in place of the usual ones, like the question heard
    # What is left of the listening session, the line under the bar: told when it starts and when
    # it ends (0). None: as it was.
    left_s: float | None = None
    words: str = ""  # like `text`, but no sentence of his or Claudio's: it does not stay at rest


@dataclass(frozen=True)
class Say:
    text: str
    in_s: float  # when it will be heard: the loudspeaker is late


@dataclass(frozen=True)
class Word:
    """The word being heard now. It says all there is to know: one that gets lost, or a graphics
    that starts half way, leaves nothing wrong."""

    text: str  # its sentence
    at: int  # which one of `text.split()`
    ahead: str = ""  # the first words of the next sentence


@dataclass(frozen=True)
class Size:
    size: str = ""
    step: int = 0
    again: bool = False  # the graphics has restarted: nobody is asking for the bar now


@dataclass(frozen=True)
class Photo:
    on: bool


@dataclass(frozen=True)
class Style:
    color: str  # of palette.py
    shape: str  # of shape.py
    wide: int = 38  # of the wide bar and its panel, see WIDTHS
    high: float = 56  # of the panel, see HEIGHTS


@dataclass(frozen=True)
class Hold:
    """The exact command waits for «confermo»: the wide bar stays over every other window. With a
    number the page has written it, and the graphics says when that one is in sight."""

    on: bool
    number: int = 0


@dataclass(frozen=True)
class Stop:
    pass


Message = StateIs | Say | Word | Size | Style | Photo | Hold | Stop


def checked(value: Any, good: bool) -> Any:
    if not good:
        raise ValueError("campo non valido")
    return value


def as_text(value: Any) -> str:
    return str(checked(value, isinstance(value, str)))


def _seconds(value: Any) -> float:
    number = isinstance(value, int | float) and not isinstance(value, bool)
    return float(checked(value, number and math.isfinite(value) and value >= 0))


def as_bool(value: Any) -> bool:
    return bool(checked(value, isinstance(value, bool)))


def as_number(value: Any) -> int:
    return int(checked(value, type(value) is int and value >= 0))


def _state(fields: dict[str, Any]) -> StateIs:
    state = as_text(fields["state"])
    left_s = _seconds(fields["left_s"]) if "left_s" in fields else None
    text, words = (as_text(fields.get(name, "")) for name in ("text", "words"))
    return StateIs(checked(state, state in STATES), text, left_s, words)


def as_word(fields: dict[str, Any]) -> Word:
    text, at = as_text(fields["text"]), fields["at"]
    number = isinstance(at, int) and not isinstance(at, bool)
    there = checked(at, number and 0 <= at < len(text.split()))
    return Word(text, there, as_text(fields["ahead"]))


def _size(fields: dict[str, Any]) -> Size:
    again = as_bool(fields.get("again", False))
    if "step" in fields:
        return Size(step=checked(fields["step"], fields["step"] in (-1, 1)), again=again)
    return Size(checked(fields["size"], fields["size"] in SIZES), again=again)


def as_style(fields: dict[str, Any]) -> Style:
    color, shape, wide = fields["color"], fields["shape"], fields.get("wide", Style.wide)
    checked(wide, type(wide) is int and WIDTHS[0] <= wide <= WIDTHS[1])
    high = fields.get("high", Style.high)
    checked(high, type(high) in (int, float) and HEIGHTS[0] <= high <= HEIGHTS[1])
    return Style(checked(color, color in PALETTES), checked(shape, shape in SHAPES), wide, high)


_MAKERS: dict[str, Callable[[dict[str, Any]], Message]] = {
    "state": _state,
    "say": lambda fields: Say(as_text(fields["text"]), _seconds(fields["in_s"])),
    "word": as_word,
    "size": _size,
    "style": as_style,
    "photo": lambda fields: Photo(as_bool(fields["on"])),
    "hold": lambda fields: Hold(as_bool(fields["on"]), as_number(fields.get("number", 0))),
    "stop": lambda _: Stop(),
}


def parse(line: bytes) -> Message | None:
    return understand(line, _MAKERS)


def understand(line: bytes, makers: dict[str, Callable[[dict[str, Any]], T]]) -> T | None:
    """The message of a line, by the maker its "do" names. The panel (chat/panel.py) has its own."""
    try:
        fields = json.loads(line)
        return makers[fields["do"]](fields)
    except (ValueError, KeyError, TypeError) as exc:  # never the line: it may hold his words
        log.warning("Messaggio non capito, saltato: %s", type(exc).__name__)
        return None


def read(
    lines: Iterable[bytes], inbox: queue.SimpleQueue[Message], wake: Callable[[], None]
) -> None:
    """Put every message in the inbox. When Claudio ends, in any way, the lines end: `Stop`."""
    for line in lines:
        if (message := parse(line)) is not None:
            inbox.put(message)
            wake()
    inbox.put(Stop())
    wake()

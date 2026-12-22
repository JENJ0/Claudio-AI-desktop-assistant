"""What Claudio tells the graphics: one JSON object a line, on its standard input. A line it
does not understand is skipped, so an older graphics never stops a newer Claudio."""

from __future__ import annotations

import json
import logging
import math
import queue
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from claudio.presence.mood import STATES
from claudio.presence.palette import PALETTES
from claudio.presence.shape import SHAPES

log = logging.getLogger(__name__)

SIZES = ("hidden", "small", "normal", "big")  # of the bar, one step apart


@dataclass(frozen=True)
class StateIs:
    state: str
    text: str = ""  # words for the bar in place of the usual ones, like the question heard
    left_s: float = 0.0  # what is left of the listening session: the line under the bar


@dataclass(frozen=True)
class Say:
    text: str
    in_s: float  # when it will be heard: the loudspeaker is late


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


@dataclass(frozen=True)
class Stop:
    pass


Message = StateIs | Say | Size | Style | Photo | Stop


def _checked(value: Any, good: bool) -> Any:
    if not good:
        raise ValueError("campo non valido")
    return value


def _text(value: Any) -> str:
    return str(_checked(value, isinstance(value, str)))


def _seconds(value: Any) -> float:
    number = isinstance(value, int | float) and not isinstance(value, bool)
    return float(_checked(value, number and math.isfinite(value) and value >= 0))


def _yes_or_no(value: Any) -> bool:
    return bool(_checked(value, isinstance(value, bool)))


def _state(fields: dict[str, Any]) -> StateIs:
    state = _text(fields["state"])
    text, left_s = _text(fields.get("text", "")), _seconds(fields.get("left_s", 0))
    return StateIs(_checked(state, state in STATES), text, left_s)


def _size(fields: dict[str, Any]) -> Size:
    again = _yes_or_no(fields.get("again", False))
    if "step" in fields:
        return Size(step=_checked(fields["step"], fields["step"] in (-1, 1)), again=again)
    return Size(_checked(fields["size"], fields["size"] in SIZES), again=again)


def _style(fields: dict[str, Any]) -> Style:
    color, shape = fields["color"], fields["shape"]
    return Style(_checked(color, color in PALETTES), _checked(shape, shape in SHAPES))


_MAKERS: dict[str, Callable[[dict[str, Any]], Message]] = {
    "state": _state,
    "say": lambda fields: Say(_text(fields["text"]), _seconds(fields["in_s"])),
    "size": _size,
    "style": _style,
    "photo": lambda fields: Photo(_yes_or_no(fields["on"])),
    "stop": lambda _: Stop(),
}


def parse(line: bytes) -> Message | None:
    try:
        fields = json.loads(line)
        return _MAKERS[fields["do"]](fields)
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

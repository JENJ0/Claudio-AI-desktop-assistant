"""`python -m claudio.presence`: the graphics process. Claudio starts it, writes messages on its
standard input (messages.py) and reads its answers, one JSON object a line, from its standard
output. It ends with him: when he goes, in any way, the standard input closes."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import queue
import sys
import threading
import time
from typing import Any

from claudio.presence import win32 as w32
from claudio.presence.bar import Bar
from claudio.presence.brain import Brain
from claudio.presence.desktop import Desktop
from claudio.presence.messages import SIZES, WIDTHS, Message, Style, read
from claudio.presence.palette import PALETTES
from claudio.presence.shape import SHAPES
from claudio.presence.show import Show
from claudio.presence.stage import Stage


def options(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="claudio.presence")
    parser.add_argument("--color", choices=PALETTES, default="ghiaccio")
    parser.add_argument("--shape", choices=SHAPES, default="nucleo")
    parser.add_argument("--wide", type=int, choices=range(WIDTHS[0], WIDTHS[1] + 1), default=38)
    parser.add_argument("--high", type=float, default=Style.high)
    parser.add_argument("--size", choices=SIZES, default="normal")
    parser.add_argument("--fps-rest", type=int, default=15)
    parser.add_argument("--fps-active", type=int, default=30)
    return parser.parse_args(arguments)


def _tell(answer: dict[str, Any]) -> None:
    with contextlib.suppress(OSError):  # Claudio has just gone: the inbox says it too
        print(json.dumps(answer), flush=True)


def _sleep(seconds: float) -> None:
    time.sleep(seconds)
    w32.pump()


def main() -> None:
    chosen = options()
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(message)s")
    w32.user32.SetProcessDpiAwarenessContext(w32.DPI_PER_MONITOR_V2)  # real pixels, not scaled
    inbox: queue.SimpleQueue[Message] = queue.SimpleQueue()
    arguments = (sys.stdin.buffer, inbox, w32.waker())
    threading.Thread(target=read, args=arguments, name="messages", daemon=True).start()
    Show(
        Stage(chosen.size, chosen.fps_rest, chosen.fps_active),
        Desktop(lit=w32.Screen().lit),
        Style(chosen.color, chosen.shape, chosen.wide, chosen.high),
        new_brain=lambda size, style: Brain(size, PALETTES[style.color], style.shape),
        new_bar=lambda screen, style, on_key: Bar(
            screen, PALETTES[style.color].accent, on_key, style.wide, style.high
        ),
        inbox=inbox,
        tell=_tell,
        clock=time.perf_counter,
        sleep=_sleep,
        idle=w32.idle,
    ).run()


if __name__ == "__main__":
    main()

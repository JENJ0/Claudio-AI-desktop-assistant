"""`python -m claudio.chat.panel`: the panel under the wide bar, the page of the chat in a window
without a frame, in a process of its own. Claudio starts it when the bar widens and writes one
JSON object a line on its standard input; it answers the same way. It ends with him: when he
goes, in any way, the standard input closes.

It is born far from the screen and is shown and hidden only by moving it: `show()` of pywebview
activates the window, and would take the keyboard away from what the user is writing."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import sys
import threading
import time
import urllib.parse
from collections.abc import Callable, Iterable
from dataclasses import astuple, dataclass
from pathlib import Path
from typing import Any

from claudio.chat.server import free_port, serve_in_thread
from claudio.chat.store import ChatStore
from claudio.presence import win32 as w32
from claudio.presence.bar import PANEL_HIGH, WIDE
from claudio.presence.messages import (
    Photo,
    Stop,
    as_bool,
    as_style,
    as_text,
    checked,
    understand,
)
from claudio.presence.palette import PALETTES
from claudio.presence.shape import SHAPES

log = logging.getLogger(__name__)

Rect = tuple[int, int, int, int]  # left, top, width, height, in real pixels

AWAY = -20_000  # far from any screen
ROUND = 0.0237  # of its width: the round corners of the foot, like the page's border
END_WAIT_S = 5.0


def panel_command(db: Path, *, color: str, shape: str) -> list[str]:
    command = [sys.executable, "-m", "claudio.chat.panel", "--db", str(db)]
    return [*command, "--color", color, "--shape", shape]


def options(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="claudio.chat.panel")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--color", choices=PALETTES, default="ghiaccio")
    parser.add_argument("--shape", choices=SHAPES, default="nucleo")
    return parser.parse_args(arguments)


# ---------- what Claudio says ----------


@dataclass(frozen=True)
class Place:
    rect: Rect | None  # None: away from the screen


@dataclass(frozen=True)
class Script:
    """A call to one of the functions the page offers (`window.claudio`)."""

    code: str


def _call(function: str, *arguments: str) -> Script:
    return Script(f"claudio.{function}({', '.join(json.dumps(a) for a in arguments)})")


def _place(fields: dict[str, Any]) -> Place:
    rect = fields["rect"]
    if rect is None:
        return Place(None)
    left, top, width, high = (checked(n, isinstance(n, int)) for n in rect)
    return Place((left, top, checked(width, width > 0), checked(high, high > 0)))


_MAKERS: dict[str, Callable[[dict[str, Any]], Place | Script | Photo | Stop]] = {
    "place": _place,
    "say": lambda fields: _call("say", as_text(fields["text"])),
    "command": lambda fields: _call("command", as_text(fields["text"])),
    "style": lambda fields: _call("style", *astuple(as_style(fields))),
    "news": lambda _: _call("news"),
    "photo": lambda fields: Photo(as_bool(fields["on"])),
    "stop": lambda _: Stop(),
}


# ---------- the window ----------


class PanelWindow:
    """What is asked of Windows for the panel's window, from any thread, without waiting."""

    def __init__(self, hwnd: int, user32: Any = w32.user32, gdi32: Any = w32.gdi32) -> None:
        self._hwnd, self._user32, self._gdi32 = hwnd, user32, gdi32

    def prepare(self, size: tuple[int, int]) -> None:
        """Before it is shown: no button on the taskbar, and its real size, away."""
        extra = self._user32.GetWindowLongPtrW(self._hwnd, w32.GWL_EXSTYLE)
        self._user32.SetWindowLongPtrW(self._hwnd, w32.GWL_EXSTYLE, extra | w32.WS_EX_TOOLWINDOW)
        self.place((AWAY, AWAY, *size))

    def place(self, rect: Rect | None) -> None:
        flags = w32.SWP_NOACTIVATE | w32.SWP_ASYNCWINDOWPOS
        if rect is None:
            rect, flags = (AWAY, AWAY, 0, 0), flags | w32.SWP_NOSIZE
        else:
            self._round_foot(rect[2], rect[3])
        self._user32.SetWindowPos(self._hwnd, w32.HWND_TOPMOST, *rect, flags)

    def let_type(self) -> None:
        """From now on a click in the box gives it the keyboard, like any window."""
        extra = self._user32.GetWindowLongPtrW(self._hwnd, w32.GWL_EXSTYLE)
        self._user32.SetWindowLongPtrW(self._hwnd, w32.GWL_EXSTYLE, extra & ~w32.WS_EX_NOACTIVATE)

    def leave_photo(self, out: bool) -> None:
        how = w32.WDA_EXCLUDEFROMCAPTURE if out else w32.WDA_NONE
        if not self._user32.SetWindowDisplayAffinity(self._hwnd, how):
            log.warning("Pannello: Windows non lo toglie dalle foto")

    def _round_foot(self, width: int, high: int) -> None:
        radius = int(width * ROUND)
        corners = (0, -radius, width + 1, high + 1)  # those of the top stay above the window
        region = self._gdi32.CreateRoundRectRgn(*corners, 2 * radius, 2 * radius)
        self._user32.SetWindowRgn(self._hwnd, region, True)  # from here the region is Windows'


class Panel:
    """Between Claudio's lines and the page. What comes before the page is ready waits."""

    def __init__(self, tell: Callable[[dict[str, Any]], None]) -> None:
        self._tell = tell
        self._page: Any = None  # the pywebview window
        self._window: PanelWindow | None = None
        self.ready = threading.Event()  # the page has shown the conversation
        self._waiting: list[Place | Script | Photo] = []
        self._lock = threading.Lock()  # one message at a time, in order

    def meet(self, page: Any, window: PanelWindow) -> None:
        self._page, self._window = page, window

    def hear(self, lines: Iterable[bytes]) -> None:
        """Claudio's lines; it returns when he wants the panel closed, or is no more. It never
        stops reading: the end must be heard even while the page loads."""
        for line in lines:
            if not self.take(line):
                break
        if self._window:
            self._window.place(None)  # out of sight at once: closing takes a second

    def take(self, line: bytes) -> bool:
        """False when it was the last one: `stop`."""
        message = understand(line, _MAKERS)
        if isinstance(message, Stop):
            return False
        if message is not None:
            with self._lock:
                if self.ready.is_set():
                    self._do(message)
                else:
                    self._waiting.append(message)
        return True

    def from_page(self, said: dict[str, Any]) -> None:
        if "ready" in said:
            with self._lock:
                if not self.ready.is_set():
                    self._become_ready()
        self._tell(said)

    def _become_ready(self) -> None:
        assert self._window
        self._page.focus = True  # or pywebview puts the bit back at every activation
        self._window.let_type()
        self.ready.set()
        for message in self._waiting:
            self._do(message)
        self._waiting.clear()

    def _do(self, message: Place | Script | Photo) -> None:
        assert self._window
        match message:
            case Place(rect):
                self._window.place(rect)
            case Photo(on):
                self._window.leave_photo(on)
                if on:
                    self._tell({"done": "photo"})
            case Script(code):
                try:
                    self._page.run_js(code)
                except Exception as exc:  # whatever it is, the next line must still be heard
                    log.warning("Pannello: la pagina non risponde (%s)", type(exc).__name__)


# ---------- the process ----------


def _teller() -> Callable[[dict[str, Any]], None]:
    """Answers come from more than one thread: each line goes out whole."""
    lock = threading.Lock()

    def tell(answer: dict[str, Any]) -> None:
        with lock, contextlib.suppress(OSError):  # Claudio has just gone: the input says it too
            print(json.dumps(answer), flush=True)

    return tell


def _listen(panel: Panel, page: Any) -> None:
    try:
        panel.hear(sys.stdin.buffer)
        # A browser closed while it is born leaves its folder on the disk.
        panel.ready.wait(END_WAIT_S)
        page.destroy()  # ends `webview.start()` and deletes that folder
    finally:
        time.sleep(END_WAIT_S)
        os._exit(1)  # still here: a browser that does not close must not outlive Claudio


def main() -> None:
    chosen = options()
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(message)s")
    w32.user32.SetProcessDpiAwarenessContext(w32.DPI_PER_MONITOR_V2)  # the bar's own pixels
    import webview  # Windows only, and slow to load

    panel, port = Panel(_teller()), free_port()
    serve_in_thread(ChatStore(chosen.db), port, on_panel=panel.from_page)
    asked = urllib.parse.urlencode({"panel": 1, "color": chosen.color, "shape": chosen.shape})
    page = webview.create_window(
        "Claudio",
        f"http://127.0.0.1:{port}/?{asked}",
        x=AWAY,
        y=AWAY,
        frameless=True,
        easy_drag=False,
        shadow=False,
        focus=False,
        on_top=True,
        text_select=True,
        background_color="#060a11",
    )
    assert page is not None

    def born() -> None:
        native: Any = page.native
        window = PanelWindow(int(native.Handle.ToInt64()))
        width, high = (w32.user32.GetSystemMetrics(i) for i in (0, 1))
        window.prepare((int(width * WIDE["big"]), int(high * PANEL_HIGH)))
        panel.meet(page, window)

    page.events.before_show += born
    threading.Thread(target=_listen, args=(panel, page), name="claudio", daemon=True).start()
    webview.start(gui="edgechromium")


if __name__ == "__main__":
    main()

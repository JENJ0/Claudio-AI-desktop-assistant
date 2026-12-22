"""`python -m claudio.chat.panel`: the panel under the wide bar, the page of the chat in a window
without a frame, in a process of its own. Claudio starts it when the bar widens and writes one
JSON object a line on its standard input; it answers the same way. It ends with him: when he
goes, in any way, the standard input closes.

It must never take the keyboard away from what the user is writing. So it is born far from the
screen, without ever coming to the front (`_quiet_form`), it is shown and hidden only by moving
it (`show()` of pywebview would activate it), and only a click keeps it in front (`in_front`)."""

from __future__ import annotations

import argparse
import contextlib
import ctypes as C
import json
import logging
import os
import sys
import threading
import urllib.parse
from collections.abc import Callable, Iterable
from ctypes import wintypes as W
from dataclasses import astuple, dataclass
from pathlib import Path
from typing import Any

from claudio.chat.server import free_port, serve_in_thread
from claudio.chat.store import ChatStore
from claudio.presence import WINDOW_CLASS
from claudio.presence import win32 as w32
from claudio.presence.bar import PANEL_HIGH
from claudio.presence.messages import (
    WIDTHS,
    Photo,
    Stop,
    as_bool,
    as_style,
    as_text,
    as_word,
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


def options(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="claudio.chat.panel")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--color", choices=PALETTES, default="ghiaccio")
    parser.add_argument("--shape", choices=SHAPES, default="nucleo")
    parser.add_argument("--wide", type=int, choices=range(WIDTHS[0], WIDTHS[1] + 1), default=38)
    return parser.parse_args(arguments)


# ---------- what Claudio says ----------


@dataclass(frozen=True)
class Place:
    rect: Rect | None  # None: away from the screen


@dataclass(frozen=True)
class Script:
    """A call to one of the functions the page offers (`window.claudio`)."""

    code: str


def _call(function: str, *arguments: str | int | list[str]) -> Script:
    return Script(f"claudio.{function}({', '.join(json.dumps(a) for a in arguments)})")


def _place(fields: dict[str, Any]) -> Place:
    rect = fields["rect"]
    if rect is None:
        return Place(None)
    left, top, width, high = (checked(n, isinstance(n, int)) for n in rect)
    return Place((left, top, checked(width, width > 0), checked(high, high > 0)))


def _word(fields: dict[str, Any]) -> Script:
    word = as_word(fields)
    return _call("word", word.text.split(), word.at, word.ahead.split())


_MAKERS: dict[str, Callable[[dict[str, Any]], Place | Script | Photo | Stop]] = {
    "place": _place,
    "say": lambda fields: _call("say", as_text(fields["text"])),
    "word": _word,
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
        """Before it is shown: no button on the taskbar, and its real size, away. Marked as
        ours: it leaves the pictures for Claude, so nothing in them may be hidden for it. Out of
        them from birth: one may be taken while it opens, and Claudio says when it is over."""
        self._user32.SetPropW(self._hwnd, WINDOW_CLASS, 1)
        self.leave_photo(True)
        extra = self._user32.GetWindowLongPtrW(self._hwnd, w32.GWL_EXSTYLE)
        extra = extra & ~w32.WS_EX_APPWINDOW | w32.WS_EX_TOOLWINDOW
        self._user32.SetWindowLongPtrW(self._hwnd, w32.GWL_EXSTYLE, extra)
        self.place((AWAY, AWAY, *size))

    def place(self, rect: Rect | None) -> None:
        """In front of the other windows, until one of them is clicked (like `Sheet.to_top`).
        None: away from the screen, and without the keyboard if it had it."""
        flags = w32.SWP_NOACTIVATE | w32.SWP_ASYNCWINDOWPOS
        if rect is None:
            rect, flags = (AWAY, AWAY, 0, 0), flags | w32.SWP_NOSIZE
        else:
            self._round_foot(rect[2], rect[3])
        for where in (w32.HWND_TOPMOST, w32.HWND_NOTOPMOST):
            self._user32.SetWindowPos(self._hwnd, where, *rect, flags)
        if flags & w32.SWP_NOSIZE and self._user32.GetForegroundWindow() == self._hwnd:
            self._leave_front()

    def hide(self) -> None:
        """For good. If it had the keyboard, Windows gives it back to the window of before."""
        self._user32.ShowWindowAsync(self._hwnd, w32.SW_HIDE)

    def let_type(self) -> None:
        """From now on a click in the box gives it the keyboard, like any window."""
        extra = self._user32.GetWindowLongPtrW(self._hwnd, w32.GWL_EXSTYLE)
        self._user32.SetWindowLongPtrW(self._hwnd, w32.GWL_EXSTYLE, extra & ~w32.WS_EX_NOACTIVATE)

    def in_front(self) -> bool:
        """True after a click. Else the window in front has closed, and Windows goes back to the
        last one used, even with WS_EX_NOACTIVATE.
        shortcut: a finger may not move the pointer, check it if CLAUDIO gets a touch screen."""
        pointer, box = W.POINT(), W.RECT()
        self._user32.GetCursorPos(C.byref(pointer))
        self._user32.GetWindowRect(self._hwnd, C.byref(box))
        if box.left <= pointer.x < box.right and box.top <= pointer.y < box.bottom:
            return True
        self._leave_front()
        return False

    def _leave_front(self) -> None:
        """Windows refuses to be told who comes next; hidden for a moment (6 ms), it chooses."""
        self._user32.ShowWindowAsync(self._hwnd, w32.SW_HIDE)
        self._user32.ShowWindowAsync(self._hwnd, w32.SW_SHOWNA)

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
        self._run: Callable[[str], None] = lambda _code: None
        self.ready = threading.Event()  # the page has shown the conversation
        self._waiting: list[Place | Script | Photo] = []
        self._lock = threading.Lock()  # one message at a time, in order

    def meet(self, page: Any, window: PanelWindow, run: Callable[[str], None]) -> None:
        self._page, self._window, self._run = page, window, run

    def hear(self, lines: Iterable[bytes]) -> None:
        """Claudio's lines; it returns when he wants the panel closed, or is no more. It never
        stops reading: the end must be heard even while the page loads."""
        for line in lines:
            if not self.take(line):
                break
        with self._lock:
            self._waiting.clear()  # ready only now, it must not show up
        if self._window:
            self._window.hide()  # at once: closing takes a second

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
                    if isinstance(message, Place):  # only the last one: it must not flash
                        self._waiting = [m for m in self._waiting if not isinstance(m, Place)]
                    self._waiting.append(message)
        return True

    def activated(self) -> None:
        """Windows has put it in front of the others: the bar over it has to follow."""
        assert self._window
        if self._window.in_front():
            self._tell({"front": True})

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
                self._do(Script(f"claudio.seen({json.dumps(rect is not None)})"))
                self._window.place(rect)
            case Photo(on):
                self._window.leave_photo(on)
                if on:
                    self._tell({"done": "photo"})
            case Script(code):
                try:
                    self._run(code)
                except Exception as exc:  # whatever it is, the next line must still be heard
                    _no_answer(exc)


# ---------- the process ----------


def _no_answer(exc: Exception) -> None:  # never the script: it holds his words
    log.warning("Pannello: la pagina non risponde (%s)", type(exc).__name__)


def script_runner(form: Any, action: Callable[[Callable[[], None]], Any]) -> Callable[[str], None]:
    """Runs a script in the page of pywebview's `form`, in order, without waiting. Its own
    `run_js` waits for an answer that never comes when the script fails, and the thread that
    hears Claudio with it. `action` makes .NET's `Action` of a function."""

    def run(code: str) -> None:
        def on_its_thread() -> None:
            try:
                form.webview.ExecuteScriptAsync(code)
            except Exception as exc:  # unheard, .NET would open a dialog
                _no_answer(exc)

        form.BeginInvoke(action(on_its_thread))

    return run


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
    finally:
        # Armed first: a browser that does not close must not outlive Claudio, nor hold us here.
        force = threading.Timer(END_WAIT_S, os._exit, (1,))
        force.daemon = True
        force.start()
        page.destroy()  # ends `webview.start()` and deletes that folder


def _quiet_form() -> None:
    """Windows gives the front to a new window in three places of pywebview, whatever its
    `focus` says: the minimum size (kept at zero by `main`), `TopMost`, set even to False, and
    `Show`. Refusing it later is worse: the front is taken from the others and nobody has it."""
    from webview.platforms.winforms import BrowserView

    class QuietForm(BrowserView.BrowserForm):
        TopMost = property(lambda self: False, lambda self, value: None)  # `place` puts it on top

        def __init__(self, *arguments: Any) -> None:
            super().__init__(*arguments)
            # What gets the keyboard when a click brings it to the front. Left to choose, the
            # form enters the page as Tab does: on the lens, not in the box that was clicked.
            self.ActiveControl = self.webview

        def Show(self) -> None:
            w32.user32.ShowWindow(int(self.Handle.ToInt64()), w32.SW_SHOWNOACTIVATE)
            self.shown.set()

    BrowserView.BrowserForm = QuietForm  # type: ignore[misc]


def main() -> None:
    chosen = options()
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(message)s")
    w32.user32.SetProcessDpiAwarenessContext(w32.DPI_PER_MONITOR_V2)  # the bar's own pixels
    # The page is on this PC: looking for the network's proxy held it back by a second, 6 times
    # out of 9 (22/12).
    os.environ["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"] = "--no-proxy-server"
    import webview  # Windows only, and slow to load

    _quiet_form()
    panel, port = Panel(_teller()), free_port()
    serve_in_thread(ChatStore(chosen.db), port, on_panel=panel.from_page)
    style = {"color": chosen.color, "shape": chosen.shape, "wide": chosen.wide}
    asked = urllib.parse.urlencode({"panel": 1, **style})
    page = webview.create_window(
        "Claudio",
        f"http://127.0.0.1:{port}/?{asked}",
        x=AWAY,
        y=AWAY,
        min_size=(0, 0),  # see `_quiet_form`
        frameless=True,
        easy_drag=False,
        shadow=False,
        focus=False,
        text_select=True,
        background_color="#060a11",
    )
    assert page is not None

    def born() -> None:
        from System import Action

        native: Any = page.native
        window = PanelWindow(int(native.Handle.ToInt64()))
        width, high = (w32.user32.GetSystemMetrics(i) for i in (0, 1))
        window.prepare((width * chosen.wide // 100, int(high * PANEL_HIGH)))
        native.Activated += lambda *_: native.BeginInvoke(Action(panel.activated))
        panel.meet(page, window, script_runner(native, Action))

    page.events.before_show += born
    threading.Thread(target=_listen, args=(panel, page), name="claudio", daemon=True).start()
    webview.start(gui="edgechromium")


if __name__ == "__main__":
    main()

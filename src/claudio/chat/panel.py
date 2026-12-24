"""`python -m claudio.chat.panel`: the panel under the wide bar, the page of the chat in a window
without a frame, in a process of its own. Claudio starts it when the bar widens and writes one
JSON object a line on its standard input; it answers the same way. It ends with him: when he
goes, in any way, the standard input closes.

It must never take the keyboard away from what the user is writing. So it is born far from the
screen, without ever coming to the front (`_quiet_form`), it is shown and hidden only by moving
it (`show()` of pywebview would activate it), and only a click, or choosing it among the open
windows (Alt+Tab, Win+Tab, the taskbar), keeps it in front (`Panel.activated`)."""

from __future__ import annotations

import argparse
import contextlib
import ctypes as C
import json
import logging
import math
import os
import sys
import threading
import time
import urllib.parse
from collections.abc import Callable, Iterable
from ctypes import wintypes as W
from dataclasses import asdict, astuple, dataclass
from pathlib import Path
from typing import Any

from claudio.chat.server import free_port, serve_in_thread
from claudio.chat.store import ChatStore
from claudio.presence import APP_ID, WINDOW_CLASS
from claudio.presence import win32 as w32
from claudio.presence.desktop import Fronts
from claudio.presence.messages import (
    WIDTHS,
    Photo,
    Stop,
    Style,
    as_bool,
    as_number,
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
CLICK_WAIT_S = 0.7  # from a click in the page to the word of it: 5-20 ms with the PC at rest
CHOICE_S = 0.15  # for a window that is closing to be gone: only then he has chosen this one
BRIEFLY_S = 5.0  # away for less, he is still writing here: the Start menu, a picture of the screen
MOUSE = (w32.VK_LBUTTON, w32.VK_RBUTTON, w32.VK_MBUTTON)


def options(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="claudio.chat.panel")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--color", choices=PALETTES, default="ghiaccio")
    parser.add_argument("--shape", choices=SHAPES, default="nucleo")
    parser.add_argument("--wide", type=int, choices=range(WIDTHS[0], WIDTHS[1] + 1), default=38)
    parser.add_argument("--high", type=float, default=Style.high)
    return parser.parse_args(arguments)


# ---------- what Claudio says ----------


@dataclass(frozen=True)
class Place:
    rect: Rect | None  # None: away from the screen
    after: int = 0  # the bar's window, to be right behind
    listed: bool = True  # among the open windows, for Alt+Tab: the chat is open


@dataclass(frozen=True)
class Script:
    """A call to one of the functions the page offers (`window.claudio`)."""

    code: str


def _call(function: str, *arguments: str | int | list[str]) -> Script:
    return Script(f"claudio.{function}({', '.join(json.dumps(a) for a in arguments)})")


def _place(fields: dict[str, Any]) -> Place:
    rect = fields["rect"]
    if rect is None:
        return Place(None, listed=as_bool(fields.get("listed", False)))
    left, top, width, high = (checked(n, isinstance(n, int)) for n in rect)
    after = checked(fields["after"], type(fields["after"]) is int)
    return Place((left, top, checked(width, width > 0), checked(high, high > 0)), after)


def _word(fields: dict[str, Any]) -> Script:
    word = as_word(fields)
    return _call("word", word.text.split(), word.at, word.ahead.split())


_MAKERS: dict[str, Callable[[dict[str, Any]], Place | Script | Photo | Stop]] = {
    "place": _place,
    "say": lambda fields: _call("say", as_text(fields["text"])),
    "word": _word,
    "heard": lambda fields: _call("heard", as_text(fields["text"])),
    "command": lambda fields: _call(
        "command", as_text(fields["text"]), as_number(fields["number"])
    ),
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
        self.fronts = Fronts(hwnd, user32)
        self._listed = False
        self._after = 0  # the bar's window: it is she who goes over the others, or under
        self._width = 0  # away from the screen
        self._dragged = 0  # the height he is giving it with the mouse, that no place undoes

    def prepare(self, size: tuple[int, int]) -> None:
        """Before it is shown: no button on the taskbar, and its real size, away. Marked as
        ours: it leaves the pictures for Claude, so nothing in them may be hidden for it. Out of
        them from birth: one may be taken while it opens, and Claudio says when it is over."""
        self._user32.SetPropW(self._hwnd, WINDOW_CLASS, 1)
        self.leave_photo(True)
        extra = self._user32.GetWindowLongPtrW(self._hwnd, w32.GWL_EXSTYLE)
        extra = extra & ~w32.WS_EX_APPWINDOW | w32.WS_EX_TOOLWINDOW
        self._user32.SetWindowLongPtrW(self._hwnd, w32.GWL_EXSTYLE, extra)
        self._round_foot(*size)
        self._set(None, (AWAY, AWAY, *size), w32.SWP_NOZORDER)

    def _list(self, on: bool) -> None:
        """Among the open windows (Alt+Tab, Win+Tab, the taskbar), or not. Windows looks at the
        style only when a window is hidden or shown, so each step must be over before the next."""
        if on == self._listed:
            return
        # Again: the mark alone tells the rest of Claudio not to write in it, nor to close it.
        if on and not self._user32.SetPropW(self._hwnd, WINDOW_CLASS, 1):
            log.warning("Pannello: senza il suo marchio resta fuori da Alt+Tab")
            return
        self._listed = on
        self._user32.ShowWindow(self._hwnd, w32.SW_HIDE)
        extra = self._user32.GetWindowLongPtrW(self._hwnd, w32.GWL_EXSTYLE)
        extra = extra & ~w32.WS_EX_TOOLWINDOW if on else extra | w32.WS_EX_TOOLWINDOW
        self._user32.SetWindowLongPtrW(self._hwnd, w32.GWL_EXSTYLE, extra)
        self._user32.ShowWindow(self._hwnd, w32.SW_SHOWNA)

    def place(self, rect: Rect | None, after: int = 0, listed: bool = True) -> None:
        """Under the bar, and among the other windows right behind hers, `after`: on top of
        everything if she is. None: away, and without the keyboard if it had it.

        It goes up as she does (`Sheet.to_top`), over them all and then back behind her: asked only
        to be behind her, Windows once moved it and left it under two windows (23/12). Whether it
        has worked, the graphics sees (`Desktop.between`)."""
        if rect is None:
            self._width = self._dragged = 0
            self._set(None, (AWAY, AWAY, 0, 0), w32.SWP_NOSIZE | w32.SWP_NOZORDER)
            self._list(listed)
            if self.has_keyboard:
                self.leave_front()
            return
        self._list(True)
        if self.fronts.away:  # no place would bring it back
            self._user32.ShowWindowAsync(self._hwnd, w32.SW_HIDE)
            self._user32.ShowWindowAsync(self._hwnd, w32.SW_SHOWNOACTIVATE)
        left, top, self._width, high = rect
        self._after, high = after, self._dragged or high
        self._round_foot(self._width, high)
        still = w32.SWP_NOSIZE | w32.SWP_NOMOVE
        self._set(w32.HWND_NOTOPMOST, (0, 0, 0, 0), still)  # or it may be deaf to the next one
        self._set(w32.HWND_TOPMOST, (0, 0, 0, 0), still)
        self._set(after, (left, top, self._width, high))

    def stretch(self, percent: float) -> None:
        """He is dragging its foot, to this much of the screen's height. At once and by itself: the
        bar hears it when he lets go."""
        if not self._width:  # closed meanwhile
            return
        self._dragged = int(self._user32.GetSystemMetrics(1) * percent / 100)
        self._round_foot(self._width, self._dragged)
        size = (0, 0, self._width, self._dragged)
        self._set(None, size, w32.SWP_NOMOVE | w32.SWP_NOZORDER)

    def let_go(self) -> None:
        self._dragged = 0

    def _set(self, after: int | None, rect: Rect, flags: int = 0) -> None:
        flags |= w32.SWP_NOACTIVATE | w32.SWP_ASYNCWINDOWPOS
        self._user32.SetWindowPos(self._hwnd, after, *rect, flags)

    def hide(self) -> None:
        """For good. If it had the keyboard, Windows gives it back to the window of before."""
        self._user32.ShowWindowAsync(self._hwnd, w32.SW_HIDE)

    def let_type(self) -> None:
        """From now on a click in the box gives it the keyboard, like any window."""
        extra = self._user32.GetWindowLongPtrW(self._hwnd, w32.GWL_EXSTYLE)
        self._user32.SetWindowLongPtrW(self._hwnd, w32.GWL_EXSTYLE, extra & ~w32.WS_EX_NOACTIVATE)

    @property
    def has_keyboard(self) -> bool:
        return bool(self._user32.GetForegroundWindow() == self._hwnd)

    def pressed(self) -> bool:
        """Is a button of the mouse down, now? Whether one was a moment ago cannot be known:
        Windows tells it once, to the first who asks, and the graphics asks all the time."""
        return any(self._user32.GetAsyncKeyState(key) < 0 for key in MOUSE)

    def pointed(self) -> bool:
        """Is the pointer over its place?
        shortcut: a finger may not move the pointer, check it if CLAUDIO gets a touch screen."""
        pointer, box = W.POINT(), W.RECT()
        self._user32.GetCursorPos(C.byref(pointer))
        self._user32.GetWindowRect(self._hwnd, C.byref(box))
        inside = box.left <= pointer.x < box.right and box.top <= pointer.y < box.bottom
        return bool(inside)

    def leave_front(self) -> None:
        """Windows refuses to be told who comes next; hidden for a moment (6 ms), it chooses.
        Shown again it is over every other window: back behind the bar. Never from the window's
        own thread: there the last order is carried out at once, before the other two."""
        self._user32.ShowWindowAsync(self._hwnd, w32.SW_HIDE)
        self._user32.ShowWindowAsync(self._hwnd, w32.SW_SHOWNA)
        if self._after:
            self._set(self._after, (0, 0, 0, 0), w32.SWP_NOSIZE | w32.SWP_NOMOVE)

    def leave_photo(self, out: bool) -> None:
        how = w32.WDA_EXCLUDEFROMCAPTURE if out else w32.WDA_NONE
        if not self._user32.SetWindowDisplayAffinity(self._hwnd, how):
            log.warning("Pannello: Windows non lo toglie dalle foto")

    def _round_foot(self, width: int, high: int) -> None:
        radius = int(width * ROUND)
        corners = (0, -radius, width + 1, high + 1)  # those of the top stay above the window
        region = self._gdi32.CreateRoundRectRgn(*corners, 2 * radius, 2 * radius)
        self._user32.SetWindowRgn(self._hwnd, region, True)  # from here the region is Windows'


def _later(seconds: float, action: Callable[[], None]) -> None:
    timer = threading.Timer(seconds, action)
    timer.daemon = True
    timer.start()


class Panel:
    """Between Claudio's lines and the page. What comes before the page is ready waits."""

    def __init__(
        self,
        tell: Callable[[dict[str, Any]], None],
        clock: Callable[[], float] = time.monotonic,
        later: Callable[[float, Callable[[], None]], None] = _later,
    ) -> None:
        self._tell, self._clock, self._later = tell, clock, later
        self._clicked = self._left = -math.inf  # when the page was; when the keyboard went
        self._kept = False  # the keyboard, the last time it came, was for him to write here
        self._page: Any = None  # the pywebview window
        self._window: PanelWindow | None = None
        self._run: Callable[[str], None] = lambda _code: None
        self.ready = threading.Event()  # the page has shown the conversation
        self._waiting: list[Place | Script | Photo] = []
        self._lock = threading.Lock()  # one message at a time, in order
        self.ending = False

    def meet(self, page: Any, window: PanelWindow, run: Callable[[str], None]) -> None:
        self._page, self._window, self._run = page, window, run

    def hear(self, lines: Iterable[bytes]) -> None:
        """Claudio's lines; it returns when he wants the panel closed, or is no more. It never
        stops reading: the end must be heard even while the page loads."""
        for line in lines:
            if not self.take(line):
                break
        self.ending = True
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
        """Windows has given it the keyboard. By a click, or chosen among the open windows; or the
        window in front has closed, and Windows goes on to the next in line or back to the last one
        used, even with WS_EX_NOACTIVATE: then what he writes must not end up in the box, unless he
        was writing there a moment ago."""
        assert self._window
        now, here = self._clock(), self._window.pointed()
        back = self._kept and now - self._left < BRIEFLY_S
        # A window closes when its button is let go: with one down, the click is for this one.
        clicked = now - self._clicked < CLICK_WAIT_S or (here and self._window.pressed())
        self._kept = back or clicked
        fronts = self._window.fronts
        if clicked:
            return
        if fronts.chosen:
            self._later(CHOICE_S, self._if_chosen)
        elif back:
            return
        elif here and not fronts.gone:  # clicked, or only left there: the page knows
            self._later(CLICK_WAIT_S, self._unless_clicked)
        else:
            self._later(0, self._window.leave_front)

    def deactivated(self) -> None:
        assert self._window
        self._left = self._clock()
        self._window.fronts.left()

    def _if_chosen(self) -> None:
        assert self._window
        if self._clock() - self._clicked < CLICK_WAIT_S or not self._window.has_keyboard:
            return
        if not self._window.fronts.chosen:
            if not self._kept:
                self._window.leave_front()
            return
        self._kept = True
        self._tell({"front": True})  # like a click: the bar comes too
        self._tell({"touched": True})

    def _unless_clicked(self) -> None:
        assert self._window
        if not self._kept and self._window.has_keyboard:
            self._window.leave_front()

    def from_page(self, said: dict[str, Any]) -> None:
        if "clicked" in said:
            self._clicked, self._kept = self._clock(), True
            self._tell({"front": True})  # the bar has to follow it over the others
            return
        if "stretch" in said:
            assert self._window
            self._window.stretch(said["stretch"])
            return
        if "style" in said and self._window:
            self._window.let_go()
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
            case Place(rect, after, listed):
                self._do(Script(f"claudio.seen({json.dumps(rect is not None)})"))
                self._window.place(rect, after, listed)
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


def keep_the_page(view: Any, leave: Callable[[int], None] = os._exit) -> None:
    """One page for the whole day. A file dropped on it would be opened in its place, and one that
    has fallen stays an error: the process goes, and Claudio starts another."""
    view.AllowExternalDrop = False

    def fallen(_core: Any, what: Any) -> None:
        if str(what.ProcessFailedKind) in ("RenderProcessExited", "BrowserProcessExited"):
            leave(1)

    def born(_view: Any, how: Any) -> None:
        if how.IsSuccess:
            view.CoreWebView2.ProcessFailed += fallen

    view.CoreWebView2InitializationCompleted += born


def close_only_the_chat(panel: Panel) -> Callable[[Any, Any], None]:
    """For `FormClosing`. The X in the list of the windows, or Alt+F4, does what the page's own
    key does; the process stays. Claudio that ends it, or Windows that shuts down, may."""

    def closing(_form: Any, how: Any) -> None:
        # The second is what .NET calls a WM_CLOSE that comes from outside.
        his = str(how.CloseReason) in ("UserClosing", "TaskManagerClosing")
        if his and not panel.ending:
            how.Cancel = True
            panel.from_page({"close": True})

    return closing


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
            keep_the_page(self.webview)

        def Show(self) -> None:
            w32.user32.ShowWindow(int(self.Handle.ToInt64()), w32.SW_SHOWNOACTIVATE)
            self.shown.set()

    BrowserView.BrowserForm = QuietForm  # type: ignore[misc]


def main() -> None:
    chosen = options()
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(message)s")
    w32.user32.SetProcessDpiAwarenessContext(w32.DPI_PER_MONITOR_V2)  # the bar's own pixels
    w32.name_app(APP_ID)
    # The page is on this PC: looking for the network's proxy held it back by a second, 6 times
    # out of 9 (22/12).
    os.environ["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"] = "--no-proxy-server"
    import webview  # Windows only, and slow to load

    _quiet_form()
    panel, port = Panel(_teller()), free_port()
    serve_in_thread(ChatStore(chosen.db), port, on_panel=panel.from_page)
    style = Style(chosen.color, chosen.shape, chosen.wide, chosen.high)
    asked = urllib.parse.urlencode({"panel": 1, **asdict(style)})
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
        # .NET's own: pythonnet makes it while the program runs, no file has its types.
        from System import Action  # pyright: ignore[reportMissingImports]

        native: Any = page.native
        window = PanelWindow(int(native.Handle.ToInt64()))
        width, high = (w32.user32.GetSystemMetrics(i) for i in (0, 1))
        window.prepare((width * chosen.wide // 100, int(high * chosen.high / 100)))
        native.BeginInvoke(Action(lambda: w32.watch_front(window.fronts.came)))
        native.FormClosing += close_only_the_chat(panel)
        native.Activated += lambda *_: native.BeginInvoke(Action(panel.activated))
        native.Deactivate += lambda *_: panel.deactivated()
        panel.meet(page, window, script_runner(native, Action))

    page.events.before_show += born
    threading.Thread(target=_listen, args=(panel, page), name="claudio", daemon=True).start()
    # Made with his shortcuts; without them, a plain one.
    webview.start(gui="edgechromium", icon=str(chosen.db.parent / "claudio.ico"))


if __name__ == "__main__":
    main()

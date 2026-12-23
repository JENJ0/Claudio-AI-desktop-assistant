"""The brain's place on the screen: behind the desktop icons; and what is in front of it."""

from __future__ import annotations

import ctypes as C
from collections.abc import Callable, Collection
from ctypes import wintypes as W
from typing import Any, NamedTuple

from claudio.presence import WINDOW_CLASS
from claudio.presence import win32 as w32

Rect = tuple[int, int, int, int]  # left, top, right, bottom

SPLIT_DESKTOP = 0x052C  # an undocumented message: Explorer puts icons and wallpaper on two layers
EXPLORER_WAIT_MS = 1000
DESKTOP = ("Progman", "WorkerW")
# In front, over the whole screen, but not a game nor a video: desktop, taskbar, Alt+Tab.
TASKBAR = "Shell_TrayWnd"
SWITCHER = "XamlExplorerHostIslandWindow"  # Alt+Tab and Win+Tab
SHELL = (*DESKTOP, TASKBAR, SWITCHER)
STAGING = "ForegroundStaging"  # in front for an instant, from one window to another
START = "Windows.UI.Core.CoreWindow"  # the Start menu and the search: they go at the first click
GONE_S = 0.5  # after a window has gone, or a click, for what follows to be its doing


class View(NamedTuple):
    visible: bool  # some of the desktop is in sight
    fullscreen: int  # the window in front that takes the whole screen; 0 = none


class Desktop:
    def __init__(
        self,
        api: Any = w32.user32,
        dwm: Any = w32.dwmapi,
        lit: Callable[[], bool] = lambda: True,  # is the screen on?
    ) -> None:
        self._api, self._dwm, self._lit = api, dwm, lit
        # For `turn`, from one time to the next.
        self._held = False  # the left button
        self._before = 0  # the window in front
        self._front, self._seen = 0, 0.0  # the last one of a program, and when it was still there
        self._place: Rect = (0, 0, 0, 0)  # where
        self._next = 0  # whose turn it is after it, for Windows, if that is behind the wide bar
        self._chosen, self._chosen_at = 0, 0.0  # the last one he has clicked in
        self.between: list[str] = []  # what kind of windows: see `covered`
        self.hidden = False

    def size(self) -> tuple[int, int]:
        """The brain's window: one pixel taller than the screen, or Windows takes it for a
        full-screen game and shows its first picture for ever. Asked again every time, because
        resolution and scale can change while it runs."""
        width, height = self._screen()
        return width, height + 1

    def attach(self, hwnd: int) -> bool:
        """Put the window between icons and wallpaper. False while Explorer is not ready."""
        api = self._api
        progman = api.FindWindowW("Progman", None)
        if not progman:
            return False
        api.SendMessageTimeoutW(progman, SPLIT_DESKTOP, 0xD, 1, 0, EXPLORER_WAIT_MS, None)
        icons = api.FindWindowExW(progman, None, "SHELLDLL_DefView", None)
        wallpaper = api.FindWindowExW(progman, None, "WorkerW", None)
        split = api.GetWindowLongPtrW(progman, w32.GWL_EXSTYLE) & w32.WS_EX_NOREDIRECTIONBITMAP
        if not (icons and wallpaper and split):
            return False
        style = api.GetWindowLongPtrW(hwnd, w32.GWL_STYLE) & ~w32.WS_POPUP | w32.WS_CHILD
        extra = api.GetWindowLongPtrW(hwnd, w32.GWL_EXSTYLE) & ~w32.WS_EX_LAYERED
        extra |= w32.WS_EX_NOACTIVATE | w32.WS_EX_TRANSPARENT
        api.SetWindowLongPtrW(hwnd, w32.GWL_STYLE, style)
        api.SetWindowLongPtrW(hwnd, w32.GWL_EXSTYLE, extra)
        if not api.SetParent(hwnd, progman):
            return False
        # Layered only now: before SetParent the window is never shown, and no error says so.
        api.SetWindowLongPtrW(hwnd, w32.GWL_EXSTYLE, extra | w32.WS_EX_LAYERED)
        api.SetLayeredWindowAttributes(hwnd, 0, 255, w32.LWA_ALPHA)
        origin = W.POINT(0, 0)  # Progman covers all the screens: the first one may not start at 0
        api.ScreenToClient(progman, C.byref(origin))
        flags = w32.SWP_NOACTIVATE | w32.SWP_SHOWWINDOW
        return bool(api.SetWindowPos(hwnd, icons, origin.x, origin.y, *self.size(), flags))

    def look(self, own: Collection[int] = ()) -> View:
        """Is some of the desktop in sight, and does the window in front take the whole screen?"""
        front = self._api.GetForegroundWindow()
        if front and front not in own and self._takes_the_screen(front):
            return View(False, front)
        area = W.RECT()
        self._api.SystemParametersInfoW(w32.SPI_GETWORKAREA, 0, C.byref(area), 0)
        left: list[Rect] = [(area.left, area.top, area.right, area.bottom)]

        def visit(hwnd: int, _: int) -> bool:
            nonlocal left
            if hwnd not in own and self._covers(hwnd):
                left = cut(left, self._frame(hwnd))
            return bool(left)  # nothing left to see: stop asking

        self._api.EnumWindows(w32.EnumProc(visit), 0)
        return View(bool(left), 0)

    def covered(self, hwnd: int, place: Rect, by_any: bool) -> bool:
        """Is a window of others over the bar `hwnd` or over its panel, which has our mark,
        somewhere in `place`? One that is always on top counts only `by_any`: a click on his icon
        would not uncover it. `between` is left with those under the bar and over the panel, and
        `hidden` says if the panel cannot be read: the screen is off, one that is not always on top
        is over them, those that are leave nothing of it in sight, or it has not come to its place,
        or is not there at all."""
        others: list[int] = []  # Windows lists them from the top
        above = 0  # how many of them come before the last of ours
        over_bar = 0  # and before the bar
        there = False  # the panel, in its place
        away = False  # or minimized with the others, or on another virtual desktop

        def visit(other: int, _: int) -> bool:
            nonlocal above, over_bar, there, away
            owner = self._api.GetAncestor(other, w32.GA_ROOTOWNER)
            if other == hwnd or self._api.GetPropW(other, WINDOW_CLASS):
                above = len(others)
                over_bar = above if other == hwnd else over_bar
                away = away or (other != hwnd and self._away(other))
                if other != hwnd and self._there(other):
                    there = there or cut([place], self._frame(other)) != [place]
            elif not self._api.GetPropW(owner, WINDOW_CLASS):  # else a list dropped from the panel
                others.append(other)
            return True

        self._api.EnumWindows(w32.EnumProc(visit), 0)
        if self._api.GetForegroundWindow() == self._front:  # else the order has just changed
            self._next = next(filter(self._has_turns, others[above:]), 0)
        self.between = [self._class(h) for h in others[over_bar:above] if self._covers(h)]
        over = any(self._is_over(other, place, False) for other in others[:above])
        left = [place]
        for other in filter(self._covers, others[:above]):
            left = cut(left, self._frame(other))
        self.hidden = over or not there or not left or not self._lit()
        return (
            away
            or over
            or (by_any and any(self._is_over(other, place, True) for other in others[:above]))
        )

    def _is_over(self, hwnd: int, place: Rect, by_any: bool) -> bool:
        if self._class(hwnd) in DESKTOP:  # Win+D: over the windows, that are all still there
            return bool(self._api.IsWindowVisible(hwnd))
        extra = self._api.GetWindowLongPtrW(hwnd, w32.GWL_EXSTYLE)
        if extra & w32.WS_EX_TOPMOST and not by_any:
            return False
        return self._covers(hwnd) and cut([place], self._frame(hwnd)) != [place]

    def turn(self, now: float) -> int | None:
        """What the wide bar has to do to stay in the order he uses the windows in, since the last
        time this was asked. To go right behind a window, the one given: he has clicked in it, and
        it was in use already, so Windows does not bring it over the others. 0, to come over the
        others: the window in front has gone, and the bar was the next. None, nothing.

        A window that was not in use comes up by itself, but for some milliseconds it is in front
        and still behind them all: who goes under it then ends at the bottom.
        shortcut: a launcher that opens with the keyboard the window just behind the bar looks like
        a window that has gone; follow Windows' own events if it happens often."""
        front, before = int(self._api.GetForegroundWindow() or 0), self._before
        if hit := self._hit():
            self._chosen, self._chosen_at = hit, now
        chosen = front == self._chosen and now - self._chosen_at <= GONE_S
        gone = self._front and not self._there(self._front) and now - self._seen <= GONE_S
        its_turn = gone and front and front == self._next and not chosen
        self._before = front
        if gone and not chosen and front and self._api.GetPropW(front, WINDOW_CLASS):
            return None  # Windows' next is the panel, that gives the keyboard back: not over yet
        self._remember(front, now)
        if its_turn:
            return 0
        if not hit or not hit == front == before == self._front:
            return None
        always_over = self._api.GetWindowLongPtrW(hit, w32.GWL_EXSTYLE) & w32.WS_EX_TOPMOST
        return None if always_over else hit

    def _hit(self) -> int:
        """The window in which he has pressed the left button since the last time, or 0."""
        api = self._api
        button = api.GetAsyncKeyState(w32.VK_LBUTTON)
        was, self._held = self._held, button < 0
        if not (button & 1 or (self._held and not was)):
            return 0
        pointer, (left, top, right, bottom) = W.POINT(), self._place
        api.GetCursorPos(C.byref(pointer))
        inside = left <= pointer.x < right and top <= pointer.y < bottom
        if inside and self._front and not self._there(self._front):
            return self._front  # closed by its own button: the pointer is over what was behind
        return int(api.GetAncestor(api.WindowFromPoint(pointer), w32.GA_ROOT) or 0)

    def _remember(self, front: int, now: float) -> None:
        if front and self._api.GetPropW(front, WINDOW_CLASS):
            self._front = 0  # he is using the panel: nobody is over us
        elif front and self._there(front) and self._class(front) not in (*SHELL, START):
            self._front = front
        if self._front and self._there(self._front):
            self._seen, self._place = now, self._frame(self._front)

    def _has_turns(self, hwnd: int) -> bool:
        never = w32.WS_EX_TOOLWINDOW | w32.WS_EX_NOACTIVATE | w32.WS_EX_TOPMOST
        extra = self._api.GetWindowLongPtrW(hwnd, w32.GWL_EXSTYLE)
        return not extra & never and self._covers(hwnd)

    def go_under(self, front: int, own: Collection[int]) -> None:
        """Put the wide bar (`own`) and its panel right behind the window `front`."""
        ours: list[int] = []

        def visit(hwnd: int, _: int) -> bool:
            if hwnd in own or self._api.GetPropW(hwnd, WINDOW_CLASS):
                ours.append(hwnd)
            return True

        self._api.EnumWindows(w32.EnumProc(visit), 0)
        flags = w32.SWP_NOSIZE | w32.SWP_NOMOVE | w32.SWP_NOACTIVATE | w32.SWP_ASYNCWINDOWPOS
        for hwnd in reversed(ours):  # each goes right behind it: the last one stays the highest
            self._api.SetWindowPos(hwnd, front, 0, 0, 0, 0, flags)

    def _screen(self) -> tuple[int, int]:
        return self._api.GetSystemMetrics(0), self._api.GetSystemMetrics(1)

    def _takes_the_screen(self, hwnd: int) -> bool:
        rect, (width, height) = W.RECT(), self._screen()
        self._api.GetWindowRect(hwnd, C.byref(rect))
        whole = rect.left <= 0 and rect.top <= 0 and rect.right >= width and rect.bottom >= height
        title = self._api.GetWindowLongPtrW(hwnd, w32.GWL_STYLE) & w32.WS_CAPTION
        return whole and title != w32.WS_CAPTION and self._class(hwnd) not in SHELL

    def _away(self, hwnd: int) -> bool:
        return bool(self._api.IsWindowVisible(hwnd)) and not self._there(hwnd)

    def _there(self, hwnd: int) -> bool:
        if not self._api.IsWindowVisible(hwnd) or self._api.IsIconic(hwnd):
            return False
        cloaked = W.DWORD()
        self._dwm.DwmGetWindowAttribute(
            hwnd, w32.DWMWA_CLOAKED, C.byref(cloaked), C.sizeof(cloaked)
        )
        return not cloaked.value

    def _covers(self, hwnd: int) -> bool:
        if not self._there(hwnd) or self._class(hwnd) in DESKTOP:
            return False
        # A layered or transparent window may be see-through: it never counts as covering.
        see_through = w32.WS_EX_LAYERED | w32.WS_EX_TRANSPARENT
        return not self._api.GetWindowLongPtrW(hwnd, w32.GWL_EXSTYLE) & see_through

    def _class(self, hwnd: int) -> str:
        name = C.create_unicode_buffer(80)
        self._api.GetClassNameW(hwnd, name, len(name))
        return name.value

    def _frame(self, hwnd: int) -> Rect:
        """What is seen of the window, without its invisible resize border."""
        rect = W.RECT()
        if self._dwm.DwmGetWindowAttribute(
            hwnd, w32.DWMWA_EXTENDED_FRAME_BOUNDS, C.byref(rect), C.sizeof(rect)
        ):
            self._api.GetWindowRect(hwnd, C.byref(rect))
        return rect.left, rect.top, rect.right, rect.bottom


class Fronts:
    """Who was in front before the window `own`. Windows gives it the keyboard when he chooses it
    (Alt+Tab, Win+Tab, its button on the taskbar), and when the one he was using has gone and it
    is the next: it never says which."""

    def __init__(self, own: int, api: Any = w32.user32, dwm: Any = w32.dwmapi) -> None:
        self._own, self._windows = own, Desktop(api, dwm)
        self._kind = ""  # of the last one in front
        self._used = 0  # the last one that is not Windows' own: 0, none or gone since a while

    def came(self, hwnd: int) -> None:
        if hwnd in (0, self._own):
            return
        kind = self._windows._class(hwnd)
        if kind == STAGING:
            return
        if self.gone:
            self._used = 0
        self._kind = kind
        if kind not in (TASKBAR, SWITCHER, START):
            self._used = hwnd

    def left(self) -> None:
        """He was in `own`, and goes elsewhere."""
        self._kind, self._used = "", self._own
        self.came(int(self._windows._api.GetForegroundWindow() or 0))  # told already, at times

    @property
    def away(self) -> bool:
        """`own` is minimized, or on another virtual desktop."""
        return self._windows._away(self._own)

    @property
    def gone(self) -> bool:
        """The one he was using was there a moment ago, and is not any more."""
        return self._used not in (0, self._own) and not self._windows._there(self._used)

    @property
    def chosen(self) -> bool:
        if self._used in (0, self._own):
            return self._kind in (TASKBAR, SWITCHER)
        return self._kind != START and not self.gone


def cut(rects: list[Rect], hole: Rect) -> list[Rect]:
    """What is left of the rectangles once the hole is taken away."""
    hole_left, hole_top, hole_right, hole_bottom = hole
    out: list[Rect] = []
    for left, top, right, bottom in rects:
        inner_left, inner_right = max(left, hole_left), min(right, hole_right)
        inner_top, inner_bottom = max(top, hole_top), min(bottom, hole_bottom)
        if inner_left >= inner_right or inner_top >= inner_bottom:
            out.append((left, top, right, bottom))
            continue
        sides = (
            (left, top, right, inner_top),
            (left, inner_bottom, right, bottom),
            (left, inner_top, inner_left, inner_bottom),
            (inner_right, inner_top, right, inner_bottom),
        )
        out += [r for r in sides if r[0] < r[2] and r[1] < r[3]]
    return out

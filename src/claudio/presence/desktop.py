"""The brain's place on the screen: behind the desktop icons; and what is in front of it."""

from __future__ import annotations

import ctypes as C
from collections.abc import Collection
from ctypes import wintypes as W
from typing import Any, NamedTuple

from claudio.presence import WINDOW_CLASS
from claudio.presence import win32 as w32

Rect = tuple[int, int, int, int]  # left, top, right, bottom

SPLIT_DESKTOP = 0x052C  # an undocumented message: Explorer puts icons and wallpaper on two layers
EXPLORER_WAIT_MS = 1000
DESKTOP = ("Progman", "WorkerW")
# In front, over the whole screen, but not a game nor a video: desktop, taskbar, Alt+Tab.
SHELL = (*DESKTOP, "Shell_TrayWnd", "XamlExplorerHostIslandWindow")
START = "Windows.UI.Core.CoreWindow"  # the Start menu and the search: they go at the first click


class View(NamedTuple):
    visible: bool  # some of the desktop is in sight
    fullscreen: int  # the window in front that takes the whole screen; 0 = none


class Desktop:
    def __init__(self, api: Any = w32.user32, dwm: Any = w32.dwmapi) -> None:
        self._api, self._dwm = api, dwm
        self._held = False  # the left button, when it was last asked about
        self._front = 0  # the window in use then: none of ours, nor of Windows itself
        self._line: list[int] = []  # those behind the wide bar while it was, from the top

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
        would not uncover it."""
        others: list[int] = []  # Windows lists them from the top
        above = 0  # how many of them come before the last of ours

        def visit(other: int, _: int) -> bool:
            nonlocal above
            if other == hwnd or self._api.GetPropW(other, WINDOW_CLASS):
                above = len(others)
            else:
                others.append(other)
            return True

        self._api.EnumWindows(w32.EnumProc(visit), 0)
        if self._api.GetForegroundWindow() == self._front:  # else the order has just changed
            self._line = others[above:]
        return any(self._is_over(other, place, by_any) for other in others[:above])

    def _is_over(self, hwnd: int, place: Rect, by_any: bool) -> bool:
        if self._class(hwnd) in DESKTOP:  # Win+D: over the windows, that are all still there
            return bool(self._api.IsWindowVisible(hwnd))
        extra = self._api.GetWindowLongPtrW(hwnd, w32.GWL_EXSTYLE)
        if extra & w32.WS_EX_TOPMOST and not by_any:
            return False
        return self._covers(hwnd) and cut([place], self._frame(hwnd)) != [place]

    def clicked(self) -> int:
        """The window in front, if it was already when he clicked in it, since the last time this
        was asked; or 0. Only one that comes in front does Windows bring over the others, and by
        itself: for some milliseconds it is in front and still behind them all, and who goes under
        it then ends at the bottom."""
        api = self._api
        front, before = api.GetForegroundWindow(), self._front
        ours = api.GetPropW(front, WINDOW_CLASS)
        if front and not ours and self._class(front) not in (*SHELL, START):
            self._front = front
        button = api.GetAsyncKeyState(w32.VK_LBUTTON)
        was, self._held = self._held, button < 0
        if not (button & 1 or (self._held and not was)):  # pressed since the last call, or now
            return 0
        pointer = W.POINT()
        api.GetCursorPos(C.byref(pointer))
        window = api.GetAncestor(api.WindowFromPoint(pointer), w32.GA_ROOT)
        if not window or ours or not window == front == before:
            return 0
        always_over = api.GetWindowLongPtrW(window, w32.GWL_EXSTYLE) & w32.WS_EX_TOPMOST
        return 0 if always_over or self._class(window) in SHELL else int(window)

    def skipped(self) -> bool:
        """The window in front has been closed or minimized, and Windows has put the next in line
        over the others, the wide bar too: it does not count windows without a button on the
        taskbar. To be asked before `clicked`.
        shortcut: a launcher that closes on the window just behind the bar looks the same; a click
        in it is enough, follow Windows' own events if it happens often."""
        api, front = self._api, self._api.GetForegroundWindow()
        if not self._front or front == self._front or self._there(self._front):
            return False
        if front != next(filter(self._has_turns, self._line), 0):
            return False
        # A window closes when the button is let go: with it down, he has clicked in this one.
        return bool(api.GetAsyncKeyState(w32.VK_LBUTTON) >= 0)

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

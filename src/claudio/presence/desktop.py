"""The brain's place on the screen: behind the desktop icons; and what is in front of it."""

from __future__ import annotations

import ctypes as C
from collections.abc import Collection
from ctypes import wintypes as W
from typing import Any, NamedTuple

from claudio.presence import win32 as w32

Rect = tuple[int, int, int, int]  # left, top, right, bottom

SPLIT_DESKTOP = 0x052C  # an undocumented message: Explorer puts icons and wallpaper on two layers
EXPLORER_WAIT_MS = 1000
DESKTOP = ("Progman", "WorkerW")
# In front, over the whole screen, but not a game nor a video: desktop, taskbar, Alt+Tab.
SHELL = (*DESKTOP, "Shell_TrayWnd", "XamlExplorerHostIslandWindow")


class View(NamedTuple):
    visible: bool  # some of the desktop is in sight
    fullscreen: int  # the window in front that takes the whole screen; 0 = none


class Desktop:
    def __init__(self, api: Any = w32.user32, dwm: Any = w32.dwmapi) -> None:
        self._api, self._dwm = api, dwm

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

    def _screen(self) -> tuple[int, int]:
        return self._api.GetSystemMetrics(0), self._api.GetSystemMetrics(1)

    def _takes_the_screen(self, hwnd: int) -> bool:
        rect, (width, height) = W.RECT(), self._screen()
        self._api.GetWindowRect(hwnd, C.byref(rect))
        whole = rect.left <= 0 and rect.top <= 0 and rect.right >= width and rect.bottom >= height
        title = self._api.GetWindowLongPtrW(hwnd, w32.GWL_STYLE) & w32.WS_CAPTION
        return whole and title != w32.WS_CAPTION and self._class(hwnd) not in SHELL

    def _covers(self, hwnd: int) -> bool:
        api = self._api
        if not api.IsWindowVisible(hwnd) or api.IsIconic(hwnd):
            return False
        # A layered or transparent window may be see-through: it never counts as covering.
        if api.GetWindowLongPtrW(hwnd, w32.GWL_EXSTYLE) & (
            w32.WS_EX_LAYERED | w32.WS_EX_TRANSPARENT
        ):
            return False
        cloaked = W.DWORD()
        self._dwm.DwmGetWindowAttribute(
            hwnd, w32.DWMWA_CLOAKED, C.byref(cloaked), C.sizeof(cloaked)
        )
        return not cloaked.value and self._class(hwnd) not in DESKTOP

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

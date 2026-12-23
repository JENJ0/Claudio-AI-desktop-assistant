"""The brain's place on the screen, on a pretend `user32`: no window is touched."""

from __future__ import annotations

import ctypes as C
import gc
import uuid
import weakref
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from claudio.presence import win32 as w32
from claudio.presence.desktop import Desktop, Fronts, cut
from claudio.presence.win32 import (
    SWP_ASYNCWINDOWPOS,
    SWP_NOACTIVATE,
    SWP_NOMOVE,
    SWP_NOSIZE,
    WS_CAPTION,
    WS_CHILD,
    WS_EX_LAYERED,
    WS_EX_NOACTIVATE,
    WS_EX_NOREDIRECTIONBITMAP,
    WS_EX_TOOLWINDOW,
    WS_EX_TOPMOST,
    WS_EX_TRANSPARENT,
    WS_POPUP,
)

GWL_STYLE, GWL_EXSTYLE = -16, -20
PROGMAN, ICONS, WALLPAPER, BRAIN, OTHER = 1, 2, 3, 10, 20
TASKBAR_H = 72


@dataclass
class Win:
    cls: str
    rect: tuple[int, int, int, int] = (0, 0, 0, 0)
    style: int = WS_CAPTION
    ex: int = 0
    parent: int = 0
    owner: int = 0  # a list that drops down has its window's
    cloaked: bool = False
    visible: bool = True
    iconic: bool = False
    place: tuple[int, ...] = field(default=())


def _raised() -> Win:
    return Win("Progman", (0, 0, 3840, 2160), WS_POPUP, WS_EX_NOREDIRECTIONBITMAP)


class FakeWindows:
    """`user32` and `dwmapi` in one, with the traps found on the real ones on 21/12."""

    def __init__(self) -> None:
        self.screen = (3840, 2160)
        self.origin = (0, 0)  # where the primary screen starts inside Progman
        self.front = PROGMAN
        self.wins: dict[int, Win] = {
            PROGMAN: _raised(),
            ICONS: Win("SHELLDLL_DefView", parent=PROGMAN),
            WALLPAPER: Win("WorkerW", parent=PROGMAN),
            BRAIN: Win("ClaudioPresence", style=WS_POPUP),
        }
        self.unseen: set[int] = set()  # layered before SetParent: never shown, and no error
        self.marked: set[int] = set()  # with our mark: the panel, of another process
        self.button = 0  # what GetAsyncKeyState says of the left one
        self.pointed, self.pointer = 0, (500, 400)  # the window under the pointer, and where
        self.moved: list[tuple[int, ...]] = []

    def GetSystemMetrics(self, what: int) -> int:
        return self.screen[what]

    def FindWindowW(self, cls: str, _title: None) -> int:
        return next((h for h, w in self.wins.items() if w.cls == cls), 0)

    def FindWindowExW(self, parent: int, _after: None, cls: str, _title: None) -> int:
        found = (h for h, w in self.wins.items() if w.cls == cls and w.parent == parent)
        return next(found, 0)

    def SendMessageTimeoutW(self, *_: Any) -> int:
        return 1

    def GetWindowLongPtrW(self, hwnd: int, what: int) -> int:
        return self.wins[hwnd].style if what == GWL_STYLE else self.wins[hwnd].ex

    def SetWindowLongPtrW(self, hwnd: int, what: int, value: int) -> int:
        if what == GWL_STYLE:
            self.wins[hwnd].style = value
        else:
            assert what == GWL_EXSTYLE
            self.wins[hwnd].ex = value
        return 1

    def SetParent(self, hwnd: int, parent: int) -> int:
        self.wins[hwnd].parent = parent
        if self.wins[hwnd].ex & WS_EX_LAYERED:
            self.unseen.add(hwnd)
        return 1

    def SetLayeredWindowAttributes(self, hwnd: int, _key: int, alpha: int, _flags: int) -> int:
        assert self.wins[hwnd].ex & WS_EX_LAYERED
        assert alpha == 255
        return 1

    def ScreenToClient(self, _hwnd: int, point: Any) -> int:
        point._obj.x, point._obj.y = self.origin
        return 1

    def GetAsyncKeyState(self, key: int) -> int:
        assert key == 1
        return self.button

    def GetCursorPos(self, point: Any) -> int:
        point._obj.x, point._obj.y = self.pointer
        return 1

    def WindowFromPoint(self, _point: Any) -> int:
        return self.pointed + 1000  # a button or a page inside it

    def GetAncestor(self, hwnd: int, which: int) -> int:
        if which == 3:  # the owner of all, or itself
            return self.wins[hwnd].owner or hwnd
        assert which == 2
        return hwnd - 1000

    def SetWindowPos(self, hwnd: int, after: int, *place: int) -> int:
        self.moved.append((hwnd, after, place[-1]))
        self.wins[hwnd].place = (after, *place[:4])
        return 1

    def GetForegroundWindow(self) -> int:
        return self.front

    def GetClassNameW(self, hwnd: int, buffer: Any, _size: int) -> int:
        buffer.value = self.wins[hwnd].cls
        return len(buffer.value)

    def GetWindowRect(self, hwnd: int, rect: Any) -> int:
        r = rect._obj
        r.left, r.top, r.right, r.bottom = self.wins[hwnd].rect
        return 1

    def GetPropW(self, hwnd: int, name: str) -> int:
        assert name == "ClaudioPresence"
        return int(hwnd in self.marked)

    def IsWindowVisible(self, hwnd: int) -> bool:
        return self.wins[hwnd].visible

    def IsIconic(self, hwnd: int) -> bool:
        return self.wins[hwnd].iconic

    def SystemParametersInfoW(self, _what: int, _n: int, rect: Any, _save: int) -> int:
        r = rect._obj
        r.left, r.top, r.right, r.bottom = 0, 0, self.screen[0], self.screen[1] - TASKBAR_H
        return 1

    def EnumWindows(self, visit: Any, _param: int) -> int:
        for hwnd, win in list(self.wins.items()):
            if not win.parent and not visit(hwnd, 0):
                return 0
        return 1

    def DwmGetWindowAttribute(self, hwnd: int, what: int, out: Any, _size: int) -> int:
        if what == 14:
            out._obj.value = int(self.wins[hwnd].cloaked)
            return 0
        return -1  # no frame of its own: the plain rectangle is used


@pytest.fixture
def win() -> FakeWindows:
    return FakeWindows()


@pytest.fixture
def desktop(win: FakeWindows) -> Desktop:
    return Desktop(win, win)


def add(win: FakeWindows, rect: tuple[int, int, int, int], **more: Any) -> None:
    win.wins[OTHER] = Win("Notepad", rect, **more)


# ---------- the place behind the icons ----------


def test_layered_only_after_set_parent(desktop: Desktop, win: FakeWindows) -> None:
    win.wins[BRAIN].ex = WS_EX_LAYERED  # even if it was born layered

    assert desktop.attach(BRAIN)

    assert BRAIN not in win.unseen
    assert win.wins[BRAIN].ex & WS_EX_LAYERED
    assert win.wins[BRAIN].ex & WS_EX_TRANSPARENT  # clicks reach the icons
    assert win.wins[BRAIN].parent == PROGMAN
    assert win.wins[BRAIN].style & WS_CHILD
    assert not win.wins[BRAIN].style & WS_POPUP


def test_window_one_pixel_taller(desktop: Desktop, win: FakeWindows) -> None:
    assert desktop.size() == (3840, 2161)
    desktop.attach(BRAIN)
    assert win.wins[BRAIN].place == (ICONS, 0, 0, 3840, 2161)  # right under the icons


def test_primary_screen_that_does_not_start_at_zero(desktop: Desktop, win: FakeWindows) -> None:
    win.origin = (1920, 0)  # a second screen on the left
    desktop.attach(BRAIN)
    assert win.wins[BRAIN].place == (ICONS, 1920, 0, 3840, 2161)


def test_attach_false_without_progman(desktop: Desktop, win: FakeWindows) -> None:
    del win.wins[PROGMAN]  # Explorer is restarting
    assert not desktop.attach(BRAIN)

    win.wins[PROGMAN] = _raised()
    assert desktop.attach(BRAIN)  # and it works again when Explorer is back


def test_attach_false_while_icons_and_wallpaper_are_not_split(
    desktop: Desktop, win: FakeWindows
) -> None:
    del win.wins[WALLPAPER]
    assert not desktop.attach(BRAIN)


def test_size_change_is_reported(desktop: Desktop, win: FakeWindows) -> None:
    desktop.size()
    win.screen = (2560, 1440)
    assert desktop.size() == (2560, 1441)


# ---------- what covers it ----------


def test_empty_desktop_is_in_sight(desktop: Desktop) -> None:
    assert desktop.look() == (True, 0)


def test_maximised_window_covers(desktop: Desktop, win: FakeWindows) -> None:
    add(win, (-8, -8, 3848, 2096))
    win.front = OTHER
    assert desktop.look() == (False, 0)  # covered, but it has a title bar: not full screen


def test_two_halves_cover(desktop: Desktop, win: FakeWindows) -> None:
    add(win, (0, 0, 1920, 2088))
    assert desktop.look().visible
    win.wins[OTHER + 1] = Win("Notepad", (1920, 0, 3840, 2088))
    assert not desktop.look().visible


@pytest.mark.parametrize(
    "not_there", [{"visible": False}, {"iconic": True}, {"cloaked": True}], ids=str
)
def test_window_not_on_screen_does_not_cover(
    desktop: Desktop, win: FakeWindows, not_there: dict[str, bool]
) -> None:
    add(win, (0, 0, 3840, 2160), **not_there)
    assert desktop.look().visible


def test_see_through_window_does_not_cover(desktop: Desktop, win: FakeWindows) -> None:
    add(win, (0, 0, 3840, 2160), ex=WS_EX_LAYERED | WS_EX_TRANSPARENT)
    assert desktop.look().visible


def test_own_windows_do_not_cover(desktop: Desktop, win: FakeWindows) -> None:
    add(win, (0, 0, 3840, 2160))
    assert desktop.look(own={OTHER}).visible


def test_borderless_front_window_is_fullscreen(desktop: Desktop, win: FakeWindows) -> None:
    add(win, (0, 0, 3840, 2160), style=WS_POPUP)
    win.front = OTHER
    assert desktop.look() == (False, OTHER)  # which window, not only "yes"


def test_borderless_window_behind_is_not_fullscreen(desktop: Desktop, win: FakeWindows) -> None:
    add(win, (0, 0, 3840, 2160), style=WS_POPUP)
    win.wins[OTHER + 1] = Win("Notepad", (100, 100, 900, 900))
    win.front = OTHER + 1
    assert desktop.look() == (False, 0)


def test_desktop_in_front_is_not_fullscreen(desktop: Desktop, win: FakeWindows) -> None:
    win.wins[PROGMAN].style = WS_POPUP
    win.front = PROGMAN
    assert desktop.look() == (True, 0)


BAR, PLACE = 30, (1190, 110, 2650, 1320)


@pytest.mark.parametrize(
    ("rect", "covered"),
    [
        ((0, 0, 3840, 2088), True),
        ((2600, 1300, 3800, 2000), True),  # a corner is enough
        ((2650, 110, 3840, 1320), False),  # next to it
        ((0, 1320, 3840, 2088), False),  # under it, on the screen
    ],
)
def test_a_window_over_the_wide_bar(
    desktop: Desktop, win: FakeWindows, rect: tuple[int, int, int, int], covered: bool
) -> None:
    add(win, rect)
    win.wins[BAR] = Win("ClaudioPresence", ex=WS_EX_LAYERED)
    win.wins[PROGMAN] = win.wins.pop(PROGMAN)  # Windows lists them from the top
    assert desktop.covered(BAR, PLACE, False) is covered


def test_what_is_behind_the_wide_bar_does_not_cover_it(desktop: Desktop, win: FakeWindows) -> None:
    win.wins[BAR] = Win("ClaudioPresence", ex=WS_EX_LAYERED)
    add(win, (0, 0, 3840, 2088))
    win.wins[PROGMAN] = win.wins.pop(PROGMAN)  # Windows lists them from the top
    assert not desktop.covered(BAR, PLACE, False)


@pytest.mark.parametrize("above_bar", [True, False])
def test_a_window_over_the_panel_alone_covers_it(
    desktop: Desktop, win: FakeWindows, above_bar: bool
) -> None:
    """The exact command is in the panel: it is there that it must be read."""
    panel = 40
    order = [OTHER, BAR, panel] if above_bar else [BAR, OTHER, panel]
    for hwnd in order:
        win.wins[hwnd] = Win("whatever", PLACE, ex=WS_EX_LAYERED if hwnd == BAR else 0)
    win.marked.add(panel)
    assert desktop.covered(BAR, PLACE, False)


def test_a_window_always_on_top_does_not_count(desktop: Desktop, win: FakeWindows) -> None:
    """A film in a corner: no click on his icon could ever put the conversation over it."""
    add(win, (2600, 1300, 3800, 2000), ex=WS_EX_TOPMOST)
    win.wins[BAR] = Win("ClaudioPresence", ex=WS_EX_LAYERED)
    win.wins[PROGMAN] = win.wins.pop(PROGMAN)  # Windows lists them from the top
    assert not desktop.covered(BAR, PLACE, False)
    assert desktop.covered(BAR, PLACE, True)  # but the exact command must be read


def test_the_desktop_brought_in_front_covers_it(desktop: Desktop, win: FakeWindows) -> None:
    """Win+D: Windows puts the desktop over the windows, and hides none."""
    win.wins[BAR] = Win("ClaudioPresence", ex=WS_EX_LAYERED)
    assert desktop.covered(BAR, PLACE, False)  # Progman is the first of the list
    win.wins[PROGMAN].visible = False  # Windows keeps a dozen that are never seen
    assert not desktop.covered(BAR, PLACE, False)
    win.wins[PROGMAN].visible = True
    win.wins[PROGMAN] = win.wins.pop(PROGMAN)  # now the last, as always
    assert not desktop.covered(BAR, PLACE, False)


def test_its_own_panel_does_not_cover_it(desktop: Desktop, win: FakeWindows) -> None:
    add(win, PLACE, ex=0)  # in Alt+Tab's list, like the windows of others
    win.marked.add(OTHER)
    win.wins[BAR] = Win("ClaudioPresence", ex=WS_EX_LAYERED)
    win.wins[PROGMAN] = win.wins.pop(PROGMAN)  # Windows lists them from the top
    assert not desktop.covered(BAR, PLACE, True)
    assert not desktop.between
    assert not desktop.hidden


@pytest.mark.parametrize("how", ["iconic", "cloaked"])
def test_a_panel_minimized_or_on_another_desktop_is_not_in_sight(
    desktop: Desktop, win: FakeWindows, how: str
) -> None:
    """The bar stays, alone: asked for, the conversation must come back and not be closed."""
    win.wins[BAR] = Win("ClaudioPresence", ex=WS_EX_LAYERED)
    add(win, PLACE)
    win.marked.add(OTHER)
    win.wins[PROGMAN] = win.wins.pop(PROGMAN)  # Windows lists them from the top
    assert not desktop.covered(BAR, PLACE, False)
    win.wins[OTHER].visible = False  # for an instant, when it enters or leaves the list
    assert not desktop.covered(BAR, PLACE, False)
    win.wins[OTHER].visible = True
    setattr(win.wins[OTHER], how, True)
    assert desktop.covered(BAR, PLACE, False)
    assert desktop.hidden


def test_a_list_that_drops_down_from_the_panel_does_not_cover_it(
    desktop: Desktop, win: FakeWindows
) -> None:
    """Choosing the brain, the small bar came up over the wide one (real screen, 22/12)."""
    panel, dropped = 40, 41
    win.wins[BAR] = Win("ClaudioPresence", ex=WS_EX_LAYERED)
    win.wins[dropped] = Win("Chrome_WidgetWin_1", (2343, 292, 2623, 404), WS_POPUP, owner=panel)
    win.wins[panel] = Win("WindowsForms10", PLACE)
    win.wins[PROGMAN] = win.wins.pop(PROGMAN)  # Windows lists them from the top
    win.marked.add(panel)
    assert not desktop.covered(BAR, PLACE, False)
    win.wins[dropped].owner = 0  # of somebody else
    assert desktop.covered(BAR, PLACE, False)


def test_a_service_window_of_the_panel_far_below_changes_nothing(
    desktop: Desktop, win: FakeWindows
) -> None:
    """Windows gives every window some it never shows, like the one of the keyboard, down among
    the last: everything seemed to be over the conversation (real screen, 22/12)."""
    panel, service = 40, 41
    win.wins[BAR] = Win("ClaudioPresence", ex=WS_EX_LAYERED)
    win.wins[panel] = Win("WindowsForms10", PLACE)
    add(win, (0, 0, 3840, 2088))
    win.wins[service] = Win("IME", visible=False, owner=panel)
    win.wins[PROGMAN] = win.wins.pop(PROGMAN)  # Windows lists them from the top
    win.marked.add(panel)
    assert not desktop.covered(BAR, PLACE, False)


def test_a_panel_left_behind_is_seen_with_what_is_in_between(
    desktop: Desktop, win: FakeWindows
) -> None:
    """The bar came up over Visual Studio Code, its panel stayed under it (23/12, 00:32:44)."""
    panel, code, hidden = 40, 41, 42
    win.wins[OTHER] = Win("Above", (0, 0, 10, 10))
    win.wins[BAR] = Win("ClaudioPresence", ex=WS_EX_LAYERED)
    win.wins[code] = Win("Chrome_WidgetWin_1", (0, 0, 3840, 2088))
    win.wins[hidden] = Win("Never", (0, 0, 3840, 2088), visible=False)
    win.wins[panel] = Win("WindowsForms10", PLACE)
    win.wins[PROGMAN] = win.wins.pop(PROGMAN)  # Windows lists them from the top
    win.marked.add(panel)
    assert desktop.covered(BAR, PLACE, True)
    assert desktop.between == ["Chrome_WidgetWin_1"] and desktop.hidden
    win.wins[code] = win.wins.pop(code)  # now under the panel
    desktop.covered(BAR, PLACE, False)
    assert desktop.between == [] and not desktop.hidden


@pytest.mark.parametrize(
    ("rects", "hidden"),
    [
        ([(2600, 1300, 3800, 2000)], False),  # a film in a corner: he could not get it away
        ([(1190, 110, 2650, 1319)], False),  # all but a line
        ([PLACE], True),
        ([(0, 0, 3840, 2160)], True),
        ([(0, 0, 2000, 2160), (2000, 0, 3840, 2160)], True),  # two of them, side by side
    ],
)
def test_one_always_on_top_hides_the_command_only_if_it_covers_it_all(
    desktop: Desktop, win: FakeWindows, rects: list[tuple[int, int, int, int]], hidden: bool
) -> None:
    """the user's choice (23/12)."""
    panel = 40
    for i, rect in enumerate(rects):
        win.wins[50 + i] = Win("Film", rect, ex=WS_EX_TOPMOST)
    win.wins[BAR] = Win("ClaudioPresence", ex=WS_EX_LAYERED | WS_EX_TOPMOST)
    win.wins[panel] = Win("WindowsForms10", PLACE, ex=WS_EX_TOPMOST)
    win.marked.add(panel)
    win.wins[PROGMAN] = win.wins.pop(PROGMAN)  # Windows lists them from the top
    assert desktop.covered(BAR, PLACE, True)
    assert desktop.hidden is hidden
    for i in range(len(rects)):  # the same, but under the panel
        win.wins[50 + i] = win.wins.pop(50 + i)
    desktop.covered(BAR, PLACE, True)
    assert not desktop.hidden


def test_with_the_screen_off_the_command_is_hidden(win: FakeWindows) -> None:
    """the user's choice (23/12): nobody can read it. For the windows nothing changes."""
    panel, lit = 40, [False]
    desktop = Desktop(win, win, lambda: lit[0])
    win.wins[BAR] = Win("ClaudioPresence", ex=WS_EX_LAYERED | WS_EX_TOPMOST)
    win.wins[panel] = Win("WindowsForms10", PLACE)
    win.marked.add(panel)
    win.wins[PROGMAN] = win.wins.pop(PROGMAN)  # Windows lists them from the top
    assert not desktop.covered(BAR, PLACE, True) and desktop.hidden
    lit[0] = True
    assert not desktop.covered(BAR, PLACE, True) and not desktop.hidden


class FakePower:
    """`powrprof`: it says how the screen is as soon as it is asked, then at every change."""

    def __init__(self, fails: int = 0) -> None:
        self.fails = fails

    def PowerSettingRegisterNotification(self, guid: Any, flags: int, ask: Any, _out: Any) -> int:
        assert (bytes(guid._obj), flags) == (uuid.UUID(w32.SESSION_DISPLAY).bytes_le, 2)
        self.asked = weakref.ref(ask._obj)  # Windows keeps nothing alive
        self.call = ask._obj.call
        if not self.fails:
            self.says(1)
        return self.fails

    def says(self, state: int) -> None:
        self.call(None, 0x8013, C.pointer(w32.PowerSetting(length=4, value=state)))


def test_windows_says_when_the_screen_goes_off() -> None:
    power = FakePower()
    screen = w32.Screen(power)
    said = [screen.lit()]
    for state in (2, 0, 1):  # dimmed, off, on
        power.says(state)
        said.append(screen.lit())
    assert said == [True, True, False, True]


def test_what_windows_calls_lives_as_long_as_who_asks() -> None:
    """Freed while Windows still calls it, the whole graphics falls (access violation)."""
    power = FakePower()
    lit = w32.Screen(power).lit  # all that the graphics keeps
    del power.call  # it holds the structure too
    gc.collect()
    assert power.asked() is not None and lit()


def test_if_windows_does_not_say_the_screen_is_taken_for_lit(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Or no command could ever be confirmed."""
    assert w32.Screen(FakePower(fails=5)).lit()
    assert "schermo" in caplog.text


@pytest.mark.parametrize("where", ["there", "away", "minimised", "gone"])
def test_the_command_is_hidden_until_the_panel_is_in_its_place(
    desktop: Desktop, win: FakeWindows, where: str
) -> None:
    """No window over its place says nothing of a panel that is slow, stuck or not started. It is
    not covered, though: for the bar over the others nothing changes. Minimized it is, since it is
    in Alt+Tab's list: nothing else would bring it back."""
    panel = 40
    win.wins[BAR] = Win("ClaudioPresence", ex=WS_EX_LAYERED | WS_EX_TOPMOST)
    if where != "gone":
        win.wins[panel] = Win("WindowsForms10", PLACE)
        win.marked.add(panel)
    if where == "away":
        win.wins[panel].rect = (-20000, -20000, -18000, -18000)
    if where == "minimised":
        win.wins[panel].iconic = True
    win.wins[PROGMAN] = win.wins.pop(PROGMAN)  # Windows lists them from the top
    for by_any in (True, False):
        assert desktop.covered(BAR, PLACE, by_any) == (where == "minimised")
        assert desktop.hidden == (where != "there")


def test_a_panel_just_clicked_is_not_left_behind(desktop: Desktop, win: FakeWindows) -> None:
    """It has come up by itself: the bar follows, the panel must not be called back."""
    panel = 40
    win.wins[panel] = Win("WindowsForms10", PLACE)
    add(win, (0, 0, 3840, 2088))
    win.wins[BAR] = Win("ClaudioPresence", ex=WS_EX_LAYERED)
    win.wins[PROGMAN] = win.wins.pop(PROGMAN)  # Windows lists them from the top
    win.marked.add(panel)
    desktop.covered(BAR, PLACE, False)
    assert desktop.between == []


# ---------- the wide bar among the other windows ----------

DOWN, PRESSED = -32768, 1  # GetAsyncKeyState: down now, pressed since somebody asked


@pytest.mark.parametrize("button", [DOWN, PRESSED], ids=["down", "since the last time"])
def test_a_click_in_the_window_in_front(desktop: Desktop, win: FakeWindows, button: int) -> None:
    add(win, (0, 0, 3840, 2088))
    win.front = win.pointed = OTHER
    assert desktop.turn(1.0) is None
    win.button = button
    assert desktop.turn(1.1) == OTHER


def test_a_button_held_down_is_one_click(desktop: Desktop, win: FakeWindows) -> None:
    """He is selecting some text in there when he is asked something: he has not just clicked."""
    add(win, (0, 0, 3840, 2088))
    win.front = win.pointed = OTHER
    said = []
    for button in (0, DOWN | PRESSED, DOWN, 0, DOWN):
        win.button = button
        said.append(desktop.turn(1.0))
    assert said == [None, OTHER, None, None, OTHER]


@pytest.mark.parametrize("what", ["another", "panel", "desktop", "start", "on top"])
def test_a_click_that_must_not_send_the_wide_bar_behind(
    desktop: Desktop, win: FakeWindows, what: str
) -> None:
    add(win, (0, 0, 3840, 2088), ex=WS_EX_TOPMOST if what == "on top" else 0)
    win.front = win.pointed = OTHER
    if what == "another":  # Windows brings it up by itself, a moment later
        win.front = PROGMAN
    elif what == "panel":
        win.marked.add(OTHER)
    elif what == "desktop":  # behind it nothing is seen any more
        win.front = win.pointed = PROGMAN
    elif what == "start":
        win.wins[OTHER].cls = "Windows.UI.Core.CoreWindow"
    assert desktop.turn(1.0) is None
    win.button = PRESSED
    assert desktop.turn(1.1) is None


def test_a_click_that_changes_window_is_left_to_windows(desktop: Desktop, win: FakeWindows) -> None:
    """It is «in front» some milliseconds before it is over the others: right behind it, then, was
    the bottom of the pile (the user, 22/12: «la porta sempre per ultima»)."""
    add(win, (0, 0, 3840, 2088))
    win.wins[TASKBAR] = Win("Shell_TrayWnd", (0, 2076, 3840, 2160), WS_POPUP, WS_EX_TOPMOST)
    win.front = OTHER
    assert desktop.turn(1.0) is None
    win.front = TASKBAR  # his icon: the conversation opens
    assert desktop.turn(9.0) is None
    win.button, win.front, win.pointed = DOWN | PRESSED, OTHER, OTHER
    assert desktop.turn(9.1) is None  # the last one used, but not in front any more
    win.button = PRESSED  # again, now that it is
    assert desktop.turn(9.2) == OTHER


# ---------- the window in front goes away: whose turn is it? ----------

FIRST, SECOND, TASKBAR, PANEL = 50, 51, 60, 40


def in_line(desktop: Desktop, win: FakeWindows) -> None:
    """OTHER in front, then the wide bar, then FIRST and SECOND."""
    add(win, (0, 0, 1000, 800))
    win.wins[BAR] = Win("ClaudioPresence", ex=WS_EX_LAYERED)
    win.wins[PANEL] = Win("WindowsForms", PLACE, ex=WS_EX_TOOLWINDOW)
    win.marked.add(PANEL)
    for hwnd in (FIRST, SECOND):
        win.wins[hwnd] = Win("Notepad", (100, 100, 900, 900))
    win.wins[TASKBAR] = Win("Shell_TrayWnd", (0, 2076, 3840, 2160), WS_POPUP, WS_EX_TOPMOST)
    win.wins[PROGMAN] = win.wins.pop(PROGMAN)  # Windows lists them from the top
    win.front = OTHER
    assert desktop.turn(1.0) is None
    desktop.covered(BAR, PLACE, False)


@pytest.mark.parametrize("how", ["minimized", "closed", "cloaked"])
def test_the_wide_bar_was_the_next_and_not_the_one_windows_says(
    desktop: Desktop, win: FakeWindows, how: str
) -> None:
    """Windows never counts those without a button on the taskbar, like ours."""
    in_line(desktop, win)
    if how == "minimized":
        win.wins[OTHER].iconic = True
    elif how == "closed":
        win.wins[OTHER].visible = False
    else:
        win.wins[OTHER].cloaked = True
    win.front, win.wins = FIRST, {FIRST: win.wins.pop(FIRST), **win.wins}
    desktop.covered(BAR, PLACE, False)  # looked at in between: the next is the one of before
    assert desktop.turn(1.1) == 0
    assert desktop.turn(1.2) is None  # once


def test_windows_passes_through_the_conversation(desktop: Desktop, win: FakeWindows) -> None:
    """In Alt+Tab's list it gets the keyboard when it is the next, and gives it back: the window
    that has it then is not one he has chosen."""
    in_line(desktop, win)
    win.wins[OTHER].visible = False
    win.front = PANEL
    assert desktop.turn(1.1) is None
    win.front = FIRST
    assert desktop.turn(1.2) == 0
    assert desktop.turn(1.3) is None


def test_chosen_while_a_window_is_there_the_order_starts_again(
    desktop: Desktop, win: FakeWindows
) -> None:
    in_line(desktop, win)
    win.front = PANEL
    assert desktop.turn(1.1) is None
    win.wins[OTHER].visible = False
    win.front = FIRST
    assert desktop.turn(1.2) is None


# ---------- why the panel has come in front ----------

SWITCHER, MENU, STAGING = 61, 62, 63


@pytest.fixture
def fronts(win: FakeWindows) -> Fronts:
    in_line(Desktop(win, win), win)
    win.wins[SWITCHER] = Win("XamlExplorerHostIslandWindow")
    win.wins[MENU] = Win("Windows.UI.Core.CoreWindow")
    win.wins[STAGING] = Win("ForegroundStaging", visible=False)
    return Fronts(PANEL, win, win)


def test_nobody_known_before_is_not_a_choice(fronts: Fronts) -> None:
    assert (fronts.chosen, fronts.gone) == (False, False)


@pytest.mark.parametrize(
    "way", [(), (SWITCHER,), (STAGING,), (STAGING, SWITCHER), (TASKBAR,), (PANEL,)]
)
def test_the_window_before_is_still_there_it_is_a_choice(
    fronts: Fronts, way: tuple[int, ...]
) -> None:
    """A quick Alt+Tab shows no list at all."""
    for hwnd in (OTHER, *way):
        fronts.came(hwnd)
    assert (fronts.chosen, fronts.gone) == (True, False)


@pytest.mark.parametrize("how", ["visible", "iconic", "cloaked"])
@pytest.mark.parametrize("way", [(), (TASKBAR,), (STAGING,), (SWITCHER,)])
def test_the_window_before_has_gone_it_is_not(
    fronts: Fronts, win: FakeWindows, how: str, way: tuple[int, ...]
) -> None:
    """Closed, or minimized from its button on the taskbar, or closed in Win+Tab and then Esc."""
    for hwnd in (OTHER, *way):
        fronts.came(hwnd)
    setattr(win.wins[OTHER], how, how != "visible")
    assert (fronts.chosen, fronts.gone) == (False, True)


@pytest.mark.parametrize("way", [PROGMAN, TASKBAR, SWITCHER])
def test_with_no_window_left_it_can_be_chosen(fronts: Fronts, win: FakeWindows, way: int) -> None:
    fronts.came(OTHER)
    win.wins[OTHER].visible = False
    fronts.came(way)
    assert (fronts.chosen, fronts.gone) == (True, False)


def test_the_start_menu_that_closes_is_not_a_choice(fronts: Fronts, win: FakeWindows) -> None:
    """He was in the conversation: whether he still is, the panel knows by the time gone by."""
    fronts.came(OTHER)
    win.front = PANEL
    fronts.left()
    assert (fronts.chosen, fronts.gone) == (False, False)
    fronts.came(MENU)
    assert (fronts.chosen, fronts.gone) == (False, False)
    fronts.came(SWITCHER)
    assert fronts.chosen


def test_left_for_a_window_already_in_front(fronts: Fronts, win: FakeWindows) -> None:
    """Windows may tell who has come before the panel knows that it has been left."""
    win.front = OTHER
    fronts.came(OTHER)
    fronts.left()
    assert fronts.chosen


def test_nobody_in_front_changes_nothing(fronts: Fronts) -> None:
    fronts.came(OTHER)
    fronts.came(0)
    assert fronts.chosen


def test_who_is_in_front_from_the_start_is_known(monkeypatch: pytest.MonkeyPatch) -> None:
    """The panel is born while he is in a window, and Windows tells only who comes later."""
    told: list[int] = []
    pretend = SimpleNamespace(SetWinEventHook=lambda *_: 1, GetForegroundWindow=lambda: OTHER)
    monkeypatch.setattr(w32, "user32", pretend)
    w32.watch_front(told.append)
    assert told == [OTHER]


def test_from_the_start_menu_only_the_window_before_counts(
    fronts: Fronts, win: FakeWindows
) -> None:
    fronts.came(OTHER)
    fronts.came(MENU)
    assert (fronts.chosen, fronts.gone) == (False, False)
    win.wins[OTHER].visible = False
    assert (fronts.chosen, fronts.gone) == (False, True)


def test_between_the_two_nobody_is_in_front(desktop: Desktop, win: FakeWindows) -> None:
    in_line(desktop, win)
    win.wins[OTHER].iconic = True
    for at, front in ((1.1, 0), (1.2, TASKBAR), (1.3, 0)):  # there he has clicked to minimize it
        win.front = front
        assert desktop.turn(at) is None
    win.front = FIRST
    assert desktop.turn(1.4) == 0


def test_with_nobody_in_front_and_nobody_in_line_nothing_moves(
    desktop: Desktop, win: FakeWindows
) -> None:
    """It was its turn at every look, ten times a second (review, 22/12)."""
    in_line(desktop, win)
    for hwnd in (FIRST, SECOND):
        win.wins[hwnd].iconic = True
    desktop.covered(BAR, PLACE, False)
    win.wins[OTHER].visible, win.front = False, 0
    assert desktop.turn(1.1) is None


@pytest.mark.parametrize("ours", [True, False], ids=["writing to him", "nobody in front"])
def test_a_window_chosen_later_stays_over_the_wide_bar(
    desktop: Desktop, win: FakeWindows, ours: bool
) -> None:
    """From the taskbar, seconds after the other one has gone (review, 22/12)."""
    in_line(desktop, win)
    if ours:
        win.front = PANEL
        assert desktop.turn(1.1) is None
    win.wins[OTHER].visible = False
    win.front = PANEL if ours else TASKBAR
    assert desktop.turn(1.2) is None
    win.front = FIRST
    assert desktop.turn(1.3 if ours else 6.0) is None


def test_a_window_open_again_was_not_in_line(desktop: Desktop, win: FakeWindows) -> None:
    in_line(desktop, win)
    win.wins[FIRST].iconic = win.wins[SECOND].iconic = True
    desktop.covered(BAR, PLACE, False)
    win.wins[OTHER].iconic, win.wins[FIRST].iconic, win.front = True, False, FIRST
    assert desktop.turn(1.1) is None


@pytest.mark.parametrize("what", ["still there", "not the next", "new", "over it"])
def test_a_window_he_has_chosen_stays_over_the_wide_bar(
    desktop: Desktop, win: FakeWindows, what: str
) -> None:
    in_line(desktop, win)
    win.wins[OTHER].visible = what == "still there"  # else gone: a launcher, for example
    win.front = FIRST
    if what == "not the next":
        win.front = SECOND
    elif what == "new":
        win.wins[70] = Win("Notepad", (100, 100, 900, 900))
        win.front = 70
    elif what == "over it":  # there were already two in front of us
        win.wins[OTHER].visible = True
        win.wins = {OTHER: win.wins.pop(OTHER), FIRST: win.wins.pop(FIRST), **win.wins}
        win.front = OTHER
        desktop.covered(BAR, PLACE, False)
        win.wins[OTHER].visible, win.front = False, FIRST
    assert desktop.turn(1.1) is None


@pytest.mark.parametrize("seen", ["before", "with it", "down"])
def test_a_box_that_goes_at_the_click_in_another_window(
    desktop: Desktop, win: FakeWindows, seen: str
) -> None:
    """The hidden icons, a launcher: the click was in the window under it, or next to it."""
    in_line(desktop, win)
    win.pointer, win.pointed = (1500, 500), FIRST
    win.button = DOWN if seen == "down" else PRESSED
    if seen == "before":  # a quick one, and the box takes its time to go
        assert desktop.turn(1.1) is None
        win.button = 0
    win.wins[OTHER].visible, win.front = False, FIRST
    assert desktop.turn(1.2) is None


def test_closed_by_its_own_button_the_click_was_not_in_the_next(
    desktop: Desktop, win: FakeWindows
) -> None:
    """The pointer has not moved, and it is over the one that was behind."""
    in_line(desktop, win)
    win.pointer, win.pointed, win.button = (990, 10), FIRST, PRESSED
    win.wins[OTHER].visible, win.front = False, FIRST
    assert desktop.turn(1.1) == 0


def test_an_old_click_does_not_count(desktop: Desktop, win: FakeWindows) -> None:
    """He clicked in it before the conversation came over it, and another window over both."""
    in_line(desktop, win)
    win.pointed, win.button = FIRST, PRESSED
    assert desktop.turn(1.1) is None
    win.button = 0
    assert desktop.turn(5.0) is None
    win.wins[OTHER].visible, win.front = False, FIRST
    assert desktop.turn(5.1) == 0


def test_a_window_never_seen_does_not_count(desktop: Desktop, win: FakeWindows) -> None:
    """The menu of his icon puts a hidden one in front, that is never «there»."""
    in_line(desktop, win)
    win.wins[80] = Win("SystemTrayIcon", visible=False)
    win.front = 80
    assert desktop.turn(1.1) is None
    win.front = FIRST
    assert desktop.turn(1.2) is None


@pytest.mark.parametrize("ex", [WS_EX_LAYERED, WS_EX_TOOLWINDOW, WS_EX_NOACTIVATE, WS_EX_TOPMOST])
def test_windows_that_never_get_a_turn_are_not_in_the_line(
    desktop: Desktop, win: FakeWindows, ex: int
) -> None:
    """NVIDIA's overlay, as large as the screen, is always among the others."""
    in_line(desktop, win)
    rest = {hwnd: win.wins.pop(hwnd) for hwnd in (FIRST, SECOND, PROGMAN)}
    win.wins |= {80: Win("CEF-OSC-WIDGET", (0, 0, 3840, 2160), ex=ex), **rest}
    desktop.covered(BAR, PLACE, False)
    win.wins[OTHER].iconic, win.front = True, FIRST
    assert desktop.turn(1.1) == 0


def test_the_wide_bar_goes_right_behind_a_window(desktop: Desktop, win: FakeWindows) -> None:
    """In the order they had: the keys over the bar."""
    panel, keys, sheet = 40, 31, BAR
    for hwnd in (panel, keys, sheet):
        win.wins[hwnd] = Win("whatever", PLACE)
    add(win, (0, 0, 3840, 2088))
    win.marked.add(panel)
    desktop.go_under(OTHER, (sheet, keys))
    flags = SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE | SWP_ASYNCWINDOWPOS
    assert win.moved == [(hwnd, OTHER, flags) for hwnd in (sheet, keys, panel)]


def test_cut_leaves_the_four_sides_around_a_hole() -> None:
    left = cut([(0, 0, 10, 10)], (3, 3, 6, 6))
    assert sorted(left) == [(0, 0, 10, 3), (0, 3, 3, 6), (0, 6, 10, 10), (6, 3, 10, 6)]
    assert cut([(0, 0, 10, 10)], (20, 20, 30, 30)) == [(0, 0, 10, 10)]
    assert cut([(0, 0, 10, 10)], (-1, -1, 11, 11)) == []

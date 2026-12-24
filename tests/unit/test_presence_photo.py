"""Claude's pictures of the screen: the bar is out of them, the brain stays and Claude knows."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from claudio.brain.prompts import SYSTEM_PROMPT_TOOLS
from claudio.pc import windows
from claudio.pc.tools import Window
from claudio.pc.windows import WindowsDesktop
from claudio.presence import WINDOW_CLASS


@pytest.fixture
def events(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    from PIL import ImageGrab

    done: list[str] = []

    def grab(**_: Any) -> str:
        done.append("grab")
        return "picture"

    monkeypatch.setattr(ImageGrab, "grab", grab)
    monkeypatch.setattr(windows, "_window_box", lambda _hwnd: (0, 0, 800, 600))
    monkeypatch.setattr(windows, "_ours_in_sight", list)
    return done


@pytest.mark.parametrize("window", [None, Window(7, "Blocco note", "notepad.exe", True)])
def test_every_picture_is_taken_without_the_bar(events: list[str], window: Window | None) -> None:
    """A window's own picture too: the bar may be in front of it."""

    @contextlib.contextmanager
    def photo() -> Iterator[None]:
        events.append("bar out")
        yield
        events.append("bar back")

    assert WindowsDesktop(photo=photo).screenshot(window) == "picture"
    assert events == ["bar out", "grab", "bar back"]


@pytest.fixture
def window_of(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """A real window with no style that hides it from Alt+Tab, never shown."""
    import ctypes

    import win32gui

    made: list[int] = []
    monkeypatch.setattr(win32gui, "IsWindowVisible", made.__contains__)
    set_prop = ctypes.windll.user32.SetPropW

    def make(ours: bool) -> int:
        hwnd = win32gui.CreateWindow("STATIC", "Claudio", 0, 0, 0, 10, 10, 0, 0, 0, None)
        made.append(hwnd)
        if ours:
            assert set_prop(ctypes.c_void_p(hwnd), WINDOW_CLASS, ctypes.c_void_p(1))
        return hwnd

    yield make
    for hwnd in made:
        win32gui.DestroyWindow(hwnd)


def test_claudios_chat_is_no_window_for_claude_though_alt_tab_shows_it(window_of: Any) -> None:
    """Else "scrivi ciao" could end in it, and "chiudi" could close it."""
    assert windows._alt_tab_window(window_of(ours=False))
    assert not windows._alt_tab_window(window_of(ours=True))
    assert windows.window_titles() == ["Claudio"]


def test_the_front_window_says_when_it_is_claudios_chat(
    window_of: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import win32gui

    from claudio.router import actions

    for ours in (False, True):
        hwnd = window_of(ours=ours)
        monkeypatch.setattr(win32gui, "GetForegroundWindow", lambda hwnd=hwnd: hwnd)
        assert actions._front_window() == actions.Target(hwnd, "Claudio", ours=ours)


def test_without_the_graphics_the_picture_is_taken_as_always(events: list[str]) -> None:
    assert WindowsDesktop().screenshot(None) == "picture"
    assert events == ["grab"]


@pytest.mark.parametrize(
    ("window", "corner"), [(None, (0, 0)), (Window(4, "x", "x", True), (5, 5))]
)
def test_a_window_of_ours_still_in_sight_is_painted_black(
    window: Window | None, corner: tuple[int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """It did not answer in time, or Windows refused to leave it out: his words stay out all
    the same. The brain lives inside the desktop, and is never among these windows."""
    import win32gui
    from PIL import Image, ImageGrab

    boxes = {1: (0, 0, 40, 4), 2: (10, 4, 30, 20), 3: (0, 0, 40, 40), 4: (5, 5, 45, 45)}
    in_sight = {1: False, 2: True, 3: True, 4: True}  # the bar has left, the panel has not
    monkeypatch.setattr(windows, "_mark", lambda hwnd: hwnd == 2)
    monkeypatch.setattr(windows, "_in_pictures", in_sight.__getitem__)
    monkeypatch.setattr(windows, "_window_box", boxes.__getitem__)
    monkeypatch.setattr(win32gui, "EnumWindows", lambda visit, _: [visit(h, None) for h in boxes])
    monkeypatch.setattr(win32gui, "GetClassName", lambda h: WINDOW_CLASS if h == 1 else "Notepad")
    monkeypatch.setattr(win32gui, "IsWindowVisible", lambda _: True)
    monkeypatch.setattr(ImageGrab, "grab", lambda **_: Image.new("RGB", (40, 40), "white"))
    image = WindowsDesktop().screenshot(window)
    x, y = corner
    black = {(i + x, j + y) for i in range(40) for j in range(40) if not image.getpixel((i, j))[0]}
    left, top, right, bottom = boxes[2]
    assert black == {(i, j) for i in range(max(left, x), right) for j in range(max(top, y), bottom)}


def test_claudios_own_windows_hide_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bar is not in the picture: painting its place black would tell Claude that
    something is being hidden from him."""
    import win32gui

    classes = {1: WINDOW_CLASS, 2: "Notepad", 3: "WindowsForms10.Window.8.app"}
    marks = {3: 1}  # the panel's window is not of our class: it carries a mark
    monkeypatch.setattr(windows, "_mark", lambda hwnd: marks.get(hwnd, 0))
    monkeypatch.setattr(win32gui, "EnumWindows", lambda visit, _: [visit(h, None) for h in classes])
    monkeypatch.setattr(win32gui, "GetClassName", classes.__getitem__)
    monkeypatch.setattr(win32gui, "IsWindowVisible", lambda _: True)
    monkeypatch.setattr(win32gui, "GetWindowText", lambda _: "x")
    monkeypatch.setattr(win32gui, "GetWindowLong", lambda *_: 0)
    monkeypatch.setattr(windows, "_cloaked", lambda _: False)
    monkeypatch.setattr(windows, "_window_box", lambda _: (0, 0, 10, 10))
    monkeypatch.setattr(windows, "_foreground", lambda: 2)
    monkeypatch.setattr(
        WindowsDesktop, "_window_of", lambda self, hwnd, *_: SimpleNamespace(handle=hwnd)
    )
    assert [layer.window.handle for layer in WindowsDesktop().layers()] == [2]


def test_claude_knows_the_brain_on_the_desktop_is_claudio() -> None:
    line = next(x for x in SYSTEM_PROMPT_TOOLS.splitlines() if "desktop icons" in x)
    assert "Claudio" in line


def test_the_mark_of_the_panel_is_read_from_a_real_window() -> None:
    """Hidden, never shown: `chat/panel.py` puts the mark, `pc/windows.py` reads it."""
    from claudio.chat.panel import PanelWindow
    from claudio.presence import win32 as w32

    hwnd = w32.create_window(0, (10, 10))
    try:
        assert not windows._mark(hwnd)
        PanelWindow(hwnd).prepare((10, 10))
        assert windows._mark(hwnd)
    finally:
        w32.destroy_window(hwnd)


def test_what_windows_says_about_a_real_window() -> None:
    """Hidden, never shown."""
    from claudio.presence import win32 as w32

    hwnd = w32.create_window(0, (10, 10))
    try:
        assert windows._in_pictures(hwnd)
        if w32.user32.SetWindowDisplayAffinity(hwnd, w32.WDA_EXCLUDEFROMCAPTURE):
            assert not windows._in_pictures(hwnd)
    finally:
        w32.destroy_window(hwnd)
    assert windows._in_pictures(hwnd)  # no answer: taken for being there


def test_the_picture_for_claude_leaves_the_panel_out(events: list[str]) -> None:
    """The photo of the wide bar, bar and panel, reaches the desktop that Claude uses."""
    from claudio.__main__ import build_responder
    from claudio.config import load_settings
    from claudio.router.actions import ActionContext

    @contextlib.contextmanager
    def photo() -> Iterator[None]:
        events.append("bar and panel out")
        yield

    settings = load_settings()
    responder = build_responder(settings, ActionContext(), photo=photo)
    brain = responder.fallback.__self__  # type: ignore[union-attr]
    assert brain.tools.desktop.screenshot(None) == "picture"
    assert events == ["bar and panel out", "grab"]

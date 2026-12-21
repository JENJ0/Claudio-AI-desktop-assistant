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


def test_without_the_graphics_the_picture_is_taken_as_always(events: list[str]) -> None:
    assert WindowsDesktop().screenshot(None) == "picture"
    assert events == ["grab"]


def test_claudios_own_windows_hide_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bar is not in the picture: painting its place black would tell Claude that
    something is being hidden from him."""
    import win32gui

    classes = {1: WINDOW_CLASS, 2: "Notepad"}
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


def test_the_desktop_claude_uses_asks_the_graphics(monkeypatch: pytest.MonkeyPatch) -> None:
    from claudio.__main__ import build_pc_tools
    from claudio.config import load_settings
    from claudio.presence.link import Presence

    presence = Presence(["nothing"])
    tools = build_pc_tools(load_settings(), presence=presence)
    assert tools is not None
    assert tools.desktop._photo == presence.photo  # type: ignore[attr-defined]

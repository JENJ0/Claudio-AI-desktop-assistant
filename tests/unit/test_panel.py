"""The process of the panel under the wide bar, without its window: what it does with Claudio's
lines, and what it asks of Windows, written down by a pretend one."""

from __future__ import annotations

import importlib.util
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from claudio.chat.panel import AWAY, Panel, PanelWindow, options
from claudio.presence import WINDOW_CLASS
from claudio.presence import win32 as w32
from claudio.presence.extended import panel_command

HWND = 1234
QUIET = w32.SWP_NOACTIVATE | w32.SWP_ASYNCWINDOWPOS


class FakeWindows:
    """user32 and gdi32: what was asked, and the window's extended style."""

    def __init__(self) -> None:
        self.asked: list[tuple[Any, ...]] = []
        self.extra = w32.WS_EX_NOACTIVATE

    def GetWindowLongPtrW(self, _hwnd: int, _which: int) -> int:
        return self.extra

    def SetWindowLongPtrW(self, _hwnd: int, which: int, value: int) -> int:
        assert which == w32.GWL_EXSTYLE
        self.extra = value
        return 1

    def __getattr__(self, name: str) -> Any:
        return lambda *arguments: self.asked.append((name, *arguments)) or 77

    def places(self) -> list[tuple[Any, ...]]:
        return [asked[2:] for asked in self.asked if asked[0] == "SetWindowPos"]


class Stand:
    """A panel with a pretend page: `scripts` is what it was told to run."""

    def __init__(self) -> None:
        self.windows = FakeWindows()
        self.scripts: list[str] = []
        self.told: list[dict[str, Any]] = []
        self.page = SimpleNamespace(focus=False, run_js=self.scripts.append)
        self.panel = Panel(self.told.append)
        self.panel.meet(self.page, PanelWindow(HWND, self.windows, self.windows))

    def hear(self, *messages: Any) -> None:
        for message in messages:
            line = message if isinstance(message, bytes) else json.dumps(message).encode()
            assert self.panel.take(line)

    def ready(self) -> None:
        self.panel.from_page({"ready": True})


def test_messages_before_ready_wait_in_order() -> None:
    stand = Stand()
    stand.hear(
        {"do": "say", "text": 'Cancello «tre» "file".'},
        {"do": "command", "text": "del C:\\x\n</script>"},
        {"do": "place", "rect": [1190, 110, 1459, 1209]},
        {"do": "news"},
    )
    assert (stand.scripts, stand.windows.places()) == ([], [])
    stand.ready()
    assert stand.scripts == [
        'claudio.say("Cancello \\u00abtre\\u00bb \\"file\\".")',
        'claudio.command("del C:\\\\x\\n</script>")',
        "claudio.news()",
    ]
    assert len(stand.windows.places()) == 1
    assert stand.told == [{"ready": True}]
    stand.hear({"do": "style", "color": "oro", "shape": "esagoni"})  # from now on, at once
    assert stand.scripts[-1] == 'claudio.style("oro", "esagoni")'
    stand.ready()  # said twice: nothing is done again
    assert len(stand.scripts) == 4


def test_place_never_activates() -> None:
    stand = Stand()
    stand.ready()
    stand.hear({"do": "place", "rect": [1190, 110, 1459, 1209]}, {"do": "place", "rect": None})
    assert stand.windows.places() == [
        (w32.HWND_TOPMOST, 1190, 110, 1459, 1209, QUIET),
        (w32.HWND_TOPMOST, AWAY, AWAY, 0, 0, QUIET | w32.SWP_NOSIZE),
    ]


def test_the_box_can_take_the_keyboard_after_ready() -> None:
    """The bit keeps it from stealing the keyboard while it is born; pywebview puts it back at
    every activation unless its `focus` says otherwise."""
    stand = Stand()
    assert stand.windows.extra & w32.WS_EX_NOACTIVATE
    assert stand.page.focus is False
    stand.ready()
    assert not stand.windows.extra & w32.WS_EX_NOACTIVATE
    assert stand.page.focus is True


def test_it_is_born_away_from_the_screen_and_off_the_taskbar() -> None:
    windows = FakeWindows()
    PanelWindow(HWND, windows, windows).prepare((1459, 1209))
    assert windows.extra & w32.WS_EX_TOOLWINDOW
    assert windows.extra & w32.WS_EX_NOACTIVATE
    assert windows.places() == [(w32.HWND_TOPMOST, AWAY, AWAY, 1459, 1209, QUIET)]
    assert ("SetPropW", HWND, WINDOW_CLASS, 1) in windows.asked  # how the pictures know it


def test_what_keeps_it_from_the_front_is_still_in_pywebview() -> None:
    """`_quiet_form` replaces these by name: with others the panel would take the keyboard while
    it is born, and only the real screen would show it (22/12: it did, after a pause in typing).
    When this fails, look at the new pywebview and try it on the screen before changing it."""
    package = importlib.util.find_spec("webview")
    assert package and package.submodule_search_locations
    code = (Path(package.submodule_search_locations[0]) / "platforms/winforms.py").read_text(
        "utf-8"
    )
    for place in (
        "    class BrowserForm(WinForms.Form):",
        "        browser = BrowserView.BrowserForm(window, cache_dir)",
        "            self.TopMost = window.on_top",
        "            self.MinimumSize = Size(",
        "            self.shown = window.events.shown",
        "                self.webview = self.browser.webview",
        "            browser.Show()\n\n        _main_window_created.set()",
    ):
        assert place in code, place
    assert code.count("BrowserView.BrowserForm(") == 1


def test_only_the_foot_is_round() -> None:
    windows = FakeWindows()
    PanelWindow(HWND, windows, windows).place((10, 20, 1000, 800))
    made = next(asked for asked in windows.asked if asked[0] == "CreateRoundRectRgn")
    _, left, top, right, bottom, across, high = made
    assert (left, right, bottom) == (0, 1001, 801)
    assert across == high == -2 * top > 0  # the round corners of the top are above the window
    assert ("SetWindowRgn", HWND, 77, True) in windows.asked


def test_out_of_the_photo_and_back() -> None:
    stand = Stand()
    stand.ready()
    stand.hear({"do": "photo", "on": True})
    assert ("SetWindowDisplayAffinity", HWND, w32.WDA_EXCLUDEFROMCAPTURE) in stand.windows.asked
    assert stand.told[-1] == {"done": "photo"}
    stand.hear({"do": "photo", "on": False})
    assert stand.windows.asked[-1] == ("SetWindowDisplayAffinity", HWND, w32.WDA_NONE)
    assert len(stand.told) == 2  # nobody waits for this one


@pytest.mark.parametrize(
    "line",
    [
        b"rubbish",
        b"[]",
        b'{"do": "dance"}',
        b'{"do": "say"}',
        b'{"do": "say", "text": 3}',
        b'{"do": "place"}',
        b'{"do": "place", "rect": [1, 2, 3]}',
        b'{"do": "place", "rect": [1, 2, 3, "4"]}',
        b'{"do": "place", "rect": [1, 2, 0, 4]}',
        b'{"do": "photo", "on": "yes"}',
        b'{"do": "style", "color": "verde", "shape": "nucleo"}',
    ],
)
def test_a_broken_line_is_skipped(line: bytes) -> None:
    stand = Stand()
    stand.ready()
    stand.hear(line, {"do": "news"})
    assert stand.scripts == ["claudio.news()"]
    assert stand.windows.places() == []


def test_a_page_that_fails_does_not_deafen_the_panel(caplog: pytest.LogCaptureFixture) -> None:
    stand = Stand()
    stand.ready()
    stand.page.run_js = lambda _script: 1 / 0
    stand.hear({"do": "say", "text": "segreto"}, {"do": "place", "rect": None})
    assert len(stand.windows.places()) == 1
    assert caplog.records
    assert "segreto" not in caplog.text


@pytest.mark.parametrize("ready", [True, False])
def test_stop_ends_it_at_once_even_before_the_page_is_ready(ready: bool) -> None:
    stand = Stand()
    if ready:
        stand.ready()
    lines = iter([b'{"do": "stop"}\n', b'{"do": "news"}\n'])
    stand.panel.hear(lines)  # it returns: whoever called closes the window
    assert len(list(lines)) == 1
    assert stand.scripts == []
    # Closing takes a second: hidden, not moved away, or it would keep the keyboard till then.
    assert stand.windows.asked[-1] == ("ShowWindowAsync", HWND, w32.SW_HIDE)
    assert stand.panel.ready.is_set() == ready


def test_the_panel_ends_with_claudio() -> None:
    """His end of the pipe closes, whatever happened to him."""
    out, into = os.pipe()
    stand = Stand()
    with os.fdopen(out, "rb") as pipe:
        listening = threading.Thread(target=stand.panel.hear, args=(pipe,), daemon=True)
        listening.start()
        os.write(into, b'{"do": "say", "text": "ciao"}\n')
        listening.join(timeout=0.2)
        assert listening.is_alive()
        os.close(into)
        listening.join(timeout=1)
        assert not listening.is_alive()


def test_what_the_page_says_goes_to_claudio() -> None:
    stand = Stand()
    for said in ({"touched": True}, {"style": ["oro", "nucleo"]}, {"close": True}):
        stand.panel.from_page(said)
    assert stand.told == [{"touched": True}, {"style": ["oro", "nucleo"]}, {"close": True}]


def test_its_command_is_understood(tmp_path: Any) -> None:
    command = panel_command(tmp_path / "claudio.db", color="oro", shape="esagoni")
    assert command[1:3] == ["-m", "claudio.chat.panel"]
    chosen = options(command[3:])
    assert vars(chosen) == {"db": tmp_path / "claudio.db", "color": "oro", "shape": "esagoni"}

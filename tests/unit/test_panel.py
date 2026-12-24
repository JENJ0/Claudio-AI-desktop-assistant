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

from claudio.chat import panel as panel_module
from claudio.chat.panel import (
    AWAY,
    BRIEFLY_S,
    CHOICE_S,
    CLICK_WAIT_S,
    Panel,
    PanelWindow,
    close_only_the_chat,
    keep_the_page,
    options,
    script_runner,
)
from claudio.presence import APP_ID, WINDOW_CLASS
from claudio.presence import win32 as w32
from claudio.presence.extended import panel_command

HWND, BAR = 1234, 88
AWAY_NOW = {"do": "place", "rect": None}
QUIET = w32.SWP_NOACTIVATE | w32.SWP_ASYNCWINDOWPOS


class FakeWindows:
    """user32 and gdi32: what was asked, and the window's extended style."""

    def __init__(self) -> None:
        self.asked: list[tuple[Any, ...]] = []
        # WinForms adds the second one by itself (read from the real window, 22/12).
        self.extra = w32.WS_EX_NOACTIVATE | w32.WS_EX_APPWINDOW
        self.iconic = False
        self.shown: list[tuple[int, bool]] = []  # hidden or shown, and was it in Alt+Tab's list

    def IsIconic(self, _hwnd: int) -> bool:
        return self.iconic

    def ShowWindow(self, _hwnd: int, how: int) -> int:
        self.shown.append((how, not self.extra & w32.WS_EX_TOOLWINDOW))
        return 1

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
        self.page = SimpleNamespace(focus=False)
        self.panel = Panel(self.told.append)
        self.meet(self.scripts.append)

    def meet(self, run: Any) -> None:
        self.panel.meet(self.page, PanelWindow(HWND, self.windows, self.windows), run)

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
        {"do": "command", "text": "del C:\\x\n</script>", "number": 7},
        {"do": "heard", "text": "Che «ora» è?"},
        {"do": "place", "rect": [1190, 110, 1459, 1209], "after": BAR},
        {"do": "news"},
    )
    assert (stand.scripts, stand.windows.places()) == ([], [])
    stand.ready()
    assert stand.scripts == [
        'claudio.say("Cancello \\u00abtre\\u00bb \\"file\\".")',
        'claudio.command("del C:\\\\x\\n</script>", 7)',
        'claudio.heard("Che \\u00abora\\u00bb \\u00e8?")',
        "claudio.seen(true)",
        "claudio.news()",
    ]
    assert {place[1:5] for place in stand.windows.places() if place[0] == BAR} == {
        (1190, 110, 1459, 1209)
    }
    assert stand.told == [{"ready": True}]
    stand.scripts.clear()
    style = {"color": "oro", "shape": "esagoni", "wide": 45, "high": 40.5}
    stand.hear({"do": "style", **style})  # at once, now
    assert stand.scripts[-1] == 'claudio.style("oro", "esagoni", 45, 40.5)'
    stand.ready()  # said twice: nothing is done again
    assert len(stand.scripts) == 1


def test_the_page_says_that_the_command_is_written() -> None:
    stand = Stand()
    stand.ready()
    stand.panel.from_page({"shown": 7})
    assert stand.told[-1] == {"shown": 7}
    page = (Path(panel_module.__file__).parent / "static/index.html").read_text("utf-8")
    body = page[page.index("  command(text, number) {") : page.index("  seen(on) {")]
    assert body.index("code.textContent = text") < body.index('tell("shown", { number })')


@pytest.mark.parametrize("number", [True, "7", None])
def test_a_command_without_its_number_is_not_shown(number: Any) -> None:
    stand = Stand()
    stand.ready()
    stand.hear({"do": "command", "text": "del", "number": number})
    assert stand.scripts == []


def test_the_page_never_splits_a_sentence_by_itself() -> None:
    """JavaScript and Python do not agree on what a space is, and `at` counts Python's words."""
    stand = Stand()
    stand.ready()
    text = "Domani\x85\ufeffsole."
    stand.hear({"do": "word", "text": text, "at": 1, "ahead": "Massima nove"})
    assert stand.scripts == [
        'claudio.word(["Domani", "\\ufeffsole."], 1, ["Massima", "nove"])',
    ]


def test_the_page_knows_when_it_is_seen() -> None:
    """Away from the screen it reads nothing, for as long as it takes (it is there all day)."""
    stand = Stand()
    stand.ready()
    stand.hear(
        {"do": "place", "rect": [1190, 110, 1459, 1209], "after": BAR},
        {"do": "place", "rect": None},
    )
    assert stand.scripts == ["claudio.seen(true)", "claudio.seen(false)"]


def test_only_the_last_place_counts_when_it_becomes_ready() -> None:
    """«+» and at once «−»: it must not flash."""
    stand = Stand()
    stand.hear(
        {"do": "place", "rect": [1, 2, 3, 4], "after": BAR},
        {"do": "say", "text": "ciao"},
        {"do": "place", "rect": None},
    )
    stand.ready()
    assert {place[1:3] for place in stand.windows.places()} == {(AWAY, AWAY)}
    assert 'claudio.say("ciao")' in stand.scripts


@pytest.mark.parametrize("in_front", [True, False])
def test_sent_away_it_gives_the_keyboard_back(in_front: bool) -> None:
    """Far from the screen, but with the keyboard, it would take what the user writes."""
    windows = FakeWindows()
    windows.GetForegroundWindow = lambda: HWND if in_front else 5  # type: ignore[attr-defined]
    PanelWindow(HWND, windows, windows).place(None)
    windows.asked = [asked for asked in windows.asked if asked[0] != "SetWindowPos"]
    shown = [asked[2] for asked in windows.asked if asked[0] == "ShowWindowAsync"]
    assert shown == ([w32.SW_HIDE, w32.SW_SHOWNA] if in_front else [])


def test_place_never_activates() -> None:
    stand = Stand()
    stand.ready()
    stand.hear({"do": "place", "rect": [1190, 110, 1459, 1209], "after": BAR}, AWAY_NOW)
    away = QUIET | w32.SWP_NOSIZE | w32.SWP_NOZORDER
    still = QUIET | w32.SWP_NOSIZE | w32.SWP_NOMOVE
    assert stand.windows.places() == [
        # Up as the bar goes: asked only to be behind her, it once stayed under two windows (23/12).
        (w32.HWND_NOTOPMOST, 0, 0, 0, 0, still),
        (w32.HWND_TOPMOST, 0, 0, 0, 0, still),
        (BAR, 1190, 110, 1459, 1209, QUIET),  # wherever that is
        (None, AWAY, AWAY, 0, 0, away),
    ]


@pytest.mark.parametrize("over_a_game", [False, True])
def test_only_with_the_chat_open_it_is_among_the_windows(over_a_game: bool) -> None:
    """Alt+Tab, Win+Tab and the taskbar; from a film in full screen too, that sends it away."""
    stand = Stand()
    stand.windows.extra = w32.WS_EX_TOOLWINDOW
    stand.ready()
    place = {"do": "place", "rect": [1190, 110, 1459, 1209], "after": BAR}
    stand.hear(place, place)
    assert not stand.windows.extra & w32.WS_EX_TOOLWINDOW
    # Windows looks at the style only when a window is hidden or shown; and only once.
    assert stand.windows.shown == [(w32.SW_HIDE, False), (w32.SW_SHOWNA, True)]
    if over_a_game:
        stand.hear({**AWAY_NOW, "listed": True})
        assert not stand.windows.extra & w32.WS_EX_TOOLWINDOW
    stand.hear(AWAY_NOW)
    assert stand.windows.extra & w32.WS_EX_TOOLWINDOW
    assert stand.windows.shown[2:] == [(w32.SW_HIDE, True), (w32.SW_SHOWNA, False)]


@pytest.mark.parametrize("again", [True, False], ids=["second time", "never"])
def test_without_our_mark_it_is_not_among_the_windows(
    again: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """The mark alone keeps «scrivi» and «chiudi» away from it, once Alt+Tab shows it."""
    windows = FakeWindows()
    windows.extra, marks = w32.WS_EX_TOOLWINDOW, iter([0, int(again)])
    windows.SetPropW = lambda *_: next(marks)  # type: ignore[attr-defined]
    window = PanelWindow(HWND, windows, windows)
    window.prepare((1459, 1209))
    window.place((1190, 110, 1459, 1209), BAR)
    assert bool(windows.extra & w32.WS_EX_TOOLWINDOW) is not again
    assert ("marchio" in caplog.text) is not again
    assert next(marks, None) is None  # asked for again


def test_minimized_with_all_the_others_it_comes_back() -> None:
    """Win+D: from there no place would bring it back."""
    windows = FakeWindows()
    window = PanelWindow(HWND, windows, windows)
    how = [w32.SW_HIDE, w32.SW_SHOWNOACTIVATE]  # hidden first: from another virtual desktop too
    for windows.iconic in (False, True):
        window.place((1190, 110, 1459, 1209), BAR)
        asked = [asked[2] for asked in windows.asked if asked[0] == "ShowWindowAsync"]
        assert asked == (how if windows.iconic else [])


def test_the_box_can_take_the_keyboard_after_ready() -> None:
    """The bit keeps it from stealing the keyboard while it is born; pywebview puts it back at
    every activation unless its `focus` says otherwise."""
    stand = Stand()
    assert stand.windows.extra & w32.WS_EX_NOACTIVATE
    assert stand.page.focus is False
    stand.ready()
    assert not stand.windows.extra & w32.WS_EX_NOACTIVATE
    assert stand.page.focus is True


class Pointed(FakeWindows):
    """The panel in front, at 10-1010 and 20-820, with the pointer somewhere."""

    def __init__(self, pointer: tuple[int, int]) -> None:
        super().__init__()
        self.pointer, self.front, self.button = pointer, HWND, 0

    def GetAsyncKeyState(self, key: int) -> int:
        return self.button if key == 1 else 0

    def GetForegroundWindow(self) -> int:
        return self.front

    def GetCursorPos(self, point: Any) -> int:
        point._obj.x, point._obj.y = self.pointer
        return 1

    def GetWindowRect(self, _hwnd: int, rect: Any) -> int:
        found = rect._obj
        found.left, found.top, found.right, found.bottom = 10, 20, 1010, 820
        return 1


class Activated:
    """A panel that Windows brings in front; `wait` ends the time given to the page's word."""

    def __init__(self, pointer: tuple[int, int] = (500, 400), button: int = 0) -> None:
        self.windows, self.told, self.now = Pointed(pointer), [], 100.0
        self.windows.button = button
        self.later: list[tuple[float, Any]] = []
        self.panel = Panel(
            self.told.append,
            clock=lambda: self.now,
            later=lambda seconds, action: self.later.append((seconds, action)),
        )
        window = PanelWindow(HWND, self.windows, self.windows)
        self.panel.meet(None, window, lambda _code: None)
        window.place((10, 20, 1000, 800), BAR)
        self.windows.asked.clear()
        self.fronts = SimpleNamespace(chosen=False, gone=False, left=lambda: None)
        window.fronts = self.fronts  # type: ignore[assignment]

    def wait(self) -> None:
        for seconds, action in self.later:
            self.now += seconds
            action()
        self.later.clear()

    @property
    def given_back(self) -> bool:
        """The keyboard; and the panel is behind the bar again, not over who covered them."""
        hidden = ("ShowWindowAsync", HWND, w32.SW_HIDE) in self.windows.asked
        assert hidden == (self.windows.places()[-1:] == [(BAR, 0, 0, 0, 0, BEHIND)])
        return hidden


BEHIND = QUIET | w32.SWP_NOSIZE | w32.SWP_NOMOVE
DOWN = -32768  # a button of the mouse, as GetAsyncKeyState says it


@pytest.mark.parametrize(("pointer", "button"), [((9, 400), 0), ((1010, 400), DOWN)])
def test_in_front_without_a_click_it_gives_the_keyboard_back(
    pointer: tuple[int, int], button: int
) -> None:
    """He used the panel, went to another window and closed it: Windows goes back to the last
    one used, whatever its style (seen on the screen, 22/12)."""
    stand = Activated(pointer, button)
    stand.panel.activated()
    # At once, but never here: on the window's own thread the last order would come first, and
    # leave the panel over the others (review, 22/12).
    assert [seconds for seconds, _ in stand.later] == [0]
    assert not stand.given_back
    stand.wait()
    assert stand.given_back
    assert stand.told == []


@pytest.mark.parametrize("button", [0, 1], ids=["still", "pressed a moment ago"])
def test_the_pointer_over_it_is_not_a_click(button: int) -> None:
    """The window he closed was over the panel, and so is the pointer: what he writes next would
    go in the box, and Enter would send it (review, 22/12). The click may have closed that one."""
    stand = Activated(button=button)
    stand.panel.activated()
    assert not stand.given_back
    stand.wait()
    assert stand.given_back


def test_a_quick_click_nobody_has_seen_waits_for_the_page() -> None:
    """The graphics had already asked Windows about it: the keyboard went away at every click
    (seen on the screen, 22/12)."""
    stand = Activated(button=0)
    stand.panel.activated()
    assert [seconds for seconds, _ in stand.later] == [CLICK_WAIT_S]


@pytest.mark.parametrize("click_first", [True, False])
def test_a_click_keeps_it_in_front_and_brings_the_bar(click_first: bool) -> None:
    """A quick one, over when Windows says that the panel is in front."""
    stand = Activated(button=1)  # «pressed a moment ago»: at times said, at times not
    if click_first:  # the page and Windows speak on two roads
        stand.panel.from_page({"clicked": True})
        stand.now += 0.01
    stand.panel.activated()
    if not click_first:
        stand.now += CLICK_WAIT_S / 2
        stand.panel.from_page({"clicked": True})
    stand.wait()
    assert not stand.given_back
    assert stand.told == [{"front": True}]


def test_with_the_button_still_down_the_page_need_not_say_it() -> None:
    """On a busy PC its word may take longer than he does to start writing."""
    stand = Activated(button=DOWN)
    stand.panel.activated()
    stand.wait()
    assert not stand.given_back


@pytest.mark.parametrize(("away", "kept"), [(BRIEFLY_S - 1, True), (BRIEFLY_S + 1, False)])
def test_back_after_a_moment_he_goes_on_writing(away: float, kept: bool) -> None:
    """The Start menu, a picture of the screen: he was writing here, and there is no click."""
    stand = Activated(button=DOWN)
    stand.panel.activated()
    stand.now += 60
    stand.panel.deactivated()
    stand.now += away
    stand.windows.button = 0
    stand.panel.activated()
    stand.wait()
    assert stand.given_back != kept


def test_a_keyboard_given_back_is_not_a_place_he_was_in() -> None:
    stand = Activated()
    for _ in range(2):  # the window behind is closed too, a moment later
        stand.windows.asked.clear()
        stand.panel.activated()
        stand.wait()
        assert stand.given_back
        stand.panel.deactivated()
        stand.now += 1


def test_already_left_it_is_not_hidden_for_nothing() -> None:
    stand = Activated()
    stand.panel.activated()
    stand.windows.front = 5
    stand.wait()
    assert not stand.given_back


@pytest.mark.parametrize("pointer", [(500, 400), (9, 400)], ids=["over it", "elsewhere"])
def test_chosen_among_the_windows_it_is_like_a_click(pointer: tuple[int, int]) -> None:
    """Alt+Tab, Win+Tab, the button on the taskbar: the keyboard stays and the bar follows."""
    stand = Activated(pointer)
    stand.fronts.chosen = True
    stand.panel.activated()
    assert [seconds for seconds, _ in stand.later] == [CHOICE_S]
    stand.wait()
    assert not stand.given_back
    # Widened only to show a command, it must not go away while he is there.
    assert stand.told == [{"front": True}, {"touched": True}]


def test_chosen_again_after_a_moment_the_bar_comes_too() -> None:
    """Alt+Tab to another window and back: he was writing here, but it is under that window."""
    stand = Activated(button=DOWN)
    stand.panel.activated()
    stand.panel.deactivated()
    stand.now += BRIEFLY_S - 1
    stand.windows.button, stand.fronts.chosen = 0, True
    stand.panel.activated()
    stand.wait()
    assert not stand.given_back
    assert {"front": True} in stand.told


@pytest.mark.parametrize("slow", [False, True])
def test_back_after_a_moment_with_the_pointer_elsewhere(slow: bool) -> None:
    """The window he had opened over it has closed, at once or a little late."""
    stand = Activated((1500, 400))
    stand.panel.from_page({"clicked": True})
    stand.panel.activated()
    stand.now += 60
    stand.panel.deactivated()
    stand.now += BRIEFLY_S - 1
    stand.fronts.chosen, stand.fronts.gone = slow, not slow
    stand.panel.activated()
    stand.fronts.chosen, stand.fronts.gone = False, True
    stand.wait()
    assert not stand.given_back


def test_a_quick_click_is_told_once() -> None:
    stand = Activated()
    stand.fronts.chosen = True  # the window he comes from is still there
    stand.panel.activated()
    stand.panel.from_page({"clicked": True})
    stand.wait()
    assert stand.told == [{"front": True}]


def test_a_window_slow_to_go_is_not_a_choice() -> None:
    """Some are still there when Windows has already passed the keyboard on."""
    stand = Activated()
    stand.fronts.chosen = True
    stand.panel.activated()
    stand.fronts.chosen, stand.fronts.gone = False, True
    stand.wait()
    assert stand.given_back
    assert stand.told == []


def test_chosen_and_left_at_once_nothing_moves() -> None:
    stand = Activated()
    stand.fronts.chosen = True
    stand.panel.activated()
    stand.windows.front = 5
    stand.wait()
    assert not stand.given_back
    assert stand.told == []


def test_after_a_window_that_has_gone_it_waits_for_no_click() -> None:
    """Or the next window comes up too late to know that it was the conversation's turn."""
    stand = Activated()
    stand.fronts.gone = True
    stand.panel.activated()
    assert [seconds for seconds, _ in stand.later] == [0]
    stand.wait()
    assert stand.given_back


@pytest.mark.parametrize(
    ("reason", "ending", "cancelled"),
    [
        ("UserClosing", False, True),
        ("TaskManagerClosing", False, True),  # what .NET calls a plain WM_CLOSE (tried, 23/12)
        ("UserClosing", True, False),
        ("WindowsShutDown", False, False),
    ],
)
def test_closed_from_the_list_of_the_windows_only_the_chat_closes(
    reason: str, ending: bool, cancelled: bool
) -> None:
    """The X there, or Alt+F4: the process would end, and count as a fall. But Claudio can still
    end it, and it never holds back Windows that shuts down."""
    stand = Stand()
    if ending:
        stand.panel.hear([b'{"do": "stop"}'])
    how = SimpleNamespace(CloseReason=reason, Cancel=False)
    close_only_the_chat(stand.panel)(None, how)
    assert how.Cancel is cancelled
    assert stand.told == ([{"close": True}] if cancelled else [])


class OnScreen(FakeWindows):
    def GetSystemMetrics(self, which: int) -> int:
        return (3840, 2160)[which]


def test_its_foot_follows_the_mouse_and_only_then_claudio_knows() -> None:
    stand = Stand()
    stand.windows = OnScreen()
    stand.meet(stand.scripts.append)
    stand.ready()
    stand.told.clear()
    place = {"do": "place", "rect": [1190, 110, 1459, 1209], "after": BAR}
    stand.hear(place)
    stand.windows.asked.clear()
    stand.panel.from_page({"stretch": 40.5})
    stays = QUIET | w32.SWP_NOMOVE | w32.SWP_NOZORDER
    assert stand.windows.places() == [(None, 0, 0, 1459, 874, stays)]
    assert any(asked[0] == "SetWindowRgn" for asked in stand.windows.asked)  # the round corners
    assert stand.told == []
    stand.hear(place)  # the click on the foot has brought it in front: with the height of before
    assert stand.windows.places()[-1] == (BAR, 1190, 110, 1459, 874, QUIET)
    chosen = {"style": ["oro", "nucleo", 38, 40.5]}
    stand.panel.from_page(chosen)
    assert stand.told == [chosen]
    stand.hear(place)  # from now on the bar decides again
    assert stand.windows.places()[-1] == (BAR, 1190, 110, 1459, 1209, QUIET)


def test_closed_while_he_drags_its_foot_it_opens_as_the_bar_says() -> None:
    stand = Stand()
    stand.windows = OnScreen()
    stand.meet(stand.scripts.append)
    stand.ready()
    place = {"do": "place", "rect": [1190, 110, 1459, 1209], "after": BAR}
    stand.hear(place)
    stand.panel.from_page({"stretch": 40.5})
    stand.hear(AWAY_NOW)
    before = len(stand.windows.asked)
    stand.panel.from_page({"stretch": 50})  # it was already on its way
    assert len(stand.windows.asked) == before
    stand.hear(place)
    assert stand.windows.places()[-1] == (BAR, 1190, 110, 1459, 1209, QUIET)


def test_the_page_says_every_click_and_the_measures() -> None:
    """Only its words say so: without the first the keyboard would leave him at every click."""
    page = (Path(panel_module.__file__).parent / "static/index.html").read_text("utf-8")
    assert 'addEventListener("pointerdown", () => tell("clicked")' in page
    assert 'tell("style", { color: name, shape, wide, high })' in page


def test_it_is_born_away_from_the_screen_and_off_the_taskbar() -> None:
    """With both bits the button came at the first click: a second CLAUDIO, it seemed (22/12)."""
    windows = FakeWindows()
    PanelWindow(HWND, windows, windows).prepare((1459, 1209))
    assert windows.extra & w32.WS_EX_TOOLWINDOW
    assert not windows.extra & w32.WS_EX_APPWINDOW
    assert windows.extra & w32.WS_EX_NOACTIVATE
    assert windows.places() == [(None, AWAY, AWAY, 1459, 1209, QUIET | w32.SWP_NOZORDER)]
    assert ("SetPropW", HWND, WINDOW_CLASS, 1) in windows.asked  # how the pictures know it


def test_it_is_born_out_of_the_photos() -> None:
    """A picture for Claude may be taken while it opens: only Claudio knows, and he says when
    it may be seen again."""
    stand = Stand()
    PanelWindow(HWND, stand.windows, stand.windows).prepare((1459, 1209))
    stand.hear({"do": "place", "rect": [1190, 110, 1459, 1209], "after": BAR})
    stand.ready()
    how = [asked for asked in stand.windows.asked if asked[0] == "SetWindowDisplayAffinity"]
    assert how == [("SetWindowDisplayAffinity", HWND, w32.WDA_EXCLUDEFROMCAPTURE)]
    names = [asked[0] for asked in stand.windows.asked]
    assert names.index("SetWindowDisplayAffinity") < names.index("SetWindowPos")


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
    PanelWindow(HWND, windows, windows).place((10, 20, 1000, 800), BAR)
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
        b'{"do": "word", "text": "ciao", "at": 1, "ahead": ""}',
        b'{"do": "place"}',
        b'{"do": "place", "rect": [1, 2, 3]}',
        b'{"do": "place", "rect": [1, 2, 3, "4"]}',
        b'{"do": "place", "rect": [1, 2, 0, 4]}',
        b'{"do": "place", "rect": [1, 2, 3, 4]}',
        b'{"do": "place", "rect": [1, 2, 3, 4], "after": "8"}',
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
    stand.meet(lambda _script: 1 / 0)
    stand.hear({"do": "say", "text": "segreto"}, {"do": "place", "rect": None})
    assert stand.windows.places()
    assert caplog.records
    assert "segreto" not in caplog.text


class FakeForm:
    """The window of pywebview: what it was asked to do later waits in `later`."""

    def __init__(self, browser: Any) -> None:
        self.webview: Any = browser
        self.later: list[Any] = []

    def BeginInvoke(self, action: Any) -> None:
        self.later.append(action)


class Hook:
    """An event of .NET: `+=` adds a listener."""

    def __init__(self) -> None:
        self.listeners: list[Any] = []

    def __iadd__(self, listener: Any) -> Hook:
        self.listeners.append(listener)
        return self

    def fire(self, *what: Any) -> None:
        for listener in self.listeners:
            listener(*what)


@pytest.mark.parametrize(
    ("kind", "left"),
    [
        ("RenderProcessExited", [1]),
        ("BrowserProcessExited", [1]),
        ("GpuProcessExited", []),  # the browser starts it again by itself
        ("RenderProcessUnresponsive", []),  # it may pass
    ],
)
def test_a_page_that_falls_ends_the_process(kind: str, left: list[int]) -> None:
    """Claudio starts another one: here the page would stay an error for the whole day, and the
    exact command with it."""
    exits: list[int] = []
    core = SimpleNamespace(ProcessFailed=Hook())
    view = SimpleNamespace(CoreWebView2InitializationCompleted=Hook(), CoreWebView2=core)
    keep_the_page(view, exits.append)
    assert view.AllowExternalDrop is False  # a file dropped on it would take the page's place
    view.CoreWebView2InitializationCompleted.fire(view, SimpleNamespace(IsSuccess=False))
    assert not core.ProcessFailed.listeners
    view.CoreWebView2InitializationCompleted.fire(view, SimpleNamespace(IsSuccess=True))
    core.ProcessFailed.fire(core, SimpleNamespace(ProcessFailedKind=kind))
    assert exits == left


def test_a_script_never_waits_for_the_page(caplog: pytest.LogCaptureFixture) -> None:
    """pywebview's own `run_js` waits for an answer that never comes when the script fails: the
    panel went deaf, and stayed over a game."""
    done: list[str] = []
    form = FakeForm(SimpleNamespace(ExecuteScriptAsync=done.append))
    run = script_runner(form, action=lambda function: function)
    run("claudio.news()")
    assert done == []  # only asked: whoever reads Claudio's lines goes on
    form.later.pop()()
    assert done == ["claudio.news()"]
    form.webview = None  # the browser has died
    run("claudio.say('segreto')")
    form.later.pop()()  # on the window's own thread: an error there would open a dialog
    assert "la pagina non risponde" in caplog.text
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


def test_a_panel_closed_before_it_is_ready_never_shows_up() -> None:
    """«+» and at once «−»: the page may become ready while the window closes."""
    stand = Stand()
    lines = [
        {"do": "say", "text": "ciao"},
        {"do": "place", "rect": [1, 2, 3, 4], "after": BAR},
        {"do": "stop"},
    ]
    stand.panel.hear(json.dumps(line).encode() for line in lines)
    stand.ready()
    assert stand.windows.places() == []
    assert stand.scripts == []


@pytest.mark.parametrize("stuck", [True, False])
def test_a_browser_that_does_not_close_is_ended_all_the_same(
    stuck: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    ended, closing = threading.Event(), threading.Event()
    monkeypatch.setattr(panel_module, "END_WAIT_S", 0.05)
    monkeypatch.setattr(panel_module.os, "_exit", lambda _code: ended.set())
    monkeypatch.setattr(panel_module.sys, "stdin", SimpleNamespace(buffer=[]))

    def destroy() -> None:
        closing.set()
        if stuck:
            assert ended.wait(5)

    panel_module._listen(Stand().panel, SimpleNamespace(destroy=destroy))
    assert closing.is_set()
    assert ended.wait(5)


def test_the_window_is_made_the_quiet_way(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Without `_quiet_form`, or with other options, the panel takes the keyboard while it is
    born, and only the real screen would show it."""
    order: list[str] = []
    made: dict[str, Any] = {}

    class Hook:
        def __iadd__(self, listener: Any) -> Hook:
            self.fire = listener
            return self

    native: Any = FakeForm(None)
    native.Handle = SimpleNamespace(ToInt64=lambda: HWND)
    native.Activated, native.Deactivate, native.FormClosing = Hook(), Hook(), Hook()
    events = SimpleNamespace(before_show=Hook())

    def create_window(_title: str, url: str, **options: Any) -> Any:
        order.append("window")
        made.update(options, url=url)
        return SimpleNamespace(events=events, native=native)

    class Window:
        def __init__(self, _hwnd: int) -> None:
            self.prepare = lambda size: made.update(size=size) or order.append("prepared")
            self.pressed = lambda: order.append("asked who clicked") or True
            self.pointed = lambda: True
            self.leave_front = lambda: order.append("keyboard given back")
            self.fronts = SimpleNamespace(came="came", left=lambda: order.append("left"))

    def start(**options: Any) -> None:
        order.append("start")
        made.update(options)

    webview = SimpleNamespace(create_window=create_window, start=start)
    monkeypatch.setitem(panel_module.sys.modules, "webview", webview)
    monkeypatch.setitem(panel_module.sys.modules, "System", SimpleNamespace(Action=lambda f: f))
    monkeypatch.setattr(panel_module, "PanelWindow", Window)
    monkeypatch.setattr(panel_module, "_quiet_form", lambda: order.append("quiet"))
    monkeypatch.setattr(panel_module, "serve_in_thread", lambda *_, **__: None)
    monkeypatch.setattr(panel_module, "_listen", lambda *_: None)
    monkeypatch.setattr(panel_module.w32.user32, "SetProcessDpiAwarenessContext", lambda _: 1)
    monkeypatch.setattr(panel_module.w32, "name_app", lambda name: made.update(app=name))
    monkeypatch.setattr(panel_module.w32, "watch_front", lambda heard: made.update(heard=heard))
    monkeypatch.setattr(
        panel_module.sys,
        "argv",
        ["panel", "--db", str(tmp_path / "c.db"), "--wide", "45", "--high", "40.5"],
    )
    monkeypatch.setenv("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS", "")
    panel_module.main()
    assert os.environ["WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"] == "--no-proxy-server"
    assert order == ["quiet", "window", "start"]
    assert "wide=45&high=40.5" in made["url"]
    screen = [panel_module.w32.user32.GetSystemMetrics(i) for i in (0, 1)]
    asked = {name: made[name] for name in ("focus", "min_size", "x", "y")}
    assert asked == {"focus": False, "min_size": (0, 0), "x": AWAY, "y": AWAY}
    # Under the same button as his shortcut, and with its icon.
    assert (made["app"], made["icon"]) == (APP_ID, str(tmp_path / "claudio.ico"))
    events.before_show.fire()
    native.later.pop()()  # on the window's own thread: the only one that hears Windows
    assert made["heard"] == "came"
    native.Activated.fire(None, None)
    assert order[3:] == ["prepared"]  # in the middle of an activation Windows would not hear
    native.later.pop()()
    assert order[3:] == ["prepared", "asked who clicked"]
    assert made["size"] == (screen[0] * 45 // 100, int(screen[1] * 40.5 / 100))
    native.Deactivate.fire(None, None)
    assert order[-1] == "left"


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
    style = {"color": "oro", "shape": "esagoni", "wide": 45, "high": 40.5}
    command = panel_command(tmp_path / "claudio.db", **style)
    assert command[1:3] == ["-m", "claudio.chat.panel"]
    chosen = options(command[3:])
    assert vars(chosen) == {"db": tmp_path / "claudio.db", **style}

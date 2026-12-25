"""What counts as private: words in the title or process, and Chrome incognito windows."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from claudio.config import PcSettings
from claudio.pc import privacy, windows
from claudio.pc.privacy import Box, Layer
from claudio.pc.tools import (
    HIDDEN_NOTE,
    MINIMISED_WHY,
    MOVED_WHY,
    PRIVATE_NO_SCREENSHOT,
    PRIVATE_NOT_READ,
    SCREENSHOT_SETTLE_S,
    PcTools,
    ToolCall,
    Window,
)
from tests.unit.test_pc_tools import FakeDesktop, retitle


@pytest.fixture
def desk() -> FakeDesktop:
    return FakeDesktop()


@pytest.fixture
def tools(desk: FakeDesktop, tmp_path: Path) -> Any:
    t = PcTools(desk, PcSettings(), home=tmp_path)
    yield t
    t.close()


def call(name: str, id: str = "t1", **args: Any) -> ToolCall:
    return ToolCall(id, name, args)


def test_incognito_mark_in_italian_and_english() -> None:
    assert privacy.incognito_in(["x", "about:blank - Google Chrome (In incognito)"])
    assert privacy.incognito_in(["about:blank - Google Chrome (Incognito)"])


def test_a_page_about_incognito_is_not_private() -> None:
    names = ["Incognito mode explained - YouTube - Google Chrome", "Nuova scheda"]
    assert not privacy.incognito_in(names)


def test_a_failed_walk_counts_as_incognito() -> None:
    def walk() -> Iterator[str]:
        yield "first"
        raise RuntimeError("UI Automation failed")

    assert privacy.incognito_in(walk())


def test_a_slow_walk_counts_as_incognito() -> None:
    ticks = iter([0.0, privacy.INCOGNITO_TIMEOUT_S + 1.0])  # the clock is read once per name
    assert privacy.incognito_in(["a", "b", "c"], clock=lambda: next(ticks))


def test_the_walk_is_bounded() -> None:
    read = 0

    def walk() -> Iterator[str]:
        nonlocal read
        for index in range(1000):
            read += 1
            yield "about:blank (Incognito)" if index == 998 else "plain"

    assert not privacy.incognito_in(walk())
    assert read <= privacy.INCOGNITO_NODES


def test_private_by_word_or_incognito() -> None:
    words = PcSettings().private_windows
    assert privacy.is_private(Window(1, "Conti-banca.kdbx - KeePassXC", "keepassxc.exe"), words)
    assert privacy.is_private(Window(1, "Apri database", "keepassxc.exe"), words)  # its program
    assert privacy.is_private(
        Window(2, "YouTube - Google Chrome", "chrome.exe", incognito=True), words
    )
    assert not privacy.is_private(Window(2, "YouTube - Google Chrome", "chrome.exe"), words)


async def test_incognito_window_is_never_read_nor_shot(tools: PcTools, desk: FakeDesktop) -> None:
    desk.open_windows[1] = Window(2, "YouTube - Google Chrome", "chrome.exe", incognito=True)
    read = await tools.run(call("read_window", window="YouTube"))
    shot = await tools.run(call("look_at_screen", window="YouTube"))
    assert read.error and shot.error
    assert not [d for d in desk.done if d[0] in ("read", "screenshot")]


# --- private titles never reach Claude or the online voice -------------------------------------

SECRETS = ("Conti-banca", "Referto-medico")


@pytest.fixture
def private_desk(desk: FakeDesktop) -> FakeDesktop:
    desk.open_windows = [
        Window(1, "Senza nome - Blocco note", "notepad.exe", active=True),
        Window(2, "YouTube - Google Chrome", "chrome.exe"),
        Window(3, "Conti-banca.kdbx - KeePassXC", "keepassxc.exe"),
        Window(4, "Referto-medico - Google Chrome", "chrome.exe", incognito=True),
    ]
    return desk


def test_list_windows_hides_private_titles(tools: PcTools, private_desk: FakeDesktop) -> None:
    shown = tools._list_windows()
    assert "private window (keepassxc.exe)" in shown
    assert "private window (chrome.exe)" in shown
    assert "YouTube - Google Chrome" in shown
    assert not any(secret in shown for secret in SECRETS)


@pytest.mark.parametrize("window", ["keepassxc", "chrome"])
@pytest.mark.parametrize("tool", ["focus_window", "close_window", "read_window", "look_at_screen"])
async def test_no_tool_result_carries_a_private_title(
    tools: PcTools, private_desk: FakeDesktop, tool: str, window: str
) -> None:
    if window == "chrome":  # the incognito window must be the only one of Chrome
        private_desk.open_windows = [w for w in private_desk.open_windows if w.handle != 2]
    outcome = await tools.run(call(tool, window=window))
    assert not any(secret in outcome.text for secret in SECRETS)
    # the tool did what it should: a broken tool must not pass for "no title shown"
    if tool in ("focus_window", "close_window"):
        assert not outcome.error
    elif tool == "read_window":
        assert outcome.error and PRIVATE_NOT_READ in outcome.text
    else:
        assert outcome.error and PRIVATE_NO_SCREENSHOT in outcome.text


@pytest.mark.parametrize("tool", ["close_window", "type_text"])
async def test_the_spoken_question_hides_a_private_title(
    tools: PcTools, private_desk: FakeDesktop, tool: str
) -> None:
    extra = {"text": "ciao"} if tool == "type_text" else {}
    said = await tools.describe_calls([call(tool, window="keepassxc", **extra)])
    assert "keepassxc (privata)" in said
    assert not any(secret in said for secret in SECRETS)


async def test_a_private_window_is_found_only_by_its_program(
    tools: PcTools, private_desk: FakeDesktop
) -> None:
    by_title = await tools.run(call("focus_window", window="Conti-banca"))
    assert by_title.error
    assert ("focus", "Conti-banca.kdbx - KeePassXC") not in private_desk.done
    by_program = await tools.run(call("focus_window", window="keepassxc"))
    assert not by_program.error
    assert ("focus", "Conti-banca.kdbx - KeePassXC") in private_desk.done


async def test_the_typed_into_check_hides_a_private_title(
    tools: PcTools, private_desk: FakeDesktop
) -> None:
    named = call("type_text", text="ciao", window="chrome")
    await tools.describe_calls([named])  # the question names the public Chrome tab
    retitle(private_desk, 2, "Conti-banca password - Google Chrome")
    outcome = await tools.run(named)
    assert outcome.error and "Nothing was typed" in outcome.text
    assert not any(secret in outcome.text for secret in SECRETS)


# --- screenshots: private windows and what covers the shot are painted black --------------------

WORDS = PcSettings().private_windows
NOTEPAD = Window(1, "Senza nome - Blocco note", "notepad.exe", active=True)
CHROME = Window(2, "YouTube - Google Chrome", "chrome.exe")
KEEPASS = Window(3, "Conti-banca.kdbx - KeePassXC", "keepassxc.exe")


def private(window: Window) -> bool:
    return privacy.is_private(window, WORDS)


def test_whole_screen_hides_only_private_layers() -> None:
    layers = [
        Layer(NOTEPAD, (0, 0, 10, 10)),
        Layer(KEEPASS, (20, 20, 30, 30)),
        Layer(CHROME, (40, 40, 50, 50)),
    ]
    assert privacy.boxes_to_hide(layers, None, private) == [(20, 20, 30, 30)]


def test_window_shot_hides_what_is_above_it_but_not_click_through_overlays() -> None:
    glass = Window(9, "Overlay", "overlay.exe")
    layers = [
        Layer(glass, (0, 0, 99, 99), click_through=True),  # harmless overlay: not covered
        Layer(replace(KEEPASS, handle=8), (1, 1, 2, 2), click_through=True),  # private: covered
        Layer(CHROME, (3, 3, 4, 4)),  # in front of the target: covered
        Layer(NOTEPAD, (0, 0, 100, 100)),
    ]
    assert privacy.boxes_to_hide(layers, NOTEPAD, private) == [(1, 1, 2, 2), (3, 3, 4, 4)]


def test_nothing_below_the_target_is_hidden() -> None:
    layers = [Layer(NOTEPAD, (0, 0, 100, 100)), Layer(KEEPASS, (5, 5, 50, 50))]
    assert privacy.boxes_to_hide(layers, NOTEPAD, private) == []


def test_black_out_moves_by_origin_and_clips() -> None:
    from PIL import Image

    white = Image.new("RGB", (100, 100), (255, 255, 255))
    out = privacy.black_out(white, [(60, 60, 70, 70)], (50, 50))
    assert out.getpixel((15, 15)) == (0, 0, 0) and out.getpixel((5, 5)) == (255, 255, 255)
    assert privacy.black_out(white, [(-20, -20, 10, 10)], (0, 0)).getpixel((5, 5)) == (0, 0, 0)
    assert white.getpixel((15, 15)) == (255, 255, 255)  # the original is untouched


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> list[tuple[list[Box], tuple[int, int]]]:
    calls: list[tuple[list[Box], tuple[int, int]]] = []

    def black_out(image: Any, boxes: Any, origin: tuple[int, int]) -> Any:
        calls.append((list(boxes), origin))
        return image

    monkeypatch.setattr(privacy, "black_out", black_out)
    return calls


async def test_whole_screen_masks_a_private_window_behind(
    tools: PcTools, desk: FakeDesktop, spy: list[Any]
) -> None:
    out = await tools.run(call("look_at_screen", whole_screen=True))
    assert not out.error and out.image is not None
    assert spy == [([(0, 0, 2560, 1440)], (0, 0))]  # only KeePassXC's box
    assert HIDDEN_NOTE in out.text and "KeePassXC" not in out.text


async def test_a_shot_with_nothing_covered_carries_no_note(
    tools: PcTools, desk: FakeDesktop, spy: list[Any]
) -> None:
    desk.open_windows = desk.open_windows[:2]
    out = await tools.run(call("look_at_screen", whole_screen=True))
    assert not out.error and HIDDEN_NOTE not in out.text


async def test_whole_screen_with_a_private_window_in_front_is_masked_not_refused(
    tools: PcTools, desk: FakeDesktop, spy: list[Any]
) -> None:
    desk.open_windows = [replace(KEEPASS, active=True), replace(NOTEPAD, active=False)]
    out = await tools.run(call("look_at_screen", whole_screen=True))
    assert not out.error and out.image is not None and spy


async def test_window_shot_masks_what_covers_it(
    tools: PcTools, desk: FakeDesktop, spy: list[Any]
) -> None:
    layers = [Layer(KEEPASS, (50, 50, 80, 80)), Layer(NOTEPAD, (10, 20, 300, 400))]
    desk.layer_script = [layers, layers]
    out = await tools.run(call("look_at_screen"))
    assert not out.error and HIDDEN_NOTE in out.text
    assert spy == [([(50, 50, 80, 80)], (10, 20))]


async def test_a_minimised_window_is_refused(tools: PcTools, desk: FakeDesktop) -> None:
    desk.layer_script = [[Layer(CHROME, (0, 0, 9, 9))]]  # the active notepad is not on screen
    out = await tools.run(call("look_at_screen"))
    assert out.error and out.text == MINIMISED_WHY.format(window=NOTEPAD.title)
    assert not [d for d in desk.done if d[0] == "screenshot"]
    desk.shot_none = True  # or the grab finds nothing
    again = await tools.run(call("look_at_screen"))
    assert again.error and again.text == out.text and again.image is None


async def test_a_window_turning_private_during_the_shot_is_refused(
    tools: PcTools, desk: FakeDesktop
) -> None:
    secret = replace(NOTEPAD, title=".env - Blocco note")
    desk.layer_script = [[Layer(NOTEPAD, (0, 0, 9, 9))], [Layer(secret, (0, 0, 9, 9))]]
    out = await tools.run(call("look_at_screen"))
    assert out.error and out.image is None and ".env" not in out.text


async def test_a_private_window_appearing_during_the_shot_is_masked(
    tools: PcTools, desk: FakeDesktop, spy: list[Any]
) -> None:
    desk.layer_script = [
        [Layer(NOTEPAD, (0, 0, 2560, 1440))],
        [Layer(KEEPASS, (7, 8, 90, 91)), Layer(NOTEPAD, (0, 0, 2560, 1440))],
    ]
    out = await tools.run(call("look_at_screen", whole_screen=True))
    assert not out.error and spy == [([(7, 8, 90, 91)], (0, 0))]


async def test_a_window_private_before_the_shot_is_refused(
    tools: PcTools, desk: FakeDesktop
) -> None:
    secret = replace(NOTEPAD, title=".env - Blocco note")
    desk.layer_script = [[Layer(secret, (0, 0, 9, 9))], [Layer(NOTEPAD, (0, 0, 9, 9))]]
    out = await tools.run(call("look_at_screen"))
    assert out.error and out.text == PRIVATE_NO_SCREENSHOT and out.image is None


async def test_a_window_that_moved_during_the_shot_is_refused(
    tools: PcTools, desk: FakeDesktop
) -> None:
    desk.layer_script = [[Layer(NOTEPAD, (0, 0, 9, 9))], [Layer(NOTEPAD, (5, 5, 20, 20))]]
    out = await tools.run(call("look_at_screen"))
    assert out.error and out.text == MOVED_WHY and out.image is None


# --- only what touches the photographed area counts ------------------------------


def test_touching_keeps_boxes_that_overlap_the_area() -> None:
    area = (100, 100, 200, 200)
    inside, across, outside = (120, 120, 130, 130), (50, 150, 150, 160), (300, 300, 400, 400)
    edge_only = (200, 100, 250, 200)  # shares the border line, not a pixel
    assert privacy.touching([inside, across, outside, edge_only], area) == [inside, across]


async def test_a_box_outside_the_shot_adds_no_black_and_no_note(
    tools: PcTools, desk: FakeDesktop, spy: list[Any]
) -> None:
    taskbar = Window(7, "Taskbar", "explorer.exe")
    layers = [Layer(taskbar, (0, 0, 5, 5)), Layer(NOTEPAD, (10, 20, 300, 400))]
    desk.layer_script = [layers, layers]
    out = await tools.run(call("look_at_screen"))
    assert not out.error and HIDDEN_NOTE not in out.text and spy == []


def test_boxes_to_hide_refuses_a_target_that_is_not_listed() -> None:
    with pytest.raises(ValueError):
        privacy.boxes_to_hide([Layer(CHROME, (0, 0, 9, 9))], NOTEPAD, private)


# --- the click-through rule -----------------------------------------------------------------------


def test_click_through_needs_both_style_bits() -> None:
    assert windows._click_through(windows.WS_EX_TRANSPARENT | windows.WS_EX_LAYERED)
    assert not windows._click_through(windows.WS_EX_TRANSPARENT)  # a plain "transparent" window
    assert not windows._click_through(windows.WS_EX_LAYERED)


# --- Chrome's incognito check: cache and hung windows --------------------------------------------


class Walks:
    """A fake `_node_names`: counts the walks and the names read, answers `names` for each."""

    def __init__(self, names: list[str]) -> None:
        self.names = names
        self.walks = 0
        self.read = 0

    def __call__(self, handle: int) -> Iterator[str]:
        self.walks += 1
        for name in self.names:
            self.read += 1
            yield name


class Time:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Time:
    return Time()


def chrome_desktop(
    monkeypatch: pytest.MonkeyPatch, names: list[str], clock: Time, hung: bool = False
) -> tuple[Any, Walks]:
    walks = Walks(names)
    monkeypatch.setattr(windows, "_node_names", walks)
    monkeypatch.setattr(windows, "_hung", lambda hwnd: hung)
    return windows.WindowsDesktop(clock=clock), walks


def is_incognito(desktop: Any) -> bool:
    return bool(desktop._is_incognito(5, 50, "chrome.exe"))


def test_a_complete_no_is_cached(monkeypatch: pytest.MonkeyPatch, clock: Time) -> None:
    desktop, walks = chrome_desktop(monkeypatch, ["plain"] * 30, clock)
    assert not is_incognito(desktop) and not is_incognito(desktop)
    assert walks.walks == 1


@pytest.mark.parametrize("names", [["plain"] * 30, ["Chrome (Incognito)"]], ids=["no", "yes"])
@pytest.mark.parametrize("listing", ["windows", "layers"])
def test_an_answer_outlives_a_list_the_window_is_not_in(
    monkeypatch: pytest.MonkeyPatch, clock: Time, names: list[str], listing: str
) -> None:
    """A minimised Chrome is not among the layers, a popup of its is not in Alt+Tab: each list
    threw away what the other had read (ultra review, 24/12)."""
    desktop, walks = chrome_desktop(monkeypatch, names, clock)
    monkeypatch.setattr("win32gui.EnumWindows", lambda visit, extra: None)
    alive = {5}
    monkeypatch.setattr("win32gui.IsWindow", lambda hwnd: hwnd in alive)
    first = is_incognito(desktop)
    assert getattr(desktop, listing)() == []
    assert is_incognito(desktop) == first and walks.walks == 1
    alive.clear()  # closed: Windows may give its handle to another window
    getattr(desktop, listing)()
    is_incognito(desktop)
    assert walks.walks == 2


def test_a_short_no_is_read_again(monkeypatch: pytest.MonkeyPatch, clock: Time) -> None:
    desktop, walks = chrome_desktop(monkeypatch, ["plain"] * 3, clock)  # a window just created
    assert not is_incognito(desktop) and not is_incognito(desktop)
    assert walks.walks == 2


def test_a_yes_is_kept_for_a_while_then_read_again(
    monkeypatch: pytest.MonkeyPatch, clock: Time
) -> None:
    desktop, walks = chrome_desktop(monkeypatch, ["x", "Chrome (Incognito)"], clock)
    assert is_incognito(desktop) and is_incognito(desktop)
    assert walks.walks == 1
    clock.now += windows.INCOGNITO_YES_TTL_S + 1
    assert is_incognito(desktop)
    assert walks.walks == 2


def test_a_hung_window_is_private_without_a_walk(
    monkeypatch: pytest.MonkeyPatch, clock: Time
) -> None:
    desktop, walks = chrome_desktop(monkeypatch, ["plain"] * 30, clock, hung=True)
    assert is_incognito(desktop) and is_incognito(desktop)
    assert walks.walks == 0


def test_the_clock_starts_before_the_first_node() -> None:
    ticks = iter([0.0, privacy.INCOGNITO_TIMEOUT_S + 0.1])  # before the walk, at the first name
    assert privacy.incognito_in(["plain"], clock=lambda: next(ticks))


# --- the screenshot waits for a window that has just moved --------------------------------------


class Pause:
    """A clock and a sleep that move together; `sleeps` lists the waits asked."""

    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def pause() -> Pause:
    return Pause()


@pytest.fixture
def paused_tools(desk: FakeDesktop, tmp_path: Path, pause: Pause) -> Any:
    t = PcTools(desk, PcSettings(), home=tmp_path, clock=pause.clock, sleep=pause.sleep)
    yield t
    t.close()


async def test_a_shot_right_after_a_focus_waits_for_the_window(
    paused_tools: PcTools, pause: Pause
) -> None:
    await paused_tools.run(call("focus_window", window="Chrome"))
    pause.now += 0.1
    pause.sleeps.clear()
    await paused_tools.run(call("look_at_screen", whole_screen=True))
    assert pause.sleeps == [pytest.approx(SCREENSHOT_SETTLE_S - 0.1)]


async def test_a_shot_without_a_recent_change_does_not_wait(
    paused_tools: PcTools, pause: Pause
) -> None:
    await paused_tools.run(call("focus_window", window="Chrome"))
    pause.now += 5
    pause.sleeps.clear()
    await paused_tools.run(call("look_at_screen", whole_screen=True))
    assert pause.sleeps == []
    fresh = PcTools(FakeDesktop(), PcSettings(), clock=pause.clock, sleep=pause.sleep)
    await fresh.run(call("look_at_screen", whole_screen=True))
    assert pause.sleeps == []
    fresh.close()


async def test_a_shot_right_after_a_close_waits_for_the_window(
    paused_tools: PcTools, pause: Pause
) -> None:
    """A private window still fading out must not land in the shot."""
    await paused_tools.run(call("close_window", window="Chrome"))
    pause.now += 0.1
    pause.sleeps.clear()
    await paused_tools.run(call("look_at_screen", whole_screen=True))
    assert pause.sleeps == [pytest.approx(SCREENSHOT_SETTLE_S - 0.1)]

"""What brain and bar really draw, read from their hidden pictures: nothing shows on the screen
and the mouse is never touched. Needs a graphics card: the CI machines have none."""

from __future__ import annotations

import ctypes as C
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import claudio.presence
from claudio.presence import win32 as w32
from claudio.presence.bar import TOP, WIDEN_S, Bar
from claudio.presence.brain import Brain
from claudio.presence.messages import HEIGHTS, WIDTHS, Word
from claudio.presence.mood import Look, Mood
from claudio.presence.palette import AMBER, PALETTES
from claudio.presence.sheet import Sheet

needs_card = pytest.mark.skipif("CI" in os.environ, reason="no graphics card")
SIZE = (640, 361)
SCREEN_W, SCREEN_H = 3840, 2160
WM_MOUSEMOVE, WM_LBUTTONDOWN, WM_MOUSELEAVE, WM_MOUSEACTIVATE = 0x200, 0x201, 0x2A3, 0x21


def look_after(state: str, seconds: float, text: str = "") -> Look:
    mood = Mood()
    mood.set(state, 0.0)
    if text:
        mood.say(text, 0.0, 0.0)
    for i in range(int(seconds * 30)):
        mood.step(i / 30)
    return mood.step(seconds)


def test_the_overlay_of_nvidia_is_never_woken() -> None:
    """Its games' overlay opens after six seconds of swapped buffers (21/12, measured)."""
    folder = Path(claudio.presence.__file__).parent
    for source in folder.glob("*.py"):
        assert not re.search("swap_?buffers", source.read_text("utf-8"), re.I), source.name


# ---------- brain ----------


@pytest.fixture
def brain() -> Iterator[Brain]:
    one = Brain(SIZE, PALETTES["ghiaccio"])
    yield one
    one.close()


def picture(brain: Brain) -> np.ndarray:
    """The hidden picture has two samples a pixel: it is read through a plain one."""
    gl, (w, h) = brain.gl, SIZE
    frame, color = C.c_uint(), C.c_uint()
    gl.glGenFramebuffers(1, C.byref(frame))
    gl.glBindFramebuffer(0x8D40, frame)
    gl.glGenRenderbuffers(1, C.byref(color))
    gl.glBindRenderbuffer(0x8D41, color)
    gl.glRenderbufferStorageMultisample(0x8D41, 0, 0x8058, w, h)
    gl.glFramebufferRenderbuffer(0x8D40, 0x8CE0, 0x8D41, color)
    gl.glBindFramebuffer(0x8CA8, brain.picture)
    gl.glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, 0x4000, 0x2600)
    gl.glBindFramebuffer(0x8CA8, frame)
    out = np.empty((h, w, 4), np.uint8)
    C.WinDLL("opengl32").glReadPixels(0, 0, w, h, 0x1908, 0x1401, out.ctypes.data_as(C.c_void_p))
    return out[::-1, :, :3].astype(int)


@needs_card
def test_brain_is_lit_and_moves(brain: Brain) -> None:
    brain.draw(look_after("listen", 4.0))
    one = picture(brain)
    middle = one[100:260, 220:420]
    assert middle.max() > 200
    assert (middle.sum(axis=2) > 90).mean() > 0.1  # a good part of it, not a stray dot
    assert middle[..., 2].mean() > 1.5 * middle[..., 0].mean()  # «Ghiaccio» is light blue

    brain.draw(look_after("listen", 4.2))
    assert np.abs(picture(brain) - one).max() > 40


@needs_card
def test_the_brain_changes_dress_in_its_own_window(brain: Brain) -> None:
    look = look_after("listen", 4.0)
    brain.draw(look)
    ice = picture(brain)
    brain.dress(PALETTES["ghiaccio"], "esagoni")
    brain.draw(look)
    cells = picture(brain)
    assert np.abs(cells - ice).max() > 100
    assert cells[100:260, 220:420].max() > 150
    brain.dress(PALETTES["rubino"], "nucleo")
    brain.draw(look)
    red = picture(brain)[100:260, 220:420]
    assert red[..., 0].mean() > 1.5 * red[..., 2].mean()
    brain.dress(PALETTES["ghiaccio"], "nucleo")
    brain.draw(look)
    assert np.array_equal(picture(brain), ice)


@needs_card
def test_streams_reach_the_edges(brain: Brain) -> None:
    brain.draw(look_after("listen", 4.0))
    edge = picture(brain)[:, :100]
    assert edge.max() > 40


@needs_card
def test_grey_and_dim_when_off(brain: Brain) -> None:
    brain.draw(look_after("off", 8.0))
    off = picture(brain)
    assert 40 < off.max() < 200  # still there, asleep
    red, blue = off[..., 0].mean(), off[..., 2].mean()
    assert blue < 1.6 * red  # nearly grey


@needs_card
def test_a_word_pushes_a_tip_out(brain: Brain) -> None:
    brain.draw(look_after("speak", 3.0))
    still = picture(brain)
    brain.draw(look_after("speak", 3.0, "Domani a Milano sole tutto il giorno, massima nove"))
    assert np.abs(picture(brain) - still).max() > 60


@needs_card
def test_brain_knows_when_its_window_is_gone(brain: Brain) -> None:
    assert brain.alive()
    w32.user32.DestroyWindow(brain.hwnd)  # what Explorer does when it dies
    assert not brain.alive()


# ---------- bar ----------


@pytest.fixture
def shown(monkeypatch: pytest.MonkeyPatch) -> dict[int, bool]:
    """Which windows would be on the screen: the real call is never made."""
    windows: dict[int, bool] = {}
    really = w32.user32.SetWindowPos

    def place(hwnd: int, after: Any, x: int, y: int, wide: int, high: int, flags: int) -> int:
        if flags & w32.SWP_SHOWWINDOW:  # ShowWindow would bring it over the others (22/12)
            assert flags & w32.SWP_NOZORDER
            windows[hwnd] = True
            return 1
        return really(hwnd, after, x, y, wide, high, flags)

    def hide(hwnd: int, how: int) -> int:
        assert how == w32.SW_HIDE
        windows[hwnd] = False
        return 1

    monkeypatch.setattr(w32.user32, "SetWindowPos", place)
    monkeypatch.setattr(w32.user32, "ShowWindow", hide)
    return windows


@pytest.fixture
def clicks() -> list[int]:
    return []


@pytest.fixture
def bar(shown: dict[int, bool], clicks: list[int]) -> Iterator[Bar]:
    one = Bar((SCREEN_W, SCREEN_H), PALETTES["ghiaccio"].accent, clicks.append)
    yield one
    one.close()


def pixels(sheet: Sheet) -> np.ndarray:
    """What the window holds: height, width, blue-green-red-alpha."""
    raw = C.string_at(sheet.bits, sheet.width * sheet.height * 4)
    return np.frombuffer(raw, np.uint8).reshape(sheet.height, sheet.width, 4).astype(int)


def draw(bar: Bar, seconds: float = 0.5, start: float = 100.0, **what: Any) -> np.ndarray:
    """Half a second of the bar, then its picture."""
    look = look_after("listen", 1.0)
    what = {"on": True, "size": "normal", "text": "Ti ascolto", "ask": False, "left": 0.0, **what}
    what = {"word": None, "rest": False, **what}
    for i in range(int(seconds * 30) + 1):
        bar.draw(look, start + i / 30, **what)
    return pixels(bar.sheet)


def wide(image: np.ndarray) -> int:
    return int((image[image.shape[0] // 2, :, 3] > 100).sum())


@needs_card
def test_bar_shows_what_he_says(bar: Bar, shown: dict[int, bool]) -> None:
    one, other = draw(bar, text="Ti ascolto"), draw(bar, text="Domani a Milano sole")
    assert all(shown[h] for h in bar.hwnds)
    assert wide(one) == pytest.approx(SCREEN_W / 4, abs=4)
    assert np.abs(one - other).max() > 100


def of_accent(image: np.ndarray) -> np.ndarray:
    """The columns with the colour of the bar, among the words only."""
    middle = image[:, image.shape[1] // 2 - 250 : image.shape[1] // 2 + 200]
    blue, red, alpha = middle[..., 0], middle[..., 2], middle[..., 3]
    return np.flatnonzero(((blue - red > 90) & (alpha > 200)).any(axis=0))


@needs_card
def test_the_word_being_heard_is_lit_and_moves_on(bar: Bar) -> None:
    text = "Domani a Milano sole tutto il giorno"
    assert not of_accent(draw(bar, text=text)).size
    first, second = (of_accent(draw(bar, word=Word(text, at))) for at in (0, 2))
    assert first.size and second.size
    assert first.max() < second.min()


@needs_card
def test_the_words_said_do_not_move(bar: Bar) -> None:
    text = "Domani a Milano sole tutto il giorno"
    left = slice(None, bar.sheet.width // 2 - 200)  # «Domani a»: ring and wave are elsewhere
    one, other = (draw(bar, word=Word(text, at))[:, left] for at in (3, 4))
    words = slice(int(bar.sheet.width / 2 - SCREEN_W / 8 + bar.sheet.height * 4.7), None)
    assert np.array_equal(one[:, words], other[:, words])


@needs_card
def test_no_word_is_drawn_over_the_wave(bar: Bar) -> None:
    long = "precipitevolissimevolmente" * 3
    wave = int(bar.sheet.width / 2 + SCREEN_W / 8 - bar.sheet.height * 1.7)
    one, other = (draw(bar, word=Word(t, 0))[:, wave:] for t in (long, "sì"))
    assert np.array_equal(one, other)


@needs_card
def test_words_are_as_wide_as_they_are_drawn(bar: Bar) -> None:
    sheet = bar.sheet
    sheet.clear()
    sheet.text("Milano", 100, 900, 30, False, 0xFFFFFFFF)
    drawn = np.flatnonzero(pixels(sheet)[..., 3].any(axis=0))
    assert drawn.min() >= 100
    assert 0 <= 100 + sheet.measure("Milano", 30, False) - drawn.max() < 20
    assert sheet.measure("Milano sole", 30, False) > 1.4 * sheet.measure("Milano", 30, False)


@needs_card
def test_small_bar_has_no_words(bar: Bar) -> None:
    one, other = (draw(bar, size="small", text=t) for t in ("Ti ascolto", "Domani a Milano"))
    assert wide(one) == pytest.approx(SCREEN_W * 0.085, abs=4)
    assert np.array_equal(one, other)


@needs_card
def test_at_rest_the_small_bar_is_dark_and_does_not_move(bar: Bar, clicks: list[int]) -> None:
    """The screen is an OLED, and it stays there all day; but its keys can still be clicked."""
    draw(bar, size="small")

    def resting(now: float, seconds: float) -> np.ndarray:
        what: dict[str, Any] = {"text": "", "word": None, "ask": False, "left": 0.0}
        look = look_after("rest", seconds)
        for i in range(10):
            bar.draw(look, now + i / 30, on=True, size="small", rest=True, **what)
        return pixels(bar.sheet)

    before = resting(101.0, 9.0)
    assert bar.still and bar.dark
    assert np.array_equal(resting(106.0, 14.0), before)
    send(bar.keys.hwnd, WM_LBUTTONDOWN, bar.keys.width - 4)
    assert clicks == [1]
    draw(bar, start=105)
    assert not bar.dark


@needs_card
def test_the_keys_do_not_blink_when_the_bar_goes_dark_and_comes_back(
    bar: Bar, monkeypatch: pytest.MonkeyPatch
) -> None:
    draw(bar, size="small")
    pushed: list[float] = []
    monkeypatch.setattr(bar.keys, "push", pushed.append)
    draw(bar, size="small", start=101.0, rest=True)
    draw(bar, size="small", start=102.0)
    assert set(pushed) <= {1.0}
    draw(bar, size="small", start=103.0, rest=True)
    pushed.clear()
    draw(bar, size="small", start=103.53, seconds=0.05, rest=True, on=False)
    assert 1 > pushed[0] > pushed[-1] > 0  # and they leave with it


@needs_card
def test_behind_a_window_only_the_title_strip_is_left(bar: Bar) -> None:
    """What he does is in the bar over the others: twice, one over the other, it is a muddle."""
    full = draw(bar, size="big", ask=True, left=0.8)
    bare = draw(bar, size="big", ask=True, left=0.8, start=102.0, bare=True)
    assert wide(bare) == wide(full)
    inside = bare[8:-8, bar.sheet.width // 2 - 400 : bar.sheet.width // 2 + 400]
    assert np.ptp(inside.reshape(-1, 4), axis=0).max() <= 2  # one colour
    assert not bar.keys._shown
    draw(bar, size="big", start=104.0)
    assert bar.keys._shown


@needs_card
def test_the_conversation_is_not_dark_at_rest(bar: Bar) -> None:
    draw(bar, size="big", rest=True)
    assert not bar.dark
    assert bar.under()


@needs_card
def test_amber_when_he_asks(bar: Bar) -> None:
    def amber(image: np.ndarray) -> int:
        return int((image[..., 2] - image[..., 0] > 100).sum())

    assert amber(draw(bar)) == 0
    assert amber(draw(bar, ask=True)) > 500


@needs_card
def test_the_bar_takes_another_color(bar: Bar) -> None:
    draw(bar)
    bar.accent = PALETTES["rubino"].accent
    ring = draw(bar, start=101)[:, : bar.sheet.width // 2]
    assert (ring[..., 2] - ring[..., 0] > 80).sum() > 100
    assert not (ring[..., 0] - ring[..., 2] > 80).any()


@needs_card
def test_line_of_the_time_left(bar: Bar) -> None:
    def line(left: float) -> int:
        return int((draw(bar, left=left)[-4, :, 0] > 150).sum())

    assert line(0.0) == 0
    assert 0.4 < line(0.5) / line(1.0) < 0.6


@needs_card
def test_the_line_is_brighter_than_the_bar_and_amber_when_he_asks(bar: Bar) -> None:
    def line(ask: bool) -> int:
        blue, green, red, _alpha = draw(bar, left=1.0, ask=ask)[-4, bar.sheet.width // 2]
        return int(red << 16 | green << 8 | blue)

    accent, lit = PALETTES["ghiaccio"].accent, line(ask=False)
    for shift in (16, 8):  # its blue is already full
        assert lit >> shift & 0xFF > accent >> shift & 0xFF
    assert line(ask=True) == AMBER


# ---------- the wide bar, with the panel under it ----------


def at(bar: Bar, now: float, size: str = "big") -> np.ndarray:
    """One picture at that moment."""
    what: dict[str, Any] = {"text": "", "word": None, "rest": False, "ask": False, "left": 0.0}
    bar.draw(look_after("listen", 1.0), now, on=True, size=size, **what)
    return pixels(bar.sheet)


@needs_card
@pytest.mark.parametrize("percent", WIDTHS)
def test_the_wide_bar_is_as_wide_as_he_chose(bar: Bar, percent: int) -> None:
    """All of it, at once and in the middle; the normal one does not change."""
    at(bar, 101.0)
    at(bar, 102.0)
    bar.wide = percent
    assert wide(at(bar, 102.1)) == pytest.approx(SCREEN_W * percent / 100, abs=4)
    x, _, width, _ = bar.under() or (0, 0, 0, 0)
    assert width == pytest.approx(SCREEN_W * percent / 100, abs=2)
    assert 2 * x + width == pytest.approx(SCREEN_W, abs=2)
    at(bar, 103.0, "normal")
    assert wide(at(bar, 104.0, "normal")) == pytest.approx(SCREEN_W * 0.25, abs=4)


@needs_card
def test_the_panel_has_a_place_only_when_the_bar_is_wide_and_still(bar: Bar) -> None:
    draw(bar)
    assert bar.under() is None
    widths = [wide(at(bar, 102.0 + i * WIDEN_S / 10)) for i in range(10)]
    assert widths == sorted(widths)
    steps = np.diff(widths)
    assert steps[0] < steps[4] > steps[-1]  # it leaves and arrives softly
    at(bar, 102.34)
    assert bar.under() is None
    assert not bar.still
    assert wide(at(bar, 102.36)) == pytest.approx(SCREEN_W * 0.38, abs=4)
    assert bar.still
    x, y, width, high = bar.under() or (0, 0, 0, 0)
    assert 2 * x + width == pytest.approx(SCREEN_W, abs=2)  # in the middle, like the bar
    assert width == pytest.approx(SCREEN_W * 0.38, abs=2)
    assert y == int(SCREEN_W * TOP) + bar.sheet.height  # it touches it
    assert high == int(SCREEN_H * 0.56)


@needs_card
@pytest.mark.parametrize("percent", HEIGHTS)
def test_the_panel_is_as_high_as_he_chose_and_never_over_the_taskbar(
    bar: Bar, percent: int
) -> None:
    draw(bar, size="big")
    bar.high = percent
    _, y, _, high = bar.under() or (0, 0, 0, 0)
    assert high == int(SCREEN_H * percent / 100)
    assert y + high < SCREEN_H * 0.955  # 48 pixels of 1080


@needs_card
def test_the_panel_waits_for_a_bar_that_is_still_coming_up(bar: Bar) -> None:
    """Asked for from the icon while the bar is away: it comes up already wide."""
    assert wide(draw(bar, seconds=0.1, size="big")) > SCREEN_W * 0.37
    assert bar.under() is None
    draw(bar, seconds=0.2, start=100.14, size="big")
    assert bar.under()


@needs_card
def test_the_panel_goes_before_the_bar_shrinks(bar: Bar) -> None:
    full = wide(draw(bar, size="big"))
    assert bar.under()
    assert wide(at(bar, 101.0, "normal")) == full
    assert bar.under() is None  # said now, while the bar has not moved yet
    assert wide(at(bar, 101.09, "normal")) == full
    assert wide(at(bar, 101.3, "normal")) < full
    assert wide(at(bar, 101.5, "normal")) == pytest.approx(SCREEN_W / 4, abs=4)


@needs_card
def test_changing_his_mind_half_way_the_bar_turns_back_from_where_it_is(bar: Bar) -> None:
    draw(bar)
    at(bar, 102.0)
    half = wide(at(bar, 102.2))
    assert wide(at(bar, 102.21, "normal")) == pytest.approx(half, abs=60)
    assert wide(at(bar, 102.6, "normal")) == pytest.approx(SCREEN_W / 4, abs=4)
    assert bar.under() is None


@needs_card
def test_the_wide_bar_has_a_straight_foot(bar: Bar) -> None:
    round_, straight = draw(bar), draw(bar, start=102, seconds=1, size="big")
    for image, foot in ((round_, False), (straight, True)):
        row = image[image.shape[0] // 2, :, 3] > 100
        left = int(row.argmax()) + 3
        assert (image[-3, left, 3] > 100) == foot
        assert not image[2, left, 3] > 100  # the top stays round


@needs_card
def test_bar_fades_away_in_a_quarter_of_a_second(bar: Bar, shown: dict[int, bool]) -> None:
    draw(bar)
    draw(bar, seconds=0.1, start=101.0, on=False)
    assert bar.visible
    draw(bar, seconds=0.2, start=101.2, on=False)
    assert not bar.visible
    assert not any(shown[h] for h in bar.hwnds)


@needs_card
def test_bar_leaves_at_once_when_asked(bar: Bar, shown: dict[int, bool]) -> None:
    draw(bar)
    bar.hide()  # a game came in front
    assert not bar.visible
    assert not any(shown[h] for h in bar.hwnds)


@needs_card
def test_both_windows_leave_the_photo_and_come_back(bar: Bar) -> None:
    def left_out() -> list[int]:
        how, get = C.c_uint(), C.WinDLL("user32").GetWindowDisplayAffinity
        get.argtypes = (C.c_void_p, C.c_void_p)
        return [get(h, C.byref(how)) and how.value for h in bar.hwnds]

    draw(bar)
    bar.leave_photo(True)
    assert left_out() == [w32.WDA_EXCLUDEFROMCAPTURE] * 2
    bar.leave_photo(False)
    assert left_out() == [w32.WDA_NONE] * 2


@needs_card
def test_going_on_top_never_takes_the_focus(bar: Bar, monkeypatch: pytest.MonkeyPatch) -> None:
    flags: list[int] = []
    monkeypatch.setattr(w32.user32, "SetWindowPos", lambda *a: flags.append(a[-1]) or 1)
    bar.to_top(stay=False)
    draw(bar, size="small")  # moves the keys
    assert len(flags) >= 4
    assert all(flag & w32.SWP_NOACTIVATE for flag in flags)


class DeafWindows:
    """What was seen on the real screen on 22/12, after a click in another program: Windows
    answers «done» to a TOPMOST and does nothing, once or twice, and to every other one until
    there is a NOTOPMOST. NOTOPMOST does nothing to a window that is not on top."""

    def __init__(self, hwnds: tuple[int, int], top: bool, ignored: int) -> None:
        self.order = [77, *hwnds]  # from the highest: a window of others covers both
        self.top, self.ignored = dict.fromkeys(hwnds, top), dict.fromkeys(hwnds, ignored)
        self.asked: list[int] = []
        self.deaf: set[int] = set()

    def SetWindowPos(self, hwnd: int, where: int, *_: Any) -> int:
        self.asked.append(hwnd)
        if where == w32.HWND_NOTOPMOST:
            self.deaf.discard(hwnd)
            self.top[hwnd] = False
        elif hwnd in self.deaf or self.ignored[hwnd]:
            self.ignored[hwnd] = max(0, self.ignored[hwnd] - 1)
            self.deaf.add(hwnd)
        else:
            self.top[hwnd] = True
            self.order.remove(hwnd)
            self.order.insert(0, hwnd)
        return 1

    def GetWindowLongPtrW(self, hwnd: int, _which: int) -> int:
        return w32.WS_EX_TOPMOST if self.top[hwnd] else 0


@needs_card
@pytest.mark.parametrize("ignored", [0, 1, 2])
@pytest.mark.parametrize("stay", [True, False])
def test_it_comes_over_the_others_even_when_windows_does_not_listen(
    bar: Bar, monkeypatch: pytest.MonkeyPatch, stay: bool, ignored: int
) -> None:
    sheet, keys = bar.hwnds
    windows = DeafWindows(bar.hwnds, False, ignored)
    monkeypatch.setattr(w32.user32, "SetWindowPos", windows.SetWindowPos)
    monkeypatch.setattr(w32.user32, "GetWindowLongPtrW", windows.GetWindowLongPtrW)
    bar.to_top(stay)
    assert windows.order == [keys, sheet, 77]
    assert windows.top == {sheet: stay, keys: stay}


@needs_card
def test_a_window_that_moves_stays_where_it_is_among_the_others(
    bar: Bar, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The keys follow the bar while it widens: they must not go back on top of everything."""
    flags: list[int] = []
    monkeypatch.setattr(w32.user32, "SetWindowPos", lambda *a: flags.append(a[-1]) or 1)
    bar.keys.move(3, 4)
    assert all(flag & w32.SWP_NOZORDER for flag in flags) and flags


@needs_card
def test_the_wide_bar_takes_the_clicks_and_never_the_focus(bar: Bar, clicks: list[int]) -> None:
    """It looks like the title of the conversation: through it, a click would go to the window
    behind, and send the conversation under it (review, 22/12)."""

    def lets_through() -> bool:
        extra = w32.user32.GetWindowLongPtrW(bar.sheet.hwnd, w32.GWL_EXSTYLE)
        return bool(extra & w32.WS_EX_TRANSPARENT)

    draw(bar)
    assert lets_through()
    at(bar, 102.0)
    assert not lets_through()
    assert send(bar.sheet.hwnd, WM_MOUSEACTIVATE) == 3  # MA_NOACTIVATE
    send(bar.sheet.hwnd, WM_LBUTTONDOWN)
    assert clicks == [0]
    at(bar, 103.0, "normal")
    assert lets_through()


def send(hwnd: int, message: int, x: int = 0) -> int:
    return int(w32.user32.SendMessageW(hwnd, message, 0, x | (10 << 16)))


@needs_card
def test_keys_take_the_click_and_never_the_focus(bar: Bar, clicks: list[int]) -> None:
    draw(bar, size="small")
    keys, width = bar.keys.hwnd, bar.keys.width
    assert send(keys, WM_MOUSEACTIVATE) == 3  # MA_NOACTIVATE
    send(keys, WM_LBUTTONDOWN, width // 4)
    send(keys, WM_LBUTTONDOWN, width * 3 // 4)
    assert clicks == [-1, 1]
    extra = w32.user32.GetWindowLongPtrW
    assert extra(bar.sheet.hwnd, w32.GWL_EXSTYLE) & w32.WS_EX_TRANSPARENT  # clicks go through
    assert not extra(keys, w32.GWL_EXSTYLE) & w32.WS_EX_TRANSPARENT
    assert extra(keys, w32.GWL_EXSTYLE) & w32.WS_EX_NOACTIVATE


@needs_card
def test_plus_is_off_when_there_is_no_bigger_bar(bar: Bar, clicks: list[int]) -> None:
    draw(bar, size="normal")
    send(bar.keys.hwnd, WM_LBUTTONDOWN, bar.keys.width * 3 // 4)
    assert clicks == [1]
    draw(bar, size="big")
    send(bar.keys.hwnd, WM_LBUTTONDOWN, bar.keys.width * 3 // 4)
    assert clicks == [1]


@needs_card
def test_key_lights_up_under_the_mouse(bar: Bar) -> None:
    draw(bar, seconds=2)
    idle = pixels(bar.keys)
    send(bar.keys.hwnd, WM_MOUSEMOVE, bar.keys.width // 4)
    draw(bar, start=103)
    lit = pixels(bar.keys)
    half = bar.keys.width // 2
    assert lit[:, :half, 3].mean() > 3 * idle[:, :half, 3].mean()
    assert np.array_equal(lit[:, half:], idle[:, half:])
    send(bar.keys.hwnd, WM_MOUSELEAVE)
    draw(bar, start=104)
    assert np.array_equal(pixels(bar.keys), idle)

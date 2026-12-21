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
from claudio.presence.bar import Bar
from claudio.presence.brain import Brain
from claudio.presence.mood import Look, Mood
from claudio.presence.palette import PALETTES
from claudio.presence.sheet import Sheet

needs_card = pytest.mark.skipif("CI" in os.environ, reason="no graphics card")
SIZE = (640, 361)
SCREEN_W = 3840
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
    monkeypatch.setattr(
        w32.user32, "ShowWindow", lambda h, how: windows.__setitem__(h, how != 0), raising=False
    )
    return windows


@pytest.fixture
def clicks() -> list[int]:
    return []


@pytest.fixture
def bar(shown: dict[int, bool], clicks: list[int]) -> Iterator[Bar]:
    one = Bar(SCREEN_W, PALETTES["ghiaccio"].accent, clicks.append)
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


@needs_card
def test_small_bar_has_no_words(bar: Bar) -> None:
    one, other = (draw(bar, size="small", text=t) for t in ("Ti ascolto", "Domani a Milano"))
    assert wide(one) == pytest.approx(SCREEN_W * 0.085, abs=4)
    assert np.array_equal(one, other)


@needs_card
def test_amber_when_he_asks(bar: Bar) -> None:
    def amber(image: np.ndarray) -> int:
        return int((image[..., 2] - image[..., 0] > 100).sum())

    assert amber(draw(bar)) == 0
    assert amber(draw(bar, ask=True)) > 500


@needs_card
def test_line_of_the_time_left(bar: Bar) -> None:
    def line(left: float) -> int:
        return int((draw(bar, left=left)[-4, :, 0] > 150).sum())

    assert line(0.0) == 0
    assert 0.4 < line(0.5) / line(1.0) < 0.6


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
    bar.to_top()
    draw(bar, size="small")  # moves the keys
    assert len(flags) >= 3
    assert all(flag & w32.SWP_NOACTIVATE for flag in flags)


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
def test_plus_is_off_until_there_is_a_bigger_bar(bar: Bar, clicks: list[int]) -> None:
    draw(bar, size="normal")
    send(bar.keys.hwnd, WM_LBUTTONDOWN, bar.keys.width * 3 // 4)
    assert clicks == []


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

"""The bar at the top of the screen: what Claudio is doing and the sentence he is saying. Clicks
go through it, except on the two small keys, «−» and «+», that change its size, and on the wide
one, which is the title of the conversation."""

from __future__ import annotations

import math
from collections.abc import Callable

from claudio.presence import win32 as w32
from claudio.presence.caption import Caption, nearer
from claudio.presence.messages import WIDTHS, Style, Word
from claudio.presence.mood import MAX_STEP_S, Look
from claudio.presence.palette import AMBER
from claudio.presence.sheet import Sheet

WIDE = {"normal": 0.25, "small": 0.085}  # of the screen's width; the big one: `Bar.wide`
WIDEN_S = 0.35  # from one width to another
PANEL_GONE_S = 0.1  # the panel is another process: the bar gives it time to go, then shrinks
HIGH, TOP = 0.019, 0.01
FADE_S = 0.22
PEEK_S = 1.5  # when the bar comes, the keys flash for a moment: one learns where they are
DARK_AT_REST = 0.5  # of the small bar: it stays on an OLED all day
IDLE, OFF = 0.34, 0.14  # how much a key shows: not under the mouse; not usable
INK, DARK = 0xFFE9F1F7, 0xFF03121A
WAVE_BARS = 22
LETTERS = 0.40  # of its height
GLOW, GLOW_RINGS = 0.045, (0.035, 0.07, 0.11)  # around the word heard: faint copies, how far
ROOM_FOR_WORDS = 8  # times its height: narrower, ring and wave only


class Bar:
    def __init__(
        self,
        screen: tuple[int, int],
        accent: int,
        on_key: Callable[[int], None],
        wide: int = Style.wide,
        high: float = Style.high,
    ) -> None:
        (self._screen, self._screen_high), self.accent, self._on_key = screen, accent, on_key
        self.wide = wide  # the big one: percent of the screen's width
        self.high = high  # the panel under it: percent of the screen's height
        width, tall = self._screen * WIDTHS[1] // 100, int(self._screen * HIGH)
        self.sheet = Sheet(width, tall, clicks=False, on_message=self._press)
        self.keys = Sheet(2 * int(tall * 0.55), tall * 3 // 5, clicks=True, on_message=self._mouse)
        self.sheet.move((self._screen - width) // 2, int(self._screen * TOP))
        self._letters = int(tall * LETTERS)
        self._caption = Caption(lambda words: self.sheet.measure(words, self._letters, False))
        self._size, self._under_mouse = "", 0
        self._width = self._from = 0  # now, and when it started to change
        self._start, self._moved = 0.0, 1.0  # when, and how much of the way is done
        self._keys_at = 0
        self._alpha, self._last, self._shown_at = 0.0, 0.0, 0.0
        self._full = 1.0  # the alpha it is going to
        self._orbit = 0.0  # of the ring: at rest it stops
        self._keys_drawn: tuple[object, ...] = ()

    @property
    def hwnds(self) -> tuple[int, int]:
        return self.sheet.hwnd, self.keys.hwnd

    @property
    def visible(self) -> bool:
        return self._alpha > 0

    @property
    def still(self) -> bool:
        """All there, and not on its way to another width."""
        return self._alpha == self._full and self._moved == 1

    @property
    def dark(self) -> bool:
        return self._alpha < 1

    def under(self) -> tuple[int, int, int, int] | None:
        """Where the panel goes, in pixels of the screen; None while it would not fit the bar."""
        if self._size != "big" or not self.still:
            return None
        left, top = (self._screen - self._width) // 2, int(self._screen * TOP)
        high = int(self._screen_high * self.high / 100)
        return left, top + self.sheet.height, self._width, high

    def close(self) -> None:
        self.sheet.close()
        self.keys.close()

    def hide(self) -> None:
        self._alpha = 0.0
        self._show(False)

    def to_top(self, stay: bool) -> None:
        self.sheet.to_top(stay)
        self.keys.to_top(stay)

    def leave_photo(self, out: bool) -> None:
        self.sheet.leave_photo(out)
        self.keys.leave_photo(out)

    def draw(
        self,
        look: Look,
        now: float,
        *,
        on: bool,
        size: str,
        text: str,
        word: Word | None,
        rest: bool,
        ask: bool,
        left: float,
        bare: bool = False,
    ) -> None:
        """One picture. `on` False fades it away; `word` is the one being heard, shown with its
        sentence in place of `text`; at `rest` nothing moves, and the small one is dark; `left` is
        the part of the session to go; `bare`, only the title of the conversation is left of it."""
        passed, self._last = min(MAX_STEP_S, max(0.0, now - self._last)), now
        appears = on and not self._alpha
        if appears:
            self._shown_at = now
        self._widen(size, now, at_once=appears)
        self._full = DARK_AT_REST if rest and size == "small" else 1.0
        self._alpha = nearer(self._alpha, self._full if on else 0.0, passed / FADE_S)
        if not self._alpha:
            self.hide()
            return
        accent = AMBER if ask else self.accent
        width, high = self._width, self.sheet.height
        x, words = (self.sheet.width - width) // 2, width > high * ROOM_FOR_WORDS
        self._place_keys(x, words)
        self.sheet.clear()
        edge = _solid(AMBER if ask else _mix(accent, 0x0C1520))
        self.sheet.pill(x, width, 0xF20B121B, edge, square_foot=size == "big")
        if bare:
            self.sheet.push(self._alpha)
            self.sheet.show(True)
            self.keys.show(False)
            return
        if not rest:
            self._orbit = look.orbit
        self._ring(look, x, accent)
        if words:
            self.sheet.text("CLAUDIO", x + high * 1.15, high * 2.6, self._letters, True, INK)
            begin, room = x + high * 4.7, width - high * 6.5
            if word:
                self._spoken(word, begin, room, passed, accent)
            else:
                self.sheet.text(text, begin, room, self._letters, False, 0xFFCFDBE6)
            self._wave(look, x + width - high * 1.7, high * 1.45, accent)
        else:
            self._wave(look, x + high * 2.4, width - high * 2.75, accent)
        if left:
            line = AMBER if ask else _mix(accent, 0xFFFFFF, 0.7)
            self.sheet.box(x + high / 2, high - 5, (width - high) * left, 3, _solid(line))
        self.sheet.push(self._alpha)
        self._draw_keys(now, accent)
        self._show(True)

    def _widen(self, size: str, now: float, *, at_once: bool) -> None:
        """One step towards the width of `size`, soft at both ends."""
        if size != self._size:
            self._start = now + (PANEL_GONE_S if self.under() else 0)
            self.sheet.take_clicks(size == "big")
            self._size, self._from = size, self._width
        goal = int(self._screen * (self.wide / 100 if size == "big" else WIDE[size]))
        if at_once:
            self._start, self._from = now - WIDEN_S, goal
        self._moved = part = min(1.0, max(0.0, (now - self._start) / WIDEN_S))
        self._width = round(self._from + (goal - self._from) * part * part * (3 - 2 * part))

    def _show(self, on: bool) -> None:
        self.sheet.show(on)
        self.keys.show(on)

    def _ring(self, look: Look, x: float, accent: int) -> None:
        high = self.sheet.height
        radius = high * 0.41
        cx, cy = x + 10 + radius, high / 2
        for i in range(3):
            start = math.degrees(self._orbit) % 360 + i * 120
            self.sheet.arc(cx, cy, radius * 0.78, start, 77.3, high * 0.05, _solid(accent))
        breath = 0.12 * look.listen * math.sin(look.time * 5) + 0.18 * look.voice
        self.sheet.disc(cx, cy, radius * (0.44 + breath), 0x59000000 | accent)
        self.sheet.disc(cx, cy, radius * 0.24, _solid(accent))

    def _spoken(self, word: Word, begin: float, room: float, passed: float, accent: int) -> None:
        rings = [(self.sheet.height * far, i * math.pi / 4) for far in GLOW_RINGS for i in range(8)]
        for one in self._caption.show(word, room, passed):
            x, left = begin + one.x, room - one.x
            if one.lit:
                halo = _faded(accent, GLOW * one.lit)
                for far, angle in rings:
                    dx, dy = far * math.cos(angle), far * math.sin(angle)
                    self.sheet.text(one.word, x + dx, left, self._letters, False, halo, dy)
            ink = _faded(_mix(accent, INK & 0xFFFFFF, one.lit), one.alpha)
            self.sheet.text(one.word, x, left, self._letters, False, ink)

    def _wave(self, look: Look, x: float, width: float, accent: int) -> None:
        high, step, time = self.sheet.height, width / WAVE_BARS, look.time
        for i in range(WAVE_BARS):
            shape = math.sin((i + 0.5) / WAVE_BARS * math.pi)
            voice = 0.5 + 0.5 * math.sin(time * 9 + i * 1.7) * math.sin(time * 5.3 + i * 0.9)
            thinking = 0.18 + 0.3 * max(0.0, math.sin(time * 5 - i * 0.5))
            level = look.listen * voice * 0.85 + look.voice * voice * 1.3 + look.think * thinking
            tall = min(1.0, max(0.08, shape * level)) * high * 0.64
            left = x + i * step + step * 0.22
            self.sheet.box(left, (high - tall) / 2, step * 0.56, tall, _solid(accent))

    # ---------- the keys ----------

    def _place_keys(self, x: int, words: bool) -> None:
        high = self.sheet.height
        left = (self._screen - self.sheet.width) // 2 + x + int(high * (3.5 if words else 1.2))
        if left != self._keys_at:
            self._keys_at = left
            self.keys.move(left, int(self._screen * TOP) + (high - self.keys.height) // 2)

    def _usable(self, key: int) -> bool:
        return key < 0 or self._size != "big"

    def _draw_keys(self, now: float, accent: int) -> None:
        age = now - self._shown_at
        idle = IDLE
        if age < PEEK_S:
            idle = age / 0.45 * 0.95 if age < 0.45 else 0.95 - (age - 0.45) / 1.05 * (0.95 - IDLE)
        alpha = min(1.0, self._alpha / DARK_AT_REST)  # never dark: they are there to be found
        drawn = (round(idle, 2), self._under_mouse, self._size, accent, alpha)
        if drawn == self._keys_drawn:
            return
        self._keys_drawn = drawn
        sheet, half = self.keys, self.keys.width / 2
        sheet.clear()
        sheet.box(0, 0, sheet.width, sheet.height, 0x02000000)  # clicks pass where nothing is drawn
        for key, middle in ((-1, half / 2), (1, half * 1.5)):
            ink = _faded(accent, idle if self._usable(key) else OFF)
            if key == self._under_mouse and self._usable(key):
                sheet.box(middle - half / 2 + 1, 2, half - 2, sheet.height - 4, _solid(accent))
                ink = DARK
            long, thick = half * 0.4, max(2.0, half * 0.08)
            sheet.box(middle - long / 2, (sheet.height - thick) / 2, long, thick, ink)
            if key > 0:
                sheet.box(middle - thick / 2, (sheet.height - long) / 2, thick, long, ink)
        sheet.push(alpha)

    def _press(self, message: int, _lparam: int) -> None:
        if message == w32.WM_LBUTTONDOWN:
            self._on_key(0)

    def _mouse(self, message: int, lparam: int) -> None:
        key = -1 if (lparam & 0xFFFF) < self.keys.width / 2 else 1
        if message == w32.WM_MOUSEMOVE:
            self._under_mouse = key
            w32.watch_mouse_leave(self.keys.hwnd)
        elif message == w32.WM_MOUSELEAVE:
            self._under_mouse = 0
        elif message == w32.WM_LBUTTONDOWN and self._usable(key):
            self._on_key(key)


def _solid(color: int) -> int:
    return 0xFF000000 | color


def _faded(color: int, alpha: float) -> int:
    return round(255 * min(1.0, alpha)) << 24 | color


def _mix(color: int, other: int, part: float = 0.45) -> int:
    """`part` of the first colour and the rest of the other."""
    out = 0
    for shift in (16, 8, 0):
        a, b = color >> shift & 0xFF, other >> shift & 0xFF
        out |= round(a * part + b * (1 - part)) << shift
    return out

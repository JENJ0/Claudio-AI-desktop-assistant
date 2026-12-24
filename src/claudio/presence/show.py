"""The loop of the graphics process: reads the messages, looks at the screen, draws, sleeps."""

from __future__ import annotations

import logging
import queue
from collections.abc import Callable
from typing import Any

from claudio.presence.brain import GraphicsError
from claudio.presence.messages import Hold, Message, Photo, Size, Stop, Style
from claudio.presence.palette import PALETTES
from claudio.presence.stage import QUIET, Stage

log = logging.getLogger(__name__)

LOOK_S = 0.25  # how often it looks at what covers the desktop: a game hides the bar within this
CLICK_S = 0.1  # the same, for the window in use while the wide bar is there
RAISE_S = 0.08  # Windows brings a window over the others some milliseconds after it is in front
CHECK_S = 1.0  # how often the windows themselves are checked
SETTLE_S = 1.5  # at rest, ring and wave have stopped by then: a bar alone is hardly drawn
AGAIN_S = 60.0  # how long after a graphics error the brain is tried again
REST_S = 0.5  # at rest for less, between a phrase and the next: nobody has called him
PASSING_S = 0.5  # the panel, another process, comes over the others a little after the bar
CALLS = 4  # to a panel left under a window that the bar is over
CALL_AGAIN_S = 0.2  # it has had the time to come up


class Show:
    """`desktop`, brain and bar are those of this package, or pretend ones in the tests.
    `sleep` waits for the next picture, `idle` for the next message."""

    def __init__(
        self,
        stage: Stage,
        desktop: Any,
        style: Style,
        *,
        new_brain: Callable[[tuple[int, int], Style], Any],
        new_bar: Callable[[tuple[int, int], Style, Callable[[int], None]], Any],
        inbox: queue.SimpleQueue[Message],
        tell: Callable[[dict[str, Any]], None],
        clock: Callable[[], float],
        sleep: Callable[[float], None],
        idle: Callable[[float], None],
    ) -> None:
        self.stage, self._desktop, self._inbox, self._tell = stage, desktop, inbox, tell
        self._style, self._new_brain, self._new_bar = style, new_brain, new_bar
        self.clock, self.sleep, self.idle = clock, sleep, idle
        self._size, self._bar_size = (0, 0), "normal"
        self._brain: Any = None
        self._bar: Any = None
        # The usual bar, in sight while a window covers the wide one: what Claudio does always is
        # (22/12). The wide one stays behind with the conversation, as its title.
        self._over: Any = None
        # The place under the bar and the bar's window, as told to Claudio.
        self._panel: tuple[int, ...] | None = None
        self._again = False  # to be told once more: it comes behind the bar, wherever that is now
        self._hold = False  # the exact command is in the panel: over every other window
        self._covered = False  # the wide bar or its panel, by a window of others: as told
        self._attached = self._told_error = False
        self._fronted = float("-inf")  # when the wide bar has last come in front
        self._called, self._calls = float("-inf"), 0  # the panel: when, and how often in vain
        self._written = 0  # the command to say, once, that it is in sight: the page has it
        self._try_brain = float("-inf")
        self._quiet_since = float("-inf")  # at rest or off
        self._second = float("inf")  # when to come in front once more
        self._looked = self._checked = self._next = float("-inf")

    def run(self) -> None:
        try:
            while self.turn():
                pass
        finally:
            for window in (self._brain, self._bar, self._over):
                if window:
                    window.close()

    def turn(self) -> bool:
        """One round: at most one picture. False when it is time to leave."""
        now = self.clock()
        if now - self._checked >= CHECK_S:
            self._checked = now
            self._check_windows(now)
        if not self._read(now):
            return False
        if self.stage.size == "big" and not self._hold:
            self._keep_its_turn(now)
        if now - self._looked >= LOOK_S:
            self._looked = now
            own = {*self._bar.hwnds, *self._over.hwnds}
            own.update((self._brain.hwnd,) if self._brain else ())
            self.stage.see(self._desktop.look(own))
            self._tell_covered()
        plan = self.stage.plan(now)
        if self.stage.view.fullscreen and not plan.bar:
            for one in (self._bar, self._over):  # over a game it does not fade: it goes
                if one.visible:
                    one.hide()
        brain = plan.brain and self._attached
        bar = plan.bar or self._bar.visible or self._over.visible
        if not brain and not bar:
            self._tell_panel()
            self.idle(LOOK_S)
            return True
        look = self.stage.mood.step(now)
        if brain:
            self._brain.draw(look)
        if bar:
            if plan.bar:  # told to leave, it fades at the size it had
                self._bar_size = self.stage.shown(now)
            words = {
                "text": self.stage.text,
                "word": self.stage.word,
                "rest": self.stage.quiet,
                "ask": self.stage.state == "ask",
                "left": self.stage.left(now),
            }
            behind = self._is_behind(now)
            self._bar.draw(look, now, on=plan.bar, size=self._bar_size, bare=behind, **words)
            self._draw_over(look, now, plan.bar and behind and self.stage.usual_there, words)
        self._tell_panel()
        settled = self.stage.quiet and now - self.stage.since >= SETTLE_S
        still = self._bar.still and (self._over.still or not self._over.visible)
        if settled and not brain and still:
            self.idle(CLICK_S if self._panel else LOOK_S)  # the mouse over a key ends it
            return True
        fps = self.stage.fps_active if bar and not still else plan.fps
        self._next = max(self._next + 1 / fps, now)  # after a pause: no burst to catch up
        self.sleep(max(0.0, self._next - self.clock()))
        return True

    def _is_behind(self, now: float) -> bool:
        """The wide bar and its conversation, behind a window he is using."""
        covered = self.stage.size == "big" and self._covered
        return covered and now - self._fronted >= PASSING_S

    def _draw_over(self, look: Any, now: float, on: bool, words: dict[str, Any]) -> None:
        if on and not self._over.visible:
            self._over.to_top(stay=True)
        if on or self._over.visible:
            self._over.draw(look, now, on=on, size=self.stage.usual(now), **words)

    def _read(self, now: float) -> bool:
        while True:
            try:
                message = self._inbox.get_nowait()
            except queue.Empty:
                return True
            if isinstance(message, Stop):
                return False
            if isinstance(message, Photo):
                for one in (self._bar, self._over):
                    one.leave_photo(message.on)
                if message.on:
                    self._tell({"done": "photo"})
            elif isinstance(message, Style):
                self._dress(message)
            elif isinstance(message, Hold):
                changed = message.on != self._hold
                self._hold, self._written = message.on, message.number
                if changed and self.stage.size == "big":
                    self._to_front()
            else:
                self._take(message, now)

    def _dress(self, style: Style) -> None:
        self._style, palette = style, PALETTES[style.color]
        for one in (self._bar, self._over):
            one.accent, one.wide, one.high = palette.accent, style.wide, style.high
        if self._brain:  # without one, the next is made like this
            self._brain.dress(palette, style.shape)

    def _take(self, message: Message, now: float) -> None:
        before, quiet, behind = self.stage.size, self.stage.quiet, self._is_behind(now)
        if behind and isinstance(message, Size) and message.step < 0:
            self.stage.take(Size("normal", again=True), now)  # one less than the bar he sees
        self.stage.take(message, now)
        if behind and self.stage.size != "big":
            self._bar.hide()  # it takes the place of the one over the others, as small as that
        if self.stage.size != before:  # Claudio does not know where a step, or a click, leads
            self._tell({"size": self.stage.size})
        if self.stage.quiet and not quiet:
            self._quiet_since = now
        called = quiet and self.stage.state not in (*QUIET, "speak")  # an announcement is not
        called = called and now - self._quiet_since >= REST_S
        if isinstance(message, Size) or (called and self.stage.size == "big"):
            self._calls = 0
            self._to_front()

    def _keep_its_turn(self, now: float) -> None:
        """Among the other windows, in the order he has used them."""
        under = self._desktop.turn(now)
        if under:
            self._second = float("inf")
            if self._panel and not self._covered:
                self._desktop.go_under(under, self._bar.hwnds)
        elif under == 0 or now >= self._second:  # twice: the other may be late in coming up
            self._second = now + RAISE_S if under == 0 else float("inf")
            self._to_front()

    def _to_front(self) -> None:
        """The wide bar is a window like the others: in front when it is asked for or he is
        called, then the one clicked last covers it. The small and the normal one are always in
        sight, and so is the wide one while it shows the exact command.
        shortcut: a full-screen window that is itself always on top stays over the wide bar, keep
        the bar on top there if one turns up."""
        wide = self.stage.size == "big"
        self._bar.to_top(stay=self._hold or not wide)
        if wide:
            self._again, self._fronted = True, self.clock()
            self._desktop.turn(self._fronted)  # what he clicked before does not count

    def _tell_panel(self) -> None:
        """Here only the bar is moved among the others: the panel goes right behind it."""
        under = self._bar.under()
        place = (*under, self._bar.hwnds[0]) if under else None
        if place != self._panel or (place and self._again):
            self._panel, self._again, self._called = place, False, self.clock()
            behind = {"after": place[4]} if place else {}
            self._tell({"panel": list(place[:4]) if place else None, **behind})

    def _key(self, key: int) -> None:
        """«−», «+», or 0: a click on the wide bar, that comes in front like any window. On the bar
        over the others «+» is the conversation, in front again."""
        self._take(Size(step=key) if key else Size("big", again=True), self.clock())

    def _tell_covered(self) -> None:
        covered = False
        if self._panel and not self._again:
            left, top, width, high, _ = self._panel
            place = (left, top, left + width, top + high)
            covered = self._desktop.covered(self._bar.hwnds[0], place, self._hold)
            there = self.stage.plan(self.clock()).bar  # a game just come takes both away
            if self._written and there and not self._desktop.hidden:
                self._tell({"up": self._written})  # looked at, after it was written: he can read it
                self._written = 0
            if self._left_behind():
                return
            if covered and self._hold:
                self._to_front()
        if covered != self._covered:
            self._covered = covered
            self._tell({"covered": covered})

    def _left_behind(self) -> bool:
        """The bar has come up and the panel has not: it is told again, a few times."""
        between = self._desktop.between
        if not between and self._calls:
            log.info("Conversazione di nuovo dietro la sua barra, dopo %d richiami", self._calls)
            self._calls = 0
        if not between or self._calls >= CALLS:
            return False
        if self.clock() - self._called >= CALL_AGAIN_S:
            self._calls, self._again = self._calls + 1, True
            log.warning("Conversazione rimasta dietro a %s: la richiamo (%d)", between, self._calls)
        return True

    def _check_windows(self, now: float) -> None:
        size = self._desktop.size()
        if size != self._size:  # at the start, and when resolution or scale change
            self._size, self._try_brain = size, now
            self._drop_brain()
            for one in (self._bar, self._over):
                if one:
                    one.close()
            self._bar = self._new_bar(size, self._style, self._key)
            self._over = self._new_bar(size, self._style, self._key)
            if self.stage.size == "big":
                self._to_front()  # it is born on top of everything
        if self._brain and not self._brain.alive():
            log.info("Finestra del cervello chiusa da Windows (Esplora risorse): la rifaccio")
            self._drop_brain()
        if not self._brain and now >= self._try_brain:
            try:
                self._brain = self._new_brain(size, self._style)
                self._brain.draw(self.stage.mood.step(now))  # never seen empty
                self._told_error = False
            except (GraphicsError, OSError) as exc:
                if not self._told_error:  # it may pass: a sleeping screen, a game on the card
                    log.warning("Cervello non disegnabile (%s): resta la barra, riprovo", exc)
                self._told_error, self._try_brain = True, now + AGAIN_S
                self._drop_brain()
        if self._brain and not self._attached:
            self._attached = self._desktop.attach(self._brain.hwnd)
        if self.stage.plan(now).bar and (self._hold or self.stage.size != "big"):
            self._bar.to_top(stay=True)
        if self._over.visible:
            self._over.to_top(stay=True)

    def _drop_brain(self) -> None:
        if self._brain:
            self._brain.close()
        self._brain, self._attached = None, False

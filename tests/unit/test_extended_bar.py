"""Who holds the wide bar together: the graphics, the panel's process, the minute, «confermo».
Graphics, panel and event loop are pretend ones; the clock is turned by hand."""

from __future__ import annotations

import contextlib
import json
import logging
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from claudio.config import PcSettings
from claudio.cost.pricing import load_pricing
from claudio.intake import Hearing
from claudio.pc.tools import PcTools
from claudio.presence import extended
from claudio.presence.extended import (
    READY_AFTER_S,
    REVIVE_AFTER_S,
    ExtendedBar,
    PanelProcess,
)
from claudio.presence.link import _popen as real_popen  # conftest.py takes it away from the tests
from claudio.router.actions import ActionRunner
from claudio.router.matcher import CommandMatcher
from claudio.router.normalizer import normalize
from claudio.router.responder import LocalResponder
from claudio.safety.confirmation import (
    ACTION_TTL_S,
    HERE_IT_IS,
    NO_WORDS,
    SEE_FIRST,
    YES_WORDS,
)
from tests.unit.test_actions import Recorder
from tests.unit.test_claude_brain import ScriptedClient, say
from tests.unit.test_cost import PRICES
from tests.unit.test_pc_tools import FakeDesktop, acting_brain, ask, use

PLACE, BAR = [1190, 110, 1459, 1209], 88
THERE = {"do": "place", "rect": PLACE, "after": BAR}
AWAY = {"do": "place", "rect": None}


class FakeLoop:
    """What `ExtendedBar` uses of the event loop, with a clock turned by `play`."""

    def __init__(self) -> None:
        self.now = 0.0
        self.time = lambda: self.now
        self.timers: list[tuple[float, Any, Callable[[], None]]] = []

    def call_soon_threadsafe(self, action: Callable[..., Any], *arguments: Any) -> None:
        action(*arguments)

    def call_later(self, delay: float, action: Callable[[], None]) -> Any:
        timer = threading.Event()  # set = cancelled
        timer.cancel = timer.set  # type: ignore[attr-defined]
        self.timers.append((self.now + delay, timer, action))
        return timer

    def play(self, seconds: float) -> None:
        end = self.now + seconds
        while due := sorted((t for t in self.timers if t[0] <= end), key=lambda t: t[0]):
            self.timers.remove(due[0])
            self.now, cancelled, action = due[0]
            if not cancelled.is_set():
                action()
        self.now = end


class FakeGraphics:
    """The bar: it changes size when told and says so, like the real one."""

    def __init__(self, size: str = "normal") -> None:
        self.size, self.given_up, self.answers = size, False, True
        self.comes_up = True  # the panel, when told: not under the windows of others
        self.placed = False
        self.asked = 0  # the command to say it has seen
        self.sent: list[dict[str, Any]] = []
        self.order: list[str] = []
        self.listeners: list[Callable[[dict[str, Any]], None]] = []

    def subscribe(self, listener: Callable[[dict[str, Any]], None]) -> None:
        self.listeners.append(listener)

    def send(self, **message: Any) -> None:
        self.sent.append(message)
        if self.answers and message["do"] == "size" and message["size"] != self.size:
            self.says(size=message["size"])
        if message["do"] == "hold" and self.answers:
            self.asked = message.get("number", 0)
        self.looks()

    def says(self, **answer: Any) -> None:
        self.size = answer.get("size", self.size)
        for listener in self.listeners:
            listener(answer)
        if "panel" in answer:
            self.placed = answer["panel"] is not None
            self.looks()

    def looks(self) -> None:
        """At the windows, as it does all the time: it says when the command is in sight."""
        if self.answers and self.asked and self.placed and self.comes_up:
            number, self.asked = self.asked, 0
            for listener in self.listeners:
                listener({"up": number})

    @contextlib.contextmanager
    def photo(self) -> Iterator[None]:
        self.order.append("bar out")
        yield
        self.order.append("bar back")


class FakePanel:
    def __init__(self, hear: Callable[[dict[str, Any]], None], style: tuple[Any, ...]) -> None:
        self._tell, self.style, self.stopped = hear, style, False
        self.sent: list[dict[str, Any]] = []
        self.order: list[str] = []
        self.ready, self.stuck = False, False  # its page
        self.asked = 0  # the command to say it has written

    def hear(self, answer: dict[str, Any]) -> None:
        self._tell(answer)
        self.ready = self.ready or "ready" in answer
        self.writes()

    def send(self, **message: Any) -> None:
        self.sent.append(message)
        if message["do"] == "command":
            self.asked = message["number"] if message["text"] else 0
            self.writes()

    def writes(self) -> None:
        """The page: what came before it was ready, and what comes now."""
        if self.asked and self.ready and not self.stuck:
            number, self.asked = self.asked, 0
            self._tell({"shown": number})

    def stop(self) -> None:
        self.stopped = True

    @contextlib.contextmanager
    def photo(self) -> Iterator[None]:
        self.order.append("panel out")
        yield
        self.order.append("panel back")

    def last(self, do: str) -> dict[str, Any]:
        return [m for m in self.sent if m["do"] == do][-1]


class FakeWindow:
    """The framed window of before."""

    def __init__(self) -> None:
        self.is_open, self.calls = False, 0

    def open(self) -> bool:
        self.calls += 1
        self.is_open, was = True, self.is_open
        return not was

    def close(self) -> bool:
        self.is_open, was = False, self.is_open
        return was


class Stand:
    def __init__(self, size: str = "normal", idle_s: float = 60.0) -> None:
        self.loop, self.graphics, self.window = FakeLoop(), FakeGraphics(size), FakeWindow()
        self.panels: list[FakePanel] = []
        self.bar = ExtendedBar(
            self.graphics,  # type: ignore[arg-type]
            self._start,
            self.window,  # type: ignore[arg-type]
            idle_s=idle_s,
            loop=self.loop,  # type: ignore[arg-type]
            style=("ghiaccio", "nucleo", 38, 56),
        )

    def _start(self, hear: Callable[[dict[str, Any]], None], *style: Any) -> FakePanel:
        self.panels.append(FakePanel(hear, style))
        return self.panels[-1]

    @property
    def panel(self) -> FakePanel:
        return self.panels[-1]

    def opened(self) -> Stand:
        """Wide, with the panel in its place."""
        self.bar.open()
        self.graphics.says(panel=PLACE, after=BAR)
        self.panel.hear({"ready": True})
        return self


# ---------- his phrase ----------

HEARD = {"do": "heard", "text": "Che ore sono?"}


def test_his_phrase_is_in_the_conversation_before_the_answer() -> None:
    stand = Stand().opened()
    stand.bar.state("transcribing")
    stand.bar.heard("Che ore sono?")
    assert stand.panel.sent[-1] == HEARD


def test_a_panel_opened_half_way_has_his_phrase_too() -> None:
    stand = Stand()
    stand.bar.state("transcribing")
    stand.bar.heard("Che ore sono?")
    stand.bar.state("responding")
    stand.bar.open()
    assert HEARD in stand.panel.sent
    stand.panel.hear({"gone": True})
    stand.bar.state("listening")  # the archive has it by now
    stand.loop.play(REVIVE_AFTER_S)
    assert len(stand.panels) == 2 and HEARD not in stand.panel.sent


def test_his_phrase_ends_the_answer_it_cuts() -> None:
    stand = Stand()
    stand.bar.state("speaking")
    stand.bar.word("È sereno.", 0, "")
    stand.bar.heard("Che ore sono?")
    stand.bar.open()
    assert [m["do"] for m in stand.panel.sent if m["do"] != "place"] == ["heard"]


# ---------- open and close ----------


def test_the_log_says_where_the_conversation_is(caplog: pytest.LogCaptureFixture) -> None:
    """On 23/12 it never came in front, and nothing in the log said when it was asked for."""
    caplog.set_level(logging.INFO, "claudio.presence.extended")
    stand = Stand().opened()
    stand.graphics.says(panel=PLACE, after=BAR)  # nothing has changed: nothing to say
    stand.graphics.says(covered=True)
    stand.graphics.says(covered=False)
    stand.graphics.says(size="normal", panel=None)
    said = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Conversazione")]
    assert said == [
        f"Conversazione: {where}"
        for where in ("non in vista", "in vista", "non in vista", "in vista", "chiusa")
    ]


def test_open_and_close_like_the_old_window() -> None:
    stand = Stand()
    bar = stand.bar
    assert not bar.close()  # nothing open yet
    assert (bar.open(), bar.is_open) == (True, True)
    assert stand.graphics.sent == [{"do": "size", "size": "big"}]
    stand.graphics.says(panel=PLACE, after=BAR)
    assert not bar.open()  # already open
    assert (bar.close(), bar.is_open) == (True, False)
    assert stand.graphics.size == "normal"
    assert stand.panel.sent[-1] == AWAY
    assert not bar.close()
    assert stand.window.calls == 0


def test_under_another_window_it_is_asked_for_and_comes_back() -> None:
    stand = Stand().opened()
    assert stand.bar.in_sight
    stand.graphics.says(covered=True)
    assert (stand.bar.is_open, stand.bar.in_sight) == (True, False)
    assert stand.bar.open()  # not «è già aperta»: he does not see it
    assert stand.graphics.sent[-1] == {"do": "size", "size": "big"}
    stand.graphics.says(covered=False)
    assert stand.bar.in_sight
    assert not stand.bar.open()


@pytest.mark.parametrize(
    ("text", "covered", "comes"),
    [
        ("Claudio, che ore sono?", True, True),
        ("Che ore sono, Claudio?", True, True),
        ("Che ore sono?", True, False),  # the session is open, and he is using another window
        ("Claudio, che ore sono?", False, False),  # already in sight
    ],
)
def test_called_by_name_with_the_session_open_it_comes_in_front(
    text: str, covered: bool, comes: bool
) -> None:
    stand = Stand().opened()
    stand.graphics.says(covered=covered)
    stand.graphics.sent.clear()
    stand.bar.heard(text)
    assert stand.graphics.sent == ([{"do": "size", "size": "big", "again": True}] if comes else [])


def test_called_by_name_a_closed_conversation_stays_closed() -> None:
    stand = Stand().opened()
    stand.graphics.says(covered=True)
    stand.bar.close()
    stand.graphics.sent.clear()
    stand.bar.heard("Claudio, che ore sono?")
    assert stand.graphics.sent == []


def test_covered_when_it_closed_or_fell_it_opens_in_sight() -> None:
    stand = Stand().opened()
    stand.graphics.says(covered=True)
    stand.bar.close()  # a graphics that falls here never says that nothing covers it
    stand.bar.open()
    assert stand.bar.in_sight


def test_a_graphics_that_gives_up_while_covered_leaves_nothing_behind() -> None:
    """The framed window takes its place: his icon must still close it."""
    stand = Stand().opened()
    stand.graphics.says(covered=True)
    stand.graphics.given_up = True
    stand.graphics.says(size="hidden")
    stand.bar.open()
    assert stand.bar.in_sight


def test_brought_in_front_the_minute_starts_again() -> None:
    stand = Stand().opened()
    stand.loop.play(50)
    stand.graphics.says(panel=PLACE, after=BAR)  # called, or clicked on the bar
    stand.loop.play(50)
    assert stand.graphics.size == "big"
    stand.loop.play(11)
    assert stand.graphics.size == "normal"


def test_a_click_in_the_panel_brings_the_bar_too() -> None:
    stand = Stand().opened()
    stand.panel.hear({"front": True})
    assert stand.graphics.sent[-1] == {"do": "size", "size": "big", "again": True}
    stand.bar.close()
    before = len(stand.graphics.sent)
    stand.panel.hear({"front": True})  # late: it must not open it again
    assert len(stand.graphics.sent) == before


def test_the_panel_is_ready_before_anybody_asks_for_it() -> None:
    """Starting it takes a second, and the bar was wide long before (22/12)."""
    stand = Stand()
    stand.bar.get_ready()
    assert not stand.panels  # not while he says that he is ready
    stand.loop.play(READY_AFTER_S)
    assert (len(stand.panels), stand.panel.sent) == (1, [])
    stand.panel.hear({"ready": True})
    for _ in range(3):  # and it is always the same
        stand.bar.open()
        stand.graphics.says(panel=PLACE, after=BAR)
        assert stand.panel.sent[-1] == THERE
        stand.bar.close()
        assert stand.panel.sent[-1] == AWAY
    assert len(stand.panels) == 1
    assert not stand.panel.stopped


def test_asked_for_before_it_is_ready_it_starts_at_once_and_only_once() -> None:
    stand = Stand()
    stand.bar.get_ready()
    stand.bar.open()
    assert len(stand.panels) == 1
    stand.loop.play(READY_AFTER_S + 1)
    assert len(stand.panels) == 1


def test_a_hidden_panel_that_falls_comes_back_but_not_for_ever() -> None:
    stand = Stand()
    stand.bar.get_ready()
    stand.loop.play(READY_AFTER_S)
    for fallen in range(1, 4):
        stand.panel.hear({"gone": True})
        assert stand.graphics.sent == []  # the bar has nothing to do with it
        stand.loop.play(REVIVE_AFTER_S)
        assert len(stand.panels) == fallen + 1
    stand.panel.hear({"gone": True})  # the fourth time in ten minutes
    stand.loop.play(300)
    assert len(stand.panels) == 4
    stand.bar.open()  # asked for, it is tried all the same
    assert len(stand.panels) == 5


def test_without_graphics_the_panel_is_let_go() -> None:
    stand = Stand().opened()
    stand.graphics.given_up = True
    stand.graphics.says(size="hidden")
    assert stand.panel.stopped
    stand.loop.play(300)
    stand.bar.get_ready()
    stand.loop.play(300)
    assert len(stand.panels) == 1  # 300 MB for a panel that can go nowhere


def test_the_panel_is_told_its_place_when_the_bar_is_ready() -> None:
    stand = Stand()
    stand.bar.open()
    assert stand.panel.sent == []  # the process is starting: the bar is not wide yet
    stand.graphics.says(panel=PLACE, after=BAR)
    assert stand.panel.sent == [THERE]
    stand.graphics.says(panel=None)  # a game came in front
    # Still open: from there Alt+Tab goes back to it.
    assert stand.panel.sent[-1] == {"do": "place", "rect": None, "listed": True}
    stand.graphics.says(size="normal")
    stand.graphics.says(panel=None)
    assert stand.panel.sent[-1] == {"do": "place", "rect": None, "listed": False}
    assert not stand.panel.stopped


def test_plus_and_minus_in_a_hurry_make_one_panel_and_leave_it_away() -> None:
    stand = Stand()
    for _ in range(3):
        stand.graphics.says(size="big")
        stand.graphics.says(size="normal")
    stand.graphics.says(size="big")
    stand.graphics.says(size="big")  # said again by a graphics that has restarted
    stand.graphics.says(size="normal")
    assert len(stand.panels) == 1
    assert stand.panel.sent[-1] == AWAY


def test_a_fallen_panel_puts_the_bar_back_to_normal() -> None:
    stand = Stand().opened()
    stand.panel.hear({"gone": True})
    assert stand.graphics.size == "normal"
    assert stand.bar.open()  # and it can be opened again
    assert len(stand.panels) == 2


def test_an_old_panel_that_ends_does_not_touch_the_new_one() -> None:
    stand = Stand().opened()
    old = stand.panel
    old.hear({"gone": True})
    stand.bar.open()
    old.hear({"close": True})
    old.hear({"gone": True})  # closing takes a second
    assert stand.graphics.size == "big"
    assert not stand.panel.stopped


def test_without_graphics_the_framed_window_opens() -> None:
    stand = Stand()
    stand.graphics.given_up = True
    assert stand.bar.open()
    assert stand.bar.is_open
    assert not stand.bar.open()
    assert stand.window.calls == 2
    assert stand.graphics.sent == []
    assert stand.bar.close()
    assert not stand.bar.is_open


def test_escape_closes_it_without_calling_the_bar_over_a_game() -> None:
    stand = Stand().opened()
    stand.panel.hear({"close": True})
    assert stand.graphics.sent[-1] == {"do": "size", "size": "normal", "again": True}


def test_stop_leaves_nothing_behind() -> None:
    stand = Stand().opened()
    stand.window.open()
    stand.bar.stop()
    assert stand.panel.stopped
    assert not stand.window.is_open
    stand.panel.hear({"gone": True})
    stand.loop.play(200)  # no timer left, and nobody starts it again
    assert (stand.graphics.size, len(stand.panels)) == ("big", 1)


# ---------- the minute ----------


def test_it_closes_after_a_minute_untouched() -> None:
    stand = Stand().opened()
    stand.loop.play(59)
    assert stand.graphics.size == "big"
    stand.loop.play(2)
    assert stand.graphics.size == "normal"
    assert stand.panel.sent[-1] == AWAY


def test_words_that_are_not_for_him_do_not_keep_it_open() -> None:
    stand = Stand().opened()
    for _ in range(3):
        stand.bar.state("transcribing")  # the television
        stand.loop.play(15)
        stand.bar.state("listening")
        stand.loop.play(3)
    stand.loop.play(8)
    assert stand.graphics.size == "normal"


def test_zero_seconds_means_never() -> None:
    stand = Stand(idle_s=0).opened()
    stand.loop.play(10_000)
    assert stand.graphics.size == "big"


@pytest.mark.parametrize(
    "life",
    [
        lambda stand: stand.panel.hear({"touched": True}),
        lambda stand: stand.bar.state("responding"),
    ],
)
def test_a_touch_or_a_request_starts_the_minute_again(life: Callable[[Stand], None]) -> None:
    stand = Stand().opened()
    stand.loop.play(50)
    life(stand)
    stand.bar.state("idle")
    stand.loop.play(59)
    assert stand.graphics.size == "big"
    stand.loop.play(2)
    assert stand.graphics.size == "normal"


def test_it_never_closes_while_he_speaks_or_waits_for_a_yes() -> None:
    stand = Stand().opened()
    stand.bar.state("speaking")
    stand.loop.play(300)  # a very long answer
    assert stand.graphics.size == "big"
    stand.bar.waiting = lambda: True
    stand.bar.state("listening")
    stand.loop.play(300)
    assert stand.graphics.size == "big"
    stand.bar.waiting = lambda: False
    stand.bar.state("idle")
    stand.loop.play(121)
    assert stand.graphics.size == "normal"


def test_a_whole_minute_after_a_long_answer() -> None:
    stand = Stand().opened()
    stand.bar.state("speaking")
    stand.loop.play(55)
    stand.bar.state("idle")
    stand.loop.play(58)
    assert stand.graphics.size == "big"


# ---------- the exact command ----------


def show(stand: Stand, command: str = "del *.tmp") -> None:
    """Claude asks about `command`, and waits for the answer until `waiting` says no."""
    stand.bar.waiting = lambda: True
    stand.bar.show_command(command, lambda: stand.bar.waiting())


def answer(stand: Stand) -> None:
    """The question is asked, «confermo» is said, the thing is done."""
    stand.bar.state("speaking")
    stand.bar.state("idle")
    stand.bar.state("listening")
    assert stand.graphics.size == "big"
    stand.bar.state("transcribing")
    stand.bar.waiting = lambda: False
    stand.bar.state("responding")
    stand.bar.state("speaking")
    assert stand.graphics.size == "big"  # until he has said how it went
    stand.bar.state("idle")


@pytest.mark.parametrize("ready", [True, False])
@pytest.mark.parametrize("size", ["normal", "small", "hidden"])
def test_the_command_opens_it_and_the_answer_puts_it_back(size: str, ready: bool) -> None:
    stand = Stand(size)
    if ready:  # away from the screen, as it is all day
        stand.bar.get_ready()
        stand.loop.play(READY_AFTER_S)
    stand.bar.state("responding")
    show(stand)
    assert stand.graphics.size == "big"
    assert [(m["do"], m["text"]) for m in stand.panel.sent] == [("command", "del *.tmp")]
    answer(stand)
    assert stand.panel.last("command")["text"] == ""
    assert stand.graphics.size == size


def test_it_shows_a_command_only_while_it_waits_in_a_wide_bar() -> None:
    """Then "chiudi" is a no to it (router/responder.py)."""
    stand = Stand("small").opened()
    assert not stand.bar.shows_command
    stand.bar.state("responding")
    show(stand)
    assert stand.bar.shows_command
    stand.graphics.says(size="normal")  # «−»: out of sight
    assert not stand.bar.shows_command
    stand.graphics.says(size="big")
    assert stand.bar.shows_command
    stand.graphics.says(covered=True)
    assert not stand.bar.shows_command
    stand.graphics.says(covered=False)
    assert stand.bar.shows_command
    stand.graphics.says(panel=None)  # a game: the bar is still the wide one, but away
    assert not stand.bar.shows_command
    stand.graphics.says(panel=PLACE)
    assert stand.bar.shows_command
    stand.bar.waiting = lambda: False
    stand.bar.state("responding")
    assert not stand.bar.shows_command


def test_the_command_in_a_bar_already_wide_leaves_it_wide() -> None:
    stand = Stand().opened()
    stand.bar.state("responding")
    show(stand)
    # On top, and there to stay: another window may come in front while he asks.
    assert {"do": "hold", "on": True} in stand.graphics.sent
    assert stand.graphics.sent[-1] == {"do": "size", "size": "big", "again": True}
    assert stand.panel.last("command")["text"] == "del *.tmp"
    answer(stand)
    assert stand.graphics.sent[-1] == {"do": "hold", "on": False}
    assert stand.panel.last("command")["text"] == ""
    assert stand.graphics.size == "big"


def test_the_command_never_opens_it_over_a_game() -> None:
    stand = Stand()
    show(stand)
    assert stand.graphics.sent[1:] == [{"do": "size", "size": "big", "again": True}]


def test_a_command_closed_by_hand_is_there_when_it_opens_again() -> None:
    stand = Stand("small")
    stand.bar.state("responding")
    show(stand)
    stand.graphics.says(size="normal")  # «−»
    stand.graphics.says(size="big")
    assert stand.panel.last("command")["text"] == "del *.tmp"
    answer(stand)
    assert stand.graphics.size == "big"  # he wanted it like this: it is not put back


def test_a_command_that_comes_as_the_panel_falls_does_not_leave_the_bar_wide() -> None:
    stand = Stand().opened()
    stand.graphics.answers = False  # told to shrink, it has not said so yet
    stand.panel.hear({"gone": True})
    show(stand)
    stand.graphics.says(size="normal")
    stand.bar.waiting = lambda: False
    stand.bar.state("idle")
    assert all(m["size"] == "normal" for m in stand.graphics.sent[2:] if m["do"] == "size")


def test_the_command_nobody_answers_goes_back_by_itself() -> None:
    stand = Stand("small", idle_s=0)
    stand.bar.state("responding")
    show(stand)
    stand.bar.state("idle")
    stand.loop.play(50)
    assert stand.graphics.size == "big"
    stand.bar.waiting = lambda: False  # too late to say yes: no state says so
    stand.loop.play(1)
    assert stand.graphics.size == "small"


def test_who_uses_a_panel_opened_by_a_command_keeps_it() -> None:
    """He was writing in it: it must not go away under his fingers with the answer."""
    stand = Stand("small")
    stand.bar.state("responding")
    show(stand)
    stand.panel.hear({"ready": True})
    stand.panel.hear({"touched": True})
    answer(stand)
    assert stand.graphics.size == "big"
    stand.loop.play(61)  # then the minute, like any other
    assert stand.graphics.size == "small"


@pytest.mark.parametrize(
    "end",
    [
        lambda stand: stand.panel.hear({"close": True}),
        lambda stand: stand.bar.close(),
        lambda stand: stand.panel.hear({"gone": True}),
    ],
    ids=["escape", "chiudi", "fallen"],
)
def test_closed_while_he_asks_the_bar_is_as_it_was(end: Callable[[Stand], None]) -> None:
    stand = Stand("small")
    stand.bar.state("responding")
    show(stand)
    stand.panel.hear({"touched": True})  # a key, like Esc, is a touch too
    end(stand)
    assert stand.graphics.size == "small"
    stand.bar.open()  # opened by him: as always
    stand.bar.close()
    assert stand.graphics.size == "normal"


def test_the_command_without_graphics_opens_the_framed_window() -> None:
    stand = Stand()
    stand.graphics.given_up = True
    show(stand)
    assert stand.window.calls == 1


# ---------- the amber, with Claude's real brain: it says what «confermo» will do ----------

DATE = [use("run_command", command="Get-Date", purpose="vedere l'ora")]
SHOWN = "PS> Get-Date"


class Asking:
    """A wide bar and the brain that asks before it acts; `says` is one phrase and its reply."""

    def __init__(self, home: Path, *legs: Any, idle_s: float = 60.0) -> None:
        self.desk = FakeDesktop()
        self.tools = PcTools(self.desk, PcSettings(), home=home)
        self.brain = acting_brain(load_pricing(PRICES), ScriptedClient(*legs), self.tools)
        self.stand = Stand(idle_s=idle_s).opened()
        self.brain.on_show = self.stand.bar.show_command
        self.brain.hides_command = lambda: self.stand.bar.hides_command
        self.stand.bar.waiting = lambda: self.brain.awaiting

    async def says(self, words: str) -> str:
        self.stand.bar.state("transcribing")
        self.stand.bar.state("responding")
        reply = await ask(self.brain, words)
        for state in ("speaking", "idle", "listening"):
            self.stand.bar.state(state)
        return reply

    @property
    def amber(self) -> str:
        return str(self.stand.panel.last("command")["text"])


@pytest.fixture
def asking(tmp_path: Path) -> Iterator[Callable[..., Asking]]:
    made: list[Asking] = []

    def new(*legs: Any, **options: Any) -> Asking:
        made.append(Asking(tmp_path, *legs, **options))
        return made[-1]

    yield new
    for one in made:
        one.tools.close()


async def test_the_amber_goes_when_claude_asks_about_something_else(asking: Any) -> None:
    """It says «Parte solo se dici confermo»: a second «confermo» would close the window with
    the old command still in sight."""
    one = asking(
        ([], "tool_use", DATE),
        ([], "tool_use", [use("close_window", window="YouTube")]),
    )
    await one.says("che ore sono sul pc?")
    assert one.amber == SHOWN
    await one.says("confermo")  # the command runs, and Claude asks about the window
    assert one.brain.awaiting
    assert one.amber == ""


async def test_the_amber_goes_by_itself_when_it_is_too_late_to_say_yes(asking: Any) -> None:
    one = asking(([], "tool_use", DATE), idle_s=0)
    await one.says("che ore sono sul pc?")
    one.brain.clock.t += ACTION_TTL_S - 1
    one.stand.loop.play(2)
    assert one.amber == SHOWN
    one.brain.clock.t += 1  # nothing happens to him: no state says that it is over
    one.stand.loop.play(1)
    assert one.amber == ""


async def test_the_amber_stays_while_he_asks_the_same_thing_again(asking: Any) -> None:
    one = asking(([], "tool_use", DATE))
    await one.says("che ore sono sul pc?")
    await one.says("mah, forse")  # neither yes nor no: he asks once more
    assert one.brain.awaiting
    assert one.amber == SHOWN
    one.stand.loop.play(5)
    assert one.amber == SHOWN


@pytest.mark.parametrize(
    ("phrase", "ran"), [("Claudio, confermo", True), ("no", False), ("chiudi", False)]
)
async def test_after_the_silence_the_amber_waits_for_the_name(
    asking: Any, matcher: CommandMatcher, phrase: str, ran: bool
) -> None:
    """The listening session goes on: a yes without the name (the TV's) does nothing, and the
    command stays in sight for the one with it."""
    one = asking(([], "tool_use", DATE), (["Fatto."], "end_turn", []))
    brain, bar = one.brain, one.stand.bar
    router = LocalResponder(
        matcher,
        ActionRunner(Recorder().ctx(), chat=bar),
        fallback=brain.ask,
        fallback_awaiting=lambda: brain.awaiting,
        fallback_cancel=brain.cancel_pending,
    )

    async def says(words: str) -> None:
        router.heard(Hearing(addressed=False))  # in the session: no wake word before it
        bar.state("responding")
        await say(router, words)
        bar.state("listening")

    await says("che ore sono sul pc, secondo windows?")
    router.cancel_pending(silence=True)
    await says("confermo")
    one.stand.loop.play(5)
    assert (one.amber, one.stand.graphics.size, one.desk.done) == (SHOWN, "big", [])
    await says(phrase)
    assert not bar.shows_command and not brain.awaiting
    assert (("command", "Get-Date") in one.desk.done) == ran


@pytest.mark.parametrize("phrase", ["barra", "Claudio, barra", "apri la barra", "mostra la barra"])
async def test_over_a_game_a_command_is_read_before_it_runs(
    asking: Any, matcher: CommandMatcher, phrase: str
) -> None:
    """The user's choice (22/12): the bar is not over a game, so "confermo" runs nothing until they
    ask for it, and asking for it does not cancel the command."""
    one = asking(([], "tool_use", DATE), (["Fatto."], "end_turn", []))
    brain, bar, graphics = one.brain, one.stand.bar, one.stand.graphics
    router = LocalResponder(
        matcher,
        ActionRunner(Recorder().ctx(), chat=bar),
        fallback=brain.ask,
        fallback_awaiting=lambda: brain.awaiting,
        fallback_cancel=brain.cancel_pending,
    )

    async def says(words: str) -> str:
        bar.state("responding")
        reply = await say(router, words)
        bar.state("listening")
        return reply

    graphics.says(panel=None)  # a game is in front
    await says("che ore sono sul pc, secondo windows?")
    assert bar.hides_command
    for _ in range(3):  # however many times he says it
        assert await says("confermo") == SEE_FIRST
    assert one.desk.done == [] and one.amber == SHOWN and router.needs_voice
    graphics.sent.clear()
    assert await says(phrase) == HERE_IT_IS
    sizes = [m for m in graphics.sent if m["do"] == "size"]
    assert sizes == [{"do": "size", "size": "big"}]  # not `again`: over the game too
    graphics.says(panel=PLACE, after=BAR)
    assert not bar.hides_command
    await says("confermo")
    assert ("command", "Get-Date") in one.desk.done


@pytest.mark.parametrize("said", [SEE_FIRST, HERE_IT_IS])
def test_the_echo_of_what_he_says_is_no_answer(said: str) -> None:
    """Its last word is what may be heard back: never a yes, and nowhere a no."""
    words = normalize(said, drop_fillers=False).split()
    assert not NO_WORDS & set(words)
    assert words[-1] not in YES_WORDS | {"confermo", "barra"}


async def test_out_of_the_game_the_yes_is_enough(asking: Any) -> None:
    one = asking(([], "tool_use", DATE), (["Fatto."], "end_turn", []))
    one.stand.graphics.says(panel=None)
    await one.says("che ore sono sul pc?")
    assert await one.says("confermo") == SEE_FIRST
    one.stand.graphics.says(panel=PLACE, after=BAR)
    await one.says("confermo")
    assert ("command", "Get-Date") in one.desk.done


async def test_read_before_the_game_came_the_yes_is_enough(asking: Any) -> None:
    one = asking(([], "tool_use", DATE), (["Fatto."], "end_turn", []))
    await one.says("che ore sono sul pc?")
    one.stand.graphics.says(panel=None)
    await one.says("confermo")
    assert ("command", "Get-Date") in one.desk.done


async def test_a_command_too_old_does_not_come_back_by_being_shown(asking: Any) -> None:
    one = asking(([], "tool_use", DATE))
    await one.says("che ore sono sul pc?")
    one.brain.clock.t += ACTION_TTL_S + 1
    one.brain.command_shown()
    assert not one.brain.awaiting


def test_a_panel_under_other_windows_shows_no_command() -> None:
    """The graphics says where it has to go: on 23/12 it stayed under two windows all the same."""
    stand = Stand().opened()
    stand.graphics.comes_up = False
    show(stand)
    stand.graphics.says(panel=PLACE, after=BAR)
    assert stand.bar.hides_command
    stand.graphics.comes_up = True
    stand.graphics.looks()
    assert not stand.bar.hides_command


def test_a_graphics_that_no_longer_answers_shows_no_command() -> None:
    """Stuck but alive, with the conversation open from before: nobody knows what is over it."""
    stand = Stand().opened()
    stand.graphics.answers = False
    show(stand)
    assert stand.bar.hides_command


def test_the_next_command_is_not_read_because_the_one_before_was() -> None:
    stand = Stand().opened()
    show(stand)
    assert not stand.bar.hides_command
    stand.graphics.comes_up = False
    stand.bar.show_command("Get-Item", lambda: True)
    assert stand.bar.hides_command


def test_a_page_ready_after_the_game_has_come_shows_no_command() -> None:
    stand = Stand()
    stand.bar.open()
    show(stand)
    stand.graphics.says(panel=PLACE, after=BAR)
    stand.graphics.says(panel=None)
    stand.panel.hear({"ready": True})
    assert stand.bar.hides_command


def test_a_page_that_is_stuck_shows_no_command() -> None:
    """The window is in its place, with nothing over it, and the command is not written in it."""
    stand = Stand().opened()
    stand.panel.stuck = True
    show(stand)
    stand.graphics.says(panel=PLACE, after=BAR)
    assert stand.bar.hides_command
    stand.panel.stuck = False  # only slow
    stand.panel.writes()
    assert not stand.bar.hides_command


@pytest.mark.parametrize("second", ["del *.tmp", "Get-Item"])
def test_a_page_stuck_on_the_first_command_does_not_show_the_second(second: str) -> None:
    """Also when it is the same one, asked about again."""
    stand = Stand().opened()
    show(stand)
    first = stand.panel.last("command")["number"]
    stand.panel.stuck = True
    show(stand, second)
    stand.panel.hear({"shown": first})  # late
    stand.graphics.says(panel=PLACE, after=BAR)
    stand.graphics.says(up=first)  # on its way since before
    assert stand.bar.hides_command


def test_seen_before_the_page_had_written_it_is_not_read() -> None:
    """The panel is in sight while the page is slow, and under a window when it writes."""
    stand = Stand().opened()
    stand.panel.stuck = True
    show(stand)
    stand.graphics.comes_up = False
    stand.panel.stuck = False
    stand.panel.writes()
    assert stand.bar.hides_command
    stand.graphics.comes_up = True
    stand.graphics.looks()
    assert not stand.bar.hides_command


@pytest.mark.parametrize("asked", [True, False])  # by him, or it comes back by itself
def test_a_panel_started_again_has_to_write_it_too(asked: bool) -> None:
    """The graphics was about to look at the one before: that says nothing of this one."""
    stand = Stand().opened()
    stand.graphics.comes_up = False
    show(stand)
    old = stand.panel.last("command")["number"]
    stand.panel.hear({"gone": True})
    if asked:
        stand.bar.open()
    else:
        stand.loop.play(REVIVE_AFTER_S)
    stand.graphics.says(panel=PLACE, after=BAR)
    assert len(stand.panels) == 2 and stand.panel.last("command")["text"] == "del *.tmp"
    stand.graphics.says(up=old)
    assert stand.bar.hides_command
    stand.graphics.comes_up = True
    stand.panel.hear({"ready": True})
    assert not stand.bar.hides_command


def test_written_too_late_it_does_not_keep_the_bar_over_the_others() -> None:
    stand = Stand().opened()
    stand.panel.stuck = True
    show(stand)
    number = stand.panel.last("command")["number"]
    stand.bar.waiting = lambda: False
    stand.loop.play(1)
    stand.panel.hear({"shown": number})
    stand.panel.hear({"shown": stand.panel.last("command")["number"]})  # that it is taken away
    assert [m for m in stand.graphics.sent if m["do"] == "hold"][-1] == {"do": "hold", "on": False}


def test_asking_for_the_bar_tries_again_what_was_lost() -> None:
    """An order that did not arrive: «Prima va letto» for ever, with the command in sight."""
    stand = Stand().opened()
    stand.graphics.answers = False
    show(stand)
    stand.graphics.answers = True
    stand.graphics.looks()
    assert stand.bar.hides_command
    stand.bar.open()
    assert not stand.bar.hides_command


def test_asking_for_the_bar_does_not_move_what_he_is_reading() -> None:
    """Written again, a long command goes back to its first line."""
    stand = Stand().opened()
    show(stand)
    told = len(stand.panel.sent)
    stand.bar.open()
    assert len(stand.panel.sent) == told and not stand.bar.hides_command


def test_every_command_has_to_be_read() -> None:
    stand = Stand().opened()
    show(stand)
    assert not stand.bar.hides_command
    stand.graphics.says(panel=None)
    show(stand)
    assert stand.bar.hides_command


async def test_a_bar_he_has_made_small_does_not_hide_the_command(asking: Any) -> None:
    """He put it away himself, with the command in front of him."""
    one = asking(([], "tool_use", DATE), (["Fatto."], "end_turn", []))
    await one.says("che ore sono sul pc?")
    one.stand.graphics.says(size="normal", panel=None)
    assert not one.stand.bar.hides_command
    await one.says("confermo")
    assert ("command", "Get-Date") in one.desk.done


def test_the_bar_over_nothing_is_only_the_bar(matcher: CommandMatcher) -> None:
    """With no command hidden «barra» is the command it always was."""
    stand = Stand().opened()
    assert not stand.bar.hides_command
    stand.graphics.says(panel=None)
    assert not stand.bar.hides_command and not stand.bar.in_sight


# ---------- what he says ----------


def test_his_words_reach_the_panel_and_the_archive_is_read_at_the_end() -> None:
    stand = Stand().opened()
    stand.bar.state("speaking")
    stand.bar.word("Domani sole.", 0, "Massima")
    word = {"do": "word", "text": "Domani sole.", "at": 0, "ahead": "Massima"}
    assert stand.panel.sent[-1] == word
    stand.bar.state("idle")
    assert stand.panel.sent[-2:] == [word, {"do": "news"}]
    stand.bar.word("Domani sole.", 1, "")  # the loudspeaker is late: the answer is over
    stand.bar.word("Sì.", 0, "")
    assert stand.panel.sent[-1] == {"do": "news"}


def test_opened_in_the_middle_of_an_answer_it_has_it_all() -> None:
    """The bar cuts a long sentence: that is when «+» is pressed."""
    stand = Stand()
    stand.bar.state("speaking")
    stand.bar.word("Domani sole.", 0, "Massima")
    stand.bar.word("Domani sole.", 1, "Massima")
    stand.bar.word("Massima nove.", 0, "")
    stand.bar.word("Minima due.", 0, "")
    stand.bar.word("Minima due.", 1, "")
    stand.graphics.says(size="big")
    assert stand.panel.sent == [
        {"do": "say", "text": "Domani sole. Massima nove."},
        {"do": "word", "text": "Minima due.", "at": 1, "ahead": ""},
    ]
    stand.bar.state("idle")
    stand.panel.hear({"gone": True})
    stand.graphics.says(size="big")
    assert stand.panel.sent == []  # it is in the archive by now


def test_the_chosen_style_goes_to_the_graphics_and_is_kept() -> None:
    stand, kept = Stand().opened(), []
    stand.bar.on_style = lambda *style: kept.append(style)
    stand.panel.hear({"style": ["oro", "esagoni", 45, 40.5]})
    chosen = {"color": "oro", "shape": "esagoni", "wide": 45, "high": 40.5}
    assert stand.graphics.sent[-1] == {"do": "style", **chosen}
    assert kept == [("oro", "esagoni", 45, 40.5)]
    stand.panel.hear({"gone": True})
    stand.bar.open()
    assert stand.panel.style == ("oro", "esagoni", 45, 40.5)


def test_the_photo_waits_for_bar_and_panel() -> None:
    stand = Stand().opened()
    stand.graphics.order = stand.panel.order = done = []
    with stand.bar.photo():
        done.append("picture")
    assert done == ["bar out", "panel out", "picture", "panel back", "bar back"]
    stand.panel.hear({"gone": True})
    done.clear()
    with stand.bar.photo():
        done.append("picture")
    assert done == ["bar out", "picture", "bar back"]


# ---------- the panel's process, a real little one ----------

GOOD = """
import json, sys
print(json.dumps({"ready": True}), flush=True)
print("rumore", flush=True)
for line in sys.stdin:
    message = json.loads(line)
    print(json.dumps({"heard": message}), flush=True)
    if message.get("on"): print(json.dumps({"done": "photo"}), flush=True)
    if message["do"] == "stop": break
"""
LATE = GOOD.replace('print(json.dumps({"ready": True}), flush=True)', "").replace(
    'if message["do"] == "stop"',
    """if message["do"] == "news": print(json.dumps({"ready": True}), flush=True)
    if message["do"] == "stop\"""",
)  # ready when it is told `news`
DEAF = "import time; time.sleep(60)"


def until(test: Callable[[], Any], limit: float = 5.0) -> None:
    end = time.monotonic() + limit
    while not test():
        assert time.monotonic() < end, "never happened"
        time.sleep(0.01)


@pytest.fixture
def process() -> Iterator[Callable[..., tuple[PanelProcess, list[dict[str, Any]]]]]:
    made: list[PanelProcess] = []

    def new(code: str, **waits: float) -> tuple[PanelProcess, list[dict[str, Any]]]:
        heard: list[dict[str, Any]] = []
        command = [sys.executable, "-S", "-c", code]
        waits = {"end_wait_s": 0.5, **waits}
        made.append(PanelProcess(command, heard.append, popen=real_popen, **waits))
        return made[-1], heard

    yield new
    for one in made:
        one.stop()
        until(lambda one=one: not one.alive)


def test_the_process_hears_answers_and_ends(process: Any) -> None:
    one, heard = process(GOOD)
    one.send(do="say", text="È sereno.")
    one.stop()
    until(lambda: heard and heard[-1] == {"gone": True})
    assert heard[0] == {"ready": True}
    told = [h["heard"]["do"] for h in heard if "heard" in h]
    assert [do for do in told if do != "photo"] == ["say", "stop"]
    until(lambda: not one.alive)


def test_a_panel_that_does_not_read_never_holds_claudio(process: Any) -> None:
    one, heard = process(DEAF)
    until(lambda: one.alive)
    start = time.perf_counter()
    for i in range(10_000):
        one.send(do="say", text=f"frase numero {i} abbastanza lunga da riempire la pipe")
    one.stop()
    assert time.perf_counter() - start < 0.5
    until(lambda: heard == [{"gone": True}])  # it is closed by force
    assert not one.alive


def test_a_panel_that_does_not_start_is_gone() -> None:
    def broken(_command: Any) -> Any:
        raise OSError("no")

    heard: list[dict[str, Any]] = []
    PanelProcess(["x"], heard.append, popen=broken)
    until(lambda: heard == [{"gone": True}])


def test_the_photo_waits_for_the_panel_only_when_it_is_there(process: Any) -> None:
    one, heard = process(GOOD)
    with one.photo():  # not ready: far from the screen, nothing to wait for
        pass
    until(lambda: {"ready": True} in heard)
    with one.photo():
        assert {"heard": {"do": "photo", "on": True}} in heard
    until(lambda: {"heard": {"do": "photo", "on": False}} in heard)
    assert json.dumps({"done": "photo"}) not in map(json.dumps, heard)  # nobody else needs it


SEEN_AGAIN = {"heard": {"do": "photo", "on": False}}


def test_ready_it_may_be_in_pictures_again(process: Any) -> None:
    """It is born out of them (chat/panel.py)."""
    one, heard = process(LATE)
    one.send(do="say", text="ciao")
    until(lambda: {"heard": {"do": "say", "text": "ciao"}} in heard)
    assert SEEN_AGAIN not in heard
    one.send(do="news")
    until(lambda: SEEN_AGAIN in heard)


def test_ready_in_the_middle_of_a_photo_it_stays_out_until_the_end(process: Any) -> None:
    one, heard = process(LATE)
    with one.photo():
        one.send(do="news")
        until(lambda: {"ready": True} in heard)
        one.send(do="say", text="ciao")
        until(lambda: {"heard": {"do": "say", "text": "ciao"}} in heard)
        assert SEEN_AGAIN not in heard
    until(lambda: SEEN_AGAIN in heard)


@pytest.fixture
def give_up(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """The end of the wait for a panel, called by the test: a real process may take any time to
    start when the PC is busy (23/12: 0.3 s were not enough for a good one)."""
    waits: list[Callable[[], None]] = []
    later = extended._later

    def held(seconds: float, action: Callable[[], None]) -> None:
        if seconds == extended.READY_WAIT_S:
            waits.append(action)
        else:
            later(seconds, action)

    monkeypatch.setattr(extended, "_later", held)

    def now() -> None:
        until(lambda: waits)
        waits.pop()()

    return now


def test_a_panel_never_ready_is_gone(process: Any) -> None:
    """Without WebView2 the bar would stay wide, with nothing under it."""
    one, heard = process(LATE, ready_wait_s=0.3)
    until(lambda: {"gone": True} in heard)
    until(lambda: not one.alive)


def test_a_panel_ready_in_time_is_not_given_up(
    process: Any, give_up: Callable[[], None], caplog: pytest.LogCaptureFixture
) -> None:
    one, heard = process(GOOD)
    until(lambda: {"ready": True} in heard)
    give_up()
    assert one.alive and {"gone": True} not in heard
    assert "non è pronto" not in caplog.text


def test_a_panel_already_ended_is_not_given_up_later(
    process: Any, give_up: Callable[[], None], caplog: pytest.LogCaptureFixture
) -> None:
    _, heard = process("")
    until(lambda: {"gone": True} in heard)
    give_up()
    assert heard == [{"gone": True}]
    assert "non è pronto" not in caplog.text

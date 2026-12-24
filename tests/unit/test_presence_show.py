"""The graphics process without its windows: what it understands, what it decides to draw and
when. Desktop, brain and bar are pretend ones; the clock is turned by hand."""

from __future__ import annotations

import io
import json
import os
import queue
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from claudio.presence.desktop import View
from claudio.presence.messages import (
    Hold,
    Message,
    Photo,
    Say,
    Size,
    StateIs,
    Stop,
    Style,
    Word,
    parse,
    read,
)
from claudio.presence.palette import PALETTES
from claudio.presence.show import Show
from claudio.presence.stage import HELD_S, Draw, Stage

OPEN, COVERED, GAME, OTHER_GAME = View(True, 0), View(False, 0), View(False, 77), View(False, 88)


# ---------- messages ----------


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ('{"do": "state", "state": "listen"}', StateIs("listen")),
        (
            '{"do": "state", "state": "think", "text": "Che ore sono?", "left_s": 60}',
            StateIs("think", "Che ore sono?", 60),
        ),
        ('{"do": "say", "text": "È qui.", "in_s": 0.12}', Say("È qui.", 0.12)),
        (
            '{"do": "word", "text": "È qui.", "at": 1, "ahead": "Poi"}',
            Word("È qui.", 1, "Poi"),
        ),
        ('{"do": "size", "size": "small"}', Size("small")),
        ('{"do": "size", "size": "big"}', Size("big")),
        ('{"do": "size", "step": -1}', Size(step=-1)),
        ('{"do": "photo", "on": true}', Photo(True)),
        ('{"do": "style", "color": "oro", "shape": "esagoni"}', Style("oro", "esagoni")),
        (
            '{"do": "style", "color": "oro", "shape": "nucleo", "wide": 55}',
            Style("oro", "nucleo", 55),
        ),
        (
            '{"do": "style", "color": "oro", "shape": "nucleo", "wide": 55, "high": 40.5}',
            Style("oro", "nucleo", 55, 40.5),
        ),
        ('{"do": "hold", "on": true}', Hold(True)),
        ('{"do": "hold", "on": true, "number": 7}', Hold(True, 7)),
        ('{"do": "state", "state": "ask", "words": "Dillo"}', StateIs("ask", words="Dillo")),
        ('{"do": "stop"}', Stop()),
    ],
)
def test_every_message(line: str, message: Message) -> None:
    assert parse(line.encode()) == message


@pytest.mark.parametrize(
    "line",
    [
        "",
        "not json",
        "[]",
        "3",
        "{}",
        '{"do": "dance"}',
        '{"do": ["state"]}',
        '{"do": "state"}',
        '{"do": "state", "state": "dance"}',
        '{"do": "state", "state": ["rest"]}',
        '{"do": "state", "state": "think", "text": 3}',
        '{"do": "state", "state": "ask", "words": 3}',
        '{"do": "say", "text": "ciao"}',
        '{"do": "say", "text": "ciao", "in_s": "now"}',
        '{"do": "say", "text": "ciao", "in_s": NaN}',
        '{"do": "say", "text": "ciao", "in_s": -1}',
        '{"do": "say", "text": "ciao", "in_s": true}',
        '{"do": "word", "text": "È qui.", "at": 1}',
        '{"do": "word", "text": "È qui.", "at": 2, "ahead": ""}',
        '{"do": "word", "text": "È qui.", "at": -1, "ahead": ""}',
        '{"do": "word", "text": "È qui.", "at": true, "ahead": ""}',
        '{"do": "word", "text": "È qui.", "at": 0.5, "ahead": ""}',
        '{"do": "word", "text": "", "at": 0, "ahead": ""}',
        '{"do": "word", "text": "È qui.", "at": 0, "ahead": 3}',
        '{"do": "size"}',
        '{"do": "size", "size": "huge"}',
        '{"do": "size", "step": 2}',
        '{"do": "photo", "on": 1}',
        '{"do": "hold", "on": 1}',
        '{"do": "hold", "on": true, "number": true}',
        '{"do": "hold", "on": true, "number": -1}',
        '{"do": "style", "color": "oro"}',
        '{"do": "style", "color": "verde", "shape": "nucleo"}',
        '{"do": "style", "color": "oro", "shape": "cubi"}',
        '{"do": "style", "color": ["oro"], "shape": "nucleo"}',
        '{"do": "style", "color": "oro", "shape": "nucleo", "wide": 24}',
        '{"do": "style", "color": "oro", "shape": "nucleo", "wide": 56}',
        '{"do": "style", "color": "oro", "shape": "nucleo", "wide": 40.5}',
        '{"do": "style", "color": "oro", "shape": "nucleo", "wide": true}',
        '{"do": "style", "color": "oro", "shape": "nucleo", "high": 24.9}',
        '{"do": "style", "color": "oro", "shape": "nucleo", "high": 88.1}',
        '{"do": "style", "color": "oro", "shape": "nucleo", "high": NaN}',
        '{"do": "style", "color": "oro", "shape": "nucleo", "high": true}',
        '{"do": "style", "color": "oro", "shape": "nucleo", "high": "50"}',
    ],
)
def test_broken_line_is_ignored(line: str, caplog: pytest.LogCaptureFixture) -> None:
    assert parse(line.encode()) is None
    assert caplog.records  # and the log says so


def test_line_that_is_not_text_is_ignored() -> None:
    assert parse(b'{"do": "say", "text": "\xff\xfe", "in_s": 0}') is None


def test_reading_goes_on_after_a_broken_line_and_ends_with_stop() -> None:
    inbox: queue.SimpleQueue[Message] = queue.SimpleQueue()
    woken: list[bool] = []
    lines = b'{"do": "size", "step": 1}\nrubbish\n{"do": "photo", "on": false}\n'
    read(io.BytesIO(lines), inbox, lambda: woken.append(True))
    assert [inbox.get_nowait() for _ in range(3)] == [Size(step=1), Photo(False), Stop()]
    assert len(woken) == 3


# ---------- what to draw ----------


def stage(state: str = "rest", view: View = OPEN, size: str = "normal") -> Stage:
    one = Stage(size=size, fps_rest=15, fps_active=30)
    one.take(StateIs(state), 0.0)
    one.see(view)
    return one


@pytest.mark.parametrize(
    ("state", "view", "size", "expected"),
    [
        ("rest", OPEN, "normal", Draw(brain=True, bar=True, fps=15)),
        ("rest", OPEN, "hidden", Draw(brain=True, bar=False, fps=15)),
        ("rest", GAME, "normal", Draw(brain=False, bar=False, fps=15)),
        ("off", OPEN, "normal", Draw(brain=True, bar=False, fps=15)),
        ("boot", OPEN, "normal", Draw(brain=True, bar=True, fps=30)),
        ("listen", OPEN, "normal", Draw(brain=True, bar=True, fps=30)),
        ("speak", OPEN, "small", Draw(brain=True, bar=True, fps=30)),
        ("ask", COVERED, "normal", Draw(brain=False, bar=True, fps=30)),
        ("speak", OPEN, "hidden", Draw(brain=True, bar=False, fps=30)),
        ("speak", GAME, "normal", Draw(brain=False, bar=False, fps=30)),
        ("rest", COVERED, "normal", Draw(brain=False, bar=True, fps=15)),
        ("speak", OPEN, "big", Draw(brain=True, bar=True, fps=30)),
        ("rest", COVERED, "big", Draw(brain=False, bar=True, fps=15)),
        ("off", OPEN, "big", Draw(brain=True, bar=True, fps=15)),
        ("rest", GAME, "big", Draw(brain=False, bar=False, fps=15)),
    ],
)
def test_plan(state: str, view: View, size: str, expected: Draw) -> None:
    assert stage(state, view, size).plan(5.0) == expected


def test_bar_called_over_a_game_stays_until_that_window_leaves() -> None:
    one = stage("listen", GAME)
    assert not one.plan(5.0).bar
    one.take(Size("normal"), 1.0)  # "barra"
    assert one.plan(5.0).bar
    one.see(GAME)
    assert one.plan(5.0).bar
    one.see(OTHER_GAME)
    assert not one.plan(5.0).bar
    one.see(GAME)  # back to the first one: it has to be asked again
    assert not one.plan(5.0).bar


def test_bar_called_over_a_game_leaves_when_he_rests() -> None:
    """Small and dark it may stay on the desktop, not on a game."""
    one = stage("listen", GAME)
    one.take(Size("normal"), 1.0)
    one.take(StateIs("rest"), 2.0)
    assert not one.plan(5.0).bar
    one.take(StateIs("listen"), 6.0)
    assert one.plan(6.0).bar


@pytest.mark.parametrize("size", ["small", "normal"])
def test_at_rest_the_bar_is_small_and_then_as_it_was(size: str) -> None:
    one = stage("rest", size=size)
    assert one.shown(5.0) == "small"
    one.take(StateIs("listen"), 6.0)
    assert (one.shown(6.0), one.size) == (size, size)


def test_at_rest_the_keys_go_one_step_at_a_time() -> None:
    one = stage("rest")
    one.take(Size(step=1), 10.0)
    assert one.shown(10.0) == one.shown(9.9 + HELD_S) == "normal"
    assert one.shown(10.0 + HELD_S) == "small"  # nobody has gone on
    one.take(Size(step=1), 200.0)
    one.take(Size(step=1), 201.0)
    assert one.shown(9999.0) == one.size == "big"  # Claudio closes that one
    one.take(Size(step=-1), 300.0)
    assert one.shown(300.0) == "normal"
    one.take(Size(step=-1), 301.0)
    assert (one.shown(301.0), one.size) == ("small", "normal")  # small only because he rests
    one.take(Size(step=-1), 302.0)
    assert one.shown(302.0) == one.size == "hidden"


def test_the_normal_bar_held_at_rest_goes_back_after_he_has_worked() -> None:
    one = stage("rest")
    one.take(Size(step=1), 10.0)
    one.take(StateIs("think"), 11.0)
    one.take(StateIs("rest"), 12.0)
    assert one.shown(12.0) == "small"


def test_normal_from_the_menu_at_rest_is_seen_for_a_minute() -> None:
    one = stage("rest", size="hidden")
    one.take(Size("normal"), 10.0)
    assert one.shown(10.0) == one.shown(9.9 + HELD_S) == "normal"
    assert one.shown(10.0 + HELD_S) == "small"
    one.take(Size("normal"), 100.0)
    one.take(Size("small"), 101.0)
    assert one.shown(101.0) == "small"
    one.take(Size("normal", again=True), 102.0)  # nobody has asked for it
    assert one.shown(102.0) == "small"


@pytest.mark.parametrize("size", ["small", "normal"])
def test_the_keys_at_rest_are_a_look_and_not_a_choice(size: str) -> None:
    one = stage("think")
    one.take(Size(size), 1.0)
    one.take(StateIs("listen"), 1.1)  # in case there is something else
    one.take(StateIs("rest"), 2.0)
    seen = []
    for step in (1, -1, -1, 1, 1, 1, -1):
        one.take(Size(step=step), 3.0)
        seen.append(one.shown(3.0))
    assert seen == ["normal", "small", "hidden", "small", "normal", "big", "normal"]
    one.take(StateIs("listen"), 4.0)
    assert one.shown(4.0) == one.size == size


def test_the_keys_are_a_choice_while_he_listens() -> None:
    one = stage("listen", size="small")
    one.take(Size(step=1), 1.0)
    one.take(StateIs("rest"), 2.0)
    one.take(StateIs("listen"), 3.0)
    assert one.shown(3.0) == "normal"


@pytest.mark.parametrize(("before", "after"), [("normal", "small"), ("hidden", "hidden")])
def test_the_conversation_closed_leaves_the_size_he_chose(before: str, after: str) -> None:
    """`ExtendedBar` only knows whether there was a bar at all."""
    one = stage("rest", size="small")
    one.take(Size("big"), 1.0)
    one.take(Size(before, again=True), 2.0)
    assert one.size == after


def test_a_graphics_that_starts_again_takes_the_size_there_was() -> None:
    one = stage("rest", size="small")  # of claudio.toml
    one.take(Size("normal", again=True), 1.0)
    one.take(StateIs("listen"), 2.0)
    assert one.shown(2.0) == "normal"


def test_bar_called_over_a_game_leaves_when_told() -> None:
    one = stage("listen", GAME)
    one.take(Size("normal"), 1.0)
    one.take(Size("hidden"), 2.0)
    assert not one.plan(5.0).bar


def test_restart_during_a_game_does_not_call_the_bar() -> None:
    one = stage("speak", GAME)
    one.take(Size("normal", again=True), 1.0)
    assert not one.plan(5.0).bar


def test_size_moves_one_step_at_a_time() -> None:
    one, seen = stage("listen"), []
    for step in (-1, -1, -1, 1, 1, 1):
        one.take(Size(step=step), 0.0)
        seen.append(one.size)
    assert seen == ["small", "hidden", "hidden", "small", "normal", "big"]


def test_plus_goes_one_step_past_normal() -> None:
    one = stage("listen", size="normal")
    for expected in ("big", "big"):  # and there it ends
        one.take(Size(step=1), 0.0)
        assert one.size == expected
    one.take(Size(step=-1), 0.0)
    assert one.size == "normal"


def test_words_in_the_bar() -> None:
    one = stage("listen")
    assert one.text == "Ti ascolto"
    one.take(StateIs("think"), 1.0)
    assert one.text == "Ci penso…"
    one.take(StateIs("speak"), 2.0)
    one.take(Say("Domani sole.", 0.1), 2.0)
    assert one.text == "Ci penso…" and one.word is None  # until the first word is heard
    one.take(first := Word("Domani sole.", 0), 2.1)
    assert one.word == first
    one.take(StateIs("speak"), 2.2)  # said again: the word stays
    one.take(StateIs("think", "Che ore\n  sono?"), 4.0)
    assert one.text == "Che ore sono?" and one.word is None


def test_at_rest_the_last_sentence_stays_with_no_word_lit() -> None:
    one = stage("rest")
    assert one.text == "Di' «Claudio»"  # nobody has said anything yet
    one.take(StateIs("speak"), 1.0)
    one.take(Word("Domani sole.", 0), 1.1)
    one.take(Word("Vuoi  altro?", 0), 2.0)
    one.take(StateIs("listen"), 3.0)
    assert one.text == "Ti ascolto"
    one.take(StateIs("rest"), 4.0)
    assert one.text == "Vuoi altro?" and one.word is None
    one.take(StateIs("think", "Che ore sono?"), 5.0)  # his, and then he gets no answer
    one.take(StateIs("rest"), 6.0)
    assert one.text == "Che ore sono?"


@pytest.mark.parametrize(
    ("state", "text"),
    [("rest", "Domani."), ("off", "Domani."), ("listen", "Ti ascolto"), ("ask", "Confermi?")],
)
def test_the_last_words_come_after_the_reply_has_ended(state: str, text: str) -> None:
    """The loudspeaker is late: by then he may already be listening, and the bar says so."""
    one = stage("speak")
    one.take(Word("Sole.", 0), 1.0)
    one.take(StateIs(state), 1.1)
    one.take(Word("Domani.", 0), 1.2)
    assert (one.text, one.word) == (text, None)


def test_his_phrase_stays_in_sight_while_claudio_thinks() -> None:
    one = stage("listen")
    one.take(StateIs("think"), 1.0)
    assert one.text == "Ci penso…"
    one.take(StateIs("think", "Che ore sono?"), 1.2)
    one.take(StateIs("think"), 1.3)  # from "transcribing" to "responding": he still thinks
    assert one.text == "Che ore sono?"
    one.take(StateIs("listen"), 3.0)
    assert one.text == "Ti ascolto"


def test_what_is_still_to_be_said_is_written_and_does_not_stay() -> None:
    """After 4 s of silence "confermo" alone runs nothing: the bar says what does."""
    one = stage("listen")
    one.take(StateIs("ask"), 1.0)
    assert one.text == "Confermi?"
    one.take(StateIs("ask", words="Di' «Claudio, confermo»"), 5.0)  # the state is the same
    assert one.text == "Di' «Claudio, confermo»"
    one.take(StateIs("listen"), 60.0)
    assert one.text == "Ti ascolto"
    one.take(StateIs("rest"), 61.0)
    assert one.text == "Di' «Claudio»"  # it is no sentence of his: at rest it is not the last one


def test_the_line_goes_on_through_a_noise() -> None:
    """Every change of state is told, the time left only when it starts again."""
    one = stage("listen")
    one.take(StateIs("listen", left_s=60), 10.0)
    one.take(StateIs("think"), 30.0)
    assert one.left(30.0) == 0  # it says how long he listens
    one.take(StateIs("ask"), 30.5)
    assert one.left(40.0) == pytest.approx(0.5)  # a yes has that time too: the line is amber
    one.take(StateIs("listen"), 31.0)
    assert one.left(40.0) == pytest.approx(0.5)
    one.take(StateIs("listen", left_s=0), 41.0)
    assert one.left(41.0) == 0


def test_line_of_the_time_left_runs_out() -> None:
    one = stage("listen")
    assert one.left(0.5) == 0
    one.take(StateIs("listen", left_s=60), 10.0)
    assert one.left(10.0) == 1
    assert one.left(40.0) == pytest.approx(0.5)
    assert one.left(100.0) == 0


# ---------- the loop ----------


class FakeDesktop:
    def __init__(self) -> None:
        self.view, self.screen, self.ready = OPEN, (3840, 2161), True
        self.own: Any = None
        self.over = False  # a window of others over the wide bar or its panel
        self.between: list[str] = []  # those between the two: the panel has not come up with her
        self.hidden = False  # by a window that is not one of those always on top
        self.asked_over: list[Any] = []
        self.pressed = 0  # the window in front, clicked since the last time it was asked
        self.under: list[Any] = []
        self.turn_lost = False  # the window in front has gone, and the next one is over us too

    def turn(self, _now: float) -> int | None:
        self.pressed, clicked = 0, self.pressed
        self.turn_lost, lost = False, self.turn_lost
        return 0 if lost else clicked or None

    def go_under(self, front: int, own: Any) -> None:
        self.under.append((front, own))

    def size(self) -> tuple[int, int]:
        return self.screen

    def look(self, own: Any) -> View:
        self.own = own
        return self.view

    def covered(self, hwnd: int, place: Any, by_any: bool) -> bool:
        self.asked_over.append((hwnd, place))
        self.by_any = by_any
        return self.over

    def attach(self, _hwnd: int) -> bool:
        return self.ready


class FakeBrain:
    def __init__(self, size: tuple[int, int]) -> None:
        self.size, self.hwnd = size, 5
        self.pictures, self.living, self.closed = 0, True, False
        self.lights: list[float] = []
        self.style: Any = None

    def dress(self, palette: Any, shape: str) -> None:
        self.style = (palette, shape)

    def alive(self) -> bool:
        return self.living

    def draw(self, look: Any) -> None:
        assert self.living
        self.pictures += 1
        self.lights.append(look.light)

    def close(self) -> None:
        self.closed = True


class FakeBar:
    hwnds = (8, 9)

    def __init__(self, screen: tuple[int, int], order: list[Any]) -> None:
        self.screen, self.visible, self.closed = screen, False, False
        self.still, self.accent, self.wide, self.high = True, 0, 0, 0.0
        self.order = order
        self.drawn: list[dict[str, Any]] = []
        self.done: list[Any] = []

    def draw(self, _look: Any, _now: float, **what: Any) -> None:
        self.visible = what["on"]
        self.drawn.append(what)

    def under(self) -> tuple[int, int, int, int] | None:
        there = self.visible and self.still and self.drawn[-1]["size"] == "big"
        return (0, 100, *self.screen) if there else None

    def hide(self) -> None:
        self.visible = False
        self.done.append("hide")

    def to_top(self, stay: bool) -> None:
        self.done.append("top" if stay else "front")

    def leave_photo(self, out: bool) -> None:
        self.done.append(("photo", out))
        self.order.append(("photo", out))

    def close(self) -> None:
        self.closed = True


class Stand:
    """A `Show` with pretend parts; `play` turns the clock by hand."""

    def __init__(self, state: str = "speak", brain: Any = FakeBrain) -> None:
        self.desktop, self.inbox = FakeDesktop(), queue.SimpleQueue[Message]()
        self.brains: list[FakeBrain] = []
        self.styles: list[Style] = []  # the one each brain and bar was made with
        self.bars: list[FakeBar] = []
        self.overs: list[FakeBar] = []  # the usual ones, over a window that covers the wide one
        self.told: list[dict[str, Any]] = []
        self.order: list[Any] = []
        self.now = 100.0
        self.waits: list[float] = []
        self.show = Show(
            Stage("normal", 15, 30),
            self.desktop,
            Style("ghiaccio", "nucleo"),
            new_brain=lambda size, style: self._kept(self.brains, brain(size), style),
            new_bar=self._new_bar,
            inbox=self.inbox,
            tell=self._tell,
            clock=lambda: self.now,
            sleep=self._pass,
            idle=self._pass,
        )
        self.inbox.put(StateIs(state))

    def _new_bar(self, screen: tuple[int, int], style: Style, on_key: Any) -> FakeBar:
        bar = FakeBar(screen, self.order)
        if len(self.bars) > len(self.overs):  # they are born together, the wide one first
            bar.hwnds, self.press_over = (508, 509), on_key
            return self._kept(self.overs, bar, style)
        bar.hwnds = (8 + 10 * len(self.bars), 9 + 10 * len(self.bars))
        self.press = on_key
        return self._kept(self.bars, bar, style)

    def _kept(self, where: list[Any], one: Any, style: Style) -> Any:
        where.append(one)
        self.styles.append(style)
        return one

    def _tell(self, answer: dict[str, Any]) -> None:
        self.told.append(answer)
        self.order.append("told")

    def _pass(self, seconds: float) -> None:
        self.waits.append(seconds)
        self.now += max(seconds, 0.001)

    def play(self, seconds: float) -> None:
        end = self.now + seconds
        while self.now < end:
            assert self.show.turn()

    @property
    def brain(self) -> FakeBrain:
        return self.brains[-1]

    @property
    def bar(self) -> FakeBar:
        return self.bars[-1]


def test_30_pictures_a_second_when_active_15_at_rest() -> None:
    stand = Stand("speak")
    stand.play(1)
    before = stand.brain.pictures
    stand.play(2)
    assert stand.brain.pictures - before == pytest.approx(60, abs=2)
    stand.inbox.put(StateIs("rest"))
    stand.play(1)
    before = stand.brain.pictures
    stand.play(2)
    assert stand.brain.pictures - before == pytest.approx(30, abs=2)


def test_at_the_start_the_light_comes_up_from_nothing() -> None:
    """The first picture is drawn before any message is read: it must not be a lit brain."""
    stand = Stand("boot")
    stand.play(4.3)
    lights = stand.brain.lights
    assert lights[0] == 0
    assert lights[len(lights) // 2] == pytest.approx(0.5, abs=0.1)
    assert lights[-1] == 1


def test_started_again_while_off_it_stays_grey() -> None:
    stand = Stand("off")
    stand.play(1)
    assert set(stand.brain.lights) == {0}


def test_covered_at_rest_the_brain_is_not_drawn_and_the_bar_four_times_a_second() -> None:
    stand = Stand("rest")
    stand.desktop.view = COVERED
    stand.play(2)  # the ring and the wave come to a stop
    drawn, stand.waits = stand.brain.pictures, []
    stand.play(5)
    assert stand.brain.pictures == drawn
    assert len(stand.waits) <= 21  # and the processor sleeps: four looks a second
    assert stand.bar.drawn[-1]["size"] == "small" and stand.bar.drawn[-1]["rest"]
    stand.inbox.put(StateIs("listen"))
    stand.play(0.3)
    assert stand.bar.drawn[-1]["size"] == "normal" and not stand.bar.drawn[-1]["rest"]


def test_it_goes_on_moving_until_the_ring_has_stopped() -> None:
    stand = Stand("speak")
    stand.desktop.view = COVERED
    stand.play(1)
    stand.inbox.put(StateIs("rest"))
    before = len(stand.bar.drawn)
    stand.play(1)
    assert len(stand.bar.drawn) - before == pytest.approx(15, abs=2)


def test_no_burst_after_the_pc_wakes_up() -> None:
    stand = Stand("speak")
    stand.play(1)
    before = stand.brain.pictures
    stand.now += 3600
    stand.play(0.5)
    assert stand.brain.pictures - before <= 17


def test_game_hides_the_bar_at_once_and_window_fades_it() -> None:
    stand = Stand("speak")
    stand.play(1)
    stand.desktop.view = GAME
    stand.play(0.3)
    assert stand.bar.done[-1] == "hide"
    assert not stand.bar.visible


def test_bar_on_top_again_every_second() -> None:
    stand = Stand("speak")
    stand.play(5.05)
    assert 4 <= stand.bar.done.count("top") <= 6
    stand.inbox.put(Size("hidden"))
    stand.play(1)
    before = stand.bar.done.count("top")
    stand.play(3)
    assert stand.bar.done.count("top") == before


def test_the_wide_bar_comes_in_front_when_called_and_then_lets_others_over_it() -> None:
    """22/12: the window clicked last is the one the user is looking at."""
    stand = Stand("rest")
    stand.inbox.put(Size("big"))
    stand.play(3)
    assert stand.bar.done[-1] == "front"
    assert stand.bar.done.count("front") == 1  # once, not every second
    for state in ("listen", "think", "speak", "rest"):  # his name brings it back, once
        stand.inbox.put(StateIs(state))
        stand.play(1.5)
    assert stand.bar.done.count("front") == 2
    stand.inbox.put(Size("big"))  # the icon, or "apri la chat"
    stand.play(1.5)
    assert stand.bar.done.count("front") == 3
    assert panels(stand) == [[0, 100, 3840, 2161]] * 3  # and every time the panel with it
    stand.press(0)  # a click on the wide bar itself
    assert stand.bar.done.count("front") == 4
    stand.inbox.put(Size("normal"))
    assert stand.show.turn()
    assert stand.bar.done[-1] == "top"  # small and normal are always in sight, from now


@pytest.mark.parametrize("before", ["think", "speak", "ask"])
def test_listening_that_goes_on_does_not_bring_the_wide_bar_in_front(before: str) -> None:
    """23/12 20:32:42: «Perfetto», not for him, and the conversation covered the editor again.
    After a reply or a dropped phrase he rests for an instant, and listens again."""
    stand = Stand("rest")
    stand.inbox.put(Size("big"))
    stand.play(1)
    for state in ("listen", before):
        stand.inbox.put(StateIs(state))
        stand.play(1)
    fronts = stand.bar.done.count("front")
    stand.inbox.put(StateIs("rest"))
    stand.play(0.1)
    stand.inbox.put(StateIs("listen"))
    stand.play(1)
    assert stand.bar.done.count("front") == fronts
    stand.inbox.put(StateIs("rest"))
    stand.play(1)
    stand.inbox.put(StateIs("listen"))  # called, from a rest that is one
    stand.play(1)
    assert stand.bar.done.count("front") == fronts + 1


def test_turned_on_by_voice_the_wide_bar_comes_in_front() -> None:
    """«Accenditi»: off for long, at rest for an instant."""
    stand = Stand("off")
    stand.inbox.put(Size("big"))
    stand.play(2)
    before = stand.bar.done.count("front")
    stand.inbox.put(StateIs("rest"))
    stand.inbox.put(StateIs("listen"))
    stand.play(1)
    assert stand.bar.done.count("front") == before + 1


def test_a_click_in_the_window_already_in_front_covers_the_wide_bar() -> None:
    """Windows brings up a window when it changes to it: the one he was writing in, with the
    conversation over it, stayed behind (seen on the screen, 22/12)."""
    stand = Stand("rest")
    stand.desktop.view = COVERED
    stand.desktop.pressed = 77  # long before, and only now asked about
    stand.inbox.put(Size("big"))
    stand.play(1)
    assert stand.desktop.under == []
    stand.desktop.pressed = 77
    stand.play(0.11)  # he must not wait for it
    assert stand.desktop.under == [(77, (8, 9))]
    stand.desktop.over = True
    stand.play(0.5)
    stand.desktop.pressed = 77  # behind already
    stand.play(0.5)
    assert len(stand.desktop.under) == 1


@pytest.mark.parametrize("covered", [True, False])
def test_the_wide_bar_keeps_its_turn_when_the_window_in_front_goes(covered: bool) -> None:
    """22/12: «dovrebbe mantenere l'ordine». Minimized or closed, the one over it leaves
    the place to the bar, not to the window that was behind it."""
    stand = Stand("rest")
    stand.desktop.view = COVERED
    stand.inbox.put(Size("big"))
    stand.desktop.over = covered  # behind a window as large as the screen, or next to it
    stand.play(1)
    before = stand.bar.done.count("front")
    stand.desktop.turn_lost, start = True, stand.now
    times: list[float] = []
    while stand.now < start + 1:
        assert stand.show.turn()
        if stand.bar.done.count("front") > before + len(times):
            times.append(stand.now - start)
    first, second = times  # at once; then for a window that takes its time to come up
    assert first <= 0.15 and 0.06 <= second - first <= 0.25
    assert panels(stand)[-1] == [0, 100, 3840, 2161]  # and the panel behind it


def test_a_click_right_after_its_turn_counts_more() -> None:
    stand = Stand("rest")
    stand.desktop.view = COVERED
    stand.inbox.put(Size("big"))
    stand.play(1)
    before = stand.bar.done.count("front")
    stand.desktop.turn_lost = True
    while stand.bar.done.count("front") == before:
        assert stand.show.turn()
    stand.desktop.pressed = 77
    stand.play(1)
    assert stand.desktop.under == [(77, (8, 9))]
    assert stand.bar.done.count("front") == before + 1


def test_after_a_game_the_wide_bar_has_its_turn_again() -> None:
    """While it was away the windows have kept their order."""
    stand = Stand("rest")
    stand.inbox.put(Size("big"))
    stand.play(1)
    stand.desktop.view = GAME
    stand.play(1)
    before = stand.bar.done.count("front")
    stand.desktop.view, stand.desktop.turn_lost = COVERED, True
    stand.play(1)
    assert stand.bar.done.count("front") > before


def test_the_small_bar_has_no_turn_to_keep() -> None:
    stand = Stand("rest")
    stand.play(1)
    stand.desktop.turn_lost = True
    stand.play(1)
    assert stand.desktop.turn_lost  # nobody has asked


def test_the_exact_command_stays_on_top_until_it_is_answered() -> None:
    """A program that Claude has just opened comes in front by itself, a second later: over the
    command that «confermo» would run (review, 22/12)."""
    stand = Stand("think")
    stand.desktop.view = COVERED
    stand.inbox.put(Hold(True))
    stand.inbox.put(Size("big", again=True))
    stand.play(3)
    assert stand.bar.done[-1] == "top"
    assert "front" not in stand.bar.done
    assert stand.bar.done.count("top") == 3  # at once, then every second, like the small one
    stand.desktop.pressed = 77  # nor does a click send it behind
    stand.play(0.5)
    assert stand.desktop.under == []
    before = len(panels(stand))
    stand.inbox.put(Hold(False))
    stand.play(1.5)
    assert stand.bar.done[-1] == "front"  # a window like the others again
    assert stand.desktop.under == []  # and what he clicked meanwhile does not count
    assert len(panels(stand)) == before + 1  # and the panel takes it from the bar


def test_even_a_window_always_on_top_does_not_hide_the_exact_command() -> None:
    """The first screen of a program, or an installation: often on top of everything."""
    stand = Stand("think")
    stand.inbox.put(Hold(True))
    stand.inbox.put(Size("big", again=True))
    stand.play(1)
    assert stand.desktop.by_any
    before = len(panels(stand))
    stand.play(0.5)
    assert len(panels(stand)) == before
    stand.desktop.over = True
    stand.play(0.5)
    assert before < len(panels(stand)) <= before + 3  # bar and panel, over it again
    stand.desktop.over = False
    stand.inbox.put(Hold(False))
    stand.play(0.5)
    assert not stand.desktop.by_any


def test_called_as_a_film_begins_the_panel_leaves_all_the_same() -> None:
    stand = Stand("rest")
    stand.inbox.put(Size("big"))
    stand.play(1)
    stand.desktop.view = GAME
    stand.show._looked = float("-inf")  # the two in the same round
    stand.inbox.put(StateIs("listen"))
    stand.play(0.3)
    assert panels(stand)[-1] is None


def test_said_by_himself_at_rest_nothing_comes_in_front() -> None:
    """The spending at 80%, another microphone: nobody has called him."""
    stand = Stand("rest")
    stand.inbox.put(Size("big"))
    stand.play(1)
    before = stand.bar.done.count("front")
    stand.inbox.put(StateIs("speak"))
    stand.play(1)
    stand.inbox.put(StateIs("rest"))
    stand.play(1)
    assert stand.bar.done.count("front") == before


def test_a_click_never_sends_the_small_bar_behind() -> None:
    stand = Stand("speak")
    for _ in range(3):
        stand.desktop.pressed = 77
        stand.play(0.5)
    assert stand.desktop.under == []


def covered(state: str = "rest") -> Stand:
    """The conversation is open, and he has gone to another window."""
    stand = Stand(state)
    stand.desktop.view = COVERED
    stand.inbox.put(Size("big"))
    stand.play(1)
    stand.desktop.over = True
    stand.play(0.4)
    return stand


def test_covered_the_usual_bar_is_over_everything() -> None:
    """22/12: at every moment the user must see what Claudio is doing, and the time left."""
    stand = covered()
    (over,) = stand.overs
    assert over.visible and over.done[0] == "top"
    assert (over.drawn[-1]["size"], over.drawn[-1]["rest"]) == ("small", True)
    assert stand.bar.drawn[-1]["bare"] and stand.bar.drawn[-1]["size"] == "big"
    stand.inbox.put(StateIs("speak"))  # an announcement: nobody has called him
    stand.inbox.put(Word("Sono le nove.", 0))
    stand.play(1)
    assert over.drawn[-1]["size"] == "normal"
    assert over.drawn[-1]["word"] == Word("Sono le nove.", 0)
    assert over.done.count("top") >= 2  # every second, like the small one
    stand.desktop.over = False  # the other window has been moved
    stand.play(0.4)
    assert not over.visible
    assert not stand.bar.drawn[-1]["bare"]


def test_a_panel_left_behind_is_called_again(caplog: pytest.LogCaptureFixture) -> None:
    """23/12: the user asked for the conversation and it never came in front, nor from the icon.
    Windows says «done» and has not done it."""
    stand = Stand("listen")
    stand.inbox.put(Size("big"))
    stand.play(0.1)
    stand.desktop.over, stand.desktop.between = True, ["Chrome_WidgetWin_1"]
    before = len(panels(stand))
    stand.play(0.6)
    assert before < len(panels(stand)) <= before + 3
    assert panels(stand)[-1] == panels(stand)[-2]  # the same place, told again
    assert {"covered": True} not in stand.told and stand.overs[0].drawn == []  # it is coming
    assert "Chrome_WidgetWin_1" in caplog.text
    stand.desktop.over, stand.desktop.between = False, []
    stand.play(1)
    told = len(panels(stand))
    stand.play(2)
    assert len(panels(stand)) == told


def test_a_panel_still_coming_up_is_not_called(caplog: pytest.LogCaptureFixture) -> None:
    """It is another process: a look right after it was told finds it where it was."""
    stand = Stand("listen")
    stand.inbox.put(Size("big"))
    while not panels(stand):
        assert stand.show.turn()
    stand.desktop.over, stand.desktop.between = True, ["Chrome_WidgetWin_1"]
    stand.show._looked = float("-inf")
    stand.play(0.03)
    assert "rimasta dietro" not in caplog.text and {"covered": True} not in stand.told


def test_a_panel_that_never_comes_up_is_not_called_for_ever() -> None:
    stand = Stand("listen")
    stand.desktop.over, stand.desktop.between = True, ["Chrome_WidgetWin_1"]
    stand.inbox.put(Size("big"))
    stand.play(4)
    told = len(panels(stand))
    assert told <= 6
    assert {"covered": True} in stand.told and stand.overs[0].visible  # what he does is in sight
    stand.play(4)
    assert len(panels(stand)) == told
    stand.inbox.put(Size("big"))  # asked for once more
    stand.play(1)
    assert len(panels(stand)) > told + 1


def ups(stand: Stand) -> int:
    return sum("up" in answer for answer in stand.told)


def test_a_command_is_said_to_be_in_sight_only_when_it_is() -> None:
    stand = Stand("think")
    stand.desktop.over, stand.desktop.between = True, ["Chrome_WidgetWin_1"]
    stand.desktop.hidden = True
    stand.inbox.put(Hold(True, 7))
    stand.inbox.put(Size("big", again=True))
    stand.play(4)
    assert panels(stand) and ups(stand) == 0
    stand.desktop.over, stand.desktop.between = False, []
    stand.desktop.hidden = False
    stand.play(1)
    assert ups(stand) == 1 and stand.told[-1] != {"panel": None}
    stand.play(2)
    assert ups(stand) == 1  # said once
    stand.inbox.put(Hold(True, 8))  # another command
    stand.play(1)
    assert ups(stand) == 2 and {"up": 7} in stand.told and stand.told[-1] == {"up": 8}


def test_a_command_not_written_yet_is_not_in_sight() -> None:
    """The page says when it is: until then the panel shows the one before, or nothing."""
    stand = Stand("think")
    stand.inbox.put(Hold(True, 6))
    stand.inbox.put(Hold(True))
    stand.inbox.put(Size("big", again=True))
    stand.play(2)
    assert panels(stand) and ups(stand) == 0
    places = len(panels(stand))
    stand.inbox.put(Hold(True, 7))
    stand.play(1)
    assert {"up": 7} in stand.told
    assert len(panels(stand)) == places  # only looked at: nothing moves


def test_a_small_window_always_on_top_does_not_hide_the_command() -> None:
    stand = Stand("think")
    stand.desktop.over = True
    stand.inbox.put(Hold(True, 7))
    stand.inbox.put(Size("big", again=True))
    stand.play(1)
    assert ups(stand)


def test_over_a_game_no_command_is_in_sight() -> None:
    stand = Stand("think")
    stand.desktop.view = View(False, 5)
    stand.inbox.put(Hold(True, 7))
    stand.inbox.put(Size("big", again=True))
    stand.play(1)
    assert ups(stand) == 0


def test_a_game_that_comes_at_that_moment_hides_the_command() -> None:
    """The same look finds the game and the panel in its place: the bar is about to go."""
    stand = Stand("think")
    stand.inbox.put(Hold(True, 7))
    stand.inbox.put(Size("big", again=True))
    while not panels(stand):
        assert stand.show.turn()
    stand.desktop.view = View(False, 5)
    stand.play(1)
    assert ups(stand) == 0


def test_the_exact_command_left_behind_is_called_until_it_is_in_sight(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Four lines in the log, but the bar goes on trying: it must be read before «confermo»."""
    stand = Stand("think")
    stand.desktop.over, stand.desktop.between = True, ["Chrome_WidgetWin_1"]
    stand.inbox.put(Hold(True))
    stand.inbox.put(Size("big", again=True))
    stand.play(4)
    told = len(panels(stand))
    stand.play(4)
    assert len(panels(stand)) > told
    assert caplog.text.count("rimasta dietro") == 4


def test_the_time_left_and_the_question_are_in_the_bar_in_sight() -> None:
    stand = covered("listen")
    stand.inbox.put(StateIs("ask", left_s=60))
    stand.play(0.1)
    drawn = stand.overs[0].drawn[-1]
    assert drawn["ask"] and drawn["left"] > 0.9 and drawn["text"] == "Confermi?"


def test_just_opened_it_is_not_covered_by_what_the_panel_has_still_to_pass() -> None:
    """The panel is another process: for some hundredths of a second it is still behind."""
    stand = Stand("rest")
    stand.desktop.view, stand.desktop.over = COVERED, True
    stand.inbox.put(Size("big"))
    stand.play(0.3)
    stand.desktop.over = False
    stand.play(1)
    assert stand.overs[0].drawn == []


def test_plus_on_the_bar_over_the_others_brings_the_conversation_back() -> None:
    stand = covered()
    before = stand.bar.done.count("front")
    stand.press_over(1)
    assert stand.bar.done.count("front") == before + 1
    stand.desktop.over = False
    stand.play(0.3)
    assert not stand.overs[0].visible and not stand.bar.drawn[-1]["bare"]
    assert stand.show.stage.size == "big"


@pytest.mark.parametrize("by_voice", [False, True])
@pytest.mark.parametrize(("state", "after"), [("listen", "small"), ("rest", "hidden")])
def test_minus_there_makes_smaller_what_he_sees_and_closes_the_conversation(
    state: str, after: str, by_voice: bool
) -> None:
    stand = covered(state)
    if by_voice:
        stand.inbox.put(Size(step=-1))
    else:
        stand.press_over(-1)
    stand.play(0.3)
    assert stand.show.stage.size == after
    assert stand.told[-1] != {"covered": True} and panels(stand)[-1] is None
    assert not stand.overs[0].visible


def test_minus_on_the_conversation_in_sight_is_one_size_less() -> None:
    stand = Stand("listen")
    stand.inbox.put(Size("big"))
    stand.play(1)
    stand.press(-1)
    assert stand.show.stage.size == "normal"


def test_closed_while_covered_the_wide_bar_does_not_shrink_over_the_others() -> None:
    stand = covered()
    done = len(stand.bar.done)
    stand.inbox.put(Size("normal", again=True))  # the minute is over
    assert stand.show.turn()
    assert "hide" in stand.bar.done[done:]  # it is back at once, as small as the usual one
    stand.play(0.5)
    assert not stand.overs[0].visible and stand.bar.drawn[-1]["size"] == "small"


def test_called_over_a_game_that_one_goes_too_when_he_rests() -> None:
    """He calls the conversation over the game, then clicks the game: at rest nothing of
    Claudio's stays on it, as with the usual bar."""
    stand = Stand("listen")
    stand.desktop.view = GAME
    stand.play(0.3)
    stand.inbox.put(Size("big"))
    stand.play(1)
    stand.desktop.over = True
    stand.play(0.4)
    assert stand.overs[0].visible
    stand.inbox.put(StateIs("rest"))
    stand.play(0.4)
    assert not stand.overs[0].visible
    stand.inbox.put(StateIs("listen"))  # called again: it is told where he is
    stand.play(0.4)
    assert stand.bar.visible


def test_over_a_game_not_even_that_one() -> None:
    stand = covered("speak")
    stand.desktop.view = GAME
    stand.play(0.3)
    assert stand.overs[0].done[-1] == "hide" and not stand.overs[0].visible


def test_off_and_covered_there_is_no_bar() -> None:
    stand = covered("speak")
    stand.inbox.put(StateIs("off"))
    stand.play(0.3)
    assert not stand.overs[0].visible


def test_with_the_exact_command_on_top_there_is_one_bar() -> None:
    stand = Stand("think")
    stand.inbox.put(Hold(True))
    stand.inbox.put(Size("big", again=True))
    stand.play(1)
    stand.desktop.over = True
    stand.play(1)
    assert stand.overs[0].drawn == []


@pytest.mark.parametrize("seen", [False, True])
def test_both_bars_leave_the_photo(seen: bool) -> None:
    """Also the one not in sight: a window may cover the conversation meanwhile."""
    stand = covered() if seen else Stand("rest")
    stand.inbox.put(Photo(True))
    stand.play(0.1)
    assert ("photo", True) in stand.bar.done and ("photo", True) in stand.overs[0].done


def test_both_bars_take_the_colour_and_go_with_the_screen() -> None:
    stand = covered()
    stand.inbox.put(Style("rubino", "nucleo"))
    stand.play(0.1)
    assert stand.overs[0].accent == stand.bar.accent == PALETTES["rubino"].accent
    stand.desktop.screen = (2560, 1441)
    stand.play(1.5)
    assert stand.overs[0].closed and len(stand.overs) == 2
    stand.inbox.put(Stop())
    assert not stand.show.turn()
    assert stand.styles[-1] == Style("rubino", "nucleo")


def test_claudio_knows_when_a_window_is_over_the_wide_bar() -> None:
    stand = Stand("rest")
    stand.desktop.over = True
    stand.play(1)
    assert stand.desktop.asked_over == []  # the small one is always on top
    stand.desktop.over = False
    stand.inbox.put(Size("big"))
    stand.play(1)
    assert set(stand.desktop.asked_over) == {(8, (0, 100, 3840, 2261))}
    stand.desktop.over = True
    stand.play(1)
    stand.desktop.over = False
    stand.play(1)
    assert [told for told in stand.told if "covered" in told] == [
        {"covered": True},
        {"covered": False},
    ]


def test_closed_while_covered_it_is_not_covered_any_more() -> None:
    stand = Stand("rest")
    stand.inbox.put(Size("big"))
    stand.desktop.over = True
    stand.play(1)
    stand.inbox.put(Size("small"))
    stand.play(1)
    assert stand.told[-1] == {"covered": False}


def test_own_windows_are_not_what_covers_the_desktop() -> None:
    stand = Stand()
    stand.play(0.5)
    assert set(stand.desktop.own) == {5, 8, 9, 508, 509}


def test_explorer_restarted_a_new_brain_is_attached() -> None:
    stand = Stand("speak")
    stand.play(1)
    stand.desktop.ready = False
    stand.brain.living = False  # Explorer destroys its children
    stand.play(3)
    assert len(stand.brains) == 2  # one is enough: it waits for Explorer
    assert stand.brains[0].closed
    assert stand.brain.pictures <= 1
    stand.desktop.ready = True
    stand.play(1.5)
    assert stand.brain.pictures > 5


def test_resolution_changed_everything_is_made_again() -> None:
    stand = Stand("speak")
    stand.play(1)
    stand.desktop.screen = (2560, 1441)
    stand.play(1.5)
    assert stand.brain.size == stand.bar.screen == (2560, 1441)
    assert stand.brains[0].closed
    assert stand.bars[0].closed


def test_without_a_brain_the_bar_goes_on() -> None:
    def broken(_size: tuple[int, int]) -> Any:
        from claudio.presence.brain import GraphicsError

        raise GraphicsError("no card")

    stand = Stand("speak", brain=broken)
    stand.play(3)
    assert len(stand.bar.drawn) > 60


def test_a_passing_graphics_error_does_not_take_the_brain_away_for_good(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The screen asleep, a remote desktop, a game that fills the card: it passes."""
    from claudio.presence.brain import GraphicsError

    tries: list[int] = []

    def shaky(size: tuple[int, int]) -> FakeBrain:
        tries.append(1)
        if len(tries) <= 3:
            raise GraphicsError("not now")
        return FakeBrain(size)

    stand = Stand("speak", brain=shaky)
    stand.play(30)
    assert len(tries) == 1  # not at every second: making one is work
    stand.desktop.screen = (2560, 1441)  # a new resolution: worth a try at once
    stand.play(1.5)
    assert len(tries) == 2
    stand.play(130)
    assert stand.brain.pictures > 10
    assert len([r for r in caplog.records if r.levelname == "WARNING"]) == 1


def test_photo_is_answered_when_the_bar_is_out() -> None:
    stand = Stand("speak")
    stand.play(0.2)
    stand.inbox.put(Photo(True))
    stand.play(0.05)
    assert stand.told == [{"done": "photo"}]
    assert stand.order == [
        ("photo", True),
        ("photo", True),
        "told",
    ]  # told before, the picture would hold it
    stand.inbox.put(Photo(False))  # nobody waits for this one: an answer could fool the next
    stand.play(0.05)
    assert stand.bar.done[-1] == ("photo", False)
    assert len(stand.told) == 1


def test_new_size_is_told_to_claudio() -> None:
    """Asked by voice in steps, or clicked: only here the result is known."""
    stand = Stand("speak")
    stand.play(0.2)
    stand.inbox.put(Size(step=-1))
    stand.play(0.05)
    assert stand.told == [{"size": "small"}]
    assert stand.bar.drawn[-1]["size"] == "small"
    stand.inbox.put(Size("small"))
    stand.play(0.05)
    assert len(stand.told) == 1  # nothing changed


def test_bar_told_to_leave_fades_at_the_size_it_had() -> None:
    stand = Stand("speak")
    stand.play(0.2)
    stand.inbox.put(Size("hidden"))
    stand.play(0.05)
    assert (stand.bar.drawn[-1]["on"], stand.bar.drawn[-1]["size"]) == (False, "normal")


def test_bar_switched_off_at_rest_fades_as_small_as_it_was() -> None:
    stand = Stand("rest")
    stand.play(0.2)
    stand.inbox.put(StateIs("off"))
    stand.play(0.05)
    assert (stand.bar.drawn[-1]["on"], stand.bar.drawn[-1]["size"]) == (False, "small")


def test_style_changes_the_brain_and_the_bar_without_closing_them_both_dark() -> None:
    stand = Stand("speak")
    stand.play(1)
    stand.inbox.put(Style("oro", "esagoni", 50, 40.5))
    assert stand.show.turn()
    assert (stand.bar.accent, stand.bar.wide) == (PALETTES["oro"].accent, 50)
    assert stand.bar.high == 40.5
    stand.play(0.1)
    assert (len(stand.brains), len(stand.bars)) == (1, 1)  # the same windows, never closed
    assert stand.brain.style == (PALETTES["oro"], "esagoni")
    assert stand.bar.accent == PALETTES["oro"].accent
    stand.desktop.screen = (2560, 1441)  # and what is made again is made like that
    stand.play(1.5)
    assert set(stand.styles[3:]) == {Style("oro", "esagoni", 50, 40.5)}


def test_style_without_a_brain_waits_for_the_next_one() -> None:
    from claudio.presence.brain import GraphicsError

    tries: list[int] = []

    def shaky(size: tuple[int, int]) -> FakeBrain:
        tries.append(1)
        if len(tries) == 1:
            raise GraphicsError("not now")
        return FakeBrain(size)

    stand = Stand("speak", brain=shaky)
    stand.play(1)
    stand.inbox.put(Style("rubino", "nucleo"))
    stand.play(62)
    assert stand.styles[-1] == Style("rubino", "nucleo")


def panels(stand: Stand) -> list[Any]:
    return [told["panel"] for told in stand.told if "panel" in told]


def test_big_bar_stays_at_rest_and_is_hardly_drawn() -> None:
    stand = Stand("rest")
    stand.desktop.view = COVERED
    stand.inbox.put(Size("big"))
    stand.play(2)
    before = len(stand.bar.drawn)
    stand.play(2)
    assert len(stand.bar.drawn) - before == pytest.approx(20, abs=1)  # it looks for a click
    stand.desktop.over = True
    stand.play(1)
    before = len(stand.bar.drawn)
    stand.play(2)
    assert len(stand.bar.drawn) - before == pytest.approx(20, abs=1)  # it may be its turn
    stand.bar.still = False  # widening, or fading: at 15 a second it would jerk
    stand.play(1)
    before = len(stand.bar.drawn)
    stand.play(2)
    assert len(stand.bar.drawn) - before == pytest.approx(60, abs=2)


def test_the_place_of_the_panel_is_told_once_and_taken_back() -> None:
    stand = Stand("speak")
    stand.play(0.5)
    assert panels(stand) == []
    stand.inbox.put(Size("big"))
    stand.play(1)
    assert panels(stand) == [[0, 100, 3840, 2161]]
    stand.inbox.put(Size(step=-1))
    assert stand.show.turn()  # at once, not at the end of the movement
    assert panels(stand)[1:] == [None]


def test_a_game_takes_the_panel_away_and_gives_it_back() -> None:
    stand = Stand("rest")
    stand.inbox.put(Size("big"))
    stand.play(1)
    stand.desktop.view = GAME
    stand.play(0.3)
    assert panels(stand)[1:] == [None]
    stand.desktop.view = COVERED
    stand.play(0.3)
    assert panels(stand)[2:] == [[0, 100, 3840, 2161]]


def test_a_new_resolution_moves_the_panel() -> None:
    stand = Stand("speak")
    stand.inbox.put(Size("big"))
    stand.play(1)
    stand.desktop.screen = (2560, 1441)
    stand.play(1.5)
    assert panels(stand)[-1] == [0, 100, 2560, 1441]
    assert stand.told[-1]["after"] == stand.bar.hwnds[0] == 18  # behind the new bar
    assert "front" in stand.bar.done  # that was born on top of everything


def test_stop_closes_the_windows() -> None:
    stand = Stand()
    stand.play(0.1)
    stand.inbox.put(Stop())
    stand.show.run()
    assert stand.brain.closed
    assert stand.bar.closed


def test_claudio_dies_and_the_graphics_leaves_within_a_second() -> None:
    """His end of the pipe closes, whatever happened to him."""
    out, into = os.pipe()
    stand = Stand("rest")
    with os.fdopen(out, "rb") as pipe:
        reader = threading.Thread(target=read, args=(pipe, stand.inbox, lambda: None))
        reader.start()
        stand.show.sleep = stand.show.idle = lambda s: time.sleep(s)
        stand.show.clock = time.perf_counter
        done = threading.Thread(target=stand.show.run)
        done.start()
        os.write(into, json.dumps({"do": "state", "state": "speak"}).encode() + b"\n")
        time.sleep(0.2)
        assert done.is_alive()
        os.close(into)
        done.join(timeout=1)
        assert not done.is_alive()
        reader.join(timeout=1)


def test_the_process_gives_the_bar_what_he_chose(monkeypatch: pytest.MonkeyPatch) -> None:
    from claudio.presence import __main__ as process

    made: dict[str, Any] = {}
    chosen = ["--color", "oro", "--wide", "45", "--high", "40.5"]
    monkeypatch.setattr(process.sys, "argv", ["presence", *chosen])
    monkeypatch.setattr(process.w32.user32, "SetProcessDpiAwarenessContext", lambda _: 1)
    monkeypatch.setattr(process, "read", lambda *_: None)
    monkeypatch.setattr(process, "Bar", lambda *what: made.update(bar=what))
    monkeypatch.setattr(
        process,
        "Show",
        lambda *who, **parts: SimpleNamespace(
            run=lambda: made.update(parts, style=who[2], desktop=who[1])
        ),
    )
    monkeypatch.setattr(process, "Desktop", lambda **what: what)
    monkeypatch.setattr(process.w32, "Screen", lambda: SimpleNamespace(lit="the real screen"))
    process.main()
    assert made["desktop"] == {"lit": "the real screen"}
    assert made["style"] == Style("oro", "nucleo", 45, 40.5)
    made["new_bar"]((3840, 2161), made["style"], "key")
    assert made["bar"] == ((3840, 2161), PALETTES["oro"].accent, "key", 45, 40.5)

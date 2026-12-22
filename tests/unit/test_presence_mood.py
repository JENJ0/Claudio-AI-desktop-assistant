"""Shape and movement of the brain: numbers only, no window and no graphics card."""

from __future__ import annotations

import math
from collections import Counter

import pytest

from claudio.presence.mood import Look, Mood
from claudio.presence.shape import build

FRAME = 1 / 30


def run(mood: Mood, start: float, seconds: float) -> list[Look]:
    return [mood.step(start + i * FRAME) for i in range(round(seconds / FRAME))]


def lit(look: Look) -> float:
    """How far the highest tip is out."""
    return max(look.hits[3::4])


# ---------- shape ----------


def test_250_nodes_around_a_core_of_cubes() -> None:
    dots = build(7).dots
    sizes = dots[7::8]
    assert len(dots) % 8 == 0
    assert sum(size > 0 for size in sizes) == 250
    assert sum(size < 0 for size in sizes) > 500  # the cubes inside


def test_same_seed_same_shape() -> None:
    assert build(7) == build(7)
    assert build(7) != build(8)


def test_the_core_brain_is_unchanged() -> None:
    """The numbers of 21/12, the ones the user chose: a second shape must not move a node."""
    for numbers, count, mark in zip(
        build(7, "nucleo"), (7496, 61620), (-4048531.0708170296, 153063852.46492118), strict=True
    ):
        assert len(numbers) == count
        assert math.fsum(i * v for i, v in enumerate(numbers)) == pytest.approx(mark, rel=1e-9)


def test_every_hexagon_wire_joins_two_neighbours() -> None:
    shape = build(7, "esagoni")
    ends = [
        tuple(tuple(round(c, 6) for c in shape.wires[at + k : at + k + 3]) for k in (0, 3))
        for at in range(0, len(shape.wires), 13 * 6)
    ]
    assert len(ends) == 1470  # 980 triangles, three sides each, every side shared by two
    assert max(math.dist(a, b) for a, b in ends) < 0.12  # none crosses the brain
    assert set(Counter(point for pair in ends for point in pair).values()) == {3}
    sizes = shape.dots[7::8]
    assert 150 < len(sizes) < 300
    assert max(sizes) < 0  # cubes, never dots


def test_wires_join_two_points() -> None:
    wires = build(7).wires
    assert len(wires) % (13 * 6) == 0  # two triangles each
    assert len(wires) // (13 * 6) > 500


# ---------- words ----------


def first_hit(text: str) -> tuple[float, ...]:
    mood = Mood()
    mood.set("speak", 0.0)
    mood.say(text, 0.0, 0.0)
    return mood.step(0.1).hits[:3]


def test_same_word_same_place() -> None:
    assert first_hit("Milano") == first_hit("milano,")
    assert first_hit("Milano") != first_hit("Torino")
    assert math.hypot(*first_hit("Milano")) == pytest.approx(1)


def test_word_rises_in_190_ms() -> None:
    mood = Mood()
    mood.say("no", 0.0, 0.0)
    rising = [lit(mood.step(t)) for t in (0.05, 0.10, 0.15, 0.19)]
    assert rising == sorted(rising)
    assert rising[-1] == pytest.approx(0.64)  # .5 + .14 for its one vowel
    assert lit(mood.step(0.25)) < rising[-1]


def starts(text: str) -> list[float]:
    """When each word of the text begins, read from outside at a thousand steps a second."""
    mood, out, before = Mood(), [], 0
    mood.say(text, 0.0, 0.0)
    for ms in range(1, 3000):
        look = mood.step(ms / 1000)
        places = {look.hits[k : k + 3] for k in range(0, 24, 4) if look.hits[k + 3] > 0}
        if len(places) > before:
            out.append(ms / 1000)
            before = len(places)
    return out


def test_comma_and_full_stop_leave_a_pause() -> None:
    plain, comma, stop = (starts(f"sole{mark} vento")[1] for mark in ("", ",", "."))
    assert plain == pytest.approx(0.07 + 0.15 * 2, abs=0.005)
    assert comma - plain == pytest.approx(0.28, abs=0.005)
    assert stop - plain == pytest.approx(0.52, abs=0.005)


def test_words_wait_for_the_loudspeaker() -> None:
    mood = Mood()
    mood.say("sole", in_s=0.3, now=10.0)
    assert lit(mood.step(10.29)) == 0
    assert lit(mood.step(10.45)) > 0


def test_next_sentence_takes_the_place_of_the_words_left() -> None:
    mood = Mood()
    mood.say("uno due tre quattro cinque sei", 0.0, 0.0)
    mood.step(0.1)
    mood.say("ecco", 0.0, 0.2)
    mood.step(0.4)
    assert lit(mood.step(1.3)) < 0.1  # only "ecco", going out: "tre", "quattro"… never came


def test_tips_are_back_two_seconds_after_the_voice() -> None:
    mood = Mood()
    mood.set("speak", 0.0)
    mood.say("Domani a Milano sole tutto il giorno, massima nove gradi.", 0.0, 0.0)
    assert lit(run(mood, 0.0, 1.0)[-1]) > 0.3
    mood.set("listen", 1.0)  # "basta": the words not said yet are dropped
    end = run(mood, 1.0, 2.0)[-1]
    assert lit(end) < 0.01
    assert end.voice < 0.02


# ---------- states ----------


def settled(state: str) -> Look:
    mood = Mood()
    mood.set(state, 0.0)
    return run(mood, 0.0, 8.0)[-1]


def test_states_look_different() -> None:
    rest, listen, think, off = (settled(s) for s in ("rest", "listen", "think", "off"))
    assert listen.glow > rest.glow
    assert listen.size > rest.size
    assert (listen.listen, listen.think) == (pytest.approx(1), pytest.approx(0))
    assert (think.listen, think.think) == (pytest.approx(0), pytest.approx(1))
    assert (rest.light, off.light) == (1, 0)  # grey when off


def test_boot_lights_up_in_four_seconds() -> None:
    mood = Mood()
    mood.set("boot", 0.0)
    looks = run(mood, 0.0, 4.2)
    assert looks[0].light < 0.05
    assert looks[60].light == pytest.approx(0.5, abs=0.03)
    assert looks[-1].light == 1


def test_never_a_still_picture() -> None:
    """The screen is an OLED: even off, everything keeps moving, slowly."""
    for state in ("rest", "off"):
        mood = Mood()
        mood.set(state, 0.0)
        a, b = run(mood, 0.0, 10.0)[-1], mood.step(10.1)
        assert b.time > a.time
        assert b.turn != a.turn


def test_change_of_state_sends_a_wave() -> None:
    mood = Mood()
    mood.set("rest", 0.0)
    mood.set("listen", 5.0)
    look = mood.step(5.1)
    assert look.waves[0] == pytest.approx(0.1)  # its age
    assert look.forces[0] == pytest.approx(1.2)
    mood.set("listen", 6.0)  # no change, no wave
    assert mood.step(6.1).waves[0] == pytest.approx(1.1)


def test_unknown_state_is_refused() -> None:
    with pytest.raises(KeyError):
        Mood().set("dance", 0.0)


def test_no_jump_after_an_hour_asleep() -> None:
    mood = Mood()
    mood.set("speak", 0.0)
    mood.say("Domani sole.", 0.0, 0.0)
    before = run(mood, 0.0, 0.5)[-1]
    after = mood.step(3600.0)
    assert 0 < after.time - before.time <= 0.1
    assert abs(after.turn - before.turn) < 0.05
    assert lit(after) < 0.001
    assert max(after.waves) == 99  # as old as a wave can be


def test_streams_never_rush_however_long_it_has_been_on() -> None:
    """Speeds change with the state: the way done is summed step by step. Time multiplied by
    the speed of now would send the streams through thousands of turns after a few hours."""
    mood = Mood()
    mood.set("listen", 0.0)
    for i in range(36_001):  # an hour, ten steps a second
        before = mood.step(i / 10)
    mood.set("think", 3600.0)
    for i in range(1, 40):
        look = mood.step(3600 + i / 30)
        assert abs(look.flow - before.flow) <= 1.6 / 30 + 1e-6
        assert 0 < look.pulses - before.pulses < 0.5 / 30
        assert 0 < look.orbit - before.orbit <= 4 / 30 + 1e-6
        before = look
    assert mood.step(3602.0).flow < before.flow  # thinking, the streams come back


def test_time_starts_again_after_an_hour() -> None:
    """The graphics card counts in 32 bits: after days its time would move in jerks."""
    mood = Mood()
    mood.set("listen", 0.0)
    for i in range(36_100):
        mood.step(i / 10)
    mood.set("rest", 3610.0)
    look = mood.step(3610.1)
    assert max(look.time, abs(look.flow), look.pulses) < 1  # all three go to the card

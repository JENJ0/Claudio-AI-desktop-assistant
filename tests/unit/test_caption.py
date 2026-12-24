"""The words he is saying, in the bar: which ones are in sight, where, how bright. A letter is
10 pixels wide, a space too; nothing is drawn."""

from __future__ import annotations

import pytest

from claudio.presence.caption import FADE_S, NEXT, Caption, Seen
from claudio.presence.messages import Word

TEXT = "Un buco nero è una regione dello spazio."


class Stand:
    def __init__(self, room: float = 1000) -> None:
        self.measured = 0
        self.caption, self.room = Caption(self._measure), room

    def _measure(self, words: str) -> float:
        self.measured += 1
        return 10.0 * len(words)

    def hear(self, at: int, text: str = TEXT, ahead: str = "", after: float = 1.0) -> list[Seen]:
        """What is in sight `after` seconds from the moment a word is heard."""
        word = Word(text, at, ahead)
        self.caption.show(word, self.room, 0.0)
        return self.caption.show(word, self.room, after)


def words(seen: list[Seen]) -> str:
    return " ".join(s.word for s in seen)


def test_said_lit_and_the_next_three() -> None:
    seen = Stand().hear(2)
    assert words(seen) == "Un buco nero è una regione"
    assert [s.lit for s in seen] == [0, 0, 1, 0, 0, 0]
    assert [s.alpha for s in seen] == [1, 1, 1, *NEXT]
    assert [s.x for s in seen] == [0, 30, 80, 130, 150, 190]


def test_a_word_lights_up_and_goes_out_softly() -> None:
    stand = Stand()
    stand.hear(0)
    half = stand.hear(1, after=FADE_S / 2)
    assert half[0].lit == pytest.approx(0.5) and half[1].lit == pytest.approx(0.5)
    assert half[1].alpha == pytest.approx(NEXT[0] + 0.5)


def test_they_stand_still_as_long_as_there_is_room() -> None:
    stand = Stand(room=135)
    assert words(stand.hear(0)) == "Un buco nero"  # the next does not fit: not yet
    before = stand.hear(2)
    assert words(before) == "Un buco nero" and before[0].x == 0
    after = stand.hear(3)
    assert words(after) == "è una regione" and after[0].x == 0  # all together, the others go
    assert [s.lit for s in after] == [1, 0, 0]


def test_a_word_longer_than_the_bar_is_there_all_the_same() -> None:
    assert words(Stand(room=60).hear(0, "precipitevolissimevolmente sì")) == (
        "precipitevolissimevolmente"
    )


def test_the_next_sentence_goes_on_from_the_words_already_in_sight() -> None:
    stand = Stand()
    last = stand.hear(7, ahead="Nasce quando una")
    assert words(last).endswith("spazio. Nasce quando una")
    first = stand.hear(0, "Nasce quando una stella muore.")
    assert words(first).startswith("Un buco nero")
    assert {s.word: s.x for s in first}["Nasce"] == {s.word: s.x for s in last}["Nasce"]
    assert [s.word for s in first if s.lit] == ["Nasce"]


def test_a_short_last_sentence_goes_on_in_a_bar_that_has_already_turned_over() -> None:
    """«Vuoi altro?»: the words are those announced, and nothing comes after them."""
    stand = Stand(room=260)
    stand.hear(6)  # the first ones have gone: «dello spazio.»
    last = stand.hear(7, ahead="Vuoi altro?")
    assert words(last) == "dello spazio. Vuoi altro?"
    first = stand.hear(0, "Vuoi altro?")
    assert [(s.word, s.x) for s in first] == [(s.word, s.x) for s in last]
    assert [s.x for s in first] == [0, 60, 140, 190]


def test_a_sentence_nobody_announced_starts_from_the_left() -> None:
    stand = Stand()
    stand.hear(7)
    first = stand.hear(0, "Nasce quando una stella muore.")
    assert words(first) == "Nasce quando una stella" and first[0].x == 0
    stand.hear(1, "Nasce quando una stella muore.", ahead="Poi crolla")
    assert stand.hear(0, "Invece no.")[0].x == 0  # and one other than the one announced


def test_messages_lost_leave_nothing_wrong() -> None:
    stand = Stand()
    stand.hear(1)
    seen = stand.hear(3, "Nasce quando una stella muore.")  # its beginning was lost
    assert words(seen) == "Nasce quando una stella muore."
    assert [s.word for s in seen if s.lit] == ["stella"]


def test_the_words_ahead_may_come_later() -> None:
    stand = Stand()
    before = stand.hear(6)
    seen = stand.hear(7, ahead="Nasce quando una")
    assert [s.x for s in seen][: len(before)] == [s.x for s in before]
    assert words(seen).endswith("spazio. Nasce quando una")


def test_words_are_measured_once_a_sentence() -> None:
    stand = Stand()
    stand.hear(0)
    measured = stand.measured
    stand.hear(1)
    stand.hear(2)
    assert stand.measured == measured

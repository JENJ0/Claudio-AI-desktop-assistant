"""When each word of a sentence is heard: the voice's own times, or a guess."""

from __future__ import annotations

import itertools
import math

import pytest

from claudio.tts.words import WordTimes


def spoken(text: str, step: float = 0.1) -> tuple[list[str], list[float]]:
    """A character every `step` seconds, the way ElevenLabs says it."""
    return list(text), [round(i * step, 3) for i in range(len(text))]


def test_the_times_of_the_voice_are_the_times_of_the_words() -> None:
    times = WordTimes("Un buco  nero.")
    times.hear(*spoken("Un buco  nero."))
    assert times.words == ["Un", "buco", "nero."]
    assert [times.start_of(i) for i in range(3)] == [0.0, 0.3, 0.9]


def test_a_word_split_between_two_pieces_counts_once() -> None:
    times = WordTimes("Un buco nero.")
    characters, starts = spoken("Un buco nero.")
    times.hear(characters[:5], starts[:5])  # «Un bu»
    times.hear(characters[5:], starts[5:])
    assert [times.start_of(i) for i in range(3)] == [0.0, 0.3, 0.8]


def test_a_word_not_heard_yet_is_guessed_from_the_last_one_known() -> None:
    times = WordTimes("Sì, domani sole.")
    times.hear(list("Sì, "), [1.0, 1.1, 1.2, 1.3])
    assert times.start_of(0) == 1.0
    guess = times.start_of(1)
    assert 1.3 < guess < 1.6  # the word, then the pause of the comma
    assert times.start_of(2) > guess
    times.hear(list("domani"), [1.5] * 6)
    assert times.start_of(1) == 1.5  # corrected as soon as it is known


def test_without_times_every_word_is_guessed_after_the_silence_at_the_start() -> None:
    times = WordTimes("Ho aperto. Poi, basta: fatto")
    times.quiet_s = 0.2
    starts = [times.start_of(i) for i in range(5)]
    assert starts[0] == 0.2
    assert starts == sorted(set(starts))
    lengths = [b - a for a, b in itertools.pairwise(starts)]
    assert lengths[1] > 0.5  # «aperto.» and the pause of a full stop
    assert lengths[2] < lengths[1]  # a comma is shorter


def test_the_guess_is_stretched_to_the_real_length() -> None:
    times, slow = WordTimes("Uno due tre quattro"), WordTimes("Uno due tre quattro")
    slow.quiet_s = 1.0
    slow.lasts(1.0 + 10 * (3 * 0.225 + 7 * 0.075))
    for i in range(4):
        assert slow.start_of(i) == pytest.approx(1.0 + 10 * times.start_of(i))


def test_words_never_made_are_not_squeezed_into_the_audio_there_is() -> None:
    """The network fell in the middle: they would all light up in a flash."""
    times = WordTimes("Un buco nerissimo e lontano da qui")
    times.hear(*spoken("Un buco "))
    times.plays(100.0, 0.8)
    times.lasts(0.8)
    assert times.heard_at(1) == pytest.approx(100.3)
    assert [times.heard_at(i) for i in range(3, 7)] == [math.inf] * 4


def test_a_length_that_makes_no_sense_changes_nothing() -> None:
    times = WordTimes("Uno due")
    before = times.start_of(1)
    times.lasts(0.0)
    assert times.start_of(1) == before


def test_a_word_said_in_many_is_lit_until_the_last_of_them() -> None:
    """The voice says «Program punto cs al 50 per cento», the bar shows «Program.cs al 50%»."""
    times = WordTimes("Program.cs al 50% ora")
    assert times.words == ["Program.cs", "al", "50%", "ora"]
    assert times.spoken == "Program punto cs al 50 per cento ora"
    times.hear(*spoken(times.spoken))
    assert [times.start_of(i) for i in range(4)] == [0.0, 1.7, 2.0, 3.3]


def test_the_guess_counts_the_words_that_are_said() -> None:
    long, short = WordTimes("75.767 ora"), WordTimes("75 ora")
    assert long.start_of(1) > 3 * short.start_of(1)


def test_a_word_said_in_many_and_heard_in_part_is_guessed_on() -> None:
    times = WordTimes("Program.cs ora")
    times.hear(*spoken("Program pu"))
    assert times.start_of(1) > 0.8  # after «punto», known, and «cs», not yet


def test_the_first_words_of_the_next_sentence_once_it_is_there() -> None:
    times = WordTimes("Un buco nero.")
    assert times.ahead == ""
    times.after = WordTimes("Nasce quando una stella muore.")
    assert times.ahead == "Nasce quando una"

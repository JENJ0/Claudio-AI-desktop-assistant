import asyncio
import threading
import time

import numpy as np
import pytest

from claudio.audio.earcons import make_earcons
from claudio.audio.player import resample
from claudio.protocols import CUT_SHORT
from claudio.tts.speaker import StreamingSpeaker, leading_silence_s


class FakeSynth:
    sample_rate = 22050

    def __init__(self, fail_on: str | None = None) -> None:
        self.calls: list[tuple[str, float]] = []
        self.fail_on = fail_on

    def synthesize(self, text: str) -> np.ndarray:
        if text == self.fail_on:
            raise RuntimeError("piper")
        self.calls.append((text, time.perf_counter()))
        time.sleep(0.02)
        return np.full(100, len(self.calls), dtype=np.int16)


class FakePlayer:
    sample_rate = 22050
    output_name = ""

    def __init__(self) -> None:
        self.played: list[tuple[int, float]] = []
        self.lock = threading.Lock()

    def write(self, audio: np.ndarray, sample_rate: int | None = None, cancel=None) -> None:
        with self.lock:
            self.played.append((int(audio[0]), time.perf_counter()))
        time.sleep(0.05)

    def starts_in_s(self) -> float:
        return 0.0


async def stream(*chunks: str):
    for c in chunks:
        await asyncio.sleep(0)
        yield c


async def test_speaks_sentences_in_order_and_overlaps_synthesis() -> None:
    synth, player = FakeSynth(), FakePlayer()
    speaker = StreamingSpeaker(synth, player)
    firsts: list[float] = []
    await speaker.speak(stream("Uno. Due", ". Tre."), on_first_audio=lambda: firsts.append(1))
    assert [t for t, _ in synth.calls] == ["Uno.", "Due.", "Tre."]
    assert [n for n, _ in player.played] == [1, 2, 3]
    assert firsts == [1]
    # sentence 2 was synthesised while sentence 1 was still playing
    assert synth.calls[1][1] < player.played[0][1] + 0.05


async def test_empty_stream_plays_nothing() -> None:
    player = FakePlayer()
    await StreamingSpeaker(FakeSynth(), player).speak(stream(""))
    assert player.played == []


async def test_synth_error_propagates() -> None:
    speaker = StreamingSpeaker(FakeSynth(fail_on="Due."), FakePlayer())
    with pytest.raises(RuntimeError, match="piper"):
        await speaker.speak(stream("Uno. Due. Tre."))


async def test_beep_uses_player() -> None:
    player = FakePlayer()
    await StreamingSpeaker(FakeSynth(), player).beep("wake")
    assert len(player.played) == 1


def test_earcons_and_resample() -> None:
    tones = make_earcons(22050, 0.25)
    assert set(tones) == {"wake", "cancel", "error", "tick"}
    assert len(tones["tick"]) < len(tones["wake"]) / 2  # the tick while off: short and soft
    assert np.abs(tones["tick"]).max() < np.abs(tones["wake"]).max() / 2
    assert all(t.dtype == np.int16 and np.abs(t).max() <= 0.25 * 32767 + 1 for t in tones.values())
    audio = np.arange(1000, dtype=np.int16)
    assert len(resample(audio, 16000, 22050)) == 1378
    assert resample(audio, 22050, 22050) is audio


class StreamingSynth:
    """Like Qwen3-TTS: stream() yields the audio of a sentence in pieces."""

    sample_rate = 24000

    def __init__(self) -> None:
        self.streamed: list[str] = []
        self.closed = 0

    def synthesize(self, text: str) -> np.ndarray:
        raise AssertionError("a streaming synth is played through stream()")

    def stream(self, text: str):
        self.streamed.append(text)
        try:
            for k in (1, 2, 3):
                yield np.full(100, k, dtype=np.int16)
        finally:
            self.closed += 1


def test_a_streaming_voice_is_played_piece_by_piece() -> None:
    synth, player = StreamingSynth(), FakePlayer()
    speaker = StreamingSpeaker(synth, player)

    async def text():
        yield "Prima frase. Seconda frase."

    asyncio.run(speaker.speak(text()))
    assert synth.streamed == ["Prima frase.", "Seconda frase."]
    assert [first for first, _ in player.played] == [1, 2, 3, 1, 2, 3]
    assert synth.closed == 2


def test_played_lists_each_sentence_once_as_it_starts() -> None:
    """Where a reply cut by a new request resumes: the sentences that started playing."""
    synth, player = StreamingSynth(), FakePlayer()
    speaker = StreamingSpeaker(synth, player)

    async def text():
        yield "Prima frase. Seconda frase."

    asyncio.run(speaker.speak(text()))
    assert speaker.played == ["Prima frase.", "Seconda frase."]


async def test_played_stops_where_the_reply_was_cut() -> None:
    player = FakePlayer()
    speaker = StreamingSpeaker(FakeSynth(), player)
    original = player.write

    def write(audio, sample_rate=None, cancel=None):
        original(audio, sample_rate, cancel)
        speaker.interrupt()  # cut during the first sentence

    player.write = write
    await speaker.speak(stream("Uno. Due. Tre."))
    assert speaker.played == ["Uno."]


@pytest.mark.parametrize(
    ("group_chars", "expected"),
    [
        (0, ["C'era una volta un re.", "Mi fermo qui: se vuoi, continuo."]),
        (220, ["C'era una volta un re. Mi fermo qui: se vuoi, continuo."]),
    ],
)
async def test_the_fragment_of_a_reply_cut_at_the_token_limit_is_never_said(
    group_chars: int, expected: list[str]
) -> None:
    """30/10: a story stopped at the token limit inside "Attraverso" and Qwen3-TTS said "Attra"."""
    synth = FakeSynth()
    speaker = StreamingSpeaker(  # the [tts] defaults: a first clause, or Qwen3-TTS's grouping
        synth, FakePlayer(), first_clause_chars=25, group_chars=group_chars, group_first_chars=60
    )
    await speaker.speak(
        stream("C'era una volta un re. Attra", CUT_SHORT, " Mi fermo qui: se vuoi, continuo.")
    )
    assert [t for t, _ in synth.calls] == expected
    assert speaker.played == expected


async def test_grouped_reply_is_said_in_pieces_up_to_the_limit() -> None:
    synth, player = FakeSynth(), FakePlayer()
    speaker = StreamingSpeaker(synth, player, group_chars=20, group_first_chars=8)
    await speaker.speak(stream("Uno. Due", ". Tre lunghissimo davvero. Quattro."))
    assert [t for t, _ in synth.calls] == ["Uno. Due.", "Tre lunghissimo davvero.", "Quattro."]
    assert speaker.played == ["Uno. Due.", "Tre lunghissimo davvero.", "Quattro."]


async def test_only_a_change_of_volume_is_logged(caplog) -> None:
    """Nobody could tell when ducking fired. Back to full volume is logged when the reply
    was lowered, not at every duck(None): every reply starts with one."""
    player = FakePlayer()
    speaker = StreamingSpeaker(FakeSynth(), player)
    with caplog.at_level("INFO", logger="claudio.tts.speaker"):
        await speaker.speak(stream("Uno."))  # already at full volume: nothing to say
        speaker.duck(0.3)
        speaker.duck(0.3)  # a second voice while it is lowered
        assert player.gain == 0.3
        speaker.duck(None)  # "not for me"
        speaker.duck(None)
        speaker.duck(0.3)  # the reply ends while a voice is being checked...
        await speaker.speak(stream("Due."))  # ...and the next one starts at full volume
    back = [r for r in caplog.records if r.getMessage() == "Risposta di nuovo a volume pieno"]
    assert len(back) == 2 and player.gain == 1.0


async def test_basta_while_claude_runs_a_tool_stops_at_once() -> None:
    """Review of IT-1 5.1: the first piece now plays while the tools run, so "basta" can
    come while speak() waits for the next piece: it must not wait for the tools, nor count
    the next piece as played."""
    synth, player = FakeSynth(), FakePlayer()
    speaker = StreamingSpeaker(synth, player, group_chars=220, group_first_chars=40)
    speaker.group_pause_s = 0.05

    async def text():
        yield "Ci guardo, amico. "
        await asyncio.sleep(2)  # the tools and the next call
        yield "Trovata."

    loop = asyncio.get_running_loop()
    loop.call_later(0.3, speaker.interrupt)
    start = loop.time()
    await speaker.speak(text())
    assert loop.time() - start < 1.0
    assert speaker.played == ["Ci guardo, amico."]
    assert [t for t, _ in synth.calls] == ["Ci guardo, amico."]


async def test_basta_from_another_thread_also_wakes_it() -> None:
    synth, player = FakeSynth(), FakePlayer()
    speaker = StreamingSpeaker(synth, player)

    async def text():
        yield "Uno. "
        await asyncio.sleep(2)
        yield "Due."

    threading.Timer(0.3, speaker.interrupt).start()
    start = time.perf_counter()
    await speaker.speak(text())
    assert time.perf_counter() - start < 1.0 and speaker.played == ["Uno."]


class Voice(FakeSynth):
    """Like Qwen3-TTS: told when a reply begins and when it is stopped."""

    def __init__(self) -> None:
        super().__init__()
        self.began_after: list[int] = []  # the sentences it had said at each new reply
        self.cancelled = 0

    def begin_reply(self) -> None:
        self.began_after.append(len(self.calls))

    def cancel(self) -> None:
        self.cancelled += 1


async def test_the_voice_is_told_a_reply_begins_before_it_speaks() -> None:
    main = Voice()
    speaker = StreamingSpeaker(main, FakePlayer())
    await speaker.speak(stream("Uno."))
    await speaker.speak(stream("Due."))
    assert main.began_after == [0, 1]


def test_interrupt_between_two_replies_stops_the_voice_and_not_the_next_reply() -> None:
    main, player = Voice(), FakePlayer()
    speaker = StreamingSpeaker(main, player)
    asyncio.run(speaker.speak(stream("Uno.")))
    speaker.interrupt()  # its loop is closed: nothing is left to wake
    assert main.cancelled == 1
    asyncio.run(speaker.speak(stream("Due.")))
    assert speaker.played == ["Due."] and len(player.played) == 2


async def test_a_player_error_reaches_the_caller_ahead_of_a_voice_error() -> None:
    class BrokenPlayer(FakePlayer):
        def write(self, audio: np.ndarray, sample_rate: int | None = None, cancel=None) -> None:
            time.sleep(0.1)  # the voice has already failed on the next sentence
            raise RuntimeError("player")

    speaker = StreamingSpeaker(FakeSynth(fail_on="Due."), BrokenPlayer())
    with pytest.raises(RuntimeError, match="player"):
        await speaker.speak(stream("Uno. Due. Tre."))
    assert speaker.played == ["Uno."]  # counted as it started


async def test_cancelling_a_reply_stops_the_text_and_leaves_nothing_running() -> None:
    ended: list[str] = []

    async def text():
        try:
            yield "Uno. "
            await asyncio.sleep(30)
            yield "Due."
        finally:
            ended.append("text")

    first = asyncio.Event()
    speaker = StreamingSpeaker(FakeSynth(), FakePlayer())
    reply = asyncio.ensure_future(speaker.speak(text(), on_first_audio=first.set))
    await asyncio.wait_for(first.wait(), 2)
    reply.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(reply, 2)
    assert reply.cancelled() and ended == ["text"]
    assert asyncio.all_tasks() == {asyncio.current_task()}


async def test_basta_while_a_voice_is_busy_in_its_thread_raises_nothing() -> None:
    """Its stream cannot be closed while a thread runs in it (ValueError): it ends by itself."""
    release = threading.Event()

    class BusySynth(StreamingSynth):
        def stream(self, text: str):
            yield np.full(100, 1, dtype=np.int16)
            release.wait(10)
            yield np.full(100, 2, dtype=np.int16)

    player = FakePlayer()
    speaker = StreamingSpeaker(BusySynth(), player)
    asyncio.get_running_loop().call_later(0.2, speaker.interrupt)
    try:
        await asyncio.wait_for(speaker.speak(stream("Uno.")), 2)
    finally:
        release.set()
    assert speaker.played == ["Uno."] and [first for first, _ in player.played] == [1]


async def test_basta_with_the_queue_full_stops_the_reply() -> None:
    """A long reply rendered ahead of the player: no room for the wake-up, none is needed."""

    class WaitingPlayer(FakePlayer):
        def write(self, audio: np.ndarray, sample_rate: int | None = None, cancel=None) -> bool:
            self.played.append((int(audio[0]), 0.0))
            cancel.wait(10)
            return False

    async def rendered_ahead() -> None:
        while len(synth.calls) < 18:  # 1 in the player, 16 queued, 1 waiting for room
            await asyncio.sleep(0.05)

    synth, player = FakeSynth(), WaitingPlayer()
    speaker = StreamingSpeaker(synth, player)
    loop = asyncio.get_running_loop()
    errors: list[dict] = []
    loop.set_exception_handler(lambda _, context: errors.append(context))
    reply = asyncio.ensure_future(speaker.speak(stream("Frase. " * 20 + "Fine.")))
    try:
        await asyncio.wait_for(rendered_ahead(), 5)
        speaker.interrupt()
        await asyncio.wait_for(reply, 2)
    finally:
        loop.set_exception_handler(None)
    assert speaker.played == ["Frase."] and len(player.played) == 1
    assert errors == []


async def test_basta_as_soon_as_the_text_starts_also_wakes_it() -> None:
    """speak() can be woken before the text is first read: no gap for a "basta" to fall into."""
    speaker = StreamingSpeaker(FakeSynth(), FakePlayer())

    async def text():
        speaker.interrupt()
        await asyncio.sleep(2)
        yield "Uno."

    loop = asyncio.get_running_loop()
    start = loop.time()
    await speaker.speak(text())
    assert loop.time() - start < 1.0 and speaker.played == []


def test_leading_silence_finds_the_first_audible_sample() -> None:
    audio = np.concatenate([np.zeros(800, np.int16), np.array([1000], np.int16)])
    assert leading_silence_s(audio, 16000) == pytest.approx(0.05)
    assert leading_silence_s(np.zeros(1600, np.int16), 16000) == pytest.approx(0.1)
    assert leading_silence_s(np.array([1000, 0], np.int16), 16000) == 0.0


class QueuedPlayer(FakePlayer):
    def starts_in_s(self) -> float:
        return 0.25  # what is queued plus the device


async def test_first_sound_delay_is_ready_when_first_audio_fires() -> None:
    class QuietStart(FakeSynth):
        def synthesize(self, text: str) -> np.ndarray:
            return np.concatenate([np.zeros(2205, np.int16), np.full(100, 1000, np.int16)])

    speaker = StreamingSpeaker(QuietStart(), QueuedPlayer())
    seen: list[float] = []
    await speaker.speak(
        stream("Uno."), on_first_audio=lambda: seen.append(speaker.first_sound_delay_s)
    )
    assert seen == [pytest.approx(0.35)]  # 0.25 s ahead, then 0.1 s of silence
    await speaker.speak(stream(""))
    assert speaker.first_sound_delay_s == 0.0  # a new reply starts from zero


async def test_after_basta_the_next_sentence_never_reaches_the_voice() -> None:
    """The window between "basta" and the producer being cancelled must not start a new
    (billed, for an online voice) render."""

    class InterruptingSynth(FakeSynth):
        def synthesize(self, text: str) -> np.ndarray:
            audio = super().synthesize(text)
            speaker._cancel.set()  # "basta" lands while the first sentence is rendered
            return audio

    synth = InterruptingSynth()
    speaker = StreamingSpeaker(synth, FakePlayer())

    async def text():  # no pause: the whole reply is already there
        yield "Prima frase. Seconda frase."

    queue: asyncio.Queue = asyncio.Queue()
    await speaker._produce(text(), queue)  # alone: nothing cancels the producer
    assert [text for text, _ in synth.calls] == ["Prima frase."]


def test_warm_up_says_hello_with_the_last_voice_of_the_chain() -> None:
    class Link:
        sample_rate = 22050

        def __init__(self, fallback=None) -> None:
            self.fallback = fallback
            self.said: list[str] = []

        def synthesize(self, text: str) -> np.ndarray:
            self.said.append(text)
            return np.zeros(10, dtype=np.int16)

    last = Link()
    middle = Link(last)
    first = Link(middle)
    del last.fallback  # the end of the chain has none
    StreamingSpeaker(first, FakePlayer()).warm_up()
    assert (first.said, middle.said, last.said) == ([], [], ["Ciao."])


# ---------- what the on-screen brain follows ----------


async def test_each_sentence_is_announced_with_the_delay_of_the_loudspeaker() -> None:
    class SlowPlayer(FakePlayer):
        def starts_in_s(self) -> float:
            return 0.2 + len(self.played)  # the sentences before it are still in the queue

    speaker = StreamingSpeaker(StreamingSynth(), SlowPlayer())
    heard: list[tuple[str, float]] = []
    speaker.on_sentence = lambda text, in_s: heard.append((text, round(in_s, 1)))
    await speaker.speak(stream("Prima frase. Seconda frase."))
    assert heard == [("Prima frase.", 0.2), ("Seconda frase.", 3.2)]  # once, not once a piece


async def test_no_sentence_is_announced_after_basta() -> None:
    player = FakePlayer()
    speaker = StreamingSpeaker(FakeSynth(), player)
    heard: list[str] = []
    speaker.on_sentence = lambda text, _in_s: heard.append(text)
    original = player.write

    def write(audio, sample_rate=None, cancel=None):
        original(audio, sample_rate, cancel)
        speaker.interrupt()

    player.write = write
    await speaker.speak(stream("Uno. Due. Tre."))
    assert heard == ["Uno."]


async def test_whoever_watches_the_sentences_never_stops_the_voice(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def broken(_text: str, _in_s: float) -> None:
        raise RuntimeError("the graphics is gone")

    speaker = StreamingSpeaker(FakeSynth(), FakePlayer())
    speaker.on_sentence = broken
    await speaker.speak(stream("Uno. Due."))
    assert speaker.played == ["Uno.", "Due."]
    assert "the graphics is gone" in caplog.text


# ---------- the word being heard ----------


class TimedSynth(StreamingSynth):
    """Like the online voice: half a second a piece, and a character every tenth of a second."""

    tells_words = True

    def __init__(self, pieces: int = 2) -> None:
        super().__init__()
        self.pieces = pieces

    def stream(self, text: str, hear=None):
        self.streamed.append(text)
        if hear:
            hear(list(text), [i / 10 for i in range(len(text))])
        for _ in range(self.pieces):
            yield np.full(self.sample_rate // 2, 1000, dtype=np.int16)


class RealTimePlayer(FakePlayer):
    """It queues what it is given and says when it will be heard, like the real one."""

    def __init__(self, late_s: float = 0.05) -> None:
        super().__init__()
        self.ends, self.late_s = 0.0, late_s
        self.starts: list[float] = []

    def starts_in_s(self) -> float:
        return max(0.0, self.ends - time.monotonic()) + self.late_s

    def write(self, audio, sample_rate=None, cancel=None) -> None:
        begin = max(self.ends, time.monotonic())
        self.starts.append(begin + self.late_s)
        self.ends = begin + len(audio) / sample_rate
        time.sleep(max(0.0, self.ends - time.monotonic() - 0.05))  # the device holds 50 ms


async def words_of(speaker: StreamingSpeaker, *text: str) -> list[tuple[float, str, int, str]]:
    heard: list[tuple[float, str, int, str]] = []
    speaker.on_word = lambda text, at, ahead: heard.append((time.monotonic(), text, at, ahead))
    await speaker.speak(stream(*text))
    await asyncio.sleep(0.3)  # the loudspeaker is late
    return heard


async def test_each_word_is_told_when_it_is_heard() -> None:
    player = RealTimePlayer()
    heard = await words_of(StreamingSpeaker(TimedSynth(), player), "Un buco. È nero.")
    assert [(text, at) for _, text, at, _ in heard] == [
        ("Un buco.", 0),
        ("Un buco.", 1),
        ("È nero.", 0),
        ("È nero.", 1),
    ]
    first, second = player.starts[0], player.starts[2]  # of the two sentences
    due = [first, first + 0.3, second, second + 0.2]
    assert [when for when, *_ in heard] == pytest.approx(due, abs=0.15)


async def test_the_voice_gets_the_words_to_say_and_the_rest_the_written_ones() -> None:
    synth = TimedSynth(pieces=1)
    speaker = StreamingSpeaker(synth, RealTimePlayer())
    heard = await words_of(speaker, "Al 50%.")
    assert synth.streamed == ["Al 50 per cento."]
    assert speaker.played == ["Al 50%."]
    assert {text for _, text, *_ in heard} == {"Al 50%."}


async def test_a_word_comes_with_the_first_ones_of_the_next_sentence() -> None:
    speaker = StreamingSpeaker(TimedSynth(), RealTimePlayer())
    heard = await words_of(speaker, "Un buco. È nero come la notte.")
    assert heard[1][3] == "È nero come"
    assert heard[-1][3] == ""


async def test_a_voice_without_times_is_guessed_on_the_length_of_its_audio() -> None:
    class OnePiece(FakeSynth):
        def synthesize(self, text: str) -> np.ndarray:
            return np.full(2 * self.sample_rate, 1000, dtype=np.int16)  # two seconds

    player = RealTimePlayer()
    heard = await words_of(StreamingSpeaker(OnePiece(), player), "Quattro quattro")
    assert [at for _, _, at, _ in heard] == [0, 1]
    assert heard[1][0] - player.starts[0] == pytest.approx(1.0, abs=0.15)


async def test_a_pause_in_the_middle_of_a_sentence_moves_the_words_after_it() -> None:
    class Slow(TimedSynth):
        def stream(self, text: str, hear=None):
            pieces = super().stream(text, hear)
            yield next(pieces)
            time.sleep(0.9)  # the network: the loudspeaker has run dry
            yield next(pieces)

    player = RealTimePlayer()
    heard = await words_of(StreamingSpeaker(Slow(), player), "Un buco nerissimo")
    assert heard[2][0] == pytest.approx(player.starts[1] + 0.3, abs=0.15)  # at 0.8, 0.5 played


async def test_basta_stops_the_words_too() -> None:
    speaker = StreamingSpeaker(TimedSynth(pieces=4), RealTimePlayer())
    asyncio.get_running_loop().call_later(0.2, speaker.interrupt)
    heard = await words_of(speaker, "Un buco nero. È nero.")
    assert [(text, at) for _, text, at, _ in heard] == [("Un buco nero.", 0)]
    again = await words_of(speaker, "Ecco.")
    assert [(text, at) for _, text, at, _ in again] == [("Ecco.", 0)]


async def test_the_last_words_of_a_reply_are_told_also_when_another_one_begins() -> None:
    speaker = StreamingSpeaker(TimedSynth(pieces=1), RealTimePlayer(late_s=0.4))
    heard: list[tuple[str, int]] = []
    speaker.on_word = lambda text, at, _ahead: heard.append((text, at))
    await speaker.speak(stream("Un buco."))
    await speaker.speak(stream("È nero."))
    await asyncio.sleep(0.6)
    assert heard == [("Un buco.", 0), ("Un buco.", 1), ("È nero.", 0), ("È nero.", 1)]


async def test_nobody_follows_the_words_and_the_times_are_not_asked() -> None:
    asked: list[bool] = []

    class Synth(TimedSynth):
        def stream(self, text: str, hear=None):
            asked.append(hear is not None)
            return super().stream(text, hear)

    await StreamingSpeaker(Synth(pieces=1), FakePlayer()).speak(stream("Uno."))
    assert asked == [False]


async def test_whoever_follows_the_words_never_stops_the_voice(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def broken(_text: str, _at: int, _ahead: str) -> None:
        raise RuntimeError("the graphics is gone")

    speaker = StreamingSpeaker(TimedSynth(pieces=1), FakePlayer())
    speaker.on_word = broken
    await speaker.speak(stream("Uno. Due."))
    await asyncio.sleep(0.05)
    assert speaker.played == ["Uno.", "Due."]
    assert "the graphics is gone" in caplog.text


async def test_the_words_of_a_sentence_cut_short_are_not_told() -> None:
    speaker = StreamingSpeaker(TimedSynth(pieces=1), RealTimePlayer())  # half a second made
    heard = await words_of(speaker, "Un buco nerissimo e lontano.")
    assert [at for _, _, at, _ in heard] == [0, 1]
    await asyncio.sleep(0.1)
    assert not speaker._telling  # and nobody waits for them


async def test_a_voice_that_fails_leaves_nobody_waiting_for_its_words() -> None:
    class Broken(TimedSynth):
        def stream(self, text: str, hear=None):
            yield next(super().stream(text, hear))
            raise RuntimeError("the voice is gone")

    speaker = StreamingSpeaker(Broken(), RealTimePlayer())
    speaker.on_word = lambda *_: None
    with pytest.raises(RuntimeError, match="the voice is gone"):
        await speaker.speak(stream("Un buco nerissimo."))
    await asyncio.sleep(0.7)
    assert not speaker._telling

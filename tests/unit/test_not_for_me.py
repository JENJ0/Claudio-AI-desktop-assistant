"""The permissive filter: a phrase that may be for somebody else goes to Claude with a note, and
Claude may answer with silence. What is silenced leaves no trace in the conversation."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx2
import pytest

from claudio.app import Assistant, State
from claudio.brain.claude import ClaudeBrain
from claudio.brain.prompts import MAYBE_OTHERS, SILENT_MARK
from claudio.chat.store import ChatStore
from claudio.config import ClaudeSettings, NoiseSettings
from claudio.cost.pricing import Pricing, load_pricing
from claudio.intake import ANYWHERE, Hearing
from claudio.protocols import CUT_SHORT
from claudio.tts.sentence_splitter import split_stream
from tests.unit.test_app import FakeStt
from tests.unit.test_claude_brain import ScriptedClient, ScriptedStream, ask, brain
from tests.unit.test_conversation import barge
from tests.unit.test_cost import PRICES, tracker
from tests.unit.test_name_anywhere import heard_at_rest, loud, pause, resting  # noqa: F401
from tests.unit.test_pc_tools import (  # noqa: F401  (home, desk and tools are fixtures)
    FakeDesktop,
    acting_brain,
    desk,
    home,
    tools,
    use,
)
from tests.unit.test_session import WINDOW_S, Room, outcomes, setup, then_say

FOR_OTHERS = "cosa mangiamo stasera?"  # looks like a request, said to somebody else
SILENCE = ([SILENT_MARK], "end_turn", [])
_END: tuple[str, list[Any], dict[str, int]] = ("end_turn", [], {"input_tokens": 1})


@pytest.fixture(scope="module")
def pricing() -> Pricing:
    return load_pricing(PRICES)


# --- what Claude is told ------------------------------------------------------------------------


async def unnamed(b: ClaudeBrain, text: str = FOR_OTHERS) -> str:
    b.heard(Hearing(addressed=False, maybe_others=True))
    return await ask(b, text)


def last_message(client: ScriptedClient) -> str:
    return client.calls[-1]["messages"][-1]["content"]


async def test_the_note_is_a_field_of_the_tag(pricing: Pricing) -> None:
    client = ScriptedClient(*[(["Pasta."], "end_turn", [])] * 3)
    b = brain(pricing, client, tell_time=True)

    await unnamed(b)
    assert last_message(client).endswith(f" | {MAYBE_OTHERS}] {FOR_OTHERS}")
    b.heard(Hearing(unsure=True, alternatives=("cosa mangi?",), maybe_others=True))
    await ask(b, FOR_OTHERS)
    assert '| unsure: "cosa mangi?"' in last_message(client) and MAYBE_OTHERS in last_message(
        client
    )
    await ask(b, "che ne dici?")  # the note was for that phrase alone
    assert MAYBE_OTHERS not in last_message(client)


async def test_the_system_prompt_is_unchanged(pricing: Pricing) -> None:
    """The note travels with the phrase: what the cache holds has the same bytes with it."""
    client = ScriptedClient(*[(["Pasta."], "end_turn", [])] * 2)
    b = brain(pricing, client)

    await ask(b, "che ne dici?")
    await unnamed(b)

    with_note, without = client.calls[1], client.calls[0]
    assert with_note["system"] == without["system"]
    assert SILENT_MARK not in str(with_note["system"])


# --- Claude's silence -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "chunks",
    [
        [SILENT_MARK],
        list(SILENT_MARK),
        ["\n", "**[Sil", "enzio]**\n"],
        [SILENT_MARK, " Parlavi con ", "un altro."],
    ],
    ids=["whole", "a letter at a time", "dressed up", "with words after it"],
)
async def test_the_mark_is_never_said(pricing: Pricing, chunks: list[str]) -> None:
    b = brain(pricing, ScriptedClient((chunks, "end_turn", [])))

    assert (await unnamed(b)).strip() == ""
    assert b.last_call["silent"] is True


@pytest.mark.parametrize(
    "chunks", [["Pasta. [silen", "zio] O riso."], ["Pasta. [silenzio] O riso."]]
)
async def test_the_mark_after_words_is_only_removed(pricing: Pricing, chunks: list[str]) -> None:
    client = ScriptedClient((chunks, "end_turn", []), (["Va bene."], "end_turn", []))
    b = brain(pricing, client)

    assert await unnamed(b) == "Pasta.  O riso."
    assert "silent" not in b.last_call
    await ask(b, "allora riso")
    assert len(client.calls[1]["messages"]) == 3  # the reply is in the history


async def test_other_brackets_are_text(pricing: Pricing) -> None:
    b = brain(pricing, ScriptedClient((["[sil", "enzioso] è un aggettivo."], "end_turn", [])))

    assert await unnamed(b) == "[silenzioso] è un aggettivo."


async def test_a_request_said_to_claudio_is_never_silenced(
    pricing: Pricing,
    tools,  # noqa: F811
    desk: FakeDesktop,  # noqa: F811
) -> None:
    """Without the note the mark means nothing: it is not said, and the rest goes on."""
    client = ScriptedClient(
        ([SILENT_MARK], "tool_use", [use("open_app", name="spotify")]),
        (["Aperto."], "end_turn", []),
    )
    b = acting_brain(pricing, client, tools)

    assert (await ask(b, "Claudio, apri Spotify")).strip() == "Aperto."
    assert ("launch", "Spotify") in desk.done and "silent" not in b.last_call


async def test_a_silent_reply_runs_no_tool(
    pricing: Pricing,
    tools,  # noqa: F811
    desk: FakeDesktop,  # noqa: F811
) -> None:
    client = ScriptedClient(([SILENT_MARK], "tool_use", [use("open_app", name="spotify")]))
    b = acting_brain(pricing, client, tools)

    assert await unnamed(b, "apri Spotify") == ""
    assert desk.done == [] and b.last_call["silent"] is True
    assert len(client.calls) == 1 and "tools" not in b.last_call


async def test_a_silent_reply_asks_nothing(
    pricing: Pricing,
    tools,  # noqa: F811
    desk: FakeDesktop,  # noqa: F811
) -> None:
    client = ScriptedClient(([SILENT_MARK], "tool_use", [use("close_app", name="youtube")]))
    b = acting_brain(pricing, client, tools)

    assert await unnamed(b, "chiudi YouTube") == ""
    assert not b.awaiting and desk.done == []


async def test_after_an_action_the_mark_is_only_removed(
    pricing: Pricing,
    tools,  # noqa: F811
    desk: FakeDesktop,  # noqa: F811
) -> None:
    """Something was done: the conversation must know it, whatever Claude writes next."""
    client = ScriptedClient(
        ([], "tool_use", [use("open_app", name="spotify")]), SILENCE, (["Sì."], "end_turn", [])
    )
    b = acting_brain(pricing, client, tools)

    assert (await unnamed(b, "apri Spotify")).strip() == ""
    assert ("launch", "Spotify") in desk.done and "silent" not in b.last_call
    await ask(b, "l'hai aperto?")
    assert "open_app ok" in client.calls[-1]["messages"][1]["content"]


@pytest.mark.parametrize("stop", ["max_tokens", "refusal"])
async def test_no_closing_sentence_follows_the_mark(pricing: Pricing, stop: str) -> None:
    b = brain(pricing, ScriptedClient(([SILENT_MARK], stop, [])))

    assert (await unnamed(b)).strip() == "" and b.last_call["silent"] is True


class Broken(ScriptedStream):
    async def get_final_message(self) -> Any:
        raise httpx2.ReadError("broken after the mark")


async def test_a_stream_broken_after_the_mark_stays_silent(pricing: Pricing) -> None:
    client = ScriptedClient(SILENCE)
    client.stream = lambda **p: client.calls.append(p) or Broken([SILENT_MARK], "end_turn", [], {})
    b = brain(pricing, client)
    b.heard(Hearing(maybe_others=True))

    said = [s async for s in split_stream(b.ask(FOR_OTHERS), 100)]

    assert said == [] and len(client.calls) == 1  # nothing said, nothing asked twice
    assert b.last_call["silent"] is True


async def test_a_reply_retried_after_a_broken_stream_may_still_be_silent(pricing: Pricing) -> None:
    client = ScriptedClient(SILENCE)
    streams = [
        Broken([], "end_turn", [], {"input_tokens": 1}),
        ScriptedStream([SILENT_MARK], *_END),
    ]
    client.stream = lambda **p: client.calls.append(p) or streams.pop(0)
    b = brain(pricing, client)
    b.heard(Hearing(maybe_others=True))

    assert "".join([c async for c in b.ask(FOR_OTHERS)]).replace(CUT_SHORT, "") == ""
    assert b.last_call["silent"] is True


async def test_a_silent_reply_is_paid_for(pricing: Pricing) -> None:
    b = brain(pricing, ScriptedClient(SILENCE))

    await unnamed(b)

    assert b.last_call["cost"] == pytest.approx(b.tracker.spent_today()) and b.last_call["cost"] > 0


async def test_a_silent_reply_stays_out_of_the_history(pricing: Pricing) -> None:
    client = ScriptedClient(SILENCE, (["Le dieci."], "end_turn", []))
    b = brain(pricing, client)

    await unnamed(b)
    await ask(b, "che ore sono?")

    assert client.calls[1]["messages"] == [{"role": "user", "content": "che ore sono?"}]


async def test_a_silent_reply_stopped_at_its_end_stays_out_of_the_history(pricing: Pricing) -> None:
    """ "Basta" just after the mark: the turn is no cut reply to go back to."""
    client = ScriptedClient(SILENCE, (["Le dieci."], "end_turn", []))
    waits = asyncio.Event()

    class Endless(ScriptedStream):
        async def get_final_message(self) -> Any:
            waits.set()
            await asyncio.Event().wait()

    script = client.stream
    client.stream = lambda **p: client.calls.append(p) or Endless([SILENT_MARK], *_END)
    b = brain(pricing, client)
    reply = asyncio.create_task(unnamed(b))
    await waits.wait()
    reply.cancel()
    await asyncio.gather(reply, return_exceptions=True)
    client.stream, client.replies = script, client.replies[1:]

    await ask(b, "che ore sono?")

    assert client.calls[1]["messages"] == [{"role": "user", "content": "che ore sono?"}]


# --- the whole assistant --------------------------------------------------------------------------


class Gated(ScriptedClient):
    """Claude's answers, once `open` is set."""

    def __init__(self, *replies: tuple[list[str], str, list[Any]]) -> None:
        super().__init__(*replies)
        self.open = asyncio.Event()
        self.open.set()

    def stream(self, **params: Any) -> ScriptedStream:
        reply, gate = super().stream(**params), self.open

        class Waiting(ScriptedStream):
            async def __aenter__(self) -> ScriptedStream:
                await gate.wait()
                return self

        return Waiting(reply.chunks, reply.stop, reply.content, reply.usage)

    @property
    def noted(self) -> list[bool]:
        """Whether each request went with the note."""
        return [MAYBE_OTHERS in c["messages"][-1]["content"] for c in self.calls]


def with_claude(assistant: Assistant, client: Any, pricing: Pricing) -> ClaudeBrain:
    """The real brain behind the assistant's responder, wired as in __main__."""
    b = ClaudeBrain(
        client, tracker(pricing, 1.0), ClaudeSettings(tell_time=False), clock=assistant.clock
    )
    r = assistant.responder
    r.fallback, r.fallback_info, r.fallback_heard = b.ask, lambda: b.last_call, b.heard
    r.fallback_cut, r.fallback_stop, r.fallback_note = b.reply_cut, b.stop_acting, b.note_local
    assistant.on_heard = r.heard
    assistant.intake.claude_min_words = 3
    return b


def says(*texts: str) -> list[tuple[list[str], str, list[Any]]]:
    return [([t], "end_turn", []) for t in texts]


def then_each(room: Room, stt: FakeStt, n: int):
    """`n` phrases, each one once CLAUDIO listens and the last one was dealt with."""
    assistant = room.assistant

    async def part():
        for heard in range(1, n + 1):
            async for f in room.quiet(
                lambda n=heard: assistant.state is State.LISTENING and len(stt.heard) == n
            ):
                yield f
            async for f in room.until(room.now + 0.4):
                yield f
            async for f in room.say():
                yield f
            async for f in room.quiet(lambda n=heard: len(stt.heard) == n + 1):
                yield f

    return part


@pytest.mark.parametrize(
    ("texts", "replies", "noted"),
    [
        (["che ore sono", FOR_OTHERS], ["Pasta."], [True]),
        (["che ore sono", "Claudio, cosa mangiamo?"], ["Pasta."], [False]),
        (["che ore sono", "cosa mangiamo stasera, Claudio?"], ["Pasta."], [False]),
        (["che ore sono", "Claudio.", FOR_OTHERS], ["Pasta."], [False]),
        (["scrivi una poesia", "sul mare"], ["Che tema vuoi?", "Onde."], [False, False]),
        (["scrivi una poesia", FOR_OTHERS], ["Onde.", "Pasta."], [False, True]),
    ],
    ids=["no name", "name", "name at the end", "after the name", "an answer", "after a reply"],
)
async def test_the_note_travels_only_with_unnamed_phrases(
    fake_vad, vad_settings, make_frames, matcher, pricing, texts, replies, noted
) -> None:
    stt, client = FakeStt(texts), Gated(*says(*replies))
    room, assistant, _, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, [], stt=stt, window_s=8.0
    )
    with_claude(assistant, client, pricing)

    await room.run(
        pause(room, 240), room.say, then_each(room, stt, len(texts) - 1),
        room.quiet(lambda: assistant.state is State.IDLE),
    )  # fmt: skip

    assert client.noted == noted


async def test_no_note_while_an_action_waits(
    fake_vad, vad_settings, make_frames, matcher, pricing
) -> None:
    """The answer window went by in silence: the action still waits when another request comes."""
    room, assistant, _, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["chiudi la finestra", FOR_OTHERS],
        window_s=10.0,
    )  # fmt: skip
    client = Gated(*says("Pasta."))
    with_claude(assistant, client, pricing)

    await room.run(room.first_request(), room.rows(2), then_say(room, 0.4, 2))

    assert client.noted == [False] and room.rec.closed == []


async def test_a_phrase_at_rest_goes_with_the_note(resting, pricing) -> None:  # noqa: F811
    text = "Ho detto a Claudio di aprire la porta."
    it = resting([text], [text])
    client = Gated(*says("Quale porta?"))
    with_claude(it.assistant, client, pricing)

    await it.room.run(pause(it.room), it.room.say(), it.room.rows(1))

    assert client.noted == [True]
    assert outcomes(it.assistant) == ["ok"]  # in doubt Claude answered: a request like any other


async def test_no_note_after_the_name_alone_at_rest(resting, pricing) -> None:  # noqa: F811
    it = resting(["Claudio."], [FOR_OTHERS], window_s=3.0)
    client = Gated(*says("Pasta."))
    with_claude(it.assistant, client, pricing)

    async def request():
        async for f in it.room.quiet(lambda: it.assistant.state is State.LISTENING):
            yield f
        async for f in it.room.until(it.room.now + 0.4):
            yield f
        async for f in it.room.say():
            yield f

    await it.room.run(pause(it.room), it.room.say(), request, it.room.rows(1))

    assert client.noted == [False]


async def test_after_a_phrase_for_others_claude_needs_the_name(
    fake_vad, vad_settings, make_frames, matcher, pricing
) -> None:
    """the user's card, 22/12: with a video on, 25 phrases of it went to Claude, who answered 10 of
    them, and each answer opened the session again. After the first one met with silence only the
    name, or a command he knows, is heard; the name puts things back."""
    texts = [
        "che ore sono",
        FOR_OTHERS,  # Claude: not for me
        "cosa facciamo adesso noi due?",  # the video goes on: not even asked
        "alza il volume",
        "Claudio, cosa mangiamo?",
        "e per dolce cosa prendiamo?",
    ]
    stt, client = FakeStt(texts), Gated(SILENCE, *says("Pasta.", "Torta."))
    room, assistant, _, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, [], stt=stt, window_s=30.0
    )
    with_claude(assistant, client, pricing)
    name_only: list[bool] = []

    async def note():
        name_only.append(assistant.name_only)
        return
        yield

    await room.run(
        pause(room, 240), room.say, room.rows(1), note,
        then_say(room, 0.4, 1), note, then_say(room, 0.4, 2), then_say(room, 0.4, 3), note,
        then_say(room, 0.4, 4), note, then_say(room, 0.4, 5),
    )  # fmt: skip

    assert outcomes(assistant) == ["ok", "not_for_me", "conversation_end", "ok", "ok", "ok"]
    assert [row.get("reply") for row in list(assistant.history)[4:6]] == ["Pasta.", "Torta."]
    assert len(client.noted) == 3  # the first for others, and the two after the name
    assert name_only == [False, True, True, False]


async def test_a_dropped_phrase_with_the_name_does_not_call_him(
    fake_vad, vad_settings, make_frames, matcher, pricing
) -> None:
    """22/12 22:06:39: Whisper wrote "Ehi Claudio, che ore sono?", its own prompt, on a video."""
    copied = "Claudio, uno due tre quattro cinque sei"  # too many words for 640 ms
    stt = FakeStt(["che ore sono", FOR_OTHERS, copied, "e per dolce cosa prendiamo?"])
    stt.last_prompt = copied
    client = Gated(SILENCE, *says("Torta."))
    room, assistant, _, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, [], stt=stt, window_s=30.0
    )
    with_claude(assistant, client, pricing)
    assistant.intake.noise = NoiseSettings()

    await room.run(
        pause(room, 240), room.say, room.rows(1),
        then_say(room, 0.4, 1), then_say(room, 0.4, 2), then_say(room, 0.4, 3),
    )  # fmt: skip

    assert outcomes(assistant) == ["ok", "not_for_me", "noise", "conversation_end"]
    assert assistant.name_only and len(client.noted) == 1


async def test_after_a_typed_message_his_spoken_answer_needs_no_name(
    fake_vad, vad_settings, make_frames, matcher, pricing
) -> None:
    client = Gated(SILENCE, *says("Che tema vuoi?", "Onde."))
    room, assistant, _, _ = setup(
        fake_vad, vad_settings, make_frames, matcher,
        ["che ore sono", FOR_OTHERS, "sul mare"], window_s=30.0,
    )  # fmt: skip
    with_claude(assistant, client, pricing)

    async def typed():
        task = asyncio.create_task(assistant.handle_typed("scrivimi una poesia"))
        async for f in room.quiet(task.done):
            yield f

    await room.run(room.first_request(), then_say(room, 0.4, 1), typed, then_say(room, 0.4, 3))

    assert outcomes(assistant) == ["ok", "not_for_me", "ok", "ok"]
    assert assistant.history[3]["reply"] == "Onde."


async def test_the_name_is_needed_only_until_the_session_ends(
    fake_vad, vad_settings, make_frames, matcher, pricing
) -> None:
    room, assistant, _, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono", FOR_OTHERS], window_s=4.0
    )
    with_claude(assistant, Gated(SILENCE), pricing)

    await room.run(room.first_request(), then_say(room, 1.0, 1), room.rows(3))

    assert outcomes(assistant)[-1] == "timeout" and not assistant.name_only


async def test_a_silent_reply_does_not_move_the_session_end(
    fake_vad, vad_settings, make_frames, matcher, pricing
) -> None:
    room, assistant, speaker, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono", FOR_OTHERS], window_s=4.0
    )
    with_claude(assistant, Gated(SILENCE), pricing)
    told: list[float] = []
    assistant.subscribe_session(told.append)
    beeps: list[str] = []

    async def note():
        beeps.extend(speaker.beeps)
        return
        yield

    await room.run(room.first_request(), then_say(room, 1.0, 1), note, room.rows(3))

    assert outcomes(assistant) == ["ok", "not_for_me", "timeout"]
    assert room.rows_at[2] - room.rows_at[0] <= 4.2  # the first reply's window
    assert told == [4.0, 0.0]
    assert beeps == ["wake"]  # nothing for the phrase said to others
    assert speaker.beeps == ["wake", "cancel"]
    assert [s for s in speaker.spoken if s] == ["Sono le 14 e 5."]


async def test_a_session_that_ends_while_claude_decides_closes_as_ever(
    fake_vad, vad_settings, make_frames, matcher, pricing
) -> None:
    room, assistant, speaker, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, ["che ore sono", FOR_OTHERS]
    )
    client = Gated(SILENCE)
    with_claude(assistant, client, pricing)
    client.open.clear()

    async def late():
        async for f in room.until(room.rows_at[0] + 0.6):
            yield f
        async for f in room.say():
            yield f
        async for f in room.until(room.rows_at[0] + WINDOW_S + 1.0):
            yield f
        client.open.set()

    await room.run(room.first_request(), late, room.rows(3))

    assert outcomes(assistant) == ["ok", "not_for_me", "timeout"]
    assert speaker.beeps == ["wake", "cancel"] and assistant.state is State.IDLE


async def test_a_silent_reply_at_rest_opens_no_session(resting, pricing) -> None:  # noqa: F811
    text = "Ho detto a Claudio di aprire la porta."
    it = resting([text], [text])
    with_claude(it.assistant, Gated(SILENCE), pricing)
    told: list[float] = []
    it.assistant.subscribe_session(told.append)

    await it.room.run(pause(it.room), it.room.say(), it.room.rows(1), pause(it.room, 1200))

    (row,) = it.assistant.history
    assert (row["outcome"], row["wake_word"]) == ("not_for_me", ANYWHERE)
    assert it.speaker.beeps == []
    assert told == [] and it.assistant.state is State.IDLE
    assert it.assistant._task.exception() is None


@pytest.mark.parametrize("listens_over", [False, True])
async def test_a_request_begun_while_claude_decides_is_heard_whole(
    fake_vad, vad_settings, make_frames, matcher, pricing, listens_over: bool
) -> None:
    """Claude takes seconds, not Whisper's 0.3 s: what is said meanwhile is not lost."""
    stt = FakeStt(["che ore sono", FOR_OTHERS, "ripeti"])
    room, assistant, speaker, _ = setup(
        fake_vad, vad_settings, make_frames, matcher, [], stt=stt, window_s=8.0,
        barge_in=barge(vad_settings, []) if listens_over else None,
    )  # fmt: skip
    client = Gated(SILENCE)
    with_claude(assistant, client, pricing)
    client.open.clear()

    async def over_the_thinking():
        async for f in room.until(room.now + 0.4):
            yield f
        async for f in room.say():
            yield f
        async for f in room.quiet(lambda: bool(client.calls)):
            yield f
        async for f in room.until(room.now + 1.0):
            yield f
        for i, f in enumerate(room.make_frames("speech", 640)):
            if i == 4:
                client.open.set()
            yield f

    await room.run(room.first_request(), over_the_thinking, room.rows(3))

    assert outcomes(assistant)[:3] == ["ok", "not_for_me", "ok"]
    assert loud(stt.heard[2]) == loud(*room.make_frames("speech", 640))
    assert [s for s in speaker.spoken if s] == ["Sono le 14 e 5.", "Sono le 14 e 5."]


async def test_a_silent_reply_stays_out_of_history_and_chat(
    fake_vad, vad_settings, make_frames, matcher, pricing, tmp_path: Path
) -> None:
    room, assistant, _, _ = setup(
        fake_vad, vad_settings, make_frames, matcher,
        ["che ore sono", FOR_OTHERS, "Claudio, dimmi una città"], window_s=8.0,
    )  # fmt: skip
    client = Gated(SILENCE, *says("Roma."))
    with_claude(assistant, client, pricing)

    await room.run(room.first_request(), then_say(room, 0.4, 1), then_say(room, 0.4, 2))
    store = ChatStore(tmp_path / "chat.db", "s")
    for row in assistant.history:
        store.add(row)

    assert assistant.history[1]["cost"] > 0  # paid for all the same
    said = [m["text"] for m in store.messages()]
    assert said == ["che ore sono", "Sono le 14 e 5.", "Claudio, dimmi una città", "Roma."]
    assert FOR_OTHERS not in str(client.calls[1]["messages"])


async def test_basta_over_a_phrase_for_others_is_not_in_the_chat(tmp_path: Path) -> None:
    """The row ended another way ("basta" came), but Claude had already chosen silence."""
    store = ChatStore(tmp_path / "chat.db", "s")

    store.add({"text": FOR_OTHERS, "outcome": "stopped", "silent": True, "reply": ""})

    assert store.messages() == []


async def test_a_phrase_dropped_in_the_session_is_not_in_the_chat(
    fake_vad, vad_settings, make_frames, matcher, tmp_path: Path
) -> None:
    """The TV with the session open: the metrics keep the row, the chat's archive does not."""
    room, assistant, _, _ = setup(
        fake_vad, vad_settings, make_frames, matcher,
        ["che ore sono", "e poi gli ho detto di no"], window_s=8.0,
    )  # fmt: skip

    await room.run(room.first_request(), then_say(room, 0.4, 1))
    store = ChatStore(tmp_path / "chat.db", "s")
    for row in assistant.history:
        store.add(row)

    assert assistant.history[1]["text"] == "e poi gli ho detto di no"
    assert [m["text"] for m in store.messages()] == ["che ore sono", "Sono le 14 e 5."]

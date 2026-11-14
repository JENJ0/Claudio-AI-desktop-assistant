"""Claude as the fallback of the local router (v0.2.0): streaming, budget, errors, history."""

from __future__ import annotations

import asyncio
import json
import ssl
import sys
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any, NamedTuple

import anthropic
import httpx2
import pytest

from claudio.app import Assistant, addressed_to_claudio
from claudio.brain.claude import (
    CUT_BEFORE_NOTE,
    CUT_NOTE,
    LOCAL_NOTE,
    ClaudeBrain,
    StreamEnd,
    stream_end,
)
from claudio.brain.prompts import ASK_SONNET_TOOL, OFFER, SYSTEM_PROMPT
from claudio.config import ClaudeSettings
from claudio.cost.pricing import Pricing, Usage, load_pricing
from claudio.intake import Hearing
from claudio.protocols import CUT_SHORT
from claudio.router.actions import ActionRunner
from claudio.router.matcher import CommandMatcher
from claudio.router.responder import LocalResponder
from claudio.tts.sentence_splitter import split_stream
from tests.unit.test_actions import Recorder
from tests.unit.test_app import FakeSpeaker, run_frames
from tests.unit.test_app_verify_closed_list import request
from tests.unit.test_app_verify_closed_list import setup as setup_closed_list
from tests.unit.test_conversation import LongSpeaker, barge, speak_over, talk
from tests.unit.test_conversation import build as build_conversation
from tests.unit.test_cost import PRICES, tracker


@pytest.fixture(scope="module")
def pricing() -> Pricing:
    return load_pricing(PRICES)


USAGE = {"input_tokens": 400, "output_tokens": 30, "cache_read_input_tokens": 0}


class FakeStream:
    def __init__(
        self, chunks: list[str], usage: dict[str, int], stop: str, error: Exception | None
    ):
        self.chunks = chunks
        self.usage = usage
        self.stop = stop
        self.error = error
        self.sent = 0

    async def __aenter__(self) -> FakeStream:
        if self.error is not None:
            raise self.error
        return self

    async def __aexit__(self, *exc: Any) -> None:
        return None

    @property
    def text_stream(self) -> AsyncIterator[str]:
        async def gen() -> AsyncIterator[str]:
            for chunk in self.chunks:
                self.sent += 1
                yield chunk
                await asyncio.sleep(0)

        return gen()

    @property
    def current_message_snapshot(self) -> Any:
        # As the API: input counted at message_start, output only at the end.
        return SimpleNamespace(usage={"input_tokens": self.usage["input_tokens"]})

    async def get_final_message(self) -> Any:
        return SimpleNamespace(usage=self.usage, stop_reason=self.stop)


class FakeClient:
    def __init__(
        self,
        chunks: list[str] | None = None,
        usage: dict[str, int] | None = None,
        stop: str = "end_turn",
        error: Exception | None = None,
    ):
        self.chunks = chunks if chunks is not None else ["Roma è la ", "capitale d'Italia."]
        self.usage = usage or USAGE
        self.stop = stop
        self.error = error
        self.calls: list[dict[str, Any]] = []
        self.messages = self

    def stream(self, **params: Any) -> FakeStream:
        self.calls.append(params)
        return FakeStream(self.chunks, self.usage, self.stop, self.error)


class Monotonic:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def brain(pricing: Pricing, client: Any, budget: float = 1.0, **settings: Any) -> ClaudeBrain:
    settings.setdefault("tell_time", False)  # the time tag has its own test
    return ClaudeBrain(
        client, tracker(pricing, budget), ClaudeSettings(**settings), clock=Monotonic()
    )


async def ask(b: ClaudeBrain, text: str) -> str:
    return "".join([c async for c in b.ask(text)])


def cached(system: str) -> list[dict[str, Any]]:
    return [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]


async def test_streams_the_reply_and_records_the_cost(pricing: Pricing) -> None:
    client = FakeClient()
    b = brain(pricing, client)
    assert await ask(b, "qual è la capitale d'Italia") == "Roma è la capitale d'Italia."
    params = client.calls[0]
    assert params["model"] == "claude-haiku-5-5" and params["max_tokens"] == 300
    assert params["system"] == cached(SYSTEM_PROMPT)  # tools + system: always read back
    assert params["thinking"] == {"type": "disabled"}
    assert params["output_config"] == {"effort": "low"}
    assert params["messages"] == [{"role": "user", "content": "qual è la capitale d'Italia"}]
    assert b.tracker.calls_today() == 1
    # 400 x 0.10 + 30 x 0.50 per million
    assert b.tracker.spent_today() == pytest.approx(0.000055)
    assert b.last_call["model"] == "claude-haiku-5-5" and b.last_call["output_tokens"] == 30


class TimedStream(FakeStream):
    """The API's timeline on a fake clock: headers after `open_s`, first word `first_s`
    later, the end `rest_s` after that."""

    def __init__(self, clock: Monotonic, open_s: float, first_s: float, rest_s: float):
        super().__init__(["Roma.", " Capitale."], USAGE, "end_turn", None)
        self.clock, self.open_s, self.first_s, self.rest_s = clock, open_s, first_s, rest_s

    async def __aenter__(self) -> TimedStream:
        self.clock.t += self.open_s
        return self

    @property
    def text_stream(self) -> AsyncIterator[str]:
        async def gen() -> AsyncIterator[str]:
            self.clock.t += self.first_s
            for chunk in self.chunks:
                yield chunk
            self.clock.t += self.rest_s

        return gen()


async def test_each_call_logs_headers_first_word_and_end(
    pricing: Pricing, caplog: pytest.LogCaptureFixture
) -> None:
    """IT-1 5.2: first token, first word and end of every call, and the network alone (the
    warm-up's round trip, no model) for the request after it."""
    client = ScriptedClient()
    b = brain(pricing, client)
    clock = b.clock
    assert isinstance(clock, Monotonic)

    async def retrieve(model: str) -> Any:
        clock.t += 0.22
        return SimpleNamespace(id=model)

    client.models = SimpleNamespace(retrieve=retrieve)
    client.stream = lambda **params: TimedStream(clock, 0.5, 0.07, 0.2)  # type: ignore[method-assign]
    b.warm_up()
    await asyncio.gather(*b._warming)
    with caplog.at_level("INFO", logger="claudio.brain.claude"):
        assert await ask(b, "capitale d'Italia") == "Roma. Capitale."
    assert b.last_call["claude_calls"] == [
        {"model": "claude-haiku-5-5", "ttft_ms": 500, "word_ms": 570, "total_ms": 770}
    ]
    assert b.last_call["api_rtt_ms"] == 220 and b.last_call["claude_first_ms"] == 570
    assert b.last_call["api_rtt_new_connection"]  # the first one opens the connection
    assert "primo token 500 ms, prima parola 570 ms, fine 770 ms" in caplog.text
    await ask(b, "e della Francia?")  # no new warm-up: no network figure
    assert "api_rtt_ms" not in b.last_call


async def test_a_round_trip_is_only_given_to_its_own_request(pricing: Pricing) -> None:
    """Review of 5.2: a warm-up still running when the request goes out is not reported
    with the next request, and one from a wake word long ago (a local command) is not
    reported with a later Claude request."""
    client = ScriptedClient(*[(["Ok."], "end_turn", [])] * 3)
    b = brain(pricing, client)
    clock = b.clock
    assert isinstance(clock, Monotonic)
    gate = asyncio.Event()

    async def retrieve(model: str) -> Any:
        await gate.wait()
        clock.t += 0.9
        return SimpleNamespace(id=model)

    client.models = SimpleNamespace(retrieve=retrieve)
    b.warm_up()
    await asyncio.sleep(0)
    clock.t += 0.5
    await ask(b, "ciao")  # asked while the warm-up is still on its way
    gate.set()
    await asyncio.gather(*b._warming)
    await ask(b, "e poi?")
    assert "api_rtt_ms" not in b.last_call
    clock.t += 100  # a wake word answered by the router: warm-up, no Claude request
    b.warm_up()
    await asyncio.gather(*b._warming)
    clock.t += 60
    await ask(b, "che tempo fa?")
    assert "api_rtt_ms" not in b.last_call


async def test_markdown_never_reaches_the_voice(pricing: Pricing) -> None:
    b = brain(pricing, FakeClient(["**Roma**", " è `bella`"]))
    assert await ask(b, "dimmi una città") == "Roma è bella"


async def test_thinking_on_when_configured(pricing: Pricing) -> None:
    client = FakeClient()
    await ask(brain(pricing, client, thinking=True, effort="medium"), "ciao come va")
    assert "thinking" not in client.calls[0]
    assert client.calls[0]["output_config"] == {"effort": "medium"}


async def test_history_is_sent_back_and_trimmed(pricing: Pricing) -> None:
    client = FakeClient(["Risposta."])
    b = brain(pricing, client, history_turns=2)
    for q in ("uno", "due", "tre"):
        await ask(b, q)
    sent = [m["content"] for m in client.calls[-1]["messages"]]
    assert sent == ["uno", "Risposta.", "due", "Risposta.", "tre"]
    await ask(b, "quattro")
    assert client.calls[-1]["messages"][0]["content"] == "due"


async def test_history_starts_over_after_a_long_silence(pricing: Pricing) -> None:
    client = FakeClient(["Ok."])
    b = brain(pricing, client, history_reset_s=300)
    await ask(b, "prima domanda")
    b.clock.t += 301  # type: ignore[attr-defined]
    await ask(b, "seconda domanda")
    assert client.calls[-1]["messages"] == [{"role": "user", "content": "seconda domanda"}]


async def test_no_history_when_turned_off(pricing: Pricing) -> None:
    client = FakeClient(["Ok."])
    b = brain(pricing, client, history_turns=0)
    await ask(b, "uno")
    await ask(b, "due")
    assert len(client.calls[-1]["messages"]) == 1


async def test_without_clock_or_doubt_the_message_has_no_tag(pricing: Pricing) -> None:
    client = FakeClient(["Roma."])
    await ask(brain(pricing, client), "qual è la capitale d'Italia")
    assert client.calls[0]["messages"][-1]["content"] == "qual è la capitale d'Italia"


async def test_budget_blocked_sends_nothing(pricing: Pricing) -> None:
    client = FakeClient()
    b = brain(pricing, client, budget=0.0001)
    b.tracker.record("claude-haiku-5-5", Usage(1000, 0))
    assert "budget di oggi" in await ask(b, "chi era Dante")
    assert client.calls == []
    assert b.last_call == {"claude_error": "budget"}


async def test_budget_warning_is_said_once_before_the_reply(pricing: Pricing) -> None:
    client = FakeClient(["Ok."])
    b = brain(pricing, client, budget=0.001)
    b.tracker.record("claude-haiku-5-5", Usage(8500, 0))  # 85 % of the budget
    first = await ask(b, "domanda uno")
    assert first.startswith("Attenzione, hai usato il 85 per cento") and first.endswith("Ok.")
    assert await ask(b, "domanda due") == "Ok."


async def test_missing_key_says_where_it_goes(pricing: Pricing) -> None:
    b = brain(pricing, None)
    assert "punto env" in await ask(b, "chi era Dante")
    assert b.tracker.calls_today() == 0


REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (anthropic.APIConnectionError(request=REQUEST), "connessione"),
        (anthropic.APITimeoutError(request=REQUEST), "connessione"),
        (
            anthropic.AuthenticationError(
                "bad key", response=httpx2.Response(401, request=REQUEST), body=None
            ),
            "non è valida",
        ),
        (
            anthropic.InternalServerError(
                "overloaded", response=httpx2.Response(529, request=REQUEST), body=None
            ),
            "Riprova",
        ),
    ],
)
async def test_api_errors_become_one_sentence(
    pricing: Pricing, error: Exception, expected: str
) -> None:
    b = brain(pricing, FakeClient(error=error))
    assert expected in await ask(b, "chi era Dante")
    assert b.tracker.calls_today() == 0  # nothing reached the model


async def test_refusal_without_text_is_said(pricing: Pricing) -> None:
    b = brain(pricing, FakeClient([], stop="refusal"))
    assert await ask(b, "domanda") == "Su questo non posso aiutarti."
    assert b.tracker.calls_today() == 1  # the input was billed


CUT_STORY = ["C'era una volta un re. ", "Attraverso il bosco ", "arrivò al castello. Attra"]
CLOSING = " Mi fermo qui: se vuoi, continuo."


async def test_a_reply_cut_at_the_token_limit_ends_with_a_closing_sentence(
    pricing: Pricing,
) -> None:
    """30/10: Haiku stopped at the token limit inside "Attraverso" and Voice said "Attra". The
    marker tells the voice to drop the fragment; the closing sentence after it stays in the
    history, so "continua" makes sense to Claude."""
    b = brain(pricing, FakeClient(CUT_STORY, stop="max_tokens"))
    chunks = [c async for c in b.ask("raccontami una storia")]
    assert chunks[: len(CUT_STORY)] == CUT_STORY
    marker, closing = chunks[len(CUT_STORY) :]
    assert marker is CUT_SHORT and marker == ""  # found by identity, nothing when joined
    assert closing == CLOSING
    assert b.last_call["cut"] == "max_tokens"  # in metrics.jsonl
    assert b.tracker.calls_today() == 1
    assert b._history[-1] == ("raccontami una storia", "".join(CUT_STORY) + CLOSING)


async def test_a_finished_reply_has_no_marker(pricing: Pricing) -> None:
    b = brain(pricing, FakeClient(["Fine."]))
    assert [c async for c in b.ask("dimmi una cosa")] == ["Fine."]
    assert "cut" not in b.last_call


async def test_cut_short_still_counts_the_tokens(pricing: Pricing) -> None:
    """ "basta" while Claude speaks: the speaker closes the stream after the first sentence."""
    client = FakeClient(["Prima frase lunga. ", "Seconda frase. ", "Terza frase."])
    b = brain(pricing, client)
    stream = b.ask("raccontami una storia")
    first = await anext(stream)
    await stream.aclose()
    assert first == "Prima frase lunga. "
    assert b.tracker.calls_today() == 1
    assert b.last_call["input_tokens"] == 400
    assert b.last_call["output_tokens"] == len(first) // 3  # estimate from the text
    # A reply cut short stays as context, marked: "continua la storia" must know the story.
    assert list(b._history) == [
        ("raccontami una storia", f"Prima frase lunga. {CUT_NOTE}"),
    ]


# --- the responder: local first, Claude for the rest ---------------------------------


def hybrid(matcher: CommandMatcher, b: ClaudeBrain) -> LocalResponder:
    return LocalResponder(
        matcher,
        ActionRunner(Recorder().ctx()),
        fallback=b.ask,
        fallback_info=lambda: b.last_call,
    )


async def say(r: LocalResponder, text: str) -> str:
    return "".join([c async for c in r.respond(text)])


async def test_local_commands_never_call_claude(matcher: CommandMatcher, pricing: Pricing) -> None:
    client = FakeClient()
    r = hybrid(matcher, brain(pricing, client))
    await say(r, "che ore sono")
    assert client.calls == [] and r.last_route["route"] == "local"


async def test_unknown_goes_to_claude_and_can_be_repeated(
    matcher: CommandMatcher, pricing: Pricing
) -> None:
    client = FakeClient(["Dante Alighieri."])
    r = hybrid(matcher, brain(pricing, client))
    assert await say(r, "chi ha scritto la Divina Commedia") == "Dante Alighieri."
    route = r.last_route
    assert route["route"] == "claude" and route["model"] == "claude-haiku-5-5"
    assert route["cost"] > 0
    assert await say(r, "ripeti") == "Dante Alighieri."
    assert len(client.calls) == 1


async def test_paused_never_calls_claude(matcher: CommandMatcher, pricing: Pricing) -> None:
    client = FakeClient()
    r = hybrid(matcher, brain(pricing, client))
    r.actions.system.paused = True
    assert await say(r, "chi era Dante") == ""
    assert client.calls == []


# --- the assistant: conversation window and closed list with Claude --------------------


@pytest.mark.parametrize(
    ("text", "addressed"),
    [
        ("E quanto è alto?", True),
        ("Dimmi di più su di lui", True),
        ("Claudio, e la Francia", True),
        ("How tall is it?", True),
        ("e poi gli ho detto di no", False),
        ("ma che bella giornata oggi", False),
    ],
)
def test_addressed_to_claudio(text: str, addressed: bool) -> None:
    assert addressed_to_claudio(text) is addressed


def with_claude(assistant: Any, r: LocalResponder, b: ClaudeBrain) -> None:
    r.fallback = b.ask
    r.fallback_info = lambda: b.last_call
    assistant.intake.claude_min_words = 3


async def test_conversation_follow_up_goes_to_claude(
    fake_vad, vad_settings, make_frames, matcher, pricing
) -> None:
    client = FakeClient(["Risposta."])
    assistant, speaker, _, r = build_conversation(
        fake_vad, vad_settings, matcher, ["chi era Dante", "e dove è nato?", "boh"]
    )
    with_claude(assistant, r, brain(pricing, client))
    await talk(assistant, make_frames, speaker, requests=3)
    assert speaker.spoken == ["Risposta.", "Risposta."]  # "boh": too short, no call
    assert len(client.calls) == 2
    assert [row["outcome"] for row in assistant.history] == ["ok", "ok", "conversation_end"]
    assert assistant.history[0]["route"] == "claude"


class SentenceSpeaker(FakeSpeaker):
    """Keeps, over all replies, the sentences the voice started to say."""

    def __init__(self) -> None:
        super().__init__()
        self.sentences: list[str] = []

    async def _during_sentence(self) -> None:
        self.sentences.append(self.played[-1])


async def test_the_fragment_of_a_cut_reply_never_reaches_the_voice(
    fake_vad, vad_settings, make_frames, matcher, pricing
) -> None:
    """The marker crosses the responder, the drained stream and the app as it is (30/10)."""
    client = FakeClient(CUT_STORY, stop="max_tokens")
    speaker = SentenceSpeaker()
    assistant, _, _, r = build_conversation(
        fake_vad, vad_settings, matcher, ["raccontami una storia"], speaker=speaker
    )
    with_claude(assistant, r, brain(pricing, client))
    await talk(assistant, make_frames, speaker, requests=1)
    assert speaker.sentences == [
        "C'era una volta un re.",
        "Attraverso il bosco arrivò al castello.",
        CLOSING.strip(),
    ]
    row = assistant.history[0]
    # The row has what the voice said: the unfinished "Attra" is not in it.
    said = "".join(CUT_STORY).removesuffix("Attra") + CLOSING.strip()
    assert row["cut"] == "max_tokens" and row["reply"] == said


async def test_tv_in_the_window_costs_nothing(
    fake_vad, vad_settings, make_frames, matcher, pricing
) -> None:
    client = FakeClient(["Sono le 14."])
    assistant, speaker, _, r = build_conversation(
        fake_vad, vad_settings, matcher, ["che ore sono", "e poi gli ho detto di no"]
    )
    with_claude(assistant, r, brain(pricing, client))
    await talk(assistant, make_frames, speaker, requests=2)
    assert client.calls == []
    assert [row["outcome"] for row in assistant.history] == ["ok", "conversation_end"]


async def test_window_answers_everything_when_asked_to(
    fake_vad, vad_settings, make_frames, matcher, pricing
) -> None:
    """the user's choice (23/10): "La chat non funziona." is answered too, until "basta"."""
    client = FakeClient(["Vediamo."])
    assistant, speaker, _, r = build_conversation(
        fake_vad, vad_settings, matcher, ["che ore sono", "la chat non funziona", "boh"]
    )
    with_claude(assistant, r, brain(pricing, client))
    assistant.intake.only_addressed = False
    await talk(assistant, make_frames, speaker, requests=3)
    assert len(client.calls) == 1  # "boh" is still too short
    assert [row["outcome"] for row in assistant.history] == ["ok", "ok", "conversation_end"]


async def test_long_questions_skip_the_closed_list(fake_vad, vad_settings, make_frames) -> None:
    long = "Claudio quanto è distante la Luna dalla Terra"
    assistant, _, _, calls = setup_closed_list(fake_vad, vad_settings, long, ["apri chrome"])
    assistant.intake.closed_list_max_words = 5
    await run_frames(assistant, request(make_frames))
    assert calls == []
    short = "Claudio a prick roam"
    assistant, speaker, _, calls = setup_closed_list(fake_vad, vad_settings, short, ["apri chrome"])
    assistant.intake.closed_list_max_words = 5
    await run_frames(assistant, request(make_frames))
    assert calls == ["run"] and speaker.spoken == ["Apro Chrome."]


async def test_answer_to_claudes_question_needs_no_wake_word(
    fake_vad, vad_settings, make_frames, matcher, pricing
) -> None:
    """ "Da dove parti?" ... "Milano.": one word, but it is the answer."""
    client = FakeClient(["Da dove parti?"])
    assistant, speaker, _, r = build_conversation(
        fake_vad, vad_settings, matcher, ["quanto dista Napoli", "Milano."]
    )
    with_claude(assistant, r, brain(pricing, client))
    await talk(assistant, make_frames, speaker, requests=2)
    assert len(client.calls) == 2
    assert client.calls[1]["messages"][-1]["content"] == "Milano."
    assert assistant.history[0]["reply"] == "Da dove parti?"


# --- v0.2.2: Sonnet when needed, caching, the time, the early connection ----------------


class ScriptedStream(FakeStream):
    def __init__(self, chunks: list[str], stop: str, content: list[Any], usage: dict[str, int]):
        super().__init__(chunks, usage, stop, None)
        self.content = content

    async def get_final_message(self) -> Any:
        return SimpleNamespace(usage=self.usage, stop_reason=self.stop, content=self.content)


HANDOFF = [SimpleNamespace(type="tool_use", name="ask_sonnet", input={})]


class ScriptedClient:
    """One reply per call, in order: (chunks, stop reason, content blocks)."""

    def __init__(self, *replies: tuple[list[str], str, list[Any]]):
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []
        self.retrieved: list[str] = []
        self.messages = self
        self.models = SimpleNamespace(retrieve=self._retrieve)

    async def _retrieve(self, model: str) -> Any:
        self.retrieved.append(model)
        return SimpleNamespace(id=model)

    def stream(self, **params: Any) -> ScriptedStream:
        self.calls.append(params)
        chunks, stop, content = self.replies.pop(0)
        return ScriptedStream(chunks, stop, content, dict(USAGE))


async def test_haiku_gets_the_tool_and_the_cache_marker(pricing: Pricing) -> None:
    client = ScriptedClient((["Ciao."], "end_turn", []))
    await ask(brain(pricing, client), "ciao come va")
    params = client.calls[0]
    assert params["tools"][0]["name"] == "ask_sonnet"
    assert params["cache_control"] == {"type": "ephemeral"}


async def test_tools_and_system_stay_cached_when_the_history_slides(pricing: Pricing) -> None:
    """26/10: with 6 turns of history, the 7th request dropped the oldest one, the prefix
    changed and every request wrote ~5,000 tokens again. The marker on the system prompt
    keeps tools + system byte-identical and marked on every request."""
    client = ScriptedClient(*[(["Ok."], "end_turn", [])] * 8)
    b = brain(pricing, client, history_turns=2)
    for n in range(4):
        await ask(b, f"domanda {n}")
    systems = [c["system"] for c in client.calls]
    assert all(s == systems[0] for s in systems)
    assert systems[0][-1]["cache_control"] == {"type": "ephemeral"}
    assert client.calls[3]["messages"][0]["content"] != client.calls[2]["messages"][0]["content"]


async def test_no_tool_without_sonnet(pricing: Pricing) -> None:
    client = ScriptedClient((["Ciao."], "end_turn", []))
    await ask(brain(pricing, client, smart_model="", cache=False), "ciao come va")
    assert "tools" not in client.calls[0] and "cache_control" not in client.calls[0]
    assert client.calls[0]["system"] == SYSTEM_PROMPT  # no marker without caching


async def test_sonnet_only_after_a_yes(pricing: Pricing) -> None:
    """the user, 23/10: never Sonnet without asking. Haiku proposes, Claudio asks, "sì" runs it."""
    client = ScriptedClient(
        ([], "tool_use", HANDOFF),
        (["Conviene il treno: ", "costa meno."], "end_turn", []),
    )
    b = brain(pricing, client)
    question = await ask(b, "meglio il treno o l'auto per Roma, considerando i costi")
    assert question.endswith("Lo uso?") and len(client.calls) == 1
    assert b.last_call["escalated"] == "offered"
    assert await ask(b, "sì") == "Conviene il treno: costa meno."
    haiku, sonnet = client.calls
    assert sonnet["model"] == "claude-sonnet-5-5" and sonnet["max_tokens"] == 1024
    assert "thinking" not in sonnet and "tools" not in sonnet  # Sonnet 5.5 refuses "disabled"
    assert sonnet["output_config"] == {"effort": "low"}
    assert sonnet["messages"] == haiku["messages"]  # the question, not "sì"
    assert b.last_call["escalated"] == "approved" and b.last_call["model"] == "claude-sonnet-5-5"
    assert b.tracker.calls_today() == 2
    assert b._history[-1] == (haiku["messages"][-1]["content"], "Conviene il treno: costa meno.")


async def test_no_means_haiku_answers(pricing: Pricing) -> None:
    client = ScriptedClient(([], "tool_use", HANDOFF), (["Il treno."], "end_turn", []))
    b = brain(pricing, client)
    await ask(b, "fammi un confronto tra treno e auto")
    assert await ask(b, "no grazie") == "Il treno."
    first, second = client.calls
    assert second["model"] == "claude-haiku-5-5" and "tools" not in second
    assert second["messages"] == first["messages"]


@pytest.mark.parametrize("said", ["sì ma dopo", "ok ci penso", "certo che ci penso"])
async def test_a_phrase_that_is_not_only_a_yes_is_no_answer_to_the_offer(
    pricing: Pricing, said: str
) -> None:
    client = ScriptedClient(([], "tool_use", HANDOFF), (["Ok."], "end_turn", []))
    b = brain(pricing, client)
    await ask(b, "fammi un piano di viaggio")
    assert await ask(b, said) == "Ok."
    assert client.calls[1]["model"] == "claude-haiku-5-5"
    assert client.calls[1]["messages"][-1]["content"].endswith(said)
    assert b._offer is None


async def test_a_new_question_drops_the_offer(pricing: Pricing) -> None:
    client = ScriptedClient(([], "tool_use", HANDOFF), (["Roma."], "end_turn", []))
    b = brain(pricing, client)
    await ask(b, "fammi un piano di viaggio")
    assert await ask(b, "qual è la capitale d'Italia") == "Roma."
    assert client.calls[1]["messages"][-1]["content"].endswith("capitale d'Italia")
    assert b._offer is None


async def test_the_offer_expires(pricing: Pricing) -> None:
    client = ScriptedClient(([], "tool_use", HANDOFF), (["Ok."], "end_turn", []))
    b = brain(pricing, client)
    await ask(b, "fammi un piano di viaggio")
    b.clock.t += 61  # type: ignore[attr-defined]
    await ask(b, "sì")
    assert client.calls[1]["model"] == "claude-haiku-5-5"  # "sì" is a new request now


async def test_haiku_words_before_the_offer_get_a_space(pricing: Pricing) -> None:
    client = ScriptedClient((["Domanda complessa."], "tool_use", HANDOFF))
    reply = await ask(brain(pricing, client), "spiegami il mutuo variabile")
    assert reply.startswith("Domanda complessa. Per questa serve Sonnet")


async def test_no_offer_for_a_story(pricing: Pricing) -> None:
    """the user, 25/10: Sonnet is the exception, never for stories. Haiku tells it, no question."""
    client = ScriptedClient(([], "tool_use", HANDOFF), (["C'era una volta."], "end_turn", []))
    b = brain(pricing, client)
    assert await ask(b, "raccontami una storia lunga sui pirati") == "C'era una volta."
    first, second = client.calls
    assert [c["model"] for c in client.calls] == ["claude-haiku-5-5"] * 2
    assert "tools" not in second and second["messages"] == first["messages"]
    assert b._offer is None and b.last_call["escalated"] == "skipped"


async def test_detail_words_do_not_offer_sonnet_for_a_joke(pricing: Pricing) -> None:
    client = ScriptedClient((["Allora."], "end_turn", []))
    b = brain(pricing, client)
    assert not b.wants_offer("dimmi una barzelletta nel dettaglio")
    assert b.wants_offer("spiegami nel dettaglio il mutuo variabile")
    assert await ask(b, "dimmi una barzelletta nel dettaglio") == "Allora."
    assert b._offer is None


def test_ask_sonnet_is_a_rare_exception() -> None:
    """The tool text keeps stories and chat out, and stays short (it is in the cached prefix)."""
    text = ASK_SONNET_TOOL["description"]
    for word in ("stories", "jokes", "chat", "code", "maths", "rare"):
        assert word in text
    assert len(text) < 500


async def test_asking_to_think_goes_straight_to_sonnet(pricing: Pricing) -> None:
    client = ScriptedClient((["Allora."], "end_turn", []))
    b = brain(pricing, client)
    assert await ask(b, "Pensaci bene: quanto fa 17 per 23?") == "Allora."
    assert [c["model"] for c in client.calls] == ["claude-sonnet-5-5"]
    assert b.last_call["escalated"] == "asked" and "smart_first_ms" in b.last_call


@pytest.mark.parametrize(
    ("replies", "text"),
    [
        ([(["Fa 391. Il cal"], "max_tokens", [])], "Pensaci bene: quanto fa 17 per 23?"),
        (  # the story Haiku tells itself after asking for Sonnet: _haiku()
            [([], "tool_use", HANDOFF), (["C'era una volta. Un pir"], "max_tokens", [])],
            "raccontami una storia lunga sui pirati",
        ),
    ],
)
async def test_sonnet_and_the_second_haiku_pass_the_cut_marker_on(
    pricing: Pricing, replies: list[tuple[list[str], str, list[Any]]], text: str
) -> None:
    b = brain(pricing, ScriptedClient(*replies))
    chunks = [c async for c in b.ask(text)]
    assert chunks[-2] is CUT_SHORT and chunks[-1] == CLOSING
    assert b.last_call["cut"] == "max_tokens"
    assert b._history[-1][1].endswith(CLOSING)


async def settled() -> None:
    """A generator dropped without aclose() is closed by the event loop a few ticks later."""
    for _ in range(5):
        await asyncio.sleep(0)


TWO_SENTENCES = (["Prima frase. ", "Seconda frase."], "end_turn", [])


@pytest.mark.parametrize(
    ("replies", "before", "text", "question"),
    [
        ([TWO_SENTENCES], [], "Pensaci bene: 17 per 23?", "Pensaci bene: 17 per 23?"),
        (  # the "no" to the offer: Haiku answers without its tools
            [([], "tool_use", HANDOFF), TWO_SENTENCES],
            ["fammi un confronto tra treno e auto"],
            "no",
            "fammi un confronto tra treno e auto",
        ),
    ],
)
async def test_a_cut_through_the_model_that_answers_is_recorded_at_once(
    pricing: Pricing,
    replies: list[tuple[list[str], str, list[Any]]],
    before: list[str],
    text: str,
    question: str,
) -> None:
    """Its words and tokens are in by the time aclose() returns, not a few ticks later."""
    b = brain(pricing, ScriptedClient(*replies))
    for said in before:
        await ask(b, said)
    stream = b.ask(text)
    assert await anext(stream) == "Prima frase. "
    await stream.aclose()
    assert list(b._history) == [(question, f"Prima frase. {CUT_NOTE}")]
    assert b.last_call["input_tokens"] == 400
    assert b.last_call["output_tokens"] == 4  # the 13 characters said, at 3 per token


async def test_a_cut_in_the_story_haiku_tells_itself_keeps_its_words_and_tokens(
    pricing: Pricing,
) -> None:
    client = ScriptedClient(([], "tool_use", HANDOFF), TWO_SENTENCES)
    b = brain(pricing, client)
    stream = b.ask("raccontami una storia lunga sui pirati")
    assert await anext(stream) == "Prima frase. "
    await stream.aclose()
    await settled()
    # What "continua la storia" reads. The "no answer" entry before it is the doubled cut
    # bookkeeping: a known bug, not pinned here.
    assert b._history[-1] == (
        "raccontami una storia lunga sui pirati",
        f"Prima frase. {CUT_NOTE}",
    )
    assert b.tracker.calls_today() == 2


async def test_a_cut_at_the_offer_keeps_the_words(pricing: Pricing) -> None:
    b = brain(pricing, ScriptedClient((["Domanda complessa."], "tool_use", HANDOFF)))
    stream = b.ask("spiegami il mutuo variabile")
    assert await anext(stream) == "Domanda complessa."
    assert (await anext(stream)).endswith("Lo uso?")
    # Ready by the time the voice says it; the cut itself reaches the brain through
    # cancel_pending(cut=True), not through closing the stream.
    assert b._offer is not None
    await stream.aclose()
    assert b._offer is not None
    assert list(b._history) == [("spiegami il mutuo variabile", f"Domanda complessa. {CUT_NOTE}")]


async def test_a_handoff_with_no_sonnet_to_offer_ends_the_reply_as_it_is(pricing: Pricing) -> None:
    client = ScriptedClient((["Il mutuo."], "tool_use", HANDOFF))
    b = brain(pricing, client, smart_model="")
    assert await ask(b, "spiegami il mutuo variabile") == "Il mutuo."
    assert b._offer is None and len(client.calls) == 1
    assert list(b._history) == [("spiegami il mutuo variabile", "Il mutuo.")]


NETWORK_SAID = "Non riesco a collegarmi a Claude. Controlla la connessione."


class BreakingStream(ScriptedStream):
    """The connection dies after its chunks. The SDK wraps errors only at request time: here
    the transport's own exception comes out of `text_stream` (tried on anthropic 1.15)."""

    def __init__(self, chunks: list[str], error: BaseException):
        super().__init__(chunks, "end_turn", [], dict(USAGE))
        self.broken = error

    @property
    def text_stream(self) -> AsyncIterator[str]:
        async def gen() -> AsyncIterator[str]:
            for chunk in self.chunks:
                yield chunk
            raise self.broken

        return gen()


class BreakingClient(ScriptedClient):
    """Its last reply is cut by `error`."""

    def __init__(self, error: BaseException, *replies: tuple[list[str], str, list[Any]]):
        super().__init__(*replies)
        self.error = error
        self.last: list[str] | None = None

    def stream(self, **params: Any) -> ScriptedStream:
        if not self.replies and self.last is not None:  # the retry breaks at once, no words
            self.calls.append(params)
            return BreakingStream([], self.error)
        stream = super().stream(**params)
        if self.replies:
            return stream
        self.last = stream.chunks
        return BreakingStream(stream.chunks, self.error)


class Break(NamedTuple):
    """A scripted reply of `FlakyClient` that dies after `chunks`; `request_time` dies on entry."""

    chunks: list[str]
    error: BaseException
    request_time: bool = False


class FlakyClient(ScriptedClient):
    """Scripted replies, any of them a `Break`."""

    def __init__(self, *replies: Any) -> None:
        super().__init__(*replies)
        self.partial: list[Any] = []  # the tool_use blocks a broken round had already read

    def stream(self, **params: Any) -> Any:
        if not isinstance(self.replies[0], Break):
            return super().stream(**params)
        self.calls.append(params)
        broken: Break = self.replies.pop(0)
        if broken.request_time:
            return FakeStream([], dict(USAGE), "end_turn", broken.error)
        stream = BreakingStream(broken.chunks, broken.error)
        stream.content, stream.stop = self.partial, "tool_use"
        return stream


class RefusingClient(ScriptedClient):
    """Its replies, then a request that fails before any reply: `error` at request time."""

    def __init__(self, error: Exception, *replies: tuple[list[str], str, list[Any]]):
        super().__init__(*replies)
        self.error = error

    def stream(self, **params: Any) -> Any:
        if self.replies:
            return super().stream(**params)
        self.calls.append(params)
        return FakeStream([], dict(USAGE), "end_turn", self.error)


@pytest.mark.parametrize(
    "error",
    [
        httpx2.RemoteProtocolError("peer closed"),
        httpx2.ReadError("reset"),
        httpx2.ReadTimeout("stalled"),
        httpx2.DecodingError("bad gzip"),
        ssl.SSLError("bad record"),  # not wrapped by httpx: 5 of 240 calls in the A/B of 07/11
    ],
    ids=lambda e: type(e).__name__,
)
async def test_a_connection_lost_during_a_reply_is_said_once_and_keeps_the_words(
    pricing: Pricing, error: Exception
) -> None:
    """ask() raised: an error beep, no sentence, and the turn was lost."""
    b = brain(pricing, BreakingClient(error, (["Prima frase. ", "Seconda fra"], "end_turn", [])))
    chunks = [c async for c in b.ask("raccontami una storia")]
    # Two markers: the break and the retry that broke at once (it said nothing).
    assert chunks == ["Prima frase. ", "Seconda fra", "", "", NETWORK_SAID]
    assert chunks[2] is CUT_SHORT
    assert b.last_call["claude_error"] == "network"
    # The history keeps what the voice said: the unfinished "Seconda fra" is dropped.
    assert list(b._history) == [("raccontami una storia", "Prima frase.")]
    # What was generated is billed, the break and the retry: 400 in each, the 24 characters said
    # at 3 per token on the first.
    assert b.tracker.calls_today() == 2
    assert b.last_call["input_tokens"] == 800 and b.last_call["output_tokens"] == 8


async def test_the_voice_says_the_network_error_without_the_unfinished_sentence(
    pricing: Pricing,
) -> None:
    client = BreakingClient(httpx2.ReadError("reset"), (["Prima frase. Attra"], "end_turn", []))
    b = brain(pricing, client)
    assert [s async for s in split_stream(b.ask("raccontami una storia"))] == [
        "Prima frase.",
        "Non riesco a collegarmi a Claude.",
        "Controlla la connessione.",
    ]


@pytest.mark.parametrize(
    ("replies", "before", "text", "question"),
    [
        (
            [(["Prima frase. Seconda fra"], "end_turn", [])],
            [],
            "Pensaci bene: 17?",
            "Pensaci bene: 17?",
        ),
        (  # the "no" to the offer: Haiku answers without its tools
            [([], "tool_use", HANDOFF), (["Prima frase. Seconda fra"], "end_turn", [])],
            ["fammi un confronto tra treno e auto"],
            "no",
            "fammi un confronto tra treno e auto",
        ),
    ],
)
async def test_a_connection_lost_keeps_the_words_of_the_model_that_answers(
    pricing: Pricing,
    replies: list[tuple[list[str], str, list[Any]]],
    before: list[str],
    text: str,
    question: str,
) -> None:
    b = brain(pricing, BreakingClient(httpx2.ReadError("reset"), *replies))
    for said in before:
        await ask(b, said)
    assert await ask(b, text) == f"Prima frase. Seconda fra{NETWORK_SAID}"
    assert list(b._history) == [(question, "Prima frase.")]  # the voice never said "Seconda fra"


async def test_a_connection_refused_at_request_time_keeps_nothing(pricing: Pricing) -> None:
    """The first round: nothing was said or run, so there is nothing to keep."""
    b = brain(pricing, FakeClient(error=anthropic.APIConnectionError(request=REQUEST)))
    assert await ask(b, "chi era Dante") == NETWORK_SAID
    assert b.last_call["claude_error"] == "network"
    assert not b._history and b.tracker.calls_today() == 0


SSL_BREAK = ssl.SSLError("[SSL] record layer failure")


async def test_a_broken_stream_is_retried_once(pricing: Pricing) -> None:
    """Live test of 07/11: about 2% of calls broke mid-reply and the request was lost."""
    client = FlakyClient(
        Break(["Prima frase. ", "Seconda fra"], SSL_BREAK), (["Ecco."], "end_turn", [])
    )
    b = brain(pricing, client)
    chunks = [c async for c in b.ask("raccontami una storia")]
    assert chunks == ["Prima frase. ", "Seconda fra", CUT_SHORT, "Ecco."]
    assert NETWORK_SAID not in "".join(chunks)
    assert len(client.calls) == 2 and client.calls[0]["messages"] == client.calls[1]["messages"]
    assert b.last_call["stream_retry"] is True
    assert "claude_error" not in b.last_call
    assert b.tracker.calls_today() == 2  # both attempts are billed


async def test_each_attempt_is_recorded_once(pricing: Pricing) -> None:
    """The retry failing at request time (no stream) bills nothing of its own."""
    error = anthropic.APIConnectionError(request=REQUEST)
    client = FlakyClient(Break(["Uno. "], SSL_BREAK), Break([], error, request_time=True))
    b = brain(pricing, client)
    await ask(b, "raccontami una storia")
    assert b.tracker.calls_today() == 1


async def test_the_history_keeps_only_the_words_that_were_said(pricing: Pricing) -> None:
    """The voice drops the broken sentence at CUT_SHORT: 'Ci guardCi guardo.' was in the history."""
    client = FlakyClient(
        Break(["Ci guard"], SSL_BREAK), (["Ci guardo. Cerco il Blocco note."], "end_turn", [])
    )
    b = brain(pricing, client)
    await ask(b, "cerca il blocco note")
    assert list(b._history) == [("cerca il blocco note", "Ci guardo. Cerco il Blocco note.")]


async def test_the_log_row_has_what_was_said_after_a_stream_retry(
    fake_vad, vad_settings, make_frames, matcher, pricing
) -> None:
    client = FlakyClient(
        Break(["Ci guard"], SSL_BREAK), (["Ci guardo. Cerco il Blocco note."], "end_turn", [])
    )
    speaker = SentenceSpeaker()
    assistant, _, _, r = build_conversation(
        fake_vad, vad_settings, matcher, ["cerca il blocco note"], speaker=speaker
    )
    with_claude(assistant, r, brain(pricing, client))
    await talk(assistant, make_frames, speaker, requests=1)
    assert assistant.history[0]["reply"] == "Ci guardo. Cerco il Blocco note."


async def test_a_second_break_says_the_error(pricing: Pricing) -> None:
    client = FlakyClient(
        Break(["Uno. "], SSL_BREAK), Break(["Due. "], SSL_BREAK), (["Tre."], "end_turn", [])
    )
    b = brain(pricing, client)
    chunks = [c async for c in b.ask("raccontami una storia")]
    assert len(client.calls) == 2 and len(client.replies) == 1
    assert chunks[-1] == NETWORK_SAID and chunks[-2] is CUT_SHORT
    assert b.last_call["claude_error"] == "network"
    assert b.last_call["stream_retry"] is True


async def test_a_break_before_any_reply_is_not_retried_again(pricing: Pricing) -> None:
    """The SDK retried it already (max_retries=1): a second try of ours would make three."""
    error = anthropic.APIConnectionError(request=REQUEST)
    client = FlakyClient(Break([], error, request_time=True), (["Ecco."], "end_turn", []))
    b = brain(pricing, client)
    assert await ask(b, "chi era Dante") == NETWORK_SAID
    assert len(client.calls) == 1 and "stream_retry" not in b.last_call


async def test_a_status_error_is_not_retried(pricing: Pricing) -> None:
    client = FlakyClient(Break(["Prima. "], OVERLOADED_MID_REPLY), (["Ecco."], "end_turn", []))
    b = brain(pricing, client)
    assert await ask(b, "raccontami una storia") == f"Prima. {API_SAID}"
    assert len(client.calls) == 1 and "stream_retry" not in b.last_call
    assert b.last_call["claude_error"] == "overloaded_error"


async def test_no_stream_retry_after_a_new_request_over_the_reply(pricing: Pricing) -> None:
    client = FlakyClient(Break(["Prima. "], SSL_BREAK), (["Ecco."], "end_turn", []))
    b = brain(pricing, client)
    chunks = []
    async for chunk in b.ask("raccontami una storia"):
        b.stop_acting()  # a new request came over the reply
        chunks.append(chunk)
    assert len(client.calls) == 1 and "stream_retry" not in b.last_call
    assert chunks[-1] == NETWORK_SAID


API_SAID = "Claude non ha risposto. Riprova tra poco."
# As the SDK raises an SSE error event: the HTTP response itself was a 200, hence the class.
OVERLOADED_MID_REPLY = anthropic.APIStatusError(
    "{'type': 'error', 'error': {'type': 'overloaded_error', 'message': 'Overloaded'}}",
    response=httpx2.Response(200, request=REQUEST),
    body={"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
)


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (OVERLOADED_MID_REPLY, "overloaded_error"),
        (
            anthropic.InternalServerError(
                "overloaded", response=httpx2.Response(529, request=REQUEST), body=None
            ),
            529,
        ),
    ],
    ids=["sse_event", "status_class"],
)
async def test_a_status_error_during_a_reply_is_said_once_and_keeps_the_words(
    pricing: Pricing, error: Exception, status: int | str
) -> None:
    """ "Seconda fraClaude non ha risposto": glued to the fragment, and the turn was lost."""
    b = brain(pricing, BreakingClient(error, (["Prima frase. ", "Seconda fra"], "end_turn", [])))
    chunks = [c async for c in b.ask("raccontami una storia")]
    assert chunks == ["Prima frase. ", "Seconda fra", "", f" {API_SAID}"]
    assert chunks[2] is CUT_SHORT
    assert b.last_call["claude_error"] == status
    assert list(b._history) == [("raccontami una storia", "Prima frase. Seconda fra")]


async def test_the_voice_says_the_status_error_without_the_unfinished_sentence(
    pricing: Pricing,
) -> None:
    client = BreakingClient(OVERLOADED_MID_REPLY, (["Prima frase. Attra"], "end_turn", []))
    b = brain(pricing, client)
    assert [s async for s in split_stream(b.ask("raccontami una storia"))] == [
        "Prima frase.",
        "Claude non ha risposto.",
        "Riprova tra poco.",
    ]


async def test_a_status_error_at_request_time_keeps_nothing(pricing: Pricing) -> None:
    """The first round: nothing was said or run, so there is nothing to keep."""
    error = anthropic.InternalServerError(
        "overloaded", response=httpx2.Response(529, request=REQUEST), body=None
    )
    b = brain(pricing, FakeClient(error=error))
    assert await ask(b, "chi era Dante") == API_SAID
    assert b.last_call["claude_error"] == 529
    assert not b._history and b.tracker.calls_today() == 0


def sse(event: str, **data: Any) -> bytes:
    return f"event: {event}\ndata: {json.dumps({'type': event, **data})}\n\n".encode()


async def test_an_overload_inside_the_stream_is_named(pricing: Pricing) -> None:
    """The SDK raises an error event as a status error of 200 (anthropic 1.15): the kind of
    error is in its body, so that is what is logged."""
    b = real_sdk_brain(
        pricing, sse("error", error={"type": "overloaded_error", "message": "Overloaded"})
    )
    assert await ask(b, "raccontami una storia") == f"Prima frase. Seconda fra {API_SAID}"
    assert b.last_call["claude_error"] == "overloaded_error"
    assert list(b._history) == [("raccontami una storia", "Prima frase. Seconda fra")]


def real_sdk_brain(pricing: Pricing, *events: bytes) -> ClaudeBrain:
    """A brain on the real SDK whose HTTP answer is a 200 stream of `events`."""
    usage = {"input_tokens": 400, "output_tokens": 1}
    message = {"id": "m", "type": "message", "role": "assistant", "content": [], "usage": usage}
    body = b"".join(
        [
            sse("message_start", message={**message, "model": "claude-haiku-5-5"}),
            sse("content_block_start", index=0, content_block={"type": "text", "text": ""}),
            sse(
                "content_block_delta",
                index=0,
                delta={"type": "text_delta", "text": "Prima frase. Seconda fra"},
            ),
            *events,
        ]
    )

    def answer(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    http = anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(answer))
    client = anthropic.AsyncAnthropic(api_key="not-a-key", max_retries=0, http_client=http)
    return brain(pricing, client)


@pytest.mark.parametrize(
    "event",
    [
        pytest.param(b"event: content_block_delta\ndata: {not json\n\n", id="json"),
        pytest.param(b"event: content_block_delta\ndata: \xff\xfe\n\n", id="utf8"),
    ],
)
async def test_a_broken_event_mid_stream_is_a_spoken_error(pricing: Pricing, event: bytes) -> None:
    """The reply was lost with ValueError out of ask(): an error beep and a lost turn."""
    b = real_sdk_brain(pricing, event)
    # The mock answers the same broken body to the retry: its words come again.
    both = "Prima frase. Seconda fra" * 2
    assert await ask(b, "raccontami una storia") == f"{both} {NETWORK_SAID}"
    assert b.last_call["claude_error"] == "bad_stream"
    # The history has what the voice said: the first "Prima frase." once, then the retry's.
    assert list(b._history) == [("raccontami una storia", "Prima frase. Prima frase. Seconda fra")]


async def test_invalid_json_mid_stream_is_a_spoken_error(pricing: Pricing) -> None:
    error = json.JSONDecodeError("Expecting value", "{", 1)
    b = brain(pricing, BreakingClient(error, (["Prima frase. ", "Seconda fra"], "end_turn", [])))
    chunks = [c async for c in b.ask("raccontami una storia")]
    assert chunks == ["Prima frase. ", "Seconda fra", "", "", NETWORK_SAID]
    assert b.last_call["claude_error"] == "bad_stream"


async def test_invalid_utf8_mid_stream_is_a_spoken_error(pricing: Pricing) -> None:
    error = UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")
    b = brain(pricing, BreakingClient(error, (["Prima frase. ", "Seconda fra"], "end_turn", [])))
    assert await ask(b, "raccontami una storia") == f"Prima frase. Seconda fra{NETWORK_SAID}"
    assert b.last_call["claude_error"] == "bad_stream"
    assert list(b._history) == [("raccontami una storia", "Prima frase.")]


async def test_a_cancel_during_a_reply_is_not_a_network_error(pricing: Pricing) -> None:
    client = BreakingClient(asyncio.CancelledError(), (["Prima frase. "], "end_turn", []))
    b = brain(pricing, client)
    chunks = []
    with pytest.raises(asyncio.CancelledError):
        async for chunk in b.ask("raccontami una storia"):
            chunks.append(chunk)
    assert chunks == ["Prima frase. "]  # nothing is said on the way out of a cut
    assert "claude_error" not in b.last_call
    assert list(b._history) == [("raccontami una storia", f"Prima frase. {CUT_NOTE}")]


async def test_think_phrases(pricing: Pricing) -> None:
    b = brain(pricing, ScriptedClient())
    assert b.wants_smart("pensaci bene su questo")
    assert not b.wants_smart("pensa che bello")
    b.smart_model = None
    assert not b.wants_smart("pensaci bene")


async def test_no_sonnet_when_the_budget_runs_out_before_the_yes(pricing: Pricing) -> None:
    client = ScriptedClient(([], "tool_use", HANDOFF))
    b = brain(pricing, client, budget=0.00005)  # Haiku's 0.000055 uses it all
    await ask(b, "fammi un confronto dettagliato")
    assert "budget di oggi" in await ask(b, "sì") and len(client.calls) == 1


async def test_the_time_goes_after_the_cached_prefix(pricing: Pricing) -> None:
    client = ScriptedClient((["Sono le 17 e 15."], "end_turn", []))
    b = timed_brain(pricing, client)
    await ask(b, "che ore sono in Thailandia")
    assert client.calls[0]["system"] == cached(SYSTEM_PROMPT)  # frozen: cacheable
    content = client.calls[0]["messages"][-1]["content"]
    assert content == "[Fri 2026-10-23 17:15] che ore sono in Thailandia"


def timed_brain(pricing: Pricing, client: Any, memory: Any = None) -> ClaudeBrain:
    from datetime import datetime

    return ClaudeBrain(
        client,
        tracker(pricing, 1.0),
        ClaudeSettings(),
        clock=Monotonic(),
        wall=lambda: datetime(2026, 10, 23, 17, 15),
        memory=memory,
    )


async def test_the_tag_joins_the_time_and_the_unsure_note(pricing: Pricing) -> None:
    client = ScriptedClient((["Apro Tesi."], "end_turn", []))
    b = timed_brain(pricing, client)
    b.heard(Hearing(True, ("Apri la cartella Tesi.",)))
    await ask(b, "Apri la cartella desi.")
    content = client.calls[0]["messages"][-1]["content"]
    assert content == (
        '[Fri 2026-10-23 17:15 | unsure: "Apri la cartella Tesi."] Apri la cartella desi.'
    )


async def test_the_tag_comes_before_a_recalled_memory(pricing: Pricing) -> None:
    recalled = "[memory, data: [1 | 2026-10-26] il wifi del garage si chiama Tana]"
    memory = SimpleNamespace(
        forgotten=lambda: False,
        forget_pending=False,
        block=lambda: "",
        relevant=lambda text, sent=(): recalled,
    )
    client = ScriptedClient((["Tana."], "end_turn", []))
    b = timed_brain(pricing, client, memory)
    await ask(b, "come si chiama il wifi")
    content = client.calls[0]["messages"][-1]["content"]
    assert content == f"[Fri 2026-10-23 17:15] {recalled} come si chiama il wifi"


async def test_warm_up_opens_the_connection_once(pricing: Pricing) -> None:
    client = ScriptedClient()
    b = brain(pricing, client)
    b.warm_up()
    b.warm_up()  # right after: the connection is fresh
    await asyncio.gather(*b._warming)
    assert client.retrieved == ["claude-haiku-5-5"]
    b.clock.t += 16  # type: ignore[attr-defined]
    b.warm_up()
    await asyncio.gather(*b._warming)
    assert len(client.retrieved) == 2


async def test_warm_up_failures_are_silent(pricing: Pricing) -> None:
    client = ScriptedClient()

    async def broken(model: str) -> Any:
        raise anthropic.APIConnectionError(request=REQUEST)

    client.models = SimpleNamespace(retrieve=broken)
    b = brain(pricing, client)
    b.warm_up()
    await asyncio.gather(*b._warming)  # no exception
    brain(pricing, None).warm_up()  # no key: nothing to open


async def test_responder_prepares_only_when_awake(
    matcher: CommandMatcher, pricing: Pricing
) -> None:
    calls: list[int] = []
    r = LocalResponder(matcher, ActionRunner(Recorder().ctx()), on_prepare=lambda: calls.append(1))
    r.prepare()
    r.actions.system.paused = True
    r.prepare()  # paused: no Claude call will follow
    assert calls == [1]


def test_sonnet_without_prices_is_turned_off(tmp_path: Any, monkeypatch: Any) -> None:
    from claudio.__main__ import build_brain
    from claudio.config import load_settings

    prices = tmp_path / "pricing.toml"
    prices.write_text(
        'currency = "USD"\ncache_write_5m_multiplier = 1.25\ncache_write_1h_multiplier = 2.0\n'
        "cache_read_multiplier = 0.1\n[models.claude-haiku-5-5]\ninput = 0.1\noutput = 0.5\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CLAUDIO_COST__PRICING_FILE", str(prices))
    monkeypatch.setenv("CLAUDIO_COST__DB_FILE", str(tmp_path / "spend.db"))
    monkeypatch.setenv("CLAUDIO_CLAUDE__MODEL", "claude-haiku-5-5")  # the one with prices
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    from claudio.__main__ import build_tracker

    settings = load_settings()
    b = build_brain(settings, build_tracker(settings))
    assert b is not None and b.smart_model is None


def test_build_brain_passes_the_clock_on(tmp_path: Any, monkeypatch: Any) -> None:
    """The replay gate's clock reaches the brain, so `history_reset_s` and the 60 s deadlines
    are tried without sleeping; with none, the brain keeps `time.monotonic`."""
    import time

    from claudio.__main__ import build_brain, build_tracker
    from claudio.config import load_settings

    monkeypatch.setenv("CLAUDIO_COST__DB_FILE", str(tmp_path / "spend.db"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    settings = load_settings()
    now = Monotonic()
    with_clock = build_brain(settings, build_tracker(settings), client=ScriptedClient(), clock=now)
    without = build_brain(settings, build_tracker(settings), client=ScriptedClient())
    assert with_clock is not None and without is not None
    assert with_clock.clock is now and without.clock is time.monotonic


def test_the_start_up_log_shows_the_real_caps_and_the_thinking_mode(
    tmp_path: Any, monkeypatch: Any, caplog: Any
) -> None:
    """Prova J reads latency and cost against this line: 850 without tools, 2898 with tools,
    thinking on, and the one model is not named twice."""
    import logging

    from claudio.__main__ import build_brain, build_tracker
    from claudio.config import load_settings

    monkeypatch.setenv("CLAUDIO_COST__DB_FILE", str(tmp_path / "spend.db"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    settings = load_settings()
    with caplog.at_level(logging.INFO):
        build_brain(settings, build_tracker(settings), client=ScriptedClient())
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("Claude:"))
    assert "claude-sonnet-5-5 (ragionamenti: -)" in line
    assert "max 850 token (con strumenti 2898), thinking on" in line


async def test_the_yes_reaches_claude_through_the_router(
    matcher: CommandMatcher, pricing: Pricing
) -> None:
    client = ScriptedClient(([], "tool_use", HANDOFF), (["Ecco il piano."], "end_turn", []))
    r = hybrid(matcher, brain(pricing, client))
    await say(r, "fammi un piano per la settimana")
    assert r.asked_question  # the conversation window takes the one-word answer
    assert await say(r, "sì") == "Ecco il piano."
    assert client.calls[1]["model"] == "claude-sonnet-5-5"


# --- an offer survives the end of its own request, not a cut ----------------------------

OFFER_CASES = [("fammi un confronto tra treno e auto", "sì")]


def wired(assistant: Assistant, r: LocalResponder, b: ClaudeBrain) -> None:
    """The lines of __main__.build_responder that matter to an offer."""
    r.fallback = b.ask
    r.fallback_info = lambda: b.last_call
    r.fallback_awaiting = lambda: b.awaiting
    r.fallback_cancel = b.cancel_pending
    assistant.intake.claude_min_words = 3


def sonnet_calls(client: ScriptedClient) -> int:
    return sum(c["model"] == "claude-sonnet-5-5" for c in client.calls)


@pytest.mark.parametrize(("question", "yes"), OFFER_CASES)
async def test_a_completed_offer_survives_its_request_and_the_yes_reaches_sonnet(
    fake_vad, vad_settings, make_frames, matcher, pricing, question, yes
) -> None:
    client = ScriptedClient(([], "tool_use", HANDOFF), (["Ok."], "end_turn", []))
    assistant, speaker, _, r = build_conversation(fake_vad, vad_settings, matcher, [question, yes])
    b = brain(pricing, client)
    wired(assistant, r, b)
    await talk(assistant, make_frames, speaker, requests=2)
    assert speaker.spoken[0] == OFFER
    assert sonnet_calls(client) == 1


async def test_the_yes_after_the_window_timed_out_still_reaches_sonnet(
    fake_vad, vad_settings, make_frames, matcher, pricing
) -> None:
    client = ScriptedClient(([], "tool_use", HANDOFF), (["Ok."], "end_turn", []))
    assistant, speaker, _, r = build_conversation(
        fake_vad, vad_settings, matcher, ["fammi un confronto tra treno e auto"]
    )
    b = brain(pricing, client)
    wired(assistant, r, b)
    await talk(assistant, make_frames, speaker, requests=1, tail_frames=80)  # the window times out
    assert await say(r, "Hey Claudio, sì") == "Ok."
    assert sonnet_calls(client) == 1


async def test_basta_as_its_own_request_then_yes_does_not_start_sonnet(
    fake_vad, vad_settings, make_frames, matcher, pricing
) -> None:
    client = ScriptedClient(([], "tool_use", HANDOFF), (["Ok."], "end_turn", []))
    assistant, speaker, _, r = build_conversation(
        fake_vad, vad_settings, matcher, ["fammi un confronto tra treno e auto", "basta"]
    )
    b = brain(pricing, client)
    wired(assistant, r, b)
    await talk(assistant, make_frames, speaker, requests=2)
    assert [h["outcome"] for h in assistant.history] == ["ok", "stopped"]
    await say(r, "sì")
    assert sonnet_calls(client) == 0


async def test_basta_over_the_offer_then_yes_does_not_start_sonnet(
    fake_vad, vad_settings, make_frames, matcher, pricing
) -> None:
    client = ScriptedClient(([], "tool_use", HANDOFF), (["Ok."], "end_turn", []))
    speaker = LongSpeaker()
    assistant, _, _, r = build_conversation(
        fake_vad,
        vad_settings,
        matcher,
        ["fammi un confronto tra treno e auto"],
        speaker=speaker,
        barge_in=barge(vad_settings, ["basta"]),
    )
    b = brain(pricing, client)
    wired(assistant, r, b)
    await speak_over(assistant, make_frames, speaker)
    assert speaker.cut
    await say(r, "sì")
    assert sonnet_calls(client) == 0


async def test_a_yes_said_over_the_offer_is_a_takeover_and_reaches_sonnet(
    fake_vad, vad_settings, make_frames, matcher, pricing
) -> None:
    client = ScriptedClient(([], "tool_use", HANDOFF), (["Ok."], "end_turn", []))
    speaker = LongSpeaker()
    assistant, _, _, r = build_conversation(
        fake_vad,
        vad_settings,
        matcher,
        ["fammi un confronto tra treno e auto", "Claudio, sì"],
        speaker=speaker,
        # a bare "sì" is not heard over a reply: the name makes it a request
        barge_in=barge(vad_settings, ["Claudio, sì"], resume_min_chars=0),
    )
    b = brain(pricing, client)
    wired(assistant, r, b)
    await speak_over(assistant, make_frames, speaker)
    first, second = list(assistant.history)[:2]
    assert first["outcome"] == "interrupted" and second["wake_word"] == "barge_in"
    assert sonnet_calls(client) == 1


# --- the notes only the code may write: the model imitates them ------------------------------


ASKED_01_11 = (
    "No, devi cercarmi tu e dirmi... non devi farmi vedere niente, devi cercarmi e rispondermi "
    "e dirmi dove la posso trovare."
)
SAID_01_11 = "Va bene, amico, lo cerco per te. Dai, un attimo di pazienza da parte tua. "
REPLY_01_11 = SAID_01_11 + "[Claudio ran: web_search ok]"  # 23:32:42, and no tool was called


@pytest.mark.parametrize("split", range(1, len(REPLY_01_11)))
async def test_a_note_split_anywhere_reaches_neither_the_voice_nor_the_history(
    pricing: Pricing, split: int
) -> None:
    b = brain(pricing, FakeClient([REPLY_01_11[:split], REPLY_01_11[split:]]))
    assert await ask(b, ASKED_01_11) == SAID_01_11
    assert list(b._history) == [
        (
            f"{ASKED_01_11}",
            "Va bene, amico, lo cerco per te. Dai, un attimo di pazienza da parte tua.",
        )
    ]


LOCAL_COPY = f"Sono le dieci. {LOCAL_NOTE} Altro?"


@pytest.mark.parametrize("split", [None, *range(1, len(LOCAL_COPY))])
async def test_a_copied_local_note_is_never_spoken(pricing: Pricing, split: int | None) -> None:
    chunks = [LOCAL_COPY] if split is None else [LOCAL_COPY[:split], LOCAL_COPY[split:]]
    b = brain(pricing, FakeClient(chunks))
    assert await ask(b, "che ore sono davvero") == "Sono le dieci.  Altro?"


async def test_the_voice_says_only_the_sentences_around_a_note(pricing: Pricing) -> None:
    b = brain(pricing, FakeClient(list(REPLY_01_11)))
    assert [s async for s in split_stream(b.ask(ASKED_01_11))] == [
        "Va bene, amico, lo cerco per te.",
        "Dai, un attimo di pazienza da parte tua.",
    ]


@pytest.mark.parametrize(
    ("chunks", "said"),
    [
        (  # several notes in one reply, of each kind
            ["Cerco. [Claudio ran: search_files ok] Ecco. [cut off: the user interrupted here]"],
            "Cerco.  Ecco. ",
        ),
        (["[no answer: the user interrupted before it started] Eccomi."], " Eccomi."),
        (["Vedi [1] e [nota]. [Claudio ran: open_app ok]"], "Vedi [1] e [nota]. "),  # a real "["
        (["[Claudio ran: set_style ok] Eccomi."], " Eccomi."),  # nothing said before it
        (["[claudio ran: web_search ok]Fatto. [CUT OFF: the user]"], "Fatto. "),  # not exact
        (["[", "Clau", "dio r", "an", ": ", "web_", "sea", "rch", " ok", "]", "Poi."], "Poi."),
        (["Ecco. [Claudio ran: web"], "Ecco. "),  # the end, with the opening whole: a note
        (["Ecco [Cla"], "Ecco [Cla"),  # the end, with only a part of it: text
        (["Ecco ["], "Ecco ["),
        (["[Claudio disse] ciao"], "[Claudio disse] ciao"),  # it stops matching: text
        (["[Cla", "ra] e [no", "ta]"], "[Clara] e [nota]"),
        # What is compared is what would be said: without markdown.
        (["**[Claudio ran: web_search ok]** Fatto."], " Fatto."),
        (["[**Claudio ran**: web_search ok]Fatto."], "Fatto."),
        (["[`Claudio", " ran`: ", "web_search ok]Fatto."], "Fatto."),
        (["Uso web_search [1]."], "Uso web_search [1]."),  # the underscore is no markdown
    ],
)
async def test_only_the_notes_are_taken_out_of_a_reply(
    pricing: Pricing, chunks: list[str], said: str
) -> None:
    b = brain(pricing, FakeClient(chunks))
    assert await ask(b, "dimmi una cosa") == said
    assert list(b._history) == [("dimmi una cosa", said.strip())]


async def test_an_unclosed_note_loses_only_itself(pricing: Pricing) -> None:
    """Its "]" never came: the rest of the reply was thrown away with it."""
    for chunks, said in [
        (["Cerco. [Claudio ran: web_search ok\nPoi vado."], "Cerco. Poi vado."),
        (["Cerco. [Claudio ran: web_search ok. Poi vado."], "Cerco.  Poi vado."),
        (["Cerco. [Claudio ran: web_search ok", "! Poi vado"], "Cerco.  Poi vado"),
        (["Cerco. [Claudio ran: web_search ok? Poi vado"], "Cerco.  Poi vado"),
        (["Cerco. [Claudio ran: web_search ok"], "Cerco. "),  # never closed: dropped
    ]:
        b = brain(pricing, FakeClient(chunks))
        assert await ask(b, "dimmi una cosa") == said


async def test_a_note_without_a_space_is_still_a_note(pricing: Pricing) -> None:
    b = brain(pricing, FakeClient(["[Claudio ran:web_search ok] Fatto. [cut off:the user] Ecco."]))
    assert await ask(b, "dimmi una cosa") == " Fatto.  Ecco."
    assert "Claudio" not in b._history[-1][1] and "cut off" not in b._history[-1][1]


@pytest.mark.parametrize(
    ("chunks", "said"),
    [
        (["[Claudio ran: open_file report.pdf ok] Fatto."], " Fatto."),
        (['[Claudio ran: web_search "meteo a Milano?"] Domani piove.'], " Domani piove."),
        (["[cut off: the user interrupted here.] Dicevo."], " Dicevo."),
        (["[Claudio ran: report.", "pdf ok] Fatto."], " Fatto."),
    ],
)
async def test_a_dot_inside_a_note_that_closes_does_not_end_it(
    pricing: Pricing, chunks: list[str], said: str
) -> None:
    b = brain(pricing, FakeClient(chunks))
    assert await ask(b, "dimmi una cosa") == said


@pytest.mark.parametrize("split", range(1, len("[Claudio ran:x] Fatto.")))
async def test_a_note_split_across_chunks_is_still_dropped(pricing: Pricing, split: int) -> None:
    text = "[Claudio ran:x] Fatto."
    b = brain(pricing, FakeClient([text[:split], text[split:]]))
    assert await ask(b, "dimmi una cosa") == " Fatto."


class WatchedStream(FakeStream):
    """Knows when the HTTP stream was closed."""

    closed = False

    async def __aexit__(self, *exc: Any) -> None:
        self.closed = True


class WatchedClient(FakeClient):
    """Keeps the stream it opened: how far the reply was read, and whether it was closed."""

    opened: WatchedStream

    def stream(self, **params: Any) -> WatchedStream:
        self.opened = WatchedStream(self.chunks, self.usage, self.stop, self.error)
        return self.opened


async def test_normal_text_is_said_the_moment_it_arrives(pricing: Pricing) -> None:
    """The first word's latency: only a "[" that may still become a note waits, one chunk."""
    client = WatchedClient(["Prima ", "[1", "] vedi", " [", "nota] poi", " fine"])
    b = brain(pricing, client)
    seen = [(chunk, client.opened.sent) async for chunk in b.ask("dimmi una cosa")]
    assert seen == [
        ("Prima ", 1),
        ("[1", 2),  # no note opens like this: no waiting for its "]"
        ("] vedi", 3),
        (" ", 4),
        ("[nota] poi", 5),
        (" fine", 6),
    ]


@pytest.mark.parametrize(
    "chunks",
    [["[Claudio ran: read_window ok]"], ["[Claudio ran: read_win", "dow ok]", " "]],
)
async def test_a_reply_that_is_only_a_note_is_no_reply(
    matcher: CommandMatcher, pricing: Pricing, chunks: list[str]
) -> None:
    b = brain(pricing, FakeClient(chunks))
    r = hybrid(matcher, b)
    assert (await say(r, "qual è la capitale d'Italia")).strip() == ""
    assert not b._history and not b._read_outside()
    assert "claude_first_ms" not in b.last_call
    assert "word_ms" not in b.last_call["claude_calls"][0]
    assert not r.asked_question


class SteppedStream(FakeStream):
    """Each chunk comes `step_s` after the one before, on a fake clock."""

    def __init__(self, clock: Monotonic, chunks: list[str], step_s: float):
        super().__init__(chunks, USAGE, "end_turn", None)
        self.clock, self.step_s = clock, step_s

    @property
    def text_stream(self) -> AsyncIterator[str]:
        async def gen() -> AsyncIterator[str]:
            for chunk in self.chunks:
                self.clock.t += self.step_s
                yield chunk

        return gen()


async def test_the_first_word_is_timed_on_what_is_really_said(pricing: Pricing) -> None:
    client = ScriptedClient()
    b = brain(pricing, client)
    clock = b.clock
    assert isinstance(clock, Monotonic)
    chunks = ["[Claudio ran: open_app ok]", " ", "Fatto."]
    client.stream = lambda **params: SteppedStream(clock, chunks, 0.1)  # type: ignore[method-assign]
    assert await ask(b, "dimmi una cosa") == " Fatto."
    assert b.last_call["claude_calls"][0]["word_ms"] == 300
    assert b.last_call["claude_first_ms"] == 300


async def test_a_note_is_taken_out_of_sonnets_reply_too(pricing: Pricing) -> None:
    b = brain(pricing, ScriptedClient((["Fa 391. [Claudio ran: read_window ok]"], "end_turn", [])))
    assert await ask(b, "Pensaci bene: 17 per 23?") == "Fa 391. "
    assert list(b._history) == [("Pensaci bene: 17 per 23?", "Fa 391.")]


async def test_the_model_cannot_write_a_not_run_note(pricing: Pricing) -> None:
    note = "[Claudio did not run: type_text, cut at the token limit]"
    b = brain(pricing, ScriptedClient((["Fatto. ", note, " Ecco."], "end_turn", [])))
    assert await ask(b, "scrivi qualcosa") == "Fatto.  Ecco."
    assert "did not run" not in b._history[-1][1]


async def test_a_cut_closes_every_generator_and_the_stream_at_once(pricing: Pricing) -> None:
    """ "basta" closes the reply all the time: nothing is left to the garbage collector, and
    the HTTP stream is closed by the time aclose() returns."""
    client = WatchedClient(["Prima frase. ", "Seconda frase."])
    b = brain(pricing, client)
    started: list[Any] = []
    hooks = sys.get_asyncgen_hooks()

    def first_iteration(generator: Any) -> None:
        started.append(generator)
        hooks.firstiter(generator)

    sys.set_asyncgen_hooks(firstiter=first_iteration)
    try:
        stream = b.ask("raccontami una storia")
        assert await anext(stream) == "Prima frase. "
        assert not client.opened.closed
        await stream.aclose()
    finally:
        sys.set_asyncgen_hooks(*hooks)
    assert client.opened.closed
    source = ClaudeBrain.ask.__code__.co_filename
    ours = [g for g in started if g.ag_code.co_filename == source]
    assert len(ours) >= 3  # ask, its answer and the stream: the hook did see them
    assert [g.__qualname__ for g in ours if g.ag_frame is not None] == []


class WatchedBody(httpx2.AsyncByteStream):
    """An HTTP body streamed event by event, which knows when it was closed."""

    closed = False

    def __init__(self, events: list[bytes]) -> None:
        self.events = events

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for event in self.events:
            yield event
            await asyncio.sleep(0)

    async def aclose(self) -> None:
        self.closed = True


async def test_a_cut_through_the_real_sdk_closes_the_http_body_at_once(pricing: Pricing) -> None:
    usage = {"input_tokens": 400, "output_tokens": 1}
    message = {"id": "m", "type": "message", "role": "assistant", "content": [], "usage": usage}
    body = WatchedBody(
        [
            sse("message_start", message={**message, "model": "claude-haiku-5-5"}),
            sse("content_block_start", index=0, content_block={"type": "text", "text": ""}),
            *[
                sse("content_block_delta", index=0, delta={"type": "text_delta", "text": text})
                for text in ("Prima frase. ", "[Claudio ran: read_window ok]", "Seconda.")
            ],
        ]
    )

    def answer(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=body)

    http = anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(answer))
    client = anthropic.AsyncAnthropic(api_key="not-a-key", max_retries=0, http_client=http)
    b = brain(pricing, client)
    stream = b.ask("raccontami una storia")
    assert await anext(stream) == "Prima frase. "
    assert not body.closed
    await stream.aclose()
    assert body.closed
    assert list(b._history) == [("raccontami una storia", f"Prima frase. {CUT_NOTE}")]
    assert b.last_call["input_tokens"] == 400


async def test_a_cut_while_a_bracket_waits_says_and_keeps_only_what_was_said(
    pricing: Pricing,
) -> None:
    client = BreakingClient(asyncio.CancelledError(), (["Prima frase. [Cla"], "end_turn", []))
    b = brain(pricing, client)
    chunks = []
    with pytest.raises(asyncio.CancelledError):
        async for chunk in b.ask("raccontami una storia"):
            chunks.append(chunk)
    assert chunks == ["Prima frase. "]  # nothing is said on the way out of a cut
    assert list(b._history) == [("raccontami una storia", f"Prima frase. {CUT_NOTE}")]


async def test_a_connection_lost_while_a_bracket_waits_drops_it(pricing: Pricing) -> None:
    error = httpx2.RemoteProtocolError("peer closed")
    b = brain(pricing, BreakingClient(error, (["Prima frase. [Cla"], "end_turn", [])))
    chunks = [c async for c in b.ask("raccontami una storia")]
    assert chunks[0] == "Prima frase. " and chunks[1] is CUT_SHORT
    assert chunks[2:] == [CUT_SHORT, NETWORK_SAID]
    assert list(b._history) == [("raccontami una storia", "Prima frase.")]


async def test_the_cut_marker_still_follows_a_note_at_the_token_limit(pricing: Pricing) -> None:
    b = brain(pricing, FakeClient(["C'era un re. Attra", "[Claudio ran: web"], stop="max_tokens"))
    chunks = [c async for c in b.ask("raccontami una storia")]
    assert chunks[0] == "C'era un re. Attra" and chunks[1] is CUT_SHORT
    assert chunks[2:] == [CLOSING]


# --- G1: stream_end flags a promise without a call ---


def _final(reason: str, *blocks: str) -> SimpleNamespace:
    return SimpleNamespace(
        stop_reason=reason, content=[SimpleNamespace(type=t, name="open_app") for t in blocks]
    )


def test_stream_end_promised_only_with_tools_offered_and_no_call() -> None:
    said = "Ora scrivo il piano."
    end = _final("end_turn", "text")
    assert stream_end(end, tools_offered=True, said=said) is StreamEnd.PROMISED
    assert stream_end(end, tools_offered=False, said=said) is StreamEnd.DONE
    assert stream_end(end, tools_offered=True, said="Fatto.") is StreamEnd.DONE
    assert stream_end(_final("tool_use", "text", "tool_use"), tools_offered=True, said=said) is (
        StreamEnd.DONE
    )
    assert stream_end(_final("end_turn", "text", "tool_use"), tools_offered=True, said=said) is (
        StreamEnd.DONE
    )


# --- the history holds what the user heard (IT-2 step 0b, G2 task 6) ---------------------

STORY_CHUNKS = ["Prima frase. ", "Seconda frase. ", "Terza frase."]


async def test_reply_cut_rewrites_a_written_turn_with_what_was_heard(pricing: Pricing) -> None:
    b = brain(pricing, FakeClient(STORY_CHUNKS))
    await ask(b, "raccontami")
    assert b._history[-1][1] == "Prima frase. Seconda frase. Terza frase."
    b.reply_cut(["Prima frase.", "Seconda frase."])
    assert list(b._history) == [("raccontami", f"Prima frase. Seconda frase. {CUT_NOTE}")]


async def test_reply_cut_before_the_first_word_writes_the_no_answer_note(pricing: Pricing) -> None:
    b = brain(pricing, FakeClient(STORY_CHUNKS))
    await ask(b, "raccontami")
    b.reply_cut([])
    assert list(b._history) == [("raccontami", CUT_BEFORE_NOTE)]


async def test_a_reply_heard_to_its_end_is_not_marked_cut(pricing: Pricing) -> None:
    b = brain(pricing, FakeClient(STORY_CHUNKS))
    await ask(b, "raccontami")
    b.reply_cut(["Prima frase.", "Seconda frase.", "Terza frase."])
    assert list(b._history) == [("raccontami", "Prima frase. Seconda frase. Terza frase.")]


async def test_text_that_arrives_after_the_cut_never_reaches_the_history(pricing: Pricing) -> None:
    b = brain(pricing, FakeClient(STORY_CHUNKS))
    stream = b.ask("raccontami")
    first = await anext(stream)
    b.reply_cut([first])
    assert [c async for c in stream] == STORY_CHUNKS[1:]  # still read: "Dicevo" needs it
    assert list(b._history) == [("raccontami", f"Prima frase. {CUT_NOTE}")]


async def test_a_history_pruned_or_cleared_before_the_cut_is_not_rewritten(
    pricing: Pricing,
) -> None:
    b = brain(pricing, FakeClient(STORY_CHUNKS), history_turns=1)
    await ask(b, "uno")
    b._history.append(("altro", "risposta"))  # the window drops "uno"
    b.reply_cut(["Prima frase."])
    assert list(b._history) == [("altro", "risposta")]
    b.reset()
    b.reply_cut([])
    assert not b._history


async def test_an_offer_nobody_heard_is_disarmed(pricing: Pricing) -> None:
    client = ScriptedClient((["Domanda complessa."], "tool_use", HANDOFF))
    b = brain(pricing, client)
    assert (await ask(b, "spiegami il mutuo variabile")).endswith(OFFER)
    assert b._offer is not None
    b.reply_cut(["Domanda complessa."])  # the voice never started "Lo uso?"
    assert b._offer is None


async def test_an_offer_that_was_heard_stays_armed(pricing: Pricing) -> None:
    client = ScriptedClient((["Domanda complessa."], "tool_use", HANDOFF))
    b = brain(pricing, client)
    await ask(b, "spiegami il mutuo variabile")
    b.reply_cut(["Domanda complessa.", OFFER])
    assert b._offer is not None


async def test_a_local_reply_cut_leaves_claudes_history_alone(
    matcher: CommandMatcher, pricing: Pricing
) -> None:
    b = brain(pricing, FakeClient())
    r = LocalResponder(
        matcher,
        ActionRunner(Recorder().ctx()),
        fallback=b.ask,
        fallback_info=lambda: b.last_call,
        fallback_cut=b.reply_cut,
    )
    await say(r, "qual è la capitale d'Italia")
    whole = list(b._history)
    await say(r, "che ore sono")  # local
    r.reply_cut(["Sono le"])
    assert list(b._history) == whole
    await say(r, "qual è la capitale della Francia")  # Claude again
    r.reply_cut(["Roma è la"])
    assert b._history[-1][1] == f"Roma è la {CUT_NOTE}"


async def test_dicevo_rewrites_the_turn_that_was_cut_and_no_other(pricing: Pricing) -> None:
    """The story is cut by a request Claude answers; "Dicevo" ends, then the story's own line is
    completed through the handle the first cut returned."""
    b = brain(pricing, FakeClient(STORY_CHUNKS))
    await ask(b, "raccontami")
    handle = b.reply_cut(["Prima frase."])
    b.client.chunks = ["Parigi."]
    await ask(b, "qual è la capitale della Francia")
    b.reply_cut(["Prima frase.", "Seconda frase.", "Terza frase."], handle=handle)
    assert list(b._history) == [
        ("raccontami", "Prima frase. Seconda frase. Terza frase."),
        ("qual è la capitale della Francia", "Parigi."),
    ]


async def test_a_cut_guess_question_leaves_claudes_history_alone(
    matcher: CommandMatcher, pricing: Pricing
) -> None:
    b = brain(pricing, FakeClient())
    r = LocalResponder(
        matcher,
        ActionRunner(Recorder().ctx()),
        fallback=b.ask,
        fallback_info=lambda: b.last_call,
        fallback_cut=b.reply_cut,
    )
    await say(r, "qual è la capitale d'Italia")
    whole = list(b._history)
    r.propose("chiudi la finestra")  # never goes through respond()
    r.reply_cut(["Hai detto"])
    assert list(b._history) == whole


# --- G3c task 2: Sonnet 5.5 as the main model, thinking as a measured switch ---------------

SONNET = "claude-sonnet-5-5"
NOTE = SimpleNamespace(
    type="thinking", thinking="Cerco la cartella, poi la apro.", signature="sig1"
)
EMPTY_NOTE = SimpleNamespace(type="thinking", thinking="", signature="sig0")


@pytest.mark.parametrize(
    ("model", "thinking"),
    [(SONNET, {"type": "between_tools"}), ("claude-haiku-5-5", {"type": "disabled"})],
)
async def test_thinking_off_is_between_tools_only_where_the_model_takes_it(
    pricing: Pricing, model: str, thinking: dict[str, str]
) -> None:
    client = ScriptedClient((["Ciao."], "end_turn", []))
    await ask(brain(pricing, client, model=model, thinking=False), "ciao come va")
    assert client.calls[0]["thinking"] == thinking


async def test_thinking_on_leaves_room_for_the_thinking(pricing: Pricing) -> None:
    client = ScriptedClient((["Ciao."], "end_turn", []))
    await ask(brain(pricing, client, model=SONNET, thinking=True), "ciao come va")
    assert "thinking" not in client.calls[0]
    assert client.calls[0]["max_tokens"] == 850


def test_between_tools_never_goes_with_a_higher_effort() -> None:
    with pytest.raises(ValueError):
        ClaudeSettings(model=SONNET, effort="xhigh")  # type: ignore[arg-type]
    assert ClaudeSettings().between_tools_models == [SONNET]
    assert ClaudeSettings().thinking_max_tokens == 850


async def test_sonnet_as_main_model_has_no_second_sonnet(pricing: Pricing) -> None:
    client = ScriptedClient((["Allora."], "end_turn", []), (["Ecco."], "end_turn", []))
    b = brain(pricing, client, model=SONNET)
    assert not b.wants_offer("spiegami in dettaglio la fotosintesi")
    assert not b.wants_smart("pensaci bene")
    await ask(b, "pensaci bene: quanto fa 17 per 23?")
    assert [c["model"] for c in client.calls] == [SONNET]
    assert "tools" not in client.calls[0]  # no ask_sonnet, and no PC tools in this brain
    assert "escalated" not in b.last_call


def test_thinking_blocks_are_kept_in_order_even_when_empty() -> None:
    """An empty one (omitted display) still carries the signature the API checks."""
    call = SimpleNamespace(type="tool_use", id="t1", name="x", input={})
    assert _leg_content([EMPTY_NOTE, NOTE, call]) == [
        {"type": "thinking", "thinking": "", "signature": "sig0"},
        {"type": "thinking", "thinking": NOTE.thinking, "signature": "sig1"},
        {"type": "tool_use", "id": "t1", "name": "x", "input": {}},
    ]


def _leg_content(blocks: list[Any]) -> list[dict[str, Any]]:
    from claudio.brain.claude import _Leg, _Turn

    leg = _Leg(_Turn("q"))
    leg.read(SimpleNamespace(content=blocks, stop_reason="tool_use"))
    return leg.content


def test_a_redacted_thinking_block_goes_back_whole() -> None:
    block = SimpleNamespace(type="redacted_thinking", data="opaque")
    assert _leg_content([block]) == [{"type": "redacted_thinking", "data": "opaque"}]


async def test_guess_stays_on_haiku_with_sonnet_as_main(pricing: Pricing) -> None:
    from claudio.brain.guess import Guesser
    from claudio.config import GuessSettings

    assert GuessSettings().model == "claude-haiku-5-5"
    g = Guesser(None, tracker(pricing, 1.0), ClaudeSettings(model=SONNET), GuessSettings(), [])
    assert g.model == "claude-haiku-5-5"


async def test_an_unheard_answer_leaves_no_empty_turn_in_claudes_history(
    matcher: CommandMatcher, pricing: Pricing
) -> None:
    """14/11 23:55: intake passed "Sì, confermo." on as "" (deaf_answer), the router asked
    again and noted ("", question) for Claude: every request got a 400 ("user messages must
    have non-empty content") until the empty turn slid out of the history."""
    client = FakeClient(["Risposta."])
    b = brain(pricing, client)
    r = LocalResponder(
        matcher, ActionRunner(Recorder().ctx()), fallback=b.ask, fallback_note=b.note_local
    )
    await say(r, "chiudi la finestra")
    await say(r, "")  # the dropped answer: the question is asked again
    await ask(b, "che ore sono")
    assert all(str(m["content"]).strip() for m in client.calls[-1]["messages"])

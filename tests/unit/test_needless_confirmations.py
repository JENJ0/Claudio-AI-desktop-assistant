"""26/10 00:25 (the user's log): "Apri Chrome e cerca Dainese Moto" asked "Confermi?" because the
search was typed (type_text, level 2), and "Confermo." said after Haiku's own spoken
"Confermi?" was thrown away as a false wake. Web searches are now one level 1 tool, and a
short answer to Claude's recent question is not lost."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from claudio.brain.prompts import SYSTEM_PROMPT_TOOLS
from claudio.config import PcSettings
from claudio.cost.pricing import load_pricing
from claudio.intake import Kind
from claudio.pc.tools import DEFINITIONS, LEVELS, PcTools, ToolCall, Window
from claudio.router.actions import ActionRunner
from claudio.router.matcher import CommandMatcher
from claudio.router.responder import ANSWER_WINDOW_S, LocalResponder
from claudio.safety.confirmation import CANCELLED
from tests.unit.test_actions import Recorder
from tests.unit.test_claude_brain import (
    FakeClient,
    Monotonic,
    ScriptedClient,
    brain,
    hybrid,
    say,
)
from tests.unit.test_conversation import build, talk
from tests.unit.test_cost import PRICES
from tests.unit.test_intake import Commands, decide
from tests.unit.test_pc_tools import FakeDesktop, acting_brain, ask, call, use


@pytest.fixture
def desk() -> FakeDesktop:
    return FakeDesktop()


@pytest.fixture
def tools(desk: FakeDesktop, tmp_path: Path) -> Any:
    t = PcTools(desk, PcSettings(), home=tmp_path)
    yield t
    t.close()


# --- web_search: level 1, only a results page -------------------------------------------------


def test_web_search_is_offered_and_needs_no_yes(tools: PcTools) -> None:
    assert "web_search" in {d["name"] for d in tools.definitions()}
    assert LEVELS["web_search"] == 1
    assert tools.level(call("web_search", query="Dainese moto", browser="Chrome")) == 1
    assert {d["name"] for d in DEFINITIONS} == set(LEVELS)


async def test_web_search_opens_the_results_in_the_named_browser(
    tools: PcTools, desk: FakeDesktop
) -> None:
    out = await tools.run(call("web_search", query="Dainese  Moto", browser="Chrome"))
    assert not out.error
    assert desk.done[-1] == (
        "url",
        "https://www.google.com/search?q=Dainese+Moto",  # the whole query, encoded
        "chrome.exe",
    )
    assert not any(d[0] in ("keys", "paste") for d in desk.done)  # nothing is typed


async def test_web_search_without_a_browser_uses_the_default(
    tools: PcTools, desk: FakeDesktop
) -> None:
    await tools.run(call("web_search", query="meteo Milano & dintorni?"))
    assert desk.done[-1] == (
        "url",
        "https://www.google.com/search?q=meteo+Milano+%26+dintorni%3F",
        None,
    )


async def test_a_query_cannot_change_the_address(tools: PcTools, desk: FakeDesktop) -> None:
    await tools.run(call("web_search", query="https://evil.example/x?a=1#frag"))
    url = desk.done[-1][1]
    assert url.startswith("https://www.google.com/search?q=")
    assert "/" not in url.removeprefix("https://www.google.com/search?q=")


async def test_unknown_or_missing_browser_falls_back(tools: PcTools, desk: FakeDesktop) -> None:
    await tools.run(call("web_search", query="moto", browser="Netscape"))
    assert desk.done[-1][2] is None  # not a browser we know: the default one
    out = await tools.run(call("web_search", query="moto", browser="Firefox"))
    assert "default browser" in out.text and not out.error  # not installed on this PC


async def test_empty_query_is_an_error(tools: PcTools, desk: FakeDesktop) -> None:
    out = await tools.run(call("web_search", query="   "))
    assert out.error and not any(d[0] == "url" for d in desk.done)


def test_search_engine_is_configurable_but_https_only() -> None:
    bing = PcSettings(web_search_url="https://www.bing.com/search?q={query}")
    assert bing.web_search_url.startswith("https://www.bing.com")
    for bad in ("http://www.google.com/search?q={query}", "https://www.google.com/"):
        with pytest.raises(ValidationError):
            PcSettings(web_search_url=bad)


def test_prompt_sends_web_searches_to_the_tool_and_forbids_spoken_confirmations() -> None:
    assert "web_search" in SYSTEM_PROMPT_TOOLS
    assert 'write "Confermi?" or another yes/no question about an action yourself' in (
        SYSTEM_PROMPT_TOOLS.replace("\n", " ")
    )


# --- "Confermo." after Claude's question is not a false wake ----------------------------------


def verifying(**kw: Any) -> Any:
    from claudio.intake import RequestFilter

    return RequestFilter(verify_wake=True, **kw)


def test_short_answer_to_a_recent_question_is_not_a_false_wake() -> None:
    r = Commands()
    assert decide("Confermo.", r, f=verifying()).kind is Kind.FALSE_WAKE  # no question asked
    r.answer_expected = True
    assert decide("Confermo.", r, f=verifying()).kind is Kind.ANSWER
    assert decide("No, va bene così.", r, f=verifying()).kind is Kind.ANSWER
    # A whole sentence without the name is still the TV, question or not.
    long = "e poi gli ho detto che non era il caso"
    assert decide(long, r, f=verifying()).kind is Kind.FALSE_WAKE


async def test_answer_expected_lasts_only_a_while(matcher: CommandMatcher) -> None:
    client = FakeClient(["Lo cerco su Chrome. Confermi?"])
    r = hybrid(matcher, brain(load_pricing(PRICES), client))
    clock = Monotonic()
    r.clock = clock
    await say(r, "cerca dainese moto")
    assert r.asked_question and r.answer_expected
    clock.t += ANSWER_WINDOW_S + 1
    assert r.asked_question and not r.answer_expected


# --- empty phrases never end the listening session --------------------------------------------


async def test_window_survives_one_empty_phrase_when_an_answer_is_expected(
    fake_vad, vad_settings, make_frames, matcher, monkeypatch
) -> None:
    monkeypatch.setattr(LocalResponder, "answer_expected", property(lambda self: True))
    assistant, speaker, _, _ = build(
        fake_vad, vad_settings, matcher, ["che ore sono", "", "ripeti"], window_s=5.0
    )
    await talk(assistant, make_frames, speaker, requests=3, tail_frames=100)
    outcomes = [row["outcome"] for row in assistant.history]
    assert outcomes == ["ok", "empty", "ok", "timeout"]


async def test_every_empty_phrase_leaves_the_session_open(
    fake_vad, vad_settings, make_frames, matcher
) -> None:
    assistant, speaker, _, _ = build(
        fake_vad, vad_settings, matcher, ["che ore sono", "", ""], window_s=8.0
    )
    await talk(assistant, make_frames, speaker, requests=3, tail_frames=140)
    assert [row["outcome"] for row in assistant.history] == ["ok", "empty", "empty", "timeout"]


# --- the whole behaviour, not only web searches: direct tools, and typing after a launch -------


async def test_open_website_needs_no_yes_and_is_https_only(
    tools: PcTools, desk: FakeDesktop
) -> None:
    assert tools.level(call("open_website", url="youtube.com")) == 1
    out = await tools.run(call("open_website", url="youtube.com", browser="Edge"))
    assert not out.error and desk.done[-1] == ("url", "https://youtube.com", "msedge.exe")
    await tools.run(call("open_website", url="http://www.dainese.com/it"))
    assert desk.done[-1][1] == "https://www.dainese.com/it"  # upgraded, never plain http
    for bad in ("file:///C:/Windows/system32/calc.exe", "ms-settings:privacy", "dainese moto"):
        out = await tools.run(call("open_website", url=bad))
        assert out.error, bad
    assert sum(d[0] == "url" for d in desk.done) == 2


def test_prompt_prefers_direct_tools_to_typing() -> None:
    prompt = SYSTEM_PROMPT_TOOLS.replace("\\\n", "").replace("\n", " ")
    assert "open_website" in prompt
    assert "type and press keys only when no tool does it" in prompt


class SlowDesktop(FakeDesktop):
    """Chrome's window shows up only a few looks after the launch, as on 26/10."""

    def __init__(self, appears_after: int) -> None:
        super().__init__()
        self.looks = 0
        self.opens_windows = False  # the window comes by `windows()`, after `appears_after` looks
        self.appears_after = appears_after
        self.chrome = Window(9, "Nuova scheda - Google Chrome", "chrome.exe")
        self.open_windows = [Window(1, "Senza nome - Blocco note", "notepad.exe", active=True)]

    def windows(self) -> list[Window]:
        self.looks += 1
        if self.looks > self.appears_after and self.chrome not in self.open_windows:
            self.open_windows = [*self.open_windows, self.chrome]
        return self.open_windows


def slow_tools(desk: FakeDesktop, home: Path, clock: Monotonic) -> PcTools:
    def sleep(s: float) -> None:
        clock.t += s

    return PcTools(desk, PcSettings(), home=home, clock=clock, sleep=sleep)


async def test_typing_right_after_a_launch_waits_for_its_window(tmp_path: Path) -> None:
    desk, clock = SlowDesktop(appears_after=10), Monotonic()  # past the open_app polling
    t = slow_tools(desk, tmp_path, clock)
    await t.run(call("open_app", name="Google Chrome"))
    before = clock.t
    out = await t.run(call("type_text", text="Dainese Moto"))
    t.close()
    assert not out.error and clock.t > before  # type_text itself waited for the window
    focus = desk.done.index(("focus", "Nuova scheda - Google Chrome"))
    assert desk.done[focus + 1] == ("keys", "Dainese Moto")  # into Chrome, after it appeared
    assert desk.looks > 3


async def test_a_named_window_of_a_new_app_is_waited_for(tmp_path: Path) -> None:
    desk, clock = SlowDesktop(appears_after=10), Monotonic()  # past the open_app polling
    t = slow_tools(desk, tmp_path, clock)
    await t.run(call("open_app", name="Google Chrome"))
    before = clock.t
    out = await t.run(call("type_text", text="ciao", window="Chrome"))
    t.close()
    assert (
        clock.t > before
        and not out.error
        and ("focus", "Nuova scheda - Google Chrome") in desk.done
    )


async def test_without_a_launch_a_missing_window_fails_at_once(tmp_path: Path) -> None:
    desk, clock = SlowDesktop(appears_after=99), Monotonic()
    t = slow_tools(desk, tmp_path, clock)
    out = await t.run(call("type_text", text="ciao", window="Chrome"))
    t.close()
    assert out.error and clock.t == 1000.0  # nothing was waited for


async def test_a_window_that_never_comes_types_nothing(tmp_path: Path) -> None:
    desk, clock = SlowDesktop(appears_after=99), Monotonic()
    t = slow_tools(desk, tmp_path, clock)
    await t.run(call("open_app", name="Google Chrome"))
    start = clock.t
    out = await t.run(call("type_text", text="ciao"))
    t.close()
    assert out.error and out.text == (
        "Not typed: no window of Google Chrome found. If it is open under another title, "
        "call list_windows."
    )
    assert not any(d[0] in ("keys", "paste") for d in desk.done)  # not into the editor in front
    assert clock.t - start <= 3.5  # waited about WINDOW_WAIT_S, not forever


# --- "chiudi" alone: the answer to Claude, or the conversation on the screen --------------------


class Conversation:
    """The wide bar, open."""

    is_open, holds_command, shows_command, hides_command = True, False, False, False

    def close(self) -> bool:
        self.is_open, was = False, self.is_open
        return was


async def test_chiudi_after_a_question_of_claudes_is_its_answer(matcher: CommandMatcher) -> None:
    replies = ("Chrome è ancora aperto: lo chiudo?", "Fatto.", "Che altro?")
    client = ScriptedClient(*(([reply], "end_turn", []) for reply in replies))
    r = hybrid(matcher, brain(load_pricing(PRICES), client))
    r.actions.chat = screen = Conversation()
    r.clock = clock = Monotonic()
    await say(r, "chrome è aperto?")
    assert await say(r, "chiudi") == "Fatto."
    assert screen.is_open
    assert await say(r, "chiudi") == ""  # no question any more: it is the conversation
    assert not screen.is_open
    await say(r, "raccontami qualcosa")
    screen.is_open = True
    clock.t += ANSWER_WINDOW_S + 1  # an old question
    assert await say(r, "chiudi") == ""
    assert not screen.is_open


async def test_chiudi_over_confermi_never_cancels_it(
    matcher: CommandMatcher, tools: PcTools
) -> None:
    client = ScriptedClient(([], "tool_use", [use("close_window", window="YouTube")]))
    b = acting_brain(load_pricing(PRICES), client, tools)
    r = LocalResponder(
        matcher,
        ActionRunner(Recorder().ctx()),
        fallback=b.ask,
        fallback_awaiting=lambda: b.awaiting,
        fallback_cancel=b.cancel_pending,
    )
    r.actions.chat = screen = Conversation()
    await say(r, "chiudi youtube")
    assert b.awaiting
    said = await say(r, "chiudi")
    assert b.awaiting  # not a yes and not a no: he asks once more
    assert "Cosa devo chiudere" not in said and CANCELLED not in said
    assert screen.is_open


async def test_chiudi_with_the_exact_command_in_sight_is_a_no(
    matcher: CommandMatcher, tools: PcTools, desk: FakeDesktop
) -> None:
    """22/12: the bar opened by itself to show it, and "chiudi" sends both away."""
    ask_first = use("run_command", command="Get-Date", purpose="vedere l'ora")
    client = ScriptedClient(([], "tool_use", [ask_first]))
    b = acting_brain(load_pricing(PRICES), client, tools)
    r = LocalResponder(
        matcher,
        ActionRunner(Recorder().ctx()),
        fallback=b.ask,
        fallback_awaiting=lambda: b.awaiting,
        fallback_cancel=b.cancel_pending,
    )
    r.actions.chat = screen = Conversation()
    screen.holds_command = screen.shows_command = True
    await say(r, "che ore sono sul pc, secondo windows?")
    assert b.awaiting
    assert (await say(r, "chiudi")).strip() == CANCELLED
    assert not b.awaiting and not screen.is_open
    assert not [done for done in desk.done if done[0] == "command"]
    assert len(client.calls) == 1  # nothing more is asked of Claude


async def test_the_contact_the_message_and_enter_are_one_question(
    tools: PcTools, desk: FakeDesktop
) -> None:
    """23/12: "scrivi a Marta su WhatsApp e invia" asked twice. In one reply, one yes does it all,
    in order; that it goes to the first result, unseen, is the user's own choice."""
    desk.open_windows = [Window(1, "WhatsApp", "WhatsApp.Root.exe", active=True)]
    calls = [
        use("press_keys", keys=["ctrl+f"]),
        use("type_text", text="Marta", window="WhatsApp"),
        use("press_keys", keys=["enter"]),
        use("type_text", text="arrivo", window="WhatsApp"),
        use("press_keys", keys=["enter"]),
    ]
    for n, each in enumerate(calls):
        each.id = f"tu_{n}"
    client = ScriptedClient(([], "tool_use", calls), (["Inviato."], "end_turn", []))
    b = acting_brain(load_pricing(PRICES), client, tools)
    question = await ask(b, "scrivi a Marta su WhatsApp che arrivo e invia")
    assert '"Marta"' in question and '"arrivo"' in question
    assert question.count("Confermi?") == 1 and not pressed(desk)
    assert (await ask(b, "sì")).endswith("Inviato.") and not b.awaiting
    assert pressed(desk) == ["^f", "Marta", "{ENTER}", "arrivo", "{ENTER}"]


def pressed(desk: FakeDesktop) -> list[str]:
    return [what for kind, what in desk.done if kind == "keys"]


FIND_MARTA = [("press_keys", {"keys": ["ctrl+f"]}), ("type_text", {"text": "Marta"})]
ENTER = ("press_keys", {"keys": ["enter"]})
MESSAGE = ("type_text", {"text": "arrivo"})
PASTE = ("press_keys", {"keys": ["ctrl+v"]})


@pytest.mark.parametrize(
    ("reply", "waits"),
    [
        ([*FIND_MARTA, ENTER, MESSAGE, ENTER], [False, True, True, True, False]),
        ([*FIND_MARTA, ENTER, PASTE, ENTER], [False, True, True, True, False]),
        ([*FIND_MARTA, ENTER], [False, True, True]),  # the message comes in the next reply
        ([MESSAGE, ENTER], [False, False]),
        ([("press_keys", {"keys": ["escape"]}), MESSAGE, ENTER], [False, False, False]),
        ([PASTE, ENTER], [False, False]),
        ([ENTER], [False]),
    ],
)
async def test_a_search_has_the_time_to_find_before_the_next_keys(
    tools: PcTools, reply: list[tuple[str, dict[str, Any]]], waits: list[bool]
) -> None:
    """Enter pressed before the list is filtered leaves the chat that was open: the message would
    go there. After the message nothing is left to find: Enter goes at once."""
    calls = [ToolCall(f"t{n}", name, args) for n, (name, args) in enumerate(reply)]
    await tools.prepare(calls)
    assert [tools.pause_before(c) > 0 for c in calls] == waits


@pytest.mark.parametrize("how", ["cancelled", "stopped"])
async def test_basta_while_the_search_is_waited_for_types_nothing_more(
    tools: PcTools, desk: FakeDesktop, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """The review of 23/12: the wait was after the last look at "basta", and the message went into
    the window the user had moved to."""
    monkeypatch.setattr("claudio.pc.tools.SEARCH_SETTLE_S", 0.3)
    desk.open_windows = [
        Window(1, "WhatsApp", "WhatsApp.Root.exe", active=True),
        Window(2, "Capo - Teams", "ms-teams.exe"),
    ]
    calls = [use(name, **args) for name, args in [*FIND_MARTA, ENTER, MESSAGE, ENTER]]
    for n, each in enumerate(calls):
        each.id = f"tu_{n}"
    client = ScriptedClient(
        ([], "tool_use", calls), (["Ecco."], "end_turn", []), (["Ecco."], "end_turn", [])
    )
    b = acting_brain(load_pricing(PRICES), client, tools)
    await ask(b, "scrivi a Marta che arrivo e invia")
    job = asyncio.create_task(ask(b, "sì"))
    async with asyncio.timeout(5):
        while len(pressed(desk)) < 3:
            await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)
    if how == "cancelled":
        job.cancel()
    else:
        b.stop_acting()
    desk.open_windows = [replace(w, active=w.handle == 2) for w in desk.open_windows]
    await asyncio.gather(job, return_exceptions=True)
    await ask(b, "che ore sono a Tokyo")
    await asyncio.sleep(0.4)
    assert pressed(desk) == ["^f", "Marta", "{ENTER}"]

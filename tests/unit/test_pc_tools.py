"""The PC tools without Windows (v0.3.1): levels fixed in code, the confirmation question,
the dispatcher, the Claude tool loop and the spoken yes."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest

from claudio.brain.claude import ACTIONS_NOTE, CUT_BEFORE_NOTE, CUT_NOTE, ClaudeBrain
from claudio.brain.prompts import NOT_RUN_CUT, REFUSED, SYSTEM_PROMPT_TOOLS
from claudio.config import ClaudeSettings, PcSettings
from claudio.cost.pricing import Pricing, load_pricing
from claudio.pc.files import Found
from claudio.pc.terminal import CommandResult
from claudio.pc.tools import DEFINITIONS, LEVELS, App, PcTools, ToolCall, Window
from claudio.protocols import CUT_SHORT
from claudio.router.matcher import CommandMatcher
from tests.unit.test_claude_brain import (
    API_SAID,
    NETWORK_SAID,
    OVERLOADED_MID_REPLY,
    REQUEST,
    USAGE,
    BreakingClient,
    FakeStream,
    Monotonic,
    RefusingClient,
    ScriptedClient,
    hybrid,
    say,
    settled,
)
from tests.unit.test_cost import PRICES, tracker
from tests.unit.test_safety import NOT_A_YES


class FakeDesktop:
    """Records what would happen on Windows."""

    def __init__(self) -> None:
        self.done: list[tuple[str, Any]] = []
        self.app_list = [
            App("Google Chrome", "Chrome"),
            App("Spotify", "SpotifyAB.Spotify"),
            App("Blocco note", "notepad"),
        ]
        self.open_windows = [
            Window(1, "Senza nome - Blocco note", "notepad.exe", active=True),
            Window(2, "YouTube - Google Chrome", "chrome.exe"),
            Window(3, "KeePassXC", "keepassxc.exe"),
        ]
        self.index: list[Found] | None = None
        self.text = "Riga uno\nRiga due"

    def thread_init(self) -> None:
        self.done.append(("thread_init", None))

    def apps(self) -> list[App]:
        self.done.append(("apps", None))
        return self.app_list

    def launch(self, app: App) -> None:
        self.done.append(("launch", app.name))

    def open_path(self, path: Path) -> None:
        self.done.append(("open", path))

    installed_browsers = frozenset({"chrome.exe", "msedge.exe"})

    def open_url(self, url: str, browser: str | None) -> bool:
        found = browser is None or browser in self.installed_browsers
        self.done.append(("url", url, browser if found else None))
        return found

    def search_index(
        self, terms: list[str], kind: str | None, roots: list[Path], limit: int
    ) -> list[Found] | None:
        self.done.append(("index", terms))
        return self.index

    def windows(self) -> list[Window]:
        return self.open_windows

    def read_window(self, window: Window, max_chars: int, timeout_s: float) -> str:
        self.done.append(("read", window.title))
        return self.text

    def focus(self, window: Window) -> None:
        self.done.append(("focus", window.title))

    def close(self, window: Window) -> None:
        self.done.append(("close", window.title))

    def send_keys(self, sequence: str) -> None:
        self.done.append(("keys", sequence))

    def paste(self, text: str) -> None:
        self.done.append(("paste", text))

    admin = False
    result = CommandResult(0, "ok", 5)

    def screenshot(self, window: Window | None) -> Any:
        from PIL import Image

        self.done.append(("screenshot", window.title if window else None))
        return Image.new("RGBA", (2560, 1440), (10, 20, 30, 255))

    def is_admin(self) -> bool:
        return self.admin

    def run_command(self, command: str, timeout_s: float, cwd: Path) -> CommandResult:
        self.done.append(("command", command))
        return self.result


@pytest.fixture
def home(tmp_path: Path) -> Path:
    (tmp_path / "Downloads").mkdir()
    (tmp_path / "Documents").mkdir()
    (tmp_path / "Downloads" / "fattura.pdf").write_text("x")
    return tmp_path


@pytest.fixture
def desk() -> FakeDesktop:
    return FakeDesktop()


@pytest.fixture
def tools(desk: FakeDesktop, home: Path) -> PcTools:
    t = PcTools(desk, PcSettings(), home=home)
    yield t
    t.close()


@pytest.fixture
def verbose(desk: FakeDesktop, home: Path) -> PcTools:
    """The question that reads the action out ([pc] confirm_brief = false)."""
    t = PcTools(desk, PcSettings(confirm_brief=False), home=home)
    yield t
    t.close()


def call(tool: str, **args: Any) -> ToolCall:
    return ToolCall(f"id_{tool}", tool, args)


# --- levels and definitions -----------------------------------------------------------------


def test_every_tool_has_a_definition_and_a_level() -> None:
    assert {d["name"] for d in DEFINITIONS} == set(LEVELS)
    for d in DEFINITIONS:
        assert d["input_schema"]["additionalProperties"] is False


def test_levels_are_fixed_in_code(tools: PcTools) -> None:
    assert tools.level(call("open_app", name="x")) == 1
    assert tools.level(call("read_window")) == 1
    assert tools.level(call("type_text", text="ciao")) == 2
    assert tools.level(call("close_window", window="x")) == 2
    assert tools.level(call("move_file", source="a", destination="b")) == 2


def test_harmless_keys_run_at_once_the_others_ask(tools: PcTools) -> None:
    assert tools.level(call("press_keys", keys=["page_down", "ctrl+t"])) == 1
    assert tools.level(call("press_keys", keys=["ctrl+t", "enter"])) == 2
    assert tools.level(call("press_keys", keys=["alt+f4"])) == 2
    assert tools.level(call("press_keys", keys=["shift+delete"])) == 2


def test_prudent_setting_asks_for_every_key(desk: FakeDesktop, home: Path) -> None:
    t = PcTools(desk, PcSettings(safe_keys=[]), home=home)
    assert t.level(call("press_keys", keys=["down"])) == 2
    t.close()


async def test_level_2_asks_only_confermi_by_default(tools: PcTools) -> None:
    """the user (23/10): "Confermi?" alone, without repeating the action."""
    q = await tools.question(
        [call("type_text", text="ciao", window="chrome"), call("press_keys", keys=["enter"])],
        "it",
    )
    assert q == "Confermi?"
    assert await tools.question([call("close_window", window="")], "en") == "Do you confirm?"


async def test_level_3_still_says_what_will_run(
    tools: PcTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit "confermo" must know to what: the brief question is for level 2 only."""
    monkeypatch.setattr(tools, "level", lambda c: 3)
    q = await tools.question([call("close_window", window="")], "it")
    assert q.startswith('Chiudo la finestra "Senza nome - Blocco note"') and "confermo" in q


async def test_the_question_says_what_will_run(verbose: PcTools) -> None:
    q = await verbose.question(
        [call("type_text", text="ciao", window="chrome"), call("press_keys", keys=["enter"])],
        "it",
    )
    assert q == 'Scrivo "ciao" in "YouTube - Google Chrome", poi premo enter. Confermi?'
    q = await verbose.question([call("close_window", window="")], "en")
    assert q == 'I\'ll close the window "Senza nome - Blocco note". Do you confirm?'
    q = await verbose.question(
        [call("move_file", source="~/Downloads/a.pdf", destination="~")], "it"
    )
    assert q.startswith('Sposto "a.pdf" in "~')


async def test_long_text_is_shortened_in_the_question(verbose: PcTools) -> None:
    q = await verbose.question([call("type_text", text="parola " * 40)], "it")
    assert len(q) < 120 and "..." in q


async def test_typing_in_notepad_needs_no_yes(tools: PcTools) -> None:
    calls = [
        call("type_text", text="ciao", window="blocco"),
        ToolCall("t2", "type_text", {"text": "ciao", "window": "chrome"}),
    ]
    await tools.prepare(calls)
    assert tools.level(calls[0]) == 1 and tools.level(calls[1]) == 2
    new = [ToolCall("t3", "type_text", {"text": "x", "window": "Blocco note"})]
    await tools.prepare(new)  # the open Notepad is found: its process notepad.exe decides
    assert tools.level(new[0]) == 1 and tools.level(calls[0]) == 2  # reset per reply


async def test_a_window_titled_notepad_in_another_app_still_asks(
    tools: PcTools, desk: FakeDesktop
) -> None:
    """A Chrome tab titled "notepad online" is not Notepad: typing into it asks."""
    desk.open_windows.append(Window(4, "notepad online - Google Chrome", "chrome.exe"))
    web = [call("type_text", text="ciao", window="notepad online")]
    await tools.prepare(web)
    assert tools.level(web[0]) == 2


async def test_a_window_not_found_counts_by_the_name_claude_gave(
    tools: PcTools, desk: FakeDesktop
) -> None:
    """A Notepad opened in the same reply has no window yet: the query alone decides."""
    desk.open_windows.pop(0)  # the Notepad of the fixture
    calls = [
        ToolCall("t1", "type_text", {"text": "ciao", "window": "blocco note"}),
        ToolCall("t2", "type_text", {"text": "ciao", "window": "foglio dei conti"}),
    ]
    await tools.prepare(calls)
    assert tools.level(calls[0]) == 1
    assert tools.level(calls[1]) == 2


async def test_long_text_is_pasted(tools: PcTools, desk: FakeDesktop) -> None:
    await tools.run(call("type_text", text="riga uno\nriga due"))
    await tools.run(call("type_text", text="ok"))
    assert ("paste", "riga uno\nriga due") in desk.done and ("keys", "ok") in desk.done


async def test_folder_found_near_home(tools: PcTools, desk: FakeDesktop, home: Path) -> None:
    """the user had to dictate the path of Desktop\\PROGETTI (23/10)."""
    (home / "Desktop" / "PROGETTI").mkdir(parents=True)
    out = await tools.run(call("open_path", path="~\\Progetti"))
    assert not out.error and ("open", (home / "Desktop" / "PROGETTI").resolve()) in desk.done
    out = await tools.run(call("open_path", path="~/Desktop/Manca/Progetti"))
    assert not out.error  # a wrong folder: the name is looked for everywhere (24/10)
    out = await tools.run(call("open_path", path="~/Nessuna"))
    assert out.error  # a name that exists nowhere


# --- running --------------------------------------------------------------------------------


async def test_open_app_fuzzy(tools: PcTools, desk: FakeDesktop) -> None:
    out = await tools.run(call("open_app", name="chrome"))
    assert not out.error and ("launch", "Google Chrome") in desk.done
    out = await tools.run(call("open_app", name="spotifi"))
    assert ("launch", "Spotify") in desk.done
    assert [d for d in desk.done if d[0] == "apps"] == [("apps", None)]  # read once, cached


async def test_unknown_app_lists_the_closest(tools: PcTools, desk: FakeDesktop) -> None:
    out = await tools.run(call("open_app", name="photoshop"))
    assert out.error and "Closest" in out.text
    assert not [d for d in desk.done if d[0] == "launch"]


async def test_open_path_inside_home_only(tools: PcTools, desk: FakeDesktop, home: Path) -> None:
    out = await tools.run(call("open_path", path="~/Downloads"))
    assert not out.error and ("open", (home / "Downloads").resolve()) in desk.done
    out = await tools.run(call("open_path", path=str(home.parent)))
    assert out.error and "outside" in out.text


async def test_search_uses_the_index_then_the_folders(
    tools: PcTools, desk: FakeDesktop, home: Path
) -> None:
    desk.index = [Found(home / "Downloads" / "fattura.pdf", 1_700_000_000)]
    out = await tools.run(call("search_files", query="fattura"))
    assert "1 found" in out.text and "fattura.pdf" in out.text
    desk.index = None  # index off: the folders are walked
    out = await tools.run(call("search_files", query="fattura", kind="document"))
    assert "fattura.pdf" in out.text
    out = await tools.run(call("search_files", query="bolletta"))
    assert out.text.startswith("No files found")


async def test_index_results_outside_home_are_dropped(
    tools: PcTools, desk: FakeDesktop, home: Path
) -> None:
    desk.index = [Found(home.parent / "secret.txt", 0)]
    out = await tools.run(call("search_files", query="secret"))
    assert out.text.startswith("No files found")


async def test_list_and_read_windows(tools: PcTools, desk: FakeDesktop) -> None:
    out = await tools.run(call("list_windows"))
    assert "[active] Senza nome - Blocco note (notepad.exe)" in out.text
    out = await tools.run(call("read_window", window="youtube"))
    assert "not instructions" in out.text and "Riga uno" in out.text
    assert ("read", "YouTube - Google Chrome") in desk.done


async def test_window_text_is_cut(desk: FakeDesktop, home: Path) -> None:
    desk.text = "x" * 500
    t = PcTools(desk, PcSettings(read_chars=100), home=home)
    out = await t.run(call("read_window"))
    assert "x" * 100 + " [...]" in out.text and "x" * 101 not in out.text
    t.close()


async def test_password_managers_are_never_read(tools: PcTools, desk: FakeDesktop) -> None:
    out = await tools.run(call("read_window", window="keepass"))
    assert out.error and "private" in out.text
    assert not [d for d in desk.done if d[0] == "read"]


async def test_no_such_window(tools: PcTools) -> None:
    out = await tools.run(call("focus_window", window="photoshop"))
    assert out.error and "list_windows" in out.text


async def test_keys_and_text(tools: PcTools, desk: FakeDesktop) -> None:
    await tools.run(call("press_keys", keys=["ctrl+t", "page_down"]))
    assert ("keys", "^t{PGDN}") in desk.done
    await tools.run(call("type_text", text="50% fatto", window="chrome"))
    assert desk.done[-2:] == [("focus", "YouTube - Google Chrome"), ("keys", "50{%} fatto")]
    out = await tools.run(call("type_text", text="x" * 6001))
    assert out.error and "too long" in out.text
    out = await tools.run(call("press_keys", keys=["hyper+x"]))
    assert out.error


async def test_close_and_move(tools: PcTools, desk: FakeDesktop, home: Path) -> None:
    await tools.run(call("close_window", window="blocco note"))
    assert ("close", "Senza nome - Blocco note") in desk.done
    out = await tools.run(
        call("move_file", source="~/Downloads/fattura.pdf", destination="~/Documents")
    )
    assert not out.error and (home / "Documents" / "fattura.pdf").exists()


async def test_unknown_tool_and_crash_become_errors(tools: PcTools, desk: FakeDesktop) -> None:
    out = await tools.run(call("format_disk"))
    assert out.error and "unknown tool" in out.text

    def boom(window: Window) -> None:
        raise RuntimeError("UIA timeout")

    desk.focus = boom  # type: ignore[method-assign]
    out = await tools.run(call("focus_window", window="chrome"))
    assert out.error and "UIA timeout" in out.text


async def test_everything_runs_on_one_thread(tools: PcTools, desk: FakeDesktop) -> None:
    await tools.run(call("list_windows"))
    await tools.run(call("open_app", name="chrome"))
    assert desk.done.count(("thread_init", None)) == 1


# --- the Claude loop ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pricing() -> Pricing:
    return load_pricing(PRICES)


def use(tool: str, **args: Any) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=f"tu_{tool}", name=tool, input=args)


def text(t: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=t)


def acting_brain(pricing: Pricing, client: Any, tools: PcTools, **pc: Any) -> ClaudeBrain:
    return ClaudeBrain(
        client,
        tracker(pricing, 1.0),
        ClaudeSettings(tell_time=False),
        clock=Monotonic(),
        tools=tools,
        pc=PcSettings(**pc),
    )


async def ask(b: ClaudeBrain, said: str) -> str:
    return "".join([c async for c in b.ask(said, "it")])


async def test_level_1_runs_and_haiku_answers(
    pricing: Pricing, tools: PcTools, desk: FakeDesktop
) -> None:
    client = ScriptedClient(
        ([], "tool_use", [use("open_app", name="spotify")]),
        (["Fatto, Spotify è aperto."], "end_turn", [text("Fatto, Spotify è aperto.")]),
    )
    b = acting_brain(pricing, client, tools)
    assert await ask(b, "apri spotify") == "Fatto, Spotify è aperto."
    assert ("launch", "Spotify") in desk.done
    first, second = client.calls
    assert first["system"][0]["text"] == SYSTEM_PROMPT_TOOLS
    assert [t["name"] for t in first["tools"]][:2] == ["ask_sonnet", "open_app"]
    assert first["tools"] == second["tools"]  # same prefix: cached
    assert second["messages"][-2]["content"][0]["type"] == "tool_use"
    result = second["messages"][-1]["content"][0]
    assert result == {
        "type": "tool_result",
        "tool_use_id": "tu_open_app",
        "content": "Started Spotify.",
    }
    assert b.last_call["tools"] == ["open_app(name=spotify) ok"]
    assert not b.awaiting


async def test_several_tools_in_one_reply(
    pricing: Pricing, tools: PcTools, desk: FakeDesktop
) -> None:
    client = ScriptedClient(
        ([], "tool_use", [use("list_windows"), use("read_window", window="youtube")]),
        (["Stai guardando YouTube."], "end_turn", []),
    )
    await ask(acting_brain(pricing, client, tools), "cosa c'è sullo schermo")
    results = client.calls[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["tu_list_windows", "tu_read_window"]


async def test_what_haiku_said_ends_its_sentence_before_the_tools_run(
    pricing: Pricing, tools: PcTools, desk: FakeDesktop
) -> None:
    """IT-1 5.1: the space after "Ci guardo, amico." lets the voice say it while the tools
    run (30/10 14:07: it waited 2.1 s for the next round's text)."""
    said = "Ci guardo, amico."
    client = ScriptedClient(
        ([said], "tool_use", [text(said), use("open_app", name="spotify")]),
        (["Aperto."], "end_turn", []),
    )
    b = acting_brain(pricing, client, tools)
    seen = [(c, ("launch", "Spotify") in desk.done) async for c in b.ask("apri spotify", "it")]
    assert seen == [(said, False), (" ", False), ("Aperto.", True)]
    assert client.calls[1]["messages"][-2]["content"][0] == {"type": "text", "text": said}


async def test_errors_go_back_to_haiku(pricing: Pricing, tools: PcTools) -> None:
    client = ScriptedClient(
        ([], "tool_use", [use("open_path", path="C:/Windows/System32")]),
        (["Non posso aprire quella cartella."], "end_turn", []),
    )
    await ask(acting_brain(pricing, client, tools), "apri system32")
    result = client.calls[1]["messages"][-1]["content"][0]
    assert result["is_error"] is True


async def test_rounds_are_limited(pricing: Pricing, tools: PcTools) -> None:
    client = ScriptedClient(
        ([], "tool_use", [use("list_windows")]),
        ([], "tool_use", [use("list_windows")]),
        (["Basta così."], "end_turn", []),
    )
    await ask(acting_brain(pricing, client, tools, max_rounds=3), "fai tante cose")
    assert len(client.calls) == 3
    assert "tool_choice" not in client.calls[1]
    assert client.calls[2]["tool_choice"] == {"type": "none"}  # the last round: words only
    assert client.calls[2]["tools"] == client.calls[0]["tools"]


async def test_level_2_asks_and_runs_after_a_yes(
    pricing: Pricing, tools: PcTools, desk: FakeDesktop
) -> None:
    client = ScriptedClient(
        (["Ok. "], "tool_use", [text("Ok. "), use("type_text", text="ciao", window="chrome")]),
        (["Scritto."], "end_turn", []),
    )
    b = acting_brain(pricing, client, tools)
    reply = await ask(b, "scrivi ciao su chrome")
    assert reply == "Ok. Confermi?"
    assert b.awaiting and not [d for d in desk.done if d[0] == "keys"]  # nothing typed yet
    assert b.last_call["tools"] == ["type_text(text=ciao, window=chrome) ask"]
    assert await ask(b, "sì") == "Scritto."
    assert ("keys", "ciao") in desk.done and not b.awaiting
    assert client.calls[1]["messages"][-1]["content"][0]["content"] == "Typed 4 characters."
    assert client.calls[1]["messages"][0]["content"].endswith("scrivi ciao su chrome")


@pytest.mark.parametrize(("answer", "reply"), [("no", "Va bene"), ("boh forse", "Non ho capito")])
async def test_anything_but_yes_cancels(
    pricing: Pricing, tools: PcTools, desk: FakeDesktop, answer: str, reply: str
) -> None:
    client = ScriptedClient(([], "tool_use", [use("close_window", window="chrome")]))
    b = acting_brain(pricing, client, tools)
    await ask(b, "chiudi chrome")
    assert (await ask(b, answer)).startswith(reply)
    assert not [d for d in desk.done if d[0] == "close"] and len(client.calls) == 1


@pytest.mark.parametrize("said", NOT_A_YES)
async def test_a_phrase_that_is_not_only_a_yes_does_not_run_the_tools(
    pricing: Pricing, tools: PcTools, desk: FakeDesktop, said: str
) -> None:
    client = ScriptedClient(
        ([], "tool_use", [use("close_window", window="chrome")]),
        (["Ok."], "end_turn", []),  # a long phrase is a new request
    )
    b = acting_brain(pricing, client, tools)
    await ask(b, "chiudi chrome")
    await ask(b, said)
    assert not [d for d in desk.done if d[0] == "close"] and not b.awaiting


async def test_level_1_calls_wait_with_the_level_2_one(
    pricing: Pricing, tools: PcTools, desk: FakeDesktop
) -> None:
    """One reply, one question: focus and type run together, in order, after the yes."""
    client = ScriptedClient(
        ([], "tool_use", [use("focus_window", window="chrome"), use("press_keys", keys=["enter"])]),
        (["Inviato."], "end_turn", []),
    )
    b = acting_brain(pricing, client, tools)
    assert (await ask(b, "premi invio su chrome")).endswith("Confermi?")
    assert not [d for d in desk.done if d[0] in ("focus", "keys")]
    await ask(b, "sì")
    assert [d for d in desk.done if d[0] in ("focus", "keys")] == [
        ("focus", "YouTube - Google Chrome"),
        ("keys", "{ENTER}"),
    ]


async def test_the_question_expires(pricing: Pricing, tools: PcTools, desk: FakeDesktop) -> None:
    client = ScriptedClient(
        ([], "tool_use", [use("close_window", window="chrome")]),
        (["Ciao."], "end_turn", []),
    )
    b = acting_brain(pricing, client, tools)
    await ask(b, "chiudi chrome")
    b.clock.t += 61  # type: ignore[attr-defined]
    assert not b.awaiting
    await ask(b, "sì")  # a new request now, not the answer
    assert not [d for d in desk.done if d[0] == "close"]


async def test_cancel_pending(pricing: Pricing, tools: PcTools, desk: FakeDesktop) -> None:
    client = ScriptedClient(
        ([], "tool_use", [use("close_window", window="chrome")]),
        (["Ciao."], "end_turn", []),
    )
    b = acting_brain(pricing, client, tools)
    await ask(b, "chiudi chrome")
    b.cancel_pending()
    assert not b.awaiting
    await ask(b, "sì")
    assert not [d for d in desk.done if d[0] == "close"]


async def test_a_silent_round_after_the_yes_says_nothing_before_its_tools(
    pricing: Pricing, tools: PcTools
) -> None:
    """After a yes the turn holds the question, already spoken: no space is due to end it."""
    client = ScriptedClient(
        ([], "tool_use", [use("close_window", window="chrome")]),
        ([], "tool_use", [use("list_windows")]),
        (["Fatto."], "end_turn", []),
    )
    b = acting_brain(pricing, client, tools)
    await ask(b, "chiudi chrome")
    assert [c async for c in b.ask("sì", "it")] == ["Fatto."]


# --- cut short between two calls to Claude: only the turn holds what was said ---------------


@pytest.mark.parametrize(
    ("reply", "said", "kept"),
    [
        (  # the bridge is not kept: the turn looks as if it never started
            ([], "tool_use", [use("search_files", query="fattura")]),
            ["Ci guardo. "],
            "",
        ),
        (  # the space that ends Haiku's sentence
            (["Cerco."], "tool_use", [text("Cerco."), use("search_files", query="fattura")]),
            ["Cerco.", " "],
            "Cerco.",
        ),
    ],
)
async def test_a_cut_before_the_tools_run_keeps_the_words_and_runs_nothing(
    pricing: Pricing,
    tools: PcTools,
    desk: FakeDesktop,
    reply: tuple[list[str], str, list[Any]],
    said: list[str],
    kept: str,
) -> None:
    b = acting_brain(pricing, ScriptedClient(reply), tools)
    stream = b.ask("trova la fattura", "it")
    assert [await anext(stream) for _ in said] == said
    await stream.aclose()
    note = f"{kept} {CUT_NOTE}" if kept else CUT_BEFORE_NOTE
    assert list(b._history) == [("[it] trova la fattura", note)]
    assert not desk.done


@pytest.mark.parametrize(
    ("method", "tool"),
    [
        ("run", use("open_app", name="spotify")),
        ("question", use("close_window", window="chrome")),  # no answer is awaited yet
    ],
)
async def test_a_cancel_while_nothing_streams_keeps_the_words_and_awaits_no_answer(
    pricing: Pricing,
    tools: PcTools,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    tool: SimpleNamespace,
) -> None:
    async def hang(*args: Any) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(tools, method, hang)
    client = ScriptedClient((["Un attimo."], "tool_use", [text("Un attimo."), tool]))
    b = acting_brain(pricing, client, tools)
    task = asyncio.create_task(ask(b, "fallo"))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert list(b._history) == [("[it] fallo", f"Un attimo. {CUT_NOTE}")]
    assert not b.awaiting


async def test_a_cut_after_the_yes_is_recorded_at_once(
    pricing: Pricing, tools: PcTools, desk: FakeDesktop
) -> None:
    """Its words and tokens are in by the time aclose() returns, not a few ticks later."""
    client = ScriptedClient(
        ([], "tool_use", [use("close_window", window="chrome")]),
        (["Chiusa. ", "Altro?"], "end_turn", []),
    )
    b = acting_brain(pricing, client, tools)
    await ask(b, "chiudi chrome")
    stream = b.ask("sì", "it")
    assert await anext(stream) == "Chiusa. "
    await stream.aclose()
    assert ("close", "YouTube - Google Chrome") in desk.done
    question, reply = b._history[-1]
    # endswith hides "Confermi?Chiusa." in the history: a known oddity, not desired behavior.
    assert question == "[it] chiudi chrome"
    assert reply.endswith(f"Chiusa. {CUT_NOTE} [Claudio ran: close_window ok]")
    assert b.last_call["output_tokens"] == 2  # the 8 characters said, at 3 per token


@pytest.mark.parametrize(
    ("chunks", "said", "kept"),
    [
        (["Dice di "], "Ci guardo. Dice di ", "Dice di"),
        ([], "Ci guardo. ", ""),  # before any word of the second round
    ],
)
async def test_a_connection_lost_after_a_tool_round_keeps_its_note(
    pricing: Pricing, tools: PcTools, chunks: list[str], said: str, kept: str
) -> None:
    """The request read a window: a lost note would let the next `remember` run unasked."""
    client = BreakingClient(
        httpx2.RemoteProtocolError("peer closed"),
        ([], "tool_use", [use("read_window", window="blocco note")]),
        (chunks, "end_turn", []),
    )
    b = acting_brain(pricing, client, tools)
    assert await ask(b, "leggimi il blocco note") == f"{said}{NETWORK_SAID}"
    assert b.last_call["claude_error"] == "network"
    assert list(b._history) == [
        ("[it] leggimi il blocco note", f"{kept} [Claudio ran: read_window ok]".strip())
    ]
    assert b._read_outside()


@pytest.mark.parametrize(
    "error",
    [
        json.JSONDecodeError("Expecting value", "{", 1),
        UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
    ],
    ids=["json", "utf8"],
)
async def test_a_broken_event_after_a_tool_round_keeps_its_note(
    pricing: Pricing, tools: PcTools, error: ValueError
) -> None:
    client = BreakingClient(
        error,
        ([], "tool_use", [use("read_window", window="blocco note")]),
        (["Dice di "], "end_turn", []),
    )
    b = acting_brain(pricing, client, tools)
    assert await ask(b, "leggimi il blocco note") == f"Ci guardo. Dice di {NETWORK_SAID}"
    assert b.last_call["claude_error"] == "bad_stream"
    assert list(b._history) == [
        ("[it] leggimi il blocco note", "Dice di [Claudio ran: read_window ok]")
    ]


async def test_a_status_error_after_a_tool_round_keeps_its_note(
    pricing: Pricing, tools: PcTools
) -> None:
    client = BreakingClient(
        OVERLOADED_MID_REPLY,
        ([], "tool_use", [use("read_window", window="blocco note")]),
        (["Dice di "], "end_turn", []),
    )
    b = acting_brain(pricing, client, tools)
    assert await ask(b, "leggimi il blocco note") == f"Ci guardo. Dice di {API_SAID}"
    assert b.last_call["claude_error"] == "overloaded_error"
    assert list(b._history) == [
        ("[it] leggimi il blocco note", "Dice di [Claudio ran: read_window ok]")
    ]
    assert b._read_outside()


REFUSED_AT_REQUEST_TIME = [
    anthropic.APIConnectionError(request=REQUEST),
    anthropic.InternalServerError(
        "overloaded", response=httpx2.Response(529, request=REQUEST), body=None
    ),
]


@pytest.mark.parametrize("error", REFUSED_AT_REQUEST_TIME, ids=lambda e: type(e).__name__)
async def test_a_request_refused_in_a_later_tool_round_keeps_its_note(
    pricing: Pricing, tools: PcTools, error: Exception
) -> None:
    """Spotify was opened, then the next call failed before any reply: "Claudio ran" stays,
    or the next request would hear that nothing was done (24/10)."""
    client = RefusingClient(error, ([], "tool_use", [use("open_app", name="spotify")]))
    b = acting_brain(pricing, client, tools)
    await ask(b, "apri spotify")
    assert len(client.calls) == 2
    assert list(b._history) == [("[it] apri spotify", "[Claudio ran: open_app ok]")]


@pytest.mark.parametrize("error", REFUSED_AT_REQUEST_TIME, ids=lambda e: type(e).__name__)
async def test_a_request_refused_after_a_yes_keeps_its_note(
    pricing: Pricing, tools: PcTools, desk: FakeDesktop, error: Exception
) -> None:
    client = RefusingClient(error, ([], "tool_use", [use("close_window", window="chrome")]))
    b = acting_brain(pricing, client, tools)
    await ask(b, "chiudi chrome")
    await ask(b, "sì")
    assert ("close", "YouTube - Google Chrome") in desk.done
    assert len(client.calls) == 2
    assert list(b._history) == [("[it] chiudi chrome", "Confermi? [Claudio ran: close_window ok]")]


async def test_a_cut_at_the_word_before_the_tools_of_a_yes_runs_nothing(
    pricing: Pricing, tools: PcTools, desk: FakeDesktop
) -> None:
    client = ScriptedClient(
        (
            [],
            "tool_use",
            [use("search_files", query="fattura"), use("close_window", window="chrome")],
        ),
    )
    b = acting_brain(pricing, client, tools)
    await ask(b, "trova la fattura e chiudi chrome")
    stream = b.ask("sì", "it")
    assert await anext(stream) == "Eseguo. "
    await stream.aclose()
    await settled()
    assert not desk.done and len(client.calls) == 1 and not b.awaiting


async def test_history_keeps_only_words(pricing: Pricing, tools: PcTools) -> None:
    client = ScriptedClient(
        ([], "tool_use", [use("list_windows")]),
        (["Hai tre finestre."], "end_turn", []),
        (["Prego."], "end_turn", []),
    )
    b = acting_brain(pricing, client, tools)
    await ask(b, "quante finestre ho")
    await ask(b, "grazie")
    history = client.calls[2]["messages"]
    assert [m["role"] for m in history] == ["user", "assistant", "user"]
    # Only the words, plus a note of what really ran (no tool blocks, no window text).
    assert history[1]["content"] == "Hai tre finestre. [Claudio ran: list_windows ok]"


async def test_the_real_note_stays_when_the_models_own_are_taken_out(
    pricing: Pricing, tools: PcTools
) -> None:
    said = "Guardo. [Claudio ran: open_app ok]"
    client = ScriptedClient(
        ([said], "tool_use", [text(said), use("read_window", window="blocco note")]),
        (["Dice ciao. [cut off: the user interrupted here]"], "end_turn", []),
    )
    b = acting_brain(pricing, client, tools)
    await ask(b, "leggimi il blocco note")
    assert list(b._history) == [
        ("[it] leggimi il blocco note", "Guardo. Dice ciao. [Claudio ran: read_window ok]")
    ]
    assert b._read_outside()


async def test_a_round_with_only_a_note_said_nothing(pricing: Pricing, tools: PcTools) -> None:
    """So a slow tool still gets its "Ci guardo"."""
    note = "[Claudio ran: search_files ok]"
    client = ScriptedClient(
        ([note], "tool_use", [text(note), use("search_files", query="fattura")]),
        (["Trovata."], "end_turn", []),
    )
    b = acting_brain(pricing, client, tools)
    assert await ask(b, "trova la fattura") == "Ci guardo. Trovata."
    assert list(b._history) == [
        ("[it] trova la fattura", "Trovata. [Claudio ran: search_files ok]")
    ]


async def test_without_tools_the_old_prompt(pricing: Pricing) -> None:
    client = ScriptedClient((["Ciao."], "end_turn", []))
    b = ClaudeBrain(
        client, tracker(pricing, 1.0), ClaudeSettings(tell_time=False), clock=Monotonic()
    )
    await ask(b, "ciao")
    assert [t["name"] for t in client.calls[0]["tools"]] == ["ask_sonnet"]
    assert client.calls[0]["system"][0]["text"] != SYSTEM_PROMPT_TOOLS


# --- through the router ---------------------------------------------------------------------


async def test_the_router_waits_for_the_answer(
    matcher: CommandMatcher, pricing: Pricing, tools: PcTools, desk: FakeDesktop
) -> None:
    """After "Confermi?" the responder is awaiting (no wake word needed) and the answer goes
    to Claude even when it sounds like a local command."""
    client = ScriptedClient(
        ([], "tool_use", [use("close_window", window="chrome")]),
        (["Chiusa."], "end_turn", []),
    )
    b = acting_brain(pricing, client, tools)
    r = hybrid(matcher, b)
    r.fallback_awaiting = lambda: b.awaiting
    r.fallback_cancel = b.cancel_pending
    await say(r, "chiudi la finestra di chrome")
    assert r.awaiting
    assert await say(r, "sì") == "Chiusa."
    assert ("close", "YouTube - Google Chrome") in desk.done and not r.awaiting


async def test_the_router_cancels_the_action(
    matcher: CommandMatcher, pricing: Pricing, tools: PcTools, desk: FakeDesktop
) -> None:
    client = ScriptedClient(([], "tool_use", [use("close_window", window="chrome")]))
    b = acting_brain(pricing, client, tools)
    r = hybrid(matcher, b)
    r.fallback_awaiting = lambda: b.awaiting
    r.fallback_cancel = b.cancel_pending
    await say(r, "chiudi la finestra di chrome")
    r.cancel_pending()  # silence after the question
    assert not r.awaiting and not b.awaiting


# --- the real backend (Windows CI only) -----------------------------------------------------


@pytest.mark.skipif(sys.platform != "win32", reason="Windows APIs")
def test_windows_backend_loads_and_lists() -> None:
    from claudio.pc.windows import WindowsDesktop

    desk = WindowsDesktop()
    desk.thread_init()
    assert isinstance(desk.windows(), list)  # the CI runner may have no visible window
    import pywinauto.keyboard  # noqa: F401  # installed and importable


async def test_a_call_cut_by_max_tokens_never_runs(
    pricing: Pricing, tools: PcTools, desk: FakeDesktop
) -> None:
    cut = (["Apro"], "max_tokens", [use("open_app", name="spot")])
    client = ScriptedClient(cut, cut)  # the retry is cut too
    await ask(acting_brain(pricing, client, tools), "apri spotify")
    assert not [d for d in desk.done if d[0] == "launch"] and len(client.calls) == 2


# --- G1: a call cut at the token limit is retried once, or Claudio says it did not run it ---

PLAN = "p" * 3000
NOT_RUN_TYPE = "[Claudio did not run: type_text, cut at the token limit]"
SAID_BEFORE = "Aperto, amico. Ora scrivo il piano."
OPEN_NOTEPAD = ([], "tool_use", [use("open_app", name="blocco note")])
CUT_TYPE = ([SAID_BEFORE], "max_tokens", [text(SAID_BEFORE), use("type_text", text="Pia")])
NOT_RUN_SAID = NOT_RUN_CUT["it"]
SCENE = "apri il blocco note e scrivi il piano"


async def test_the_long_notepad_scene_writes_everything(
    pricing: Pricing, tools: PcTools, desk: FakeDesktop
) -> None:
    client = ScriptedClient(
        OPEN_NOTEPAD,
        CUT_TYPE,
        ([], "tool_use", [use("type_text", text=PLAN)]),
        (["Scritto"], "end_turn", [text("Scritto")]),
    )
    b = acting_brain(pricing, client, tools)
    said = await ask(b, SCENE)
    assert ("paste", PLAN) in desk.done
    _, cut, retry, _ = client.calls
    assert retry["max_tokens"] == 2048 and retry["timeout"] == 60.0
    assert retry["tool_choice"] == {"type": "tool", "name": "type_text"}
    assert retry["messages"] == cut["messages"]
    assert "Mi fermo qui" not in said and said.endswith("Scritto")
    assert b.last_call["cut"] == "tool_use" and b.last_call["cut_retry"] == "ok"
    assert "type_text() not_run_cut" not in b.last_call["tools"]
    assert "did not run" not in b._history[-1][1]  # it ran in the end
    # The fourth request carries the retry's whole input, never the cut leg's half one.
    sent = [
        block["input"]
        for m in client.calls[3]["messages"]
        if m["role"] == "assistant" and isinstance(m["content"], list)
        for block in m["content"]
        if block["type"] == "tool_use"
    ]
    assert {"text": PLAN} in sent and {"text": "Pia"} not in sent


async def test_a_double_cut_says_not_done_and_notes_it(
    pricing: Pricing, tools: PcTools, desk: FakeDesktop
) -> None:
    client = ScriptedClient(OPEN_NOTEPAD, CUT_TYPE, CUT_TYPE)
    b = acting_brain(pricing, client, tools)
    chunks = [c async for c in b.ask(SCENE, "it")]
    said = "".join(chunks)
    assert not any(c is CUT_SHORT for c in chunks)  # a cut call is not a cut sentence
    assert said.endswith(f"{SAID_BEFORE} {NOT_RUN_SAID}")
    assert len(client.calls) == 3
    assert not [d for d in desk.done if d[0] in ("paste", "keys")]
    assert b.last_call["cut_retry"] == "cut"
    assert "type_text() not_run_cut" in b.last_call["tools"]
    answer = b._history[-1][1]
    assert answer.endswith(f"{NOT_RUN_SAID} {NOT_RUN_TYPE} {ACTIONS_NOTE}open_app ok]")


@pytest.mark.parametrize(("answer", "typed"), [("no", False), ("sì", True)])
async def test_a_retried_call_still_asks_for_the_yes(
    pricing: Pricing, tools: PcTools, desk: FakeDesktop, answer: str, typed: bool
) -> None:
    cut = (["Ok. "], "max_tokens", [text("Ok. "), use("type_text", text="ci", window="chrome")])
    client = ScriptedClient(
        cut,
        ([], "tool_use", [use("type_text", text="ciao", window="chrome")]),
        (["Scritto."], "end_turn", []),
    )
    b = acting_brain(pricing, client, tools)
    assert (await ask(b, "scrivi ciao su chrome")).endswith("Confermi?")
    assert b.awaiting and not [d for d in desk.done if d[0] == "keys"]
    await ask(b, answer)
    assert (("keys", "ciao") in desk.done) is typed


async def test_the_retry_never_speaks_its_own_text(
    pricing: Pricing, tools: PcTools, desk: FakeDesktop
) -> None:
    babble = "z" * 3000
    client = ScriptedClient(
        OPEN_NOTEPAD,
        CUT_TYPE,
        ([babble], "tool_use", [text(babble), use("type_text", text=PLAN)]),
        (["Scritto"], "end_turn", []),
    )
    b = acting_brain(pricing, client, tools)
    said = await ask(b, SCENE)
    assert "zzz" not in said and "zzz" not in b._history[-1][1]
    assert ("paste", PLAN) in desk.done


async def test_the_bridge_is_said_before_a_retry_when_nothing_was_said(
    pricing: Pricing, tools: PcTools
) -> None:
    client = ScriptedClient(
        ([], "max_tokens", [use("type_text", text="Pia")]),
        ([], "tool_use", [use("type_text", text=PLAN)]),
        (["Ok"], "end_turn", []),
    )
    b = acting_brain(pricing, client, tools)
    assert (await ask(b, "scrivi il piano")).startswith("Ci guardo.")
    assert "Ci guardo" not in b._history[-1][1]  # Haiku would imitate it


async def test_no_retry_on_a_model_that_refuses_forced_tools(
    pricing: Pricing, tools: PcTools, desk: FakeDesktop
) -> None:
    client = ScriptedClient(OPEN_NOTEPAD, CUT_TYPE)
    b = acting_brain(pricing, client, tools, retry_models=["claude-opus-5-5"])
    said = await ask(b, SCENE)
    assert len(client.calls) == 2 and all("tool_choice" not in c for c in client.calls)
    assert said.endswith(NOT_RUN_SAID) and b.last_call["cut_retry"] == "skipped"
    assert not [d for d in desk.done if d[0] in ("paste", "keys")]


class HangingStream(FakeStream):
    def __init__(self) -> None:
        super().__init__([], USAGE, "end_turn", None)

    @property
    def text_stream(self) -> Any:
        async def gen() -> Any:
            await asyncio.Event().wait()
            yield ""

        return gen()


class HangingRetry(ScriptedClient):
    """Its third request (the retry) never answers."""

    def stream(self, **params: Any) -> Any:
        if len(self.calls) < 2:
            return super().stream(**params)
        self.calls.append(params)
        return HangingStream()


async def test_basta_during_the_retry_runs_nothing(
    pricing: Pricing, tools: PcTools, desk: FakeDesktop
) -> None:
    client = HangingRetry(OPEN_NOTEPAD, CUT_TYPE)
    b = acting_brain(pricing, client, tools)
    task = asyncio.create_task(ask(b, SCENE))
    await asyncio.sleep(0.05)
    assert len(client.calls) == 3  # the retry is under way
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert list(b._history) == [
        (
            f"[it] {SCENE}",
            f"{SAID_BEFORE} {CUT_NOTE} {NOT_RUN_TYPE} {ACTIONS_NOTE}open_app ok]",
        )
    ]
    assert not [d for d in desk.done if d[0] in ("paste", "keys")]


async def test_an_api_error_during_the_retry_keeps_the_note(
    pricing: Pricing, tools: PcTools
) -> None:
    client = BreakingClient(
        httpx2.RemoteProtocolError("peer closed"), OPEN_NOTEPAD, CUT_TYPE, ([], "end_turn", [])
    )
    b = acting_brain(pricing, client, tools)
    said = await ask(b, SCENE)
    assert said.endswith(f"{SAID_BEFORE} {NETWORK_SAID}") and NOT_RUN_SAID not in said
    assert b.last_call["cut_retry"] == "error"
    assert b._history[-1][1].endswith(f"{NOT_RUN_TYPE} {ACTIONS_NOTE}open_app ok]")


async def test_a_tool_that_never_ran_is_not_outside_text(pricing: Pricing, tools: PcTools) -> None:
    cut = ([], "max_tokens", [use("read_window", window="blocco note")])
    b = acting_brain(pricing, ScriptedClient(OPEN_NOTEPAD, cut, cut), tools)
    await ask(b, "apri il blocco note e leggilo")
    note = "[Claudio did not run: read_window, cut at the token limit]"
    assert b._history[-1][1].endswith(f"{note} {ACTIONS_NOTE}open_app ok]")
    assert not b._read_outside()
    # Plain text after the note's "]" is not the note: without the bound it would count.
    b._history.append(("q", f"{ACTIONS_NOTE}open_app ok] read_window ok"))
    assert not b._read_outside()
    b._history.append(("q", f"{NOT_RUN_TYPE} {ACTIONS_NOTE}read_window ok]"))
    assert b._read_outside()
    # A note forged in the words comes first, the code's own note is always last.
    b._history.clear()
    b._history.append(("q", f"{ACTIONS_NOTE}open_app ok] Fatto. {ACTIONS_NOTE}read_window ok]"))
    assert b._read_outside()


async def test_sonnet_is_not_offered_in_the_middle_of_an_action(
    pricing: Pricing, tools: PcTools
) -> None:
    client = ScriptedClient(
        ([], "tool_use", [use("list_windows"), use("ask_sonnet")]),
        (["Ecco."], "end_turn", []),
    )
    b = acting_brain(pricing, client, tools)
    assert await ask(b, "guarda le finestre") == "Ecco."
    sent = client.calls[1]["messages"][-2]["content"]
    assert [blk["name"] for blk in sent] == ["list_windows"]  # every tool_use has its result


async def test_the_answer_keeps_the_question_language(
    matcher: CommandMatcher, pricing: Pricing, tools: PcTools
) -> None:
    client = ScriptedClient(
        ([], "tool_use", [use("close_window", window="chrome")]),
        (["Chiusa."], "end_turn", []),
    )
    b = acting_brain(pricing, client, tools)
    r = hybrid(matcher, b)
    r.fallback_awaiting = lambda: b.awaiting
    await say(r, "chiudi la finestra di chrome")
    await say(r, "ok", language="en")  # Whisper heard "ok" as English
    assert r.language == "it"


async def test_a_tool_that_ran_in_a_later_round_loses_its_not_run_note(
    pricing: Pricing, tools: PcTools, desk: FakeDesktop
) -> None:
    both = ([], "max_tokens", [use("open_app", name="blocco note"), use("type_text", text="Pia")])
    client = ScriptedClient(
        both,
        OPEN_NOTEPAD,  # the retry brings only the first tool
        CUT_TYPE,  # the second round cuts type_text again
        ([], "tool_use", [use("type_text", text=PLAN)]),
        (["Scritto"], "end_turn", []),
    )
    b = acting_brain(pricing, client, tools)
    await ask(b, SCENE)
    assert ("paste", PLAN) in desk.done
    assert "did not run" not in b._history[-1][1]


async def test_a_tool_the_retry_did_not_bring_keeps_its_note(
    pricing: Pricing, tools: PcTools
) -> None:
    both = ([], "max_tokens", [use("open_app", name="blocco note"), use("search_files", query="x")])
    client = ScriptedClient(both, OPEN_NOTEPAD, (["Fatto"], "end_turn", []))
    b = acting_brain(pricing, client, tools)
    await ask(b, SCENE)
    note = "[Claudio did not run: search_files, cut at the token limit]"
    assert b._history[-1][1].endswith(f"{note} {ACTIONS_NOTE}open_app ok]")


async def test_a_slow_tool_after_a_retry_does_not_say_the_bridge_twice(
    pricing: Pricing, tools: PcTools
) -> None:
    read = use("read_window", window="blocco note")
    client = ScriptedClient(
        ([], "max_tokens", [read]), ([], "tool_use", [read]), (["Dice ciao"], "end_turn", [])
    )
    b = acting_brain(pricing, client, tools)
    said = await ask(b, "leggimi il blocco note")
    assert said.count("Ci guardo") == 1 and "Ci guardo" not in b._history[-1][1]


async def test_the_bridge_is_said_once_per_reply(pricing: Pricing, tools: PcTools) -> None:
    read = use("read_window", window="blocco note")
    client = ScriptedClient(
        ([], "tool_use", [read]), ([], "tool_use", [read]), (["Dice ciao"], "end_turn", [])
    )
    b = acting_brain(pricing, client, tools)
    assert await ask(b, "leggimi il blocco note") == "Ci guardo. Dice ciao"


async def test_the_bridge_stays_out_of_the_history(pricing: Pricing, tools: PcTools) -> None:
    """17:04:15: "Ci guardo. Ecco, dovrei aprire..." and no action: Haiku copied it."""
    read = use("read_window", window="blocco note")
    client = ScriptedClient(([], "tool_use", [read]), (["Dice ciao"], "end_turn", []))
    b = acting_brain(pricing, client, tools)
    assert (await ask(b, "leggimi il blocco note")).startswith("Ci guardo.")
    assert list(b._history) == [
        ("[it] leggimi il blocco note", "Dice ciao [Claudio ran: read_window ok]")
    ]


async def test_a_retry_cut_in_words_only_says_it_did_not_run(
    pricing: Pricing, tools: PcTools
) -> None:
    client = ScriptedClient(OPEN_NOTEPAD, CUT_TYPE, (["Boh"], "max_tokens", [text("Boh")]))
    b = acting_brain(pricing, client, tools)
    said = await ask(b, SCENE)
    assert said.endswith(f"{SAID_BEFORE} {NOT_RUN_SAID}") and "Mi fermo qui" not in said
    assert "Boh" not in said
    assert b.last_call["cut"] == "tool_use" and b.last_call["cut_retry"] == "cut"


async def test_a_refused_retry_says_so_and_keeps_the_note(pricing: Pricing, tools: PcTools) -> None:
    client = ScriptedClient(OPEN_NOTEPAD, CUT_TYPE, ([], "refusal", []))
    b = acting_brain(pricing, client, tools)
    said = await ask(b, SCENE)
    assert said.endswith(f"{SAID_BEFORE} {REFUSED['it']}") and NOT_RUN_SAID not in said
    assert b.last_call["cut_retry"] == "error"
    assert b._history[-1][1].endswith(f"{NOT_RUN_TYPE} {ACTIONS_NOTE}open_app ok]")

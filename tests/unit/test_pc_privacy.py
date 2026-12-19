"""What counts as private: words in the title or process, and Chrome incognito windows."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from claudio.config import PcSettings
from claudio.pc import privacy
from claudio.pc.tools import PcTools, ToolCall, Window
from tests.unit.test_pc_tools import FakeDesktop, retitle


@pytest.fixture
def desk() -> FakeDesktop:
    return FakeDesktop()


@pytest.fixture
def tools(desk: FakeDesktop, tmp_path: Path) -> Any:
    t = PcTools(desk, PcSettings(), home=tmp_path)
    yield t
    t.close()


def call(name: str, id: str = "t1", **args: Any) -> ToolCall:
    return ToolCall(id, name, args)


def test_incognito_mark_in_italian_and_english() -> None:
    assert privacy.incognito_in(["x", "about:blank - Google Chrome (In incognito)"])
    assert privacy.incognito_in(["about:blank - Google Chrome (Incognito)"])


def test_a_page_about_incognito_is_not_private() -> None:
    names = ["Incognito mode explained - YouTube - Google Chrome", "Nuova scheda"]
    assert not privacy.incognito_in(names)


def test_a_failed_walk_counts_as_incognito() -> None:
    def walk() -> Iterator[str]:
        yield "first"
        raise RuntimeError("UI Automation failed")

    assert privacy.incognito_in(walk())


def test_a_slow_walk_counts_as_incognito() -> None:
    ticks = iter([0.0, privacy.INCOGNITO_TIMEOUT_S + 1.0])  # the clock is read once per name
    assert privacy.incognito_in(["a", "b", "c"], clock=lambda: next(ticks))


def test_the_walk_is_bounded() -> None:
    read = 0

    def walk() -> Iterator[str]:
        nonlocal read
        for index in range(1000):
            read += 1
            yield "about:blank (Incognito)" if index == 998 else "plain"

    assert not privacy.incognito_in(walk())
    assert read <= privacy.INCOGNITO_NODES


def test_private_by_word_or_incognito() -> None:
    words = PcSettings().private_windows
    assert privacy.is_private(Window(1, "Conti-banca.kdbx - KeePassXC", "keepassxc.exe"), words)
    assert privacy.is_private(
        Window(2, "YouTube - Google Chrome", "chrome.exe", incognito=True), words
    )
    assert not privacy.is_private(Window(2, "YouTube - Google Chrome", "chrome.exe"), words)


async def test_incognito_window_is_never_read_nor_shot(tools: PcTools, desk: FakeDesktop) -> None:
    desk.open_windows[1] = Window(2, "YouTube - Google Chrome", "chrome.exe", incognito=True)
    read = await tools.run(call("read_window", window="YouTube"))
    shot = await tools.run(call("look_at_screen", window="YouTube"))
    assert read.error and shot.error
    assert not [d for d in desk.done if d[0] in ("read", "screenshot")]


# --- private titles never reach Claude or the online voice -------------------------------------

SECRETS = ("Conti-banca", "Referto-medico")


@pytest.fixture
def private_desk(desk: FakeDesktop) -> FakeDesktop:
    desk.open_windows = [
        Window(1, "Senza nome - Blocco note", "notepad.exe", active=True),
        Window(2, "YouTube - Google Chrome", "chrome.exe"),
        Window(3, "Conti-banca.kdbx - KeePassXC", "keepassxc.exe"),
        Window(4, "Referto-medico - Google Chrome", "chrome.exe", incognito=True),
    ]
    return desk


def test_list_windows_hides_private_titles(tools: PcTools, private_desk: FakeDesktop) -> None:
    shown = tools._list_windows()
    assert "private window (keepassxc.exe)" in shown
    assert "private window (chrome.exe)" in shown
    assert "YouTube - Google Chrome" in shown
    assert not any(secret in shown for secret in SECRETS)


@pytest.mark.parametrize("window", ["keepassxc", "chrome"])
@pytest.mark.parametrize("tool", ["focus_window", "close_window", "read_window", "look_at_screen"])
async def test_no_tool_result_carries_a_private_title(
    tools: PcTools, private_desk: FakeDesktop, tool: str, window: str
) -> None:
    if window == "chrome":  # the incognito window must be the only one of Chrome
        private_desk.open_windows = [w for w in private_desk.open_windows if w.handle != 2]
    outcome = await tools.run(call(tool, window=window))
    assert not any(secret in outcome.text for secret in SECRETS)


@pytest.mark.parametrize("tool", ["close_window", "type_text"])
async def test_the_spoken_question_hides_a_private_title(
    tools: PcTools, private_desk: FakeDesktop, tool: str
) -> None:
    extra = {"text": "ciao"} if tool == "type_text" else {}
    said = await tools.describe_calls([call(tool, window="keepassxc", **extra)])
    assert "keepassxc (privata)" in said
    assert not any(secret in said for secret in SECRETS)


async def test_a_private_window_is_found_only_by_its_program(
    tools: PcTools, private_desk: FakeDesktop
) -> None:
    by_title = await tools.run(call("focus_window", window="Conti-banca"))
    assert by_title.error
    assert ("focus", "Conti-banca.kdbx - KeePassXC") not in private_desk.done
    by_program = await tools.run(call("focus_window", window="keepassxc"))
    assert not by_program.error
    assert ("focus", "Conti-banca.kdbx - KeePassXC") in private_desk.done


async def test_the_typed_into_check_hides_a_private_title(
    tools: PcTools, private_desk: FakeDesktop
) -> None:
    named = call("type_text", text="ciao", window="chrome")
    await tools.describe_calls([named])  # the question names the public Chrome tab
    retitle(private_desk, 2, "Conti-banca password - Google Chrome")
    outcome = await tools.run(named)
    assert outcome.error and "Nothing was typed" in outcome.text
    assert not any(secret in outcome.text for secret in SECRETS)

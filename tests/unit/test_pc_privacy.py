"""What counts as private: words in the title or process, and Chrome incognito windows."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from claudio.config import PcSettings
from claudio.pc import privacy
from claudio.pc.tools import PcTools, ToolCall, Window
from tests.unit.test_pc_tools import FakeDesktop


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

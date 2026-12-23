"""A command is read before "confermo" runs it (the user, 22/12), with the whole assistant: its
session, the silences, the router, Claude's brain and the wide bar. Graphics, panel, voice and PC
are pretend ones."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest

from claudio.app import State
from claudio.presence import follow as follower
from claudio.presence.extended import ExtendedBar
from claudio.presence.follow import follow
from claudio.safety.confirmation import ACTION_TTL_S, CANCELLED, HERE_IT_IS, SEE_FIRST
from tests.unit.test_extended_bar import BAR, DATE, PLACE, FakeGraphics, FakePanel, FakeWindow
from tests.unit.test_pc_tools import FakeDesktop
from tests.unit.test_presence_link import FakePresence
from tests.unit.timeline import Scene, inline_to_thread

ASK, RUN = "che ore sono sul pc secondo windows", ("command", "Get-Date")


class Screen(FakeGraphics):
    """The wide bar goes over a game only when it is asked for, not with `again`."""

    game = True

    def send(self, **message: Any) -> None:
        super().send(**message)
        if self.answers and message["do"] == "size":
            if message["size"] != "big":
                self.says(panel=None)
            elif not (self.game and message.get("again")):
                self.says(panel=PLACE, after=BAR)


class Talk:
    def __init__(self, scene: Scene, desk: FakeDesktop) -> None:
        self.scene, self.desk, self.screen = scene, desk, Screen()
        self.panels: list[FakePanel] = []
        self.page_comes, self.window = True, FakeWindow()
        self.bar = ExtendedBar(
            self.screen,  # type: ignore[arg-type]
            self._start,
            self.window,  # type: ignore[arg-type]
            idle_s=60.0,
            loop=asyncio.get_running_loop(),
            style=("ghiaccio", "nucleo", 38, 56),
        )
        scene.brain.on_show = self.bar.show_command
        scene.brain.hides_command = lambda: self.bar.hides_command
        scene.responder.actions.chat = self.bar
        self.bar.waiting = lambda: scene.responder.needs_voice
        scene.assistant.on_heard = scene.responder.heard
        scene.assistant.subscribe(self.bar.state)

    def _start(self, hear: Callable[[dict[str, Any]], None], *style: Any) -> FakePanel:
        self.panels.append(FakePanel(hear, style))
        if self.page_comes:
            asyncio.get_running_loop().call_soon(self.panels[-1].hear, {"ready": True})
        return self.panels[-1]

    async def says(self, text: str) -> str:
        before = len(self.scene.rows)
        await self.scene.say(text)
        await self.scene.until(lambda: len(self.scene.rows) > before, poll_s=0.002)
        return str(self.scene.rows[before].get("reply") or "").strip()

    async def silence(self) -> None:
        """Until only a phrase with the name is an answer."""
        await self.scene.until(lambda: self.scene.responder.name_needed, poll_s=0.002)

    @property
    def ran(self) -> bool:
        return RUN in self.desk.done


@pytest.fixture
async def talk(
    fake_vad: Any, vad_settings: Any, matcher: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Talk]:
    monkeypatch.setattr(asyncio, "to_thread", inline_to_thread)
    legs = (([], "tool_use", DATE), (["Fatto."], "end_turn", []))
    desk = FakeDesktop()
    scene = Scene(fake_vad, vad_settings, matcher, legs, desk=desk, home=tmp_path, window_s=60.0)
    yield Talk(scene, desk)
    await scene.close()


async def test_the_words_he_is_told_to_say_are_heard(talk: Talk) -> None:
    """Said whole Whisper writes them right, six times out of six; "chat" alone never did."""
    assert SEE_FIRST == "Prima va letto: dì apri la chat."
    await talk.says(ASK)
    assert await talk.says("confermo") == SEE_FIRST
    assert await talk.says("Apri la chat.") == HERE_IT_IS
    await talk.says("confermo")
    assert talk.ran


async def test_over_a_game_he_reads_it_and_then_it_runs(talk: Talk) -> None:
    await talk.says(ASK)
    assert await talk.says("confermo") == SEE_FIRST
    assert await talk.says("barra") == HERE_IT_IS
    assert not talk.ran
    await talk.says("confermo")
    assert talk.ran


@pytest.mark.parametrize("phrase", ["Claudio, barra", "Claudio, apri la barra"])
@pytest.mark.parametrize("tried", [False, True])
async def test_after_a_silence_the_bar_does_not_cancel_it(
    talk: Talk, phrase: str, tried: bool
) -> None:
    """It said «Dì confermo» and cancelled the command at the same moment."""
    await talk.says(ASK)
    if tried:
        assert await talk.says("confermo") == SEE_FIRST
    await talk.silence()
    assert await talk.says(phrase) == HERE_IT_IS
    assert talk.scene.brain.awaiting and talk.bar.shows_command
    await talk.says("confermo")
    assert talk.ran


@pytest.mark.parametrize(
    "phrase", ["barra", "apri la barra", "mostra la barra", "ingrandisci la barra", "apri la chat"]
)
@pytest.mark.parametrize("seen", [False, True])
async def test_asking_for_the_bar_never_cancels_the_command(
    talk: Talk, phrase: str, seen: bool
) -> None:
    """The question itself says that the command is in the bar. He leaves the game by himself and
    then says "barra", or he says it twice to read again: it was cancelled as soon as seen."""
    await talk.says(ASK)
    assert await talk.says("confermo") == SEE_FIRST
    if seen:
        talk.screen.game = False
        talk.screen.says(panel=PLACE, after=BAR)
    for _ in range(2):
        assert await talk.says(phrase) == HERE_IT_IS
        assert talk.bar.shows_command and not talk.ran
    await talk.says("confermo")
    assert talk.ran


async def test_with_the_panel_fallen_too_the_command_is_read_in_the_framed_window(
    talk: Talk,
) -> None:
    await talk.says(ASK)
    talk.panels[-1].hear({"gone": True})
    talk.screen.given_up = True
    talk.screen.says(size="hidden", panel=None)
    await asyncio.sleep(0)
    assert talk.window.is_open


@pytest.mark.parametrize("phrase", ["chiudi la barra", "togli la barra", "rimpicciolisci la barra"])
async def test_putting_the_bar_away_is_not_asking_to_read(talk: Talk, phrase: str) -> None:
    talk.screen.game = False
    await talk.says(ASK)
    await talk.says(phrase)
    assert not talk.scene.brain.awaiting
    await talk.says("confermo")
    assert not talk.ran


async def test_to_read_it_he_has_a_whole_minute(talk: Talk) -> None:
    """Asked for at the fiftieth second, it went away while he was reading."""
    clock = talk.scene.brain.clock
    await talk.says(ASK)
    clock.t += ACTION_TTL_S - 10  # type: ignore[attr-defined]
    assert await talk.says("Claudio, barra") == HERE_IT_IS
    clock.t += ACTION_TTL_S - 10  # type: ignore[attr-defined]
    await talk.says("Claudio, confermo")
    assert talk.ran


async def test_asking_for_the_bar_too_late_brings_nothing_back(talk: Talk) -> None:
    await talk.says(ASK)
    talk.scene.brain.clock.t += ACTION_TTL_S + 1  # type: ignore[attr-defined]
    assert await talk.says("Claudio, barra") != HERE_IT_IS
    await talk.says("Claudio, confermo")
    assert not talk.ran


async def test_he_may_read_for_as_long_as_he_likes(talk: Talk) -> None:
    await talk.says(ASK)
    await talk.says("barra")
    await talk.silence()
    await talk.says("Claudio, confermo")
    assert talk.ran


async def test_after_a_silence_the_bar_says_what_to_say(talk: Talk) -> None:
    """In his test the user said "confermo" twice for nothing, under «Ti ascolto» (22/12, 21:39)."""
    screen, responder = FakePresence(), talk.scene.responder
    follow(
        screen,  # type: ignore[arg-type]
        talk.scene.assistant,
        responder.actions.system,
        talk.scene.speaker,
        named=lambda: responder.yes_with_name,
    )
    talk.screen.game = False
    await talk.says(ASK)
    await talk.scene.until(lambda: screen.state == "ask", poll_s=0.002)
    assert "words" not in screen.sent[-1]  # «Confermi?»: the word alone is enough
    await talk.silence()
    await talk.scene.advance(0.5)
    said = [m for m in screen.sent if m["do"] == "state"][-1]
    assert (said["state"], said["words"]) == ("ask", "Di' «Claudio, confermo»")
    await talk.says("confermo")
    await talk.scene.advance(0.5)
    assert not talk.ran and screen.sent[-1].get("words") == said["words"]  # still there
    await talk.says("Claudio, confermo")
    await talk.scene.advance(0.5)
    assert talk.ran and responder.yes_with_name == ""
    assert "words" not in [m for m in screen.sent if m["do"] == "state"][-1]


async def test_when_it_is_too_late_the_bar_stops_saying_it(
    talk: Talk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nobody says that an action has got too old: the words stayed there for some ten seconds,
    and whoever obeyed them paid for a new request."""
    monkeypatch.setattr(follower, "LOOK_AGAIN_S", 0.01)
    screen, responder = FakePresence(), talk.scene.responder
    follow(
        screen,  # type: ignore[arg-type]
        talk.scene.assistant,
        responder.actions.system,
        talk.scene.speaker,
        named=lambda: responder.yes_with_name,
    )
    await talk.says(ASK)
    await talk.silence()
    await talk.scene.advance(0.5)
    # Never seen, over a game: «confermo» would only be told to read it first.
    assert screen.sent[-1]["words"] == "Di' «Claudio, apri la chat»"
    talk.screen.says(panel=PLACE, after=BAR)
    await asyncio.sleep(0.05)
    assert screen.sent[-1]["words"] == "Di' «Claudio, confermo»"
    told = len(screen.sent)
    await asyncio.sleep(0.05)
    assert len(screen.sent) == told  # it looks, and says nothing when nothing has changed
    talk.scene.brain.clock.t += ACTION_TTL_S  # type: ignore[attr-defined]
    await asyncio.sleep(0.05)
    assert screen.state == "listen" and "words" not in screen.sent[-1]


async def test_after_a_silence_a_voice_without_the_name_runs_nothing(talk: Talk) -> None:
    """The television: it cancels, as it always did, and he hears it."""
    await talk.says(ASK)
    await talk.silence()
    assert CANCELLED in await talk.says("che ore sono") or not talk.scene.brain.awaiting
    await talk.says("confermo")
    assert not talk.ran


@pytest.mark.parametrize(
    ("phrase", "level"),
    [
        *(
            (words, 3)
            for words in ("chat", "la chat", "mostra la chat", "voglio scrivere", "espandi")
        ),
        *((words, 2) for words in ("barra", "apri la barra", "apri la chat")),
    ],
)
async def test_after_a_silence_only_the_bar_and_only_for_a_command(
    talk: Talk, phrase: str, level: int
) -> None:
    """A video says "chat", then "sì": where a yes is enough, as for a web address, it would have
    run. With his name every phrase that asks to see is good."""
    await talk.says(ASK)
    action = talk.scene.brain._action
    assert action is not None
    action.level = level
    await talk.silence()
    assert await talk.says(phrase) != HERE_IT_IS
    assert not talk.scene.brain.awaiting
    await talk.says("confermo")
    assert not talk.ran


async def test_where_a_yes_is_enough_the_bar_asks_for_the_yes(talk: Talk) -> None:
    """Nobody makes him read a web address first: "barra" would be one step more."""
    await talk.says(ASK)
    action = talk.scene.brain._action
    assert action is not None
    action.level = 2
    await talk.silence()
    assert talk.bar.hides_command and talk.scene.responder.yes_with_name == "sì"
    assert await talk.says("Claudio, chat") == HERE_IT_IS


@pytest.mark.parametrize(
    "phrase", ["barra", "apri la chat", "apri chat", "Aprila chat.", "puoi aprire la chat"]
)
async def test_after_a_silence_the_bar_needs_no_name(talk: Talk, phrase: str) -> None:
    """the user, 22 and 23/12: showing it runs nothing. Then "confermo" alone is enough, as he is told,
    for as long as after any question."""
    await talk.says(ASK)
    await talk.silence()
    assert await talk.says(phrase) == HERE_IT_IS
    await talk.silence()
    await talk.says("confermo")
    assert not talk.ran and talk.scene.brain.awaiting
    assert await talk.says(phrase) == HERE_IT_IS
    await talk.says("confermo")
    assert talk.ran


@pytest.mark.parametrize("phrase", ["La barra.", "Ok, la barra."])
async def test_the_bar_with_its_article_shows_the_command(
    talk: Talk, phrase: str, caplog: pytest.LogCaptureFixture
) -> None:
    """the user's own words (22/12, 18:31 and 18:32). Alone "la barra" is a "chiudi la barra" that
    lost its verb and opens nothing; while a command waits it is asked for to read it. The second
    one cancelled the command."""
    await talk.says(ASK)
    with caplog.at_level(logging.INFO, "claudio.router.responder"):
        assert await talk.says(phrase) == HERE_IT_IS
    assert "Mostro il comando che aspetta «confermo»" in caplog.text
    assert talk.scene.brain.awaiting and not talk.ran


@pytest.mark.parametrize("phrase", ["no, mostra la chat", "no"])
async def test_a_no_is_a_no_whatever_it_names(talk: Talk, phrase: str) -> None:
    await talk.says(ASK)
    await talk.says(phrase)
    assert not talk.scene.brain.awaiting
    await talk.says("confermo")
    assert not talk.ran


async def test_a_panel_that_falls_before_it_is_read(talk: Talk) -> None:
    """The bar goes back to its size, and "confermo" ran what nobody had seen."""
    await talk.says(ASK)
    talk.panels[-1].hear({"gone": True})
    assert await talk.says("confermo") == SEE_FIRST
    assert await talk.says("barra") == HERE_IT_IS
    await talk.says("confermo")
    assert talk.ran


async def test_a_page_not_there_yet_shows_nothing(talk: Talk) -> None:
    talk.screen.game = talk.page_comes = False
    await talk.says(ASK)
    assert await talk.says("confermo") == SEE_FIRST
    talk.panels[-1].hear({"ready": True})
    await talk.says("confermo")
    assert talk.ran


async def test_a_page_that_is_stuck_runs_nothing(talk: Talk) -> None:
    """The panel is where it has to be, and the command has never appeared in it."""
    talk.screen.game = talk.page_comes = False
    await talk.says(ASK)
    page = talk.panels[-1]
    page.stuck = True
    page.hear({"ready": True})
    for _ in range(2):
        assert await talk.says("confermo") == SEE_FIRST
        assert await talk.says("barra") == HERE_IT_IS
    assert not talk.ran
    page.stuck = False
    page.writes()
    await talk.says("confermo")
    assert talk.ran


async def test_a_panel_left_under_other_windows_is_not_read(talk: Talk) -> None:
    """What happened to the conversation on 23/12, with a command that waits."""
    talk.screen.game = talk.screen.comes_up = False
    await talk.says(ASK)
    talk.screen.says(covered=True)
    assert await talk.says("confermo") == SEE_FIRST
    assert not talk.ran
    talk.screen.comes_up = True
    assert await talk.says("barra") == HERE_IT_IS
    await talk.says("confermo")
    assert talk.ran


async def test_with_the_graphics_already_given_up_it_is_read_in_the_framed_window(
    talk: Talk,
) -> None:
    talk.screen.given_up = True
    talk.screen.says(size="hidden", panel=None)
    await talk.says(ASK)
    assert talk.window.is_open
    talk.window.close()  # by hand, before he has read it
    assert await talk.says("confermo") == SEE_FIRST
    assert await talk.says("barra") == HERE_IT_IS and talk.window.is_open
    await talk.says("confermo")
    assert talk.ran


async def test_a_small_window_always_on_top_does_not_lock_him_out(talk: Talk) -> None:
    talk.screen.game = False
    await talk.says(ASK)
    talk.screen.says(covered=True)
    await talk.says("confermo")
    assert talk.ran


async def test_without_a_game_nothing_changes(talk: Talk) -> None:
    talk.screen.game = False
    await talk.says(ASK)
    await talk.says("confermo")
    assert talk.ran and talk.scene.assistant.state in tuple(State)


async def test_a_graphics_that_gives_up_leaves_the_framed_window(talk: Talk) -> None:
    """There the command is under the reply: "confermo" works as before the bar."""
    await talk.says(ASK)
    talk.screen.given_up = True
    talk.screen.says(size="hidden", panel=None)
    await asyncio.sleep(0)
    assert talk.window.is_open
    talk.window.close()  # by hand, before he has read it
    assert await talk.says("confermo") == SEE_FIRST
    assert await talk.says("barra") == HERE_IT_IS and talk.window.is_open
    await talk.says("confermo")
    assert talk.ran

"""The brain and the bar follow Claudio: his states, whether he is off, the words he says and
those he hears."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from claudio.config import PresenceSettings
from claudio.presence import extended
from claudio.presence.extended import ExtendedBar, panel_command
from claudio.presence.link import Presence, graphics_command
from claudio.presence.stage import NOTHING_SAID
from claudio.system import OFF

if TYPE_CHECKING:
    from claudio.app import Assistant
    from claudio.chat.launcher import ChatWindow
    from claudio.system import SystemControl
    from claudio.tts.speaker import StreamingSpeaker

log = logging.getLogger(__name__)

CHAT_DB = "claudio.db"  # in data/: every conversation, shown by the wide bar and `claudio --ui`
STYLE_FILE = "presence.json"  # in data/: colour, brain and measures chosen in the wide bar
LOOK_AGAIN_S = 1.0  # nobody says when it is too late for the yes written in the bar
STATES = {  # `app.State` -> the graphics' own
    "idle": "rest",
    "listening": "listen",
    "transcribing": "think",
    "responding": "think",
    "speaking": "speak",
}


def load_style(file: Path, settings: PresenceSettings) -> PresenceSettings:
    """The settings with what was chosen in the wide bar, if it ever was."""
    try:
        saved = json.loads(file.read_text("utf-8"))
        chosen = {"color": saved["color"], "shape": saved["shape"]}
        chosen |= {k: saved[k] for k in ("wide", "high") if k in saved}  # not there before 22/12
        return PresenceSettings.model_validate({**settings.model_dump(), **chosen})
    except FileNotFoundError:
        return settings
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log.warning("%s non leggibile (%s): uso claudio.toml", file.name, type(exc).__name__)
        return settings


def save_style(file: Path, color: str, shape: str, wide: int, high: float) -> None:
    """Whole or not at all: a power cut leaves the old file."""
    draft = file.with_suffix(".tmp")
    style = {"color": color, "shape": shape, "wide": wide, "high": high}
    try:
        draft.write_text(json.dumps(style), "utf-8")
        os.replace(draft, file)
    except OSError as exc:
        log.warning("Colore, cervello e misure non salvati (%s)", exc)


def wide_bar(
    presence: Presence, window: ChatWindow, settings: PresenceSettings, data: Path
) -> ExtendedBar:
    """The wide bar in place of the framed `window`, from the running event loop. `data`: the
    folder of the conversations and of the chosen style."""
    bar = ExtendedBar(
        presence,
        lambda hear, color, shape, wide, high: extended.PanelProcess(
            panel_command(data / CHAT_DB, color=color, shape=shape, wide=wide, high=high), hear
        ),
        window,
        idle_s=settings.panel_idle_s,
        loop=asyncio.get_running_loop(),
        style=(settings.color, settings.shape, settings.wide, settings.high),
    )
    bar.on_style = lambda *style: save_style(data / STYLE_FILE, *style)
    return bar


def start_presence(settings: PresenceSettings) -> Presence | None:
    """Before the models load: the first sign that Claudio is starting."""
    if not settings.enabled or sys.platform != "win32":
        return None
    command = graphics_command(
        color=settings.color,
        shape=settings.shape,
        wide=settings.wide,
        high=settings.high,
        size=settings.size,
        fps_rest=settings.fps_rest,
        fps_active=settings.fps_active,
    )
    presence = Presence(command, size=settings.size)
    presence.send(do="state", state="boot")
    presence.start()
    return presence


def follow(
    presence: Presence,
    assistant: Assistant,
    system: SystemControl,
    speaker: StreamingSpeaker,
    wide: ExtendedBar | None = None,
    named: Callable[[], str] | None = None,
) -> None:
    """Called when Claudio is ready, on the event loop. Every call from him returns at once.
    `named`: the yes that an action still wants, but only with his name now ("" = none)."""

    loop = asyncio.get_running_loop() if named else None
    asking = looking = False
    written = ""  # that yes, while the bar says it

    def show(_change: Any = None, **more: Any) -> None:
        nonlocal written
        # Off, he still listens for "accenditi": on the screen he stays asleep.
        state = "off" if system.off else STATES[assistant.state]
        written = named() if named and state == "listen" and not asking else ""
        if written:
            more["words"] = f"Di' «Claudio, {written}»"
            look_later()
        elif state == "listen" and not asking and assistant.name_only:
            more["words"] = NOTHING_SAID
        if written or (state == "listen" and asking):
            state = "ask"
        presence.send(do="state", state=state, **more)
        if wide:
            wide.state("idle" if system.off else assistant.state)

    def look_later() -> None:
        nonlocal looking
        if loop and not looking:
            looking = True
            loop.call_soon_threadsafe(loop.call_later, LOOK_AGAIN_S, look)  # the tray's thread too

    def look() -> None:
        nonlocal looking
        looking = False
        if named and written:
            look_later() if named() == written else show()

    def switched(what: str) -> None:
        show()
        if wide and what == OFF:
            wide.close()

    def say(text: str, in_s: float) -> None:
        if not system.off and STATES[assistant.state] != "speak":  # announce(): "Sono pronto."
            presence.send(do="state", state="speak")
        presence.send(do="say", text=text, in_s=in_s)

    def word(text: str, at: int, ahead: str) -> None:
        presence.send(do="word", text=text, at=at, ahead=ahead)
        if wide:
            wide.word(text, at, ahead)

    def heard(text: str) -> None:
        """His phrase, at once: the archive has it only with the answer."""
        show(text=text)
        if wide:
            wide.heard(text)

    def asks(is_open: bool) -> None:
        nonlocal asking
        asking = is_open
        show()

    assistant.subscribe(show)
    assistant.subscribe_heard(heard)
    if wide:
        assistant.subscribe_called(wide.called)
    assistant.subscribe_asking(asks)
    assistant.subscribe_session(lambda seconds: show(left_s=seconds))
    system.subscribe(switched)
    speaker.on_sentence, speaker.on_word = say, word
    show()
    if wide:
        wide.get_ready()

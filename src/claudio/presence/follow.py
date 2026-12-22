"""The brain and the bar follow Claudio: his states, whether he is off, the words he says."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

from claudio.presence.link import Presence, graphics_command

if TYPE_CHECKING:
    from claudio.app import Assistant
    from claudio.config import PresenceSettings
    from claudio.system import SystemControl
    from claudio.tts.speaker import StreamingSpeaker

STATES = {  # `app.State` -> the graphics' own
    "idle": "rest",
    "listening": "listen",
    "transcribing": "think",
    "responding": "think",
    "speaking": "speak",
}


def start_presence(settings: PresenceSettings) -> Presence | None:
    """Before the models load: the first sign that Claudio is starting."""
    if not settings.enabled or sys.platform != "win32":
        return None
    command = graphics_command(
        color=settings.color,
        shape=settings.shape,
        size=settings.size,
        fps_rest=settings.fps_rest,
        fps_active=settings.fps_active,
    )
    presence = Presence(command, size=settings.size)
    presence.send(do="state", state="boot")
    presence.start()
    return presence


def follow(
    presence: Presence, assistant: Assistant, system: SystemControl, speaker: StreamingSpeaker
) -> None:
    """Called when Claudio is ready. Every call from him returns at once."""

    def show(_change: Any = None) -> None:
        # Off, he still listens for "accenditi": on the screen he stays asleep.
        presence.send(do="state", state="off" if system.off else STATES[assistant.state])

    def say(text: str, in_s: float) -> None:
        if not system.off and STATES[assistant.state] != "speak":  # announce(): "Sono pronto."
            presence.send(do="state", state="speak")
        presence.send(do="say", text=text, in_s=in_s)

    assistant.subscribe(show)
    system.subscribe(show)
    speaker.on_sentence = say
    show()

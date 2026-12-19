"""Off, on and shut down by voice: the state the router and the assistant share.

Off ("Claudio, spegniti") goes further: no beeps, no replies, no Claude, no second Whisper
pass. Only the wake word listens, with a slightly higher threshold, and the one phrase heard
after it is matched against "accenditi" alone. "Chiuditi" still closes the program."""

from __future__ import annotations

import logging
from collections.abc import Callable

log = logging.getLogger(__name__)

SHUTDOWN, OFF, ON = "shutdown", "off", "on"
# In the logs and the rows, in place of a phrase heard while off: one was heard, and it is gone.
HIDDEN = "<hidden: off>"


class SystemControl:
    def __init__(self) -> None:
        self.off = False  # set by "spegniti": silent until "accenditi"
        self.stopping = False  # set by "chiuditi": the assistant exits after its reply
        self._listeners: list[Callable[[str], None]] = []

    def subscribe(self, listener: Callable[[str], None]) -> None:
        """Call `listener(what)` after every change, by voice or from the tray menu (the tray
        icon turns gray on "spegniti")."""
        self._listeners.append(listener)

    def apply(self, what: str) -> bool:
        """Do `what` (off, on, shutdown); False when there was nothing to
        change."""
        if what == OFF:
            changed, self.off = not self.off, True
        elif what == ON:
            changed, self.off = self.off, False
        elif what == SHUTDOWN:
            changed, self.stopping = not self.stopping, True
        else:
            raise ValueError(f"Comando di sistema sconosciuto '{what}'")
        if changed:
            log.info("Sistema: %s", what, extra={"system": what})
            for listener in self._listeners:
                try:
                    listener(what)
                except Exception:  # a listener never undoes or blocks the command
                    log.exception("Avviso del cambio di stato non riuscito")
        return changed

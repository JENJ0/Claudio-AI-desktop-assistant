"""Open and close the chat window from the running assistant ("apri la chat").

The window is `claudio --ui` in a child process: pywebview wants the main thread, which the
assistant's event loop already holds, and a crash in WebView2 must not take the voice down.
Both processes share data/claudio.db, so the window shows the conversation live."""

from __future__ import annotations

import logging
import math
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

log = logging.getLogger(__name__)

DOUBLE_CLICK_S = 0.6  # Windows' own is 0.5; from the taskbar each click starts a program


class ChatWindow(Protocol):
    """What "apri la chat" opens: this framed window, or the panel under the wide bar
    (presence/extended.py)."""

    @property
    def is_open(self) -> bool: ...
    @property
    def in_sight(self) -> bool: ...  # open, and not behind another window
    @property
    def shows_command(self) -> bool: ...  # the one waiting for «confermo», in sight now
    @property
    def holds_command(self) -> bool: ...  # one waits, seen or not
    @property
    def hides_command(self) -> bool: ...  # it waits, and has never been in sight
    def open(self) -> bool: ...
    def close(self) -> bool: ...
    def click(self, only_open: bool = False) -> None: ...
    def show_command(self, command: str, waits: Callable[[], bool]) -> None: ...


class Clickable:
    """What a click on his icon does to the conversation, `in_sight`, `open` and `close`."""

    clicked_at = -math.inf

    def click(self: Any, only_open: bool = False) -> None:
        """Closed when it is there to be seen; else opened, or brought back in front. The second
        click of a double one does nothing: icons are opened like that."""
        now = time.monotonic()
        double, self.clicked_at = now - self.clicked_at < DOUBLE_CLICK_S, now
        if double:
            return
        close = self.in_sight and not only_open
        log.info("Clic sull'icona: %s la conversazione", "chiudo" if close else "apro")
        if close:
            self.close()
        else:
            self.open()


def window_command(config: Path | None = None) -> list[str]:
    """The same Python and the same configuration as the assistant."""
    command = [sys.executable, "-m", "claudio", "--ui"]
    if config is not None:
        command += ["--config", str(config.resolve())]
    return command


def _popen(command: Sequence[str]) -> Any:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # no console box behind the window
    return subprocess.Popen(
        list(command),
        creationflags=flags,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
    )


class ChatLauncher(Clickable):
    # Here it is read under the reply, once said.
    shows_command = holds_command = hides_command = False

    def __init__(
        self, command: Sequence[str], popen: Callable[[Sequence[str]], Any] = _popen
    ) -> None:
        self.command = list(command)
        self._popen = popen
        self._process: Any = None

    @property
    def is_open(self) -> bool:
        return self._process is not None and self._process.poll() is None

    in_sight = is_open

    def open(self) -> bool:
        """Open the window; False when it is already open (the user closed it: reopened)."""
        if self.is_open:
            return False
        self._process = self._popen(self.command)
        log.info("Chat aperta", extra={"pid": getattr(self._process, "pid", None)})
        return True

    def show_command(self, command: str, waits: Callable[[], bool]) -> None:
        """An action waits for "confermo": here its exact text is read under the reply."""
        self.open()

    def close(self) -> bool:
        """Close the window; False when it was not open."""
        if not self.is_open:
            return False
        self._process.terminate()
        try:
            self._process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self._process.kill()
        self._process = None
        log.info("Chat chiusa")
        return True

"""Claudio's end of the wire: starts the graphics process, sends it messages, starts it again
when it falls. Nothing here ever holds the voice: whoever sends only leaves a message in a
queue, and a thread of its own does the writing, which stops when the graphics stops reading."""

from __future__ import annotations

import contextlib
import json
import logging
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from typing import Any

log = logging.getLogger(__name__)

QUEUE = 64  # full, the oldest message is dropped: what counts is what happens now
RESTARTS, RESTARTS_S = 3, 600.0
KEPT = ("style", "hold", "state")  # the last one of each, for a graphics that starts again
PHOTO_WAIT_S = 0.3
END_WAIT_S = 1.0


def graphics_command(
    *, color: str, shape: str, wide: int, high: float, size: str, fps_rest: int, fps_active: int
) -> list[str]:
    command = [sys.executable, "-m", "claudio.presence", "--color", color, "--shape", shape]
    command += ["--wide", str(wide), "--high", str(high)]
    fluid = ["--fps-rest", str(fps_rest), "--fps-active", str(fps_active)]
    return [*command, "--size", size, *fluid]


def _popen(command: Sequence[str]) -> subprocess.Popen[bytes]:
    # No console, and it gives way to Whisper and to the voice when the processor is busy.
    flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
    return subprocess.Popen(
        list(command),
        creationflags=flags,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def answers(process: subprocess.Popen[bytes], who: str) -> Iterator[dict[str, Any]]:
    """What the process says, until it ends. Always to be read: a program whose words nobody
    reads stops after a few of them. What is no answer, its log or an error, goes to the log."""
    assert process.stdout
    for line in process.stdout:
        try:
            answer = json.loads(line)
        except ValueError:
            answer = None
        if isinstance(answer, dict):
            yield answer
        else:
            log.info("%s: %s", who, line.decode(errors="replace").rstrip())


@contextlib.contextmanager
def out_of_photo(
    send: Callable[..., None], is_out: threading.Event, asked: bool, who: str
) -> Iterator[None]:
    """A window of ours is left out of the pictures of the screen taken in here."""
    if asked:
        is_out.clear()
        send(do="photo", on=True)
        if not is_out.wait(PHOTO_WAIT_S):
            log.info("%s: potrebbe restare nella foto (nessuna risposta)", who)
    try:
        yield
    finally:
        if asked:
            send(do="photo", on=False)


class Presence:
    def __init__(
        self,
        command: Sequence[str],
        popen: Callable[[Sequence[str]], subprocess.Popen[bytes]] | None = None,
        *,
        size: str = "",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.size = size  # of the bar: the one it starts with, then what the graphics says
        self._listeners: list[Callable[[dict[str, Any]], None]] = []
        self.given_up = False
        self.command, self._popen, self._clock = command, popen or _popen, clock
        self._queue: deque[dict[str, Any]] = deque(maxlen=QUEUE)
        self._last: dict[str, dict[str, Any]] = {}  # see KEPT
        self._news = threading.Condition()
        self._process: subprocess.Popen[bytes] | None = None
        self._bar_is_out = threading.Event()
        self._closing = False
        self._thread = threading.Thread(target=self._run, name="presence", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def subscribe(self, listener: Callable[[dict[str, Any]], None]) -> None:
        """Called, on the thread that listens to the graphics, when the bar changes size
        (`{"size": ...}`), when the panel has to go to the place under it, right behind the
        bar's window (`{"panel": [x, y, width, height], "after": ...}`; None: no place), when the
        command of that number has been seen there, not under other windows (`{"up": 7}`), and
        when a window of others comes over the wide bar or leaves it (`{"covered": ...}`). Without
        the graphics the place is None; once it has given up, the size is "hidden"."""
        self._listeners.append(listener)

    def _tell(self, answer: dict[str, Any]) -> None:
        for listener in self._listeners:
            try:
                listener(answer)
            except Exception:  # whoever listens never stops the others
                log.exception("Avviso della grafica non riuscito")

    @property
    def alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def send(self, **message: Any) -> None:
        """Returns at once, from any thread, whatever the graphics is doing."""
        with self._news:
            if message["do"] in KEPT:
                self._last[message["do"]] = message
            self._queue.append(message)
            self._news.notify()

    def photo(self) -> contextlib.AbstractContextManager[None]:
        """The bar is left out of the pictures of the screen taken in here."""
        return out_of_photo(self.send, self._bar_is_out, self.alive, "Barra")

    def close(self) -> None:
        with self._news:
            self._closing = True
            self._news.notify()
            process = self._process
        if process:
            _end(process)
        if self._thread.is_alive():
            self._thread.join(END_WAIT_S)

    # ---------- the thread ----------

    def _run(self) -> None:
        starts: deque[float] = deque(maxlen=RESTARTS + 1)
        while not self._closing:
            now = self._clock()
            if len(starts) == starts.maxlen and now - starts[0] < RESTARTS_S:
                log.warning("Grafica caduta %d volte in 10 minuti: resto senza", len(starts))
                break
            if starts:
                self._as_it_was()
            starts.append(now)
            try:
                process = self._popen(self.command)
            except OSError as exc:
                log.warning("Grafica non avviata (%s): resto senza", exc)
                break
            with self._news:
                self._process = process
            gone = threading.Event()
            threading.Thread(
                target=self._listen, args=(process, gone), name="presence-answers", daemon=True
            ).start()
            self._write(process, gone)
            _end(process)
            log.info("Grafica chiusa (codice %s)", process.returncode)
        if not self._closing:
            self.given_up, self.size = True, "hidden"
            self._tell({"size": self.size})

    def _as_it_was(self) -> None:
        """Old messages are stale: a new graphics only needs the size and those of KEPT."""
        with self._news:
            self._queue.clear()
            if self.size:
                self._queue.append({"do": "size", "size": self.size, "again": True})
            self._queue.extend(self._last[kind] for kind in KEPT if kind in self._last)

    def _write(self, process: subprocess.Popen[bytes], gone: threading.Event) -> None:
        assert process.stdin
        while True:
            with self._news:
                self._news.wait_for(lambda: self._queue or gone.is_set() or self._closing)
                if gone.is_set() or self._closing:
                    return
                message = self._queue.popleft()
            try:
                process.stdin.write(json.dumps(message).encode() + b"\n")
                process.stdin.flush()  # may wait for ever: only this thread does
            except OSError:
                return

    def _listen(self, process: subprocess.Popen[bytes], gone: threading.Event) -> None:
        for answer in answers(process, "Grafica"):
            if answer.get("done") == "photo":
                self._bar_is_out.set()
                continue
            self.size = answer.get("size", self.size)
            self._tell(answer)
        self._tell({"panel": None})
        with self._news:
            gone.set()
            self._news.notify()


def _end(process: subprocess.Popen[bytes]) -> None:
    """It holds nothing worth saving."""
    with contextlib.suppress(OSError):
        process.terminate()
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(END_WAIT_S)

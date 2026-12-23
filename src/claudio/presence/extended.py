"""The wide bar and the panel under it, held together: the graphics owns the size of the bar and
says where the panel goes; the panel is a process of its own (chat/panel.py), kept ready far from
the screen: starting it takes a second. If it falls, the voice and the bar do not notice.

`ExtendedBar` opens and closes like the chat window it takes the place of (`ChatLauncher`)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import queue
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from claudio.chat.launcher import ChatWindow, Clickable
from claudio.presence import link
from claudio.presence.link import RESTARTS, RESTARTS_S, Presence, answers, out_of_photo
from claudio.presence.messages import Word
from claudio.router.normalizer import says_name

log = logging.getLogger(__name__)

BIG = "big"
RESTING, ANSWERING = ("idle", "listening"), ("responding", "speaking")  # of `app.State`
READY_WAIT_S = 15.0  # ready in 1-2 s (22/12); without WebView2 it never is
END_WAIT_S = 10.0  # a panel closed while it starts first finishes starting
READY_AFTER_S = 5.0  # not while Claudio says that he is ready
REVIVE_AFTER_S = 1.0
COMMAND_CHECK_S = 1.0  # nobody says when it is too late for «confermo»

Answer = dict[str, Any]


def panel_command(db: Path, *, color: str, shape: str, wide: int, high: float) -> list[str]:
    command = [sys.executable, "-m", "claudio.chat.panel", "--db", str(db)]
    command += ["--color", color, "--shape", shape]
    return [*command, "--wide", str(wide), "--high", str(high)]


class PanelProcess:
    """The panel's process and the wire to it. Nobody waits here: a thread of its own starts it
    and writes, another one reads. When it ends, for any reason, it says `{"gone": true}`."""

    def __init__(
        self,
        command: Sequence[str],
        hear: Callable[[Answer], None],
        popen: Callable[[Sequence[str]], subprocess.Popen[bytes]] | None = None,
        end_wait_s: float = END_WAIT_S,
        ready_wait_s: float = READY_WAIT_S,
    ) -> None:
        self._hear, self._end_wait_s, self._ready_wait_s = hear, end_wait_s, ready_wait_s
        self._outbox: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()
        self._process: subprocess.Popen[bytes] | None = None
        self._ready = False  # before, it is far from the screen
        self._is_out = threading.Event()  # of the photo
        self._in_photo = False
        self._lock = threading.Lock()  # ready and photo: which one came first
        start = (command, popen or link._popen)
        threading.Thread(target=self._run, args=start, name="panel", daemon=True).start()

    @property
    def alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def send(self, **message: Any) -> None:
        self._outbox.put(message)

    @contextlib.contextmanager
    def photo(self) -> Iterator[None]:
        with self._lock:
            self._in_photo, asked = True, self._ready and self.alive
        try:
            with out_of_photo(self.send, self._is_out, asked, "Pannello"):
                yield
        finally:
            with self._lock:
                self._in_photo = False
                if self._ready and not asked:
                    self.send(do="photo", on=False)

    def _now_ready(self) -> None:
        """It is born out of the pictures, and comes back into them from here."""
        with self._lock:
            self._ready = True
            if not self._in_photo:
                self.send(do="photo", on=False)

    def stop(self) -> None:
        """It closes by itself, and cleans up; by force only if it does not."""
        self.send(do="stop")
        _later(self._end_wait_s, self._kill)

    def _give_up(self) -> None:
        if self.alive and not self._ready:
            log.warning("Pannello: non è pronto dopo %.0f s, lo chiudo", self._ready_wait_s)
            self._hear({"gone": True})
            self.stop()

    def _kill(self) -> None:
        if self._process and self.alive:
            log.warning("Pannello: non si chiude, lo fermo")
            self._process.kill()

    def _run(
        self, command: Sequence[str], popen: Callable[[Sequence[str]], subprocess.Popen[bytes]]
    ) -> None:
        try:
            self._process = process = popen(command)
        except OSError as exc:
            log.warning("Pannello non avviato (%s)", exc)
            self._hear({"gone": True})
            return
        reader = threading.Thread(target=self._listen, args=(process,), daemon=True)
        reader.name = "panel-answers"
        reader.start()
        _later(self._ready_wait_s, self._give_up)
        assert process.stdin
        with contextlib.suppress(OSError):  # it has ended: the other thread says so
            for message in iter(self._outbox.get, None):
                process.stdin.write(json.dumps(message).encode() + b"\n")
                process.stdin.flush()  # may wait for ever: only this thread does
                if message["do"] == "stop":
                    break
            process.stdin.close()

    def _listen(self, process: subprocess.Popen[bytes]) -> None:
        for answer in answers(process, "Pannello"):
            if answer.get("done") == "photo":
                self._is_out.set()
                continue
            if "ready" in answer:
                self._now_ready()
            self._hear(answer)
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(self._end_wait_s)
        self.send(do="stop")  # nothing more to write: its thread ends too
        self._hear({"gone": True})


def _later(seconds: float, action: Callable[[], None]) -> None:
    timer = threading.Timer(seconds, action)
    timer.daemon = True
    timer.start()


StartPanel = Callable[[Callable[[Answer], None], str, str, int, float], PanelProcess]


class ExtendedBar(Clickable):
    """Everything that changes happens on the event loop, whoever asks for it and from
    whatever thread: no locks. `start_panel(hear, color, shape, wide, high)` starts
    the process."""

    def __init__(
        self,
        presence: Presence,
        start_panel: StartPanel,
        window: ChatWindow,
        *,
        idle_s: float,
        loop: asyncio.AbstractEventLoop,
        style: tuple[str, str, int, float],
    ) -> None:
        self.waiting: Callable[[], bool] = lambda: False  # an action waits for a spoken yes
        self.on_style: Callable[[str, str, int, float], None] = lambda *_style: None
        self._presence, self._start_panel, self._window = presence, start_panel, window
        self._idle_s, self._loop = idle_s, loop
        self._style: tuple[str, str, int, float] = style
        self._panel: PanelProcess | None = None
        self._falls: list[float] = []  # when, in the last ten minutes
        self._closing = False
        self._timer: asyncio.TimerHandle | None = None
        self._state = "idle"
        self._heard = ""  # his phrase, until the archive has it
        # The answer being said, that the archive has only at the end: the sentences before, and
        # the word being heard.
        self._said = ""
        self._word: Word | None = None
        self._command = ""  # the exact one Claude asked about, until he is at rest again
        self._waits: Callable[[], bool] = lambda: False  # «confermo» would still run that one
        self._amber = ""  # what the panel shows of it
        self._check: asyncio.TimerHandle | None = None
        self._before = "normal"  # the size to go back to
        self._lent = False  # widened by a command, for its answer only: nobody uses it
        self._covered = False  # open, but behind another window
        self._placed = False  # the panel is under the bar; not over a game, that hides both
        # A new one every time the panel is told the command. The page says it back when it has
        # written it, then the graphics when it has looked: an old answer is about something else.
        self._number = 0
        self._read = False  # the command that waits has been in sight
        self._logged = "chiusa"  # where the log says the conversation is
        presence.subscribe(lambda answer: self._soon(self._graphics_said, answer))

    # ---------- like the chat window (any thread) ----------

    @property
    def is_open(self) -> bool:
        return self._presence.size == BIG or self._window.is_open

    @property
    def in_sight(self) -> bool:
        wide = self._presence.size == BIG and self._placed and not self._covered
        return wide or self._window.is_open

    @property
    def holds_command(self) -> bool:
        return bool(self._amber)

    @property
    def shows_command(self) -> bool:
        return self.holds_command and self.in_sight

    @property
    def hides_command(self) -> bool:
        """The one waiting has never been where he can read it: a game in full screen is over the
        bar, the panel has fallen, is under other windows or has not written it. Once read it may
        go.
        A window always on top that touches it does not count: he would have no way out. In the
        framed window it is read under the reply."""
        return self.holds_command and not self._read and not self._window.is_open

    def open(self) -> bool:
        """Open, and in front of the other windows. False when it was there already: over a game
        it is called back all the same."""
        if self._presence.given_up:
            return self._window.open()
        was = self.in_sight
        self._presence.send(do="size", size=BIG)
        if self.hides_command:  # whatever was lost on the way, asking for it tries again
            self._soon(self._write_command)
        return not was

    def close(self) -> bool:
        was = self.is_open
        self._window.close()
        if self._presence.size == BIG:
            self._go_back()
        return was

    def get_ready(self) -> None:
        """Claudio is ready: the panel can start, away from the screen."""
        self._soon(self._start_later, READY_AFTER_S)

    def stop(self) -> None:
        """Claudio is closing."""
        self._closing = True
        self._window.close()
        self._stop_minute()
        if self._panel:
            self._panel.stop()

    # ---------- what happens to Claudio (any thread) ----------

    def show_command(self, command: str, waits: Callable[[], bool]) -> None:
        """An action waits for «confermo»: its exact text, where it can be read, for as long
        as `waits` says that it is still the one."""
        self._soon(self._show_command, command, waits)
        if self._presence.given_up:
            self._window.open()

    def state(self, state: str) -> None:
        self._soon(self._state_is, state)

    def heard(self, text: str) -> None:
        """What he has just said, before the answer."""
        self._soon(self._heard_is, text)

    def called(self, text: str) -> None:
        """He has said only the name, or a greeting: the request is still to come."""
        self._soon(self._called_is, text)

    def word(self, text: str, at: int, ahead: str) -> None:
        """The word being heard: see `messages.Word`."""
        self._soon(self._word_is, Word(text, at, ahead))

    @contextlib.contextmanager
    def photo(self) -> Iterator[None]:
        """Bar and panel are left out of the pictures of the screen taken in here."""
        panel = self._panel
        with self._presence.photo(), panel.photo() if panel else contextlib.nullcontext():
            yield

    # ---------- on the event loop ----------

    def _soon(self, action: Callable[..., None], *arguments: Any) -> None:
        with contextlib.suppress(RuntimeError):  # the loop has closed: Claudio is going
            self._loop.call_soon_threadsafe(action, *arguments)

    def _graphics_said(self, answer: Answer) -> None:
        if "panel" in answer:
            self._placed = answer["panel"] is not None
            place = {k: answer[k] for k in ("after",) if k in answer}
            # Away over a game, but open: Alt+Tab still goes back to it.
            listed = {} if self._placed else {"listed": self._presence.size == BIG}
            if self._panel:
                self._panel.send(do="place", rect=answer["panel"], **place, **listed)
            if place:  # asked for, called or clicked: it has come in front
                self._start_minute()
        if answer.get("up") == self._number:
            log.info("Comando %d in vista", self._number)
            self._read = True
        if "covered" in answer:
            self._covered = answer["covered"]
        if "size" in answer:
            if answer["size"] == BIG:
                self._widened()
            else:
                self._shrunk()
        where = "in vista" if self.in_sight else "non in vista" if self.is_open else "chiusa"
        if where != self._logged:
            self._logged = where
            log.info("Conversazione: %s", where)

    def _widened(self) -> None:
        self._covered = False  # a graphics that fell while it was never says so
        self._start_minute()
        self._start()

    def _start_later(self, seconds: float) -> None:
        self._loop.call_later(seconds, self._start)

    def _start(self) -> None:
        """The panel's process, if it is not there already."""
        if self._panel or self._closing or self._presence.given_up:
            return
        mine: list[PanelProcess] = []  # an old one, still closing, must not speak for the new

        def heard(answer: Answer) -> None:
            if self._panel in mine and not self._closing:
                self._panel_said(answer)

        def hear(answer: Answer) -> None:
            self._soon(heard, answer)

        self._panel = self._start_panel(hear, *self._style)
        mine.append(self._panel)
        if self._heard:
            self._panel.send(do="heard", text=self._heard)
        if self._said:
            self._panel.send(do="say", text=self._said)
        if self._word:
            self._panel.send(do="word", **asdict(self._word))
        if self._amber:
            self._write_command()

    def _shrunk(self) -> None:
        self._stop_minute()
        self._before, self._lent, self._covered = "normal", False, False
        if self._presence.given_up:  # there is no bar left to hold it
            if self._panel:
                self._panel.stop()
            self._panel = None
            if self._amber:
                self._window.open()  # it must still be read somewhere
        elif self._panel:
            self._panel.send(do="place", rect=None)  # at once: the graphics says it a little later

    def _panel_said(self, answer: Answer) -> None:
        if "shown" in answer:
            if self._amber and answer["shown"] == self._number:
                log.info("Comando %d scritto nella conversazione", self._number)
                self._presence.send(do="hold", on=True, number=self._number)
        elif "touched" in answer:
            self._lent = False  # it must not go away under his fingers
            self._start_minute()
        elif "front" in answer:  # clicked, over the window that covered both: the bar follows
            if self._presence.size == BIG:
                self._presence.send(do="size", size=BIG, again=True)
        elif "style" in answer:
            color, shape, wide, high = self._style = tuple(answer["style"])
            self._presence.send(do="style", color=color, shape=shape, wide=wide, high=high)
            self.on_style(color, shape, wide, high)
        elif "close" in answer:
            self._go_back()
        elif "gone" in answer:
            self._panel = None
            if self._presence.size == BIG:
                self._go_back()
            self._revive()

    def _revive(self) -> None:
        now = self._loop.time()
        self._falls = [t for t in self._falls if now - t < RESTARTS_S] + [now]
        if len(self._falls) <= RESTARTS:
            log.warning("Pannello caduto: lo riavvio")
            self._start_later(REVIVE_AFTER_S)
        else:
            log.warning("Pannello caduto %d volte in 10 minuti: solo a richiesta", len(self._falls))

    def _show_command(self, command: str, waits: Callable[[], bool]) -> None:
        self._command, self._waits, self._read = command, waits, False
        self._check_command(new=True)
        if self._presence.size != BIG:
            self._before, self._lent = self._presence.size, True
        elif not self._panel:  # just fallen: the bar is on its way back
            return
        # In front of the other windows, to be read; not over a game: nobody asked for it.
        self._presence.send(do="size", size=BIG, again=True)

    def _state_is(self, state: str) -> None:
        was, self._state = self._state, state
        if state in RESTING:
            self._heard, self._said, self._word = "", "", None
            if self._panel:
                self._panel.send(do="news")
        self._check_command()
        if self._timer and (was in ANSWERING or state in ANSWERING):  # not for any noise heard
            self._start_minute()

    def _heard_is(self, text: str) -> None:
        self._heard, self._said, self._word = text, "", None  # an answer it cuts is over
        if self._panel:
            self._panel.send(do="heard", text=text)
        self._called_is(text)

    def _called_is(self, text: str) -> None:
        """Called by name, a conversation open behind another window comes in front. From rest the
        graphics sees the call by itself."""
        if self._covered and self._presence.size == BIG and says_name(text):
            self._presence.send(do="size", size=BIG, again=True)

    def _word_is(self, word: Word) -> None:
        if self._state in RESTING:  # the loudspeaker is late: the answer is over
            return
        if word.at == 0 and self._word:
            self._said = f"{self._said} {self._word.text}".strip()
        self._word = word
        if self._panel:
            self._panel.send(do="word", **asdict(word))

    def _write_command(self) -> None:
        self._number += 1
        if self._panel:
            self._panel.send(do="command", text=self._amber, number=self._number)

    def _check_command(self, new: bool = False) -> None:
        """At every state, and now and then: «confermo» runs what is waiting now, so another
        command, or one that is over, must not be in sight."""
        if self._check:
            self._check.cancel()
            self._check = None
        if not self._command:
            return
        amber = self._command if self._waits() else ""
        if new or amber != self._amber:  # the same one, asked about again, is read again
            self._amber = amber
            # Over every other window, and it stays there: one may open while he is asking.
            self._presence.send(do="hold", on=bool(amber))
            self._write_command()
        if amber or self._state not in RESTING or self.waiting():
            self._check = self._loop.call_later(COMMAND_CHECK_S, self._check_command)
            return
        self._command = ""  # and he has said how it went
        if self._lent:
            self._go_back()

    def _go_back(self) -> None:
        # `again`: closing never calls the bar over a game.
        self._presence.send(do="size", size=self._before, again=True)

    # ---------- the minute ----------

    def _start_minute(self) -> None:
        self._stop_minute()
        if self._idle_s:
            self._timer = self._loop.call_later(self._idle_s, self._minute_over)

    def _stop_minute(self) -> None:
        if self._timer:
            self._timer.cancel()
            self._timer = None

    def _minute_over(self) -> None:
        if self._state not in RESTING or self.waiting():
            self._start_minute()
        else:
            self._go_back()

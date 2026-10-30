"""Voice's voice: a worker process (Qwen3-TTS + RVC, see jack_worker.py) behind the same
synthesize()/sample_rate interface as Kokoro and Piper.

The worker has its own venv (torch, Applio), so Claudio never imports them. If it cannot
start, or dies, or is too slow for a sentence, that sentence is spoken by `fallback` and the
worker is restarted in the background; Claudio always answers."""

from __future__ import annotations

import atexit
import contextlib
import json
import logging
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from claudio.i18n import tr
from claudio.tts.spoken_text import to_spoken_it

log = logging.getLogger(__name__)

SAMPLE_RATE = 24_000
RESTART_COOLDOWN_S = 30.0
# rvc "auto": a sentence asked for after this long without speaking opens a reply, so it is
# streamed in blocks (first audio ~0.3 s); the next ones are generated while it plays, so
# they can go through RVC whole (clearer) without a pause.
REPLY_GAP_S = 1.0
CREATE_NO_WINDOW = 0x08000000  # Windows: no console window for the worker


class WorkerError(RuntimeError):
    pass


class WorkerTimeout(WorkerError):
    """The worker said nothing in time: a busy graphics card (30/10), not a broken install."""


def worker_command(models: Path, tts: Any, **overrides: Any) -> list[str]:
    """The worker's command line from the [tts] settings (paths relative to `models`);
    `overrides` replace single settings, e.g. jack_checkpoint=... for a comparison."""

    def get(name: str) -> Any:
        return overrides.get(name, getattr(tts, name))

    return [
        str(models / get("jack_python")),
        str(Path(__file__).with_name("jack_worker.py")),
        "--checkpoint",
        str(models / get("jack_checkpoint")),
        "--rvc-model",
        str(models / get("jack_rvc_model")),
        "--applio",
        str(models / get("jack_applio")),
        "--speed",
        str(get("jack_speed")),
        "--temperature",
        str(get("jack_temperature")),
        "--seed",
        str(get("jack_seed")),
        "--top-p",
        str(get("jack_top_p")),
        *(["--pitch-fix"] if get("jack_pitch_fix") else []),
    ]


class JackSynth:
    """`command` starts the worker; `fallback` (any synth) speaks when the worker cannot."""

    def __init__(
        self,
        command: list[str],
        fallback: Any,
        startup_timeout_s: float = 90.0,
        sentence_timeout_s: float = 15.0,
        language: str = "Italian",
        rvc: str = "blocks",
        words: dict[str, str] | None = None,
        first_wait_s: float = 30.0,
        monitor: Any = None,
    ) -> None:
        self.monitor = monitor  # VoiceMonitor: every piece said is saved and its pitch logged
        self.words = dict(words or {})  # respellings: "file" -> "fàil" (see spoken_text)
        self.command = command
        # Told to Qwen3. Always Italian (the user, 24/10): "Auto" guessed the language per
        # sentence and drifted to Spanish/English accents and stresses.
        self.language = language
        self.rvc = rvc  # "blocks", "sentence" or "auto" (see REPLY_GAP_S)
        self._last_done = 0.0
        self.fallback = fallback
        self.startup_timeout_s = startup_timeout_s
        # A sentence spoken while the worker is still loading waits this long for it, so
        # that Claudio speaks with Voice's voice from the first reply (0 = fallback at once).
        self.first_wait_s = first_wait_s
        self.sentence_timeout_s = sentence_timeout_s
        self.language = language  # told to Qwen3: "Auto" or "Italian"
        # Read by StreamingSpeaker right after synthesize(): the rate of the voice that spoke.
        self.sample_rate = SAMPLE_RATE
        self.load_s = 0.0
        self.vram_mb = 0
        self.last_first_ms: int | None = None  # worker-side timing of the last sentence
        self.last_total_ms = 0
        self._proc: subprocess.Popen[bytes] | None = None
        self._ready = False  # models loaded: only then does synthesize() use the worker
        self._events: queue.Queue[tuple[dict[str, Any], bytes] | None] = queue.Queue()
        self._send_lock = threading.Lock()
        self._next_id = 0
        self._restart_at = 0.0
        self._restarting = False
        self._started = threading.Event()  # set = no first start in progress
        self._started.set()
        self._wait_until = 0.0  # replies wait for a loading worker until then (monotonic)
        # The graphics card has room for the worker (set by the app from nvidia-smi): a
        # worker that timed out on a full card is tried again only then. None: no check.
        self.can_start: Callable[[], bool] | None = None
        # This reply began in the fallback voice while Voice was loading: it ends in it.
        self._loading_reply = False
        self._abort_wait = threading.Event()  # "basta" while waiting for the first start
        atexit.register(self.close)

    # -- process ----------------------------------------------------------------------------

    def start(self) -> None:
        """Start the worker and wait until its models are loaded. Raises WorkerError."""
        self._ready = False
        self._events = queue.Queue()
        flags = CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            proc = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=flags,
            )
        except OSError as exc:
            raise WorkerError(tr("worker Voice non avviabile: {error}", error=exc)) from exc
        self._proc = proc
        threading.Thread(target=self._read_stdout, args=(proc, self._events), daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(proc,), daemon=True).start()
        try:
            event = self._next_event(self.startup_timeout_s)
        except WorkerError:
            self.close()
            raise
        if event.get("event") != "ready":
            self.close()
            raise WorkerError(tr("worker Voice: {error}", error=event.get("message", event)))
        self.sample_rate = int(event.get("sample_rate", SAMPLE_RATE))
        self.load_s = float(event.get("load_s", 0.0))
        self.vram_mb = int(event.get("vram_mb", 0))
        self._ready = True
        log.info("Worker Voice pronto in %.1f s (VRAM GPU %d MB)", self.load_s, self.vram_mb)

    def start_in_background(
        self,
        on_done: Callable[[WorkerError | None], None] | None = None,
        wait_s: float | None = None,
    ) -> None:
        """Start the worker without waiting for it: its models load (8-30 s) while Claudio
        loads the rest and listens. `on_done` gets None once it is ready, or the error. A
        worker that fails here is not retried (its fallback speaks, as with start()), unless
        it timed out and `can_start` is set: then it is tried again once the card has room.
        Replies wait for it up to `wait_s` (default first_wait_s) from now, all together:
        later pieces of a reply do not wait again, and 0 lets the fallback speak at once
        (the graphics card is full: Voice may load late, or never)."""
        self._wait_until = time.monotonic() + (self.first_wait_s if wait_s is None else wait_s)
        self._restarting = True  # a sentence meanwhile must not start a second worker
        self._started.clear()

        def run() -> None:
            error: WorkerError | None = None
            try:
                self.start()
            except WorkerError as exc:
                error = exc
                retry = isinstance(exc, WorkerTimeout) and self.can_start is not None
                self._restart_at = time.monotonic() + RESTART_COOLDOWN_S if retry else float("inf")
            finally:
                self._restarting = False
                self._started.set()
            if on_done is not None:
                on_done(error)

        threading.Thread(target=run, daemon=True, name="jack-start").start()

    @property
    def starting(self) -> bool:
        return not self._started.is_set()

    def wait_started(self, timeout: float | None = None) -> bool:
        """Wait until a background start has ended (ready or failed); False on timeout."""
        return self._started.wait(timeout)

    def close(self) -> None:
        proc, self._proc, self._ready = self._proc, None, False
        if proc is None:
            return
        with contextlib.suppress(Exception):
            self._send({"op": "quit"}, proc)
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
        if proc.stdin:
            with contextlib.suppress(OSError):
                proc.stdin.close()  # flushing into a dead worker's pipe raises

    def alive(self) -> bool:
        return self._ready and self._proc is not None and self._proc.poll() is None

    def _read_stdout(self, proc: subprocess.Popen[bytes], events: queue.Queue[Any]) -> None:
        """Header lines, each `audio` one followed by its PCM bytes. None = worker is gone."""
        assert proc.stdout is not None
        try:
            while line := proc.stdout.readline():
                header = json.loads(line)
                payload = b""
                if header.get("event") == "audio":
                    payload = proc.stdout.read(int(header["bytes"]))
                events.put((header, payload))
        except (OSError, ValueError) as exc:
            log.warning("Worker Voice: protocollo rotto (%s)", exc)
        finally:
            events.put(None)

    def _read_stderr(self, proc: subprocess.Popen[bytes]) -> None:
        assert proc.stderr is not None
        for raw in proc.stderr:
            log.debug("%s", "jack-worker: " + raw.decode("utf-8", "replace").rstrip())

    def _send(self, message: dict[str, Any], proc: subprocess.Popen[bytes] | None = None) -> None:
        proc = proc or self._proc
        if proc is None or proc.stdin is None:
            raise WorkerError("worker Voice non attivo")
        try:
            with self._send_lock:
                proc.stdin.write(json.dumps(message).encode() + b"\n")
                proc.stdin.flush()
        except OSError as exc:
            raise WorkerError(f"worker Voice: {exc}") from exc

    def _next_event(self, timeout: float) -> dict[str, Any]:
        """Next event as a dict (audio events carry their bytes under "pcm")."""
        try:
            item = self._events.get(timeout=timeout)
        except queue.Empty:
            raise WorkerTimeout(
                tr("worker Voice: nessuna risposta in {seconds} s", seconds=round(timeout))
            ) from None
        if item is None:
            raise WorkerError(tr("worker Voice terminato"))
        header, payload = item
        return {**header, "pcm": payload} if payload else header

    # -- synth interface --------------------------------------------------------------------

    def cancel(self, upto: int | None = None) -> None:
        """ "basta": stop the sentences sent so far, or only up to `upto` (the audio already
        sent is dropped). A sentence asked for after this call is never cancelled by it, even
        when the message reaches the worker late."""
        if upto is None:  # a late cancel of one old sentence must not abort the next one
            self._abort_wait.set()
        if self.alive():
            with contextlib.suppress(WorkerError):
                self._send({"op": "interrupt", "upto": self._next_id if upto is None else upto})

    def synthesize(self, text: str) -> np.ndarray:
        """The whole sentence at once (see stream() for audio as it is generated)."""
        chunks = list(self.stream(text))
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)

    def stream(self, text: str) -> Iterator[np.ndarray]:
        """int16 chunks as the worker produces them; the first one arrives in ~0.3 s.
        A worker that fails before any audio leaves the sentence to the fallback voice."""
        spoken = False
        if self.starting and not self._wait_for_start():
            return  # "basta" while waiting: nothing to say
        if self.starting:  # still loading: this reply is the fallback's to the end, or Voice
            self._loading_reply = True  # ready halfway would change the voice mid-reply
        if self.alive() and not self._loading_reply:
            try:
                self.sample_rate = SAMPLE_RATE
                for chunk in self._speak(text):
                    spoken = True
                    yield chunk
                return
            except WorkerError as exc:
                log.warning("Voice non ha risposto (%s): uso la voce di ripiego", exc)
                self.close()
        if not self.alive():
            self._schedule_restart()
        if spoken:  # cut in the middle: a second voice would repeat what was already said
            return
        audio = self.fallback.synthesize(text)
        self.sample_rate = int(self.fallback.sample_rate)
        yield audio

    def begin_reply(self) -> None:
        """A new reply (the speaker calls this): Voice speaks it if he is ready."""
        self._loading_reply = False

    def _wait_for_start(self) -> bool:
        """Wait for the worker still loading, until the deadline of its start: each piece
        waited first_wait_s anew before, so a reply in three pieces could wait 90 s when
        the worker hung (IT-1 5.3). False if cancelled."""
        self._abort_wait.clear()
        while not self._started.wait(0.05):
            if self._abort_wait.is_set():
                return False
            if time.monotonic() >= self._wait_until:
                log.info("Voice si sta ancora caricando: questa frase la dice la voce di riserva")
                break
        return True

    def _speak(self, text: str) -> Iterator[np.ndarray]:
        self._next_id += 1
        rid = self._next_id
        # Digits, symbols, acronyms and English words become Italian spelling: left alone,
        # the model guesses them, sometimes in Spanish or English.
        self._send(
            {
                "op": "speak",
                "id": rid,
                "text": to_spoken_it(text, self.words),
                "language": self.language,
                "rvc": self._rvc_for_next(),
            }
        )
        deadline = time.monotonic() + self.sentence_timeout_s
        finished = False
        said: list[np.ndarray] = []  # for the monitor
        try:
            while True:
                event = self._next_event(max(deadline - time.monotonic(), 0.01))
                if event.get("id") != rid:
                    continue  # leftovers of an interrupted sentence
                kind = event.get("event")
                if kind == "audio":
                    # A reply said in one piece can last longer than the timeout: it counts
                    # from the last audio, so only a worker that stops producing fails.
                    deadline = time.monotonic() + self.sentence_timeout_s
                    chunk = np.frombuffer(event["pcm"], dtype="<i2").astype(np.int16)
                    if self.monitor is not None:
                        said.append(chunk)
                    yield chunk
                elif kind == "done":
                    self.last_first_ms = event.get("first_ms")
                    self.last_total_ms = int(event.get("total_ms", 0))
                    finished = True
                    self._last_done = time.monotonic()
                    if self.monitor is not None and said and not event.get("cancelled"):
                        self.monitor.check(text, np.concatenate(said), self.sample_rate)
                    return
                elif kind == "error":
                    raise WorkerError(event.get("message", "errore"))
        finally:
            if not finished:
                # Abandoned half way (barge-in, error): stop generating. Only this sentence:
                # an abandoned stream may be closed late, after the next reply has started
                # (the user 25/10: "che ore sono?" after a takeover was never heard).
                self.cancel(upto=rid)

    def _rvc_for_next(self) -> str:
        if self.rvc != "auto":
            return self.rvc
        return "blocks" if time.monotonic() - self._last_done > REPLY_GAP_S else "sentence"

    def _schedule_restart(self) -> None:
        """After a failure, try the worker again in the background, at most every 30 s, and
        not while the graphics card is full (it would only time out again)."""
        if self._restarting or time.monotonic() < self._restart_at:
            return
        if self.can_start is not None and not self.can_start():
            self._restart_at = time.monotonic() + RESTART_COOLDOWN_S
            return
        self._restarting = True

        def restart() -> None:
            try:
                self.start()
            except WorkerError as exc:
                log.warning("Riavvio del worker Voice fallito: %s", exc)
            finally:
                self._restart_at = time.monotonic() + RESTART_COOLDOWN_S
                self._restarting = False

        threading.Thread(target=restart, daemon=True).start()

"""One CLAUDIO at a time: a named Windows mutex, held while the assistant runs.

With the start at login, a second `claudio` (typed in a terminal, or the task started again)
would share the microphone with the first: two wake words, two replies to every request.
The name is per Windows session ("Local\\"): another user logged in on the same PC has
their own CLAUDIO. Windows closes the handle when the process ends, a crash included, so a
restart never finds a stale lock, as it could with a lock file.

Started again while he is there (a click on his icon), the second one calls the first with a
named event, `already_there`, and the first answers, `Calls`."""

from __future__ import annotations

import ctypes
import functools
import logging
import sys
import threading
import time
from collections.abc import Callable
from types import TracebackType
from typing import Any

log = logging.getLogger(__name__)

MUTEX_NAME = "Local\\CLAUDIO-voice-assistant"
CALL_NAME = "Local\\CLAUDIO-called"
EVENT_MODIFY_STATE, SYNCHRONIZE, INFINITE, WAIT_OBJECT_0 = 0x0002, 0x00100000, 0xFFFFFFFF, 0
CLOSING_WAIT_S = 10.0  # from «chiuditi» to the end it takes 0.1-5.2 s (his logs)
CLOSING_STEP_S = 0.2
ERROR_ACCESS_DENIED = 5
ERROR_ALREADY_EXISTS = 183
# The exit code of a CLAUDIO that found another one running: not a crash, never restarted.
# Not 3: that is how a native abort() ends the process while faulthandler is on.
EXIT_ALREADY_RUNNING = ERROR_ALREADY_EXISTS


@functools.cache
def _kernel32() -> Any:
    from ctypes import wintypes

    # A private WinDLL: argtypes set here do not leak into other users of ctypes.windll.
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    kernel32.CreateMutexW.restype = wintypes.HANDLE
    kernel32.CreateEventW.argtypes = [
        ctypes.c_void_p,
        wintypes.BOOL,
        wintypes.BOOL,
        wintypes.LPCWSTR,
    ]
    kernel32.CreateEventW.restype = wintypes.HANDLE
    kernel32.OpenEventW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    kernel32.OpenEventW.restype = wintypes.HANDLE
    kernel32.OpenMutexW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    kernel32.OpenMutexW.restype = wintypes.HANDLE
    kernel32.SetEvent.argtypes = [wintypes.HANDLE]
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    return kernel32


def _create_mutex(name: str) -> tuple[int, int]:
    """(handle or 0, GetLastError) of CreateMutexW: the existing mutex or a new one.
    Not owned (bInitialOwner False): the name existing is the lock. The handle is not
    inherited (no security attributes), so the Qwen3-TTS worker and the chat window never keep it
    alive after CLAUDIO ends."""
    handle = _kernel32().CreateMutexW(None, False, name)
    return handle or 0, ctypes.get_last_error()


class SingleInstance:
    """`with SingleInstance() as alone:` alone is False when another CLAUDIO holds the name."""

    def __init__(self, name: str = MUTEX_NAME) -> None:
        self.name = name
        self._handle: int | None = None

    @property
    def held(self) -> bool:
        return self._handle is not None

    def acquire(self) -> bool:
        """True when this is the only CLAUDIO (the name is now held); False when another
        process holds it. Outside Windows there is no mutex: always True."""
        if self._handle is not None:
            return True
        if sys.platform != "win32":
            return True
        handle, error = _create_mutex(self.name)
        if not handle:
            # A CLAUDIO started as administrator holds the name and its mutex cannot be
            # opened by this one (CreateMutexW documents ERROR_ACCESS_DENIED): it is taken.
            if error == ERROR_ACCESS_DENIED:
                return False
            raise ctypes.WinError(error)
        if error == ERROR_ALREADY_EXISTS:
            _kernel32().CloseHandle(handle)
            return False
        self._handle = handle
        return True

    def release(self) -> None:
        if self._handle is not None:
            _kernel32().CloseHandle(self._handle)
            self._handle = None

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.release()


def call_running(name: str = CALL_NAME) -> bool:
    """Call the CLAUDIO that is running; False when there is none (Windows forgets the event
    with the process that made it, a crash included)."""
    if sys.platform != "win32":
        return False
    event = _kernel32().OpenEventW(EVENT_MODIFY_STATE, False, name)
    if not event:
        return False
    try:
        return bool(_kernel32().SetEvent(event))
    finally:
        _kernel32().CloseHandle(event)


class Calls:
    """The calls of `call_running`. Made together with the name, so that none is lost while the
    models load: the first waits for `start`, which answers them on a thread of its own."""

    def __init__(self, name: str = CALL_NAME) -> None:
        self._closing, self._event = False, 0
        self._thread: threading.Thread | None = None
        if sys.platform != "win32":
            return
        self._event = _kernel32().CreateEventW(None, False, False, name) or 0  # resets by itself
        if not self._event:  # the icon opens nothing: no reason to stay without CLAUDIO
            log.warning("Clic sull'icona non ascoltati (errore %d)", ctypes.get_last_error())

    def start(self, answer: Callable[[], object]) -> None:
        if self._event:
            self._thread = threading.Thread(
                target=self._listen, args=(answer,), name="calls", daemon=True
            )
            self._thread.start()

    def _listen(self, answer: Callable[[], object]) -> None:
        while _kernel32().WaitForSingleObject(self._event, INFINITE) == WAIT_OBJECT_0:
            if self._closing:
                return
            try:
                answer()
            except Exception:  # the next click is still heard
                log.exception("Clic sull'icona non riuscito")

    def close(self) -> None:
        """From here on nobody is there to be called."""
        if not self._event:
            return
        self._closing = True
        if self._thread:
            _kernel32().SetEvent(self._event)
            self._thread.join()
        _kernel32().CloseHandle(self._event)
        self._event = 0


def is_running(name: str = MUTEX_NAME) -> bool:
    if sys.platform != "win32":
        return False
    if mutex := _kernel32().OpenMutexW(SYNCHRONIZE, False, name):
        _kernel32().CloseHandle(mutex)
        return True
    return bool(ctypes.get_last_error() == ERROR_ACCESS_DENIED)  # an administrator's


def already_there(
    name: str = MUTEX_NAME,
    call_name: str = CALL_NAME,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> bool:
    """Whether a CLAUDIO is running, who has now been called. One that no longer answers is
    closing: his end is waited for, CLOSING_WAIT_S at most, and the answer is no."""
    began = clock()
    while is_running(name) and clock() - began < CLOSING_WAIT_S:
        if call_running(call_name):
            return True
        sleep(CLOSING_STEP_S)
    return False

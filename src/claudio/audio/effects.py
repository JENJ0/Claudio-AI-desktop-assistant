"""Windows' audio effects (APOs) on the microphone Claudio uses.

Noise suppression and its kin stretch the echo of Claudio's own voice past the answer window's
200 ms tail (the xfail in tests/unit/test_own_sound.py): when Windows turns one back on, the user
hears it once. Choices and measures: research_notes/D-T4 effetti/ricerca.md."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from claudio.audio.devices import MME_NAME_LENGTH

log = logging.getLogger(__name__)

CHECK_TIMEOUT_S = 5.0  # Windows' audio service stuck: give up, Claudio runs on without the check
# The effects that stretch the echo (ksmedia.h, SDK 10.0.26100.0), with the warning's article.
ECHO_EFFECTS = {
    "{6F64ADBE-8211-11E2-8C70-2C27D7F001FA}": ("la", "cancellazione dell'eco"),
    "{6F64ADBF-8211-11E2-8C70-2C27D7F001FA}": ("la", "soppressione del rumore"),
    "{6F64ADC0-8211-11E2-8C70-2C27D7F001FA}": ("il", "controllo automatico del volume"),
    "{6F64ADC1-8211-11E2-8C70-2C27D7F001FA}": ("il", "beamforming"),
    "{6F64ADD0-8211-11E2-8C70-2C27D7F001FA}": ("la", "soppressione del rumore avanzata"),
}


@dataclass(frozen=True)
class Effect:
    guid: str  # "{6F64ADBF-8211-11E2-8C70-2C27D7F001FA}", upper case
    on: bool


Reading = tuple[str, list[Effect]]  # the microphone's full Windows name, its effects


def read_capture_effects(name: str) -> Reading:
    """Windows only, blocking: the effects on a stream like Claudio's from the microphone
    PortAudio calls `name`. Raises OSError with the reason (COM, no single endpoint)."""
    from claudio.audio import effects_windows  # comtypes sets up COM in the thread importing it

    return effects_windows.read(name)


def find_endpoint(name: str, endpoints: dict[str, str]) -> str:
    """The ID of the one active microphone ({ID: Windows name}) PortAudio calls `name`: the
    same name, "2-" included; for a name MME cut short, the one it starts. LookupError for
    none or more than one."""
    found = [i for i, friendly in endpoints.items() if friendly == name]
    if not found and len(name) >= MME_NAME_LENGTH:
        found = [i for i, friendly in endpoints.items() if friendly.startswith(name)]
    if not found:
        raise LookupError("endpoint non trovato")
    if len(found) > 1:
        raise LookupError(f"endpoint ambiguo ({len(found)})")
    return found[0]


def spoken_name(friendly: str) -> str:
    """The device in "Microfono (2- Wireless Stereo Headset)": "Wireless Stereo Headset"."""
    if "(" not in friendly or not friendly.endswith(")"):
        return friendly
    return re.sub(r"^\d+- ", "", friendly[friendly.index("(") + 1 : -1])


def _warning(friendly: str, on: list[tuple[str, str]]) -> str:
    named = [f"{article} {name}" for article, name in on]
    listed = named[0] if len(named) == 1 else f"{', '.join(named[:-1])} e {named[-1]}"
    if len(on) == 1:
        pronoun = "la" if on[0][0] == "la" else "lo"
    else:
        pronoun = "le" if all(article == "la" for article, _ in on) else "li"
    return (
        f"Attenzione: Windows ha acceso {listed} sul microfono {spoken_name(friendly)}. "
        f"Spegni{pronoun} in Ottimizzazione audio."
    )


def _listed(effects: list[Effect]) -> str:
    return ", ".join(
        f"{ECHO_EFFECTS.get(e.guid, ('', e.guid))[1]}: {'sì' if e.on else 'no'}" for e in effects
    )


class EffectsGuard:
    """Checks every microphone the capture opens (AudioCapture.on_device_name), in the
    background and within CHECK_TIMEOUT_S: never in the way of the start. An echo effect on:
    a log line every time, said once per microphone and set of effects, remembered in
    `state_file` until the set changes."""

    def __init__(
        self,
        say: Callable[[str], Awaitable[bool]],
        state_file: Path,
        read: Callable[[str], Reading] = read_capture_effects,
        timeout_s: float = CHECK_TIMEOUT_S,
    ) -> None:
        self.say = say  # True once the user heard it (__main__.announce_after)
        self.state_file = state_file
        self.read = read
        self.timeout_s = timeout_s
        self._told = self._load()  # {microphone: the effects on when it was said}
        self._telling: set[tuple[str, tuple[str, ...]]] = set()  # waiting to be said
        self._checked: str | None = None  # the microphone checked last
        self._tasks: set[asyncio.Task[None]] = set()  # one nobody references may be collected

    def check(self, name: str) -> None:
        """The capture opened `name` (on the event loop): check it, unless it was the last."""
        if name == self._checked:
            return
        self._checked = name
        task = asyncio.get_running_loop().create_task(self.run(name))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def run(self, name: str) -> None:
        start = time.perf_counter()
        try:
            friendly, effects = await self._read(name)
        except Exception as exc:
            reason = (
                f"Windows non ha risposto in {self.timeout_s:g} s"
                if isinstance(exc, TimeoutError)
                else str(exc)
            )
            log.warning("Effetti del microfono non controllati su «%s»: %s", name, reason)
            if self._checked == name:  # not checked after all: reopened, it is tried again
                self._checked = None
            return
        ms = (time.perf_counter() - start) * 1000
        lit = {e.guid for e in effects if e.on}
        on = [named for guid, named in ECHO_EFFECTS.items() if guid in lit]
        if not effects:
            log.info(
                "Effetti del microfono su «%s»: nessun effetto dichiarato da Windows (%.0f ms)",
                friendly,
                ms,
            )
            self._remember(friendly, [])
        elif not on:
            log.info(
                "Effetti del microfono che allungano l'eco spenti su «%s»: %s (%.0f ms)",
                friendly,
                _listed(effects),
                ms,
            )
            self._remember(friendly, [])
        else:
            log.warning(
                "Effetti del microfono accesi su «%s»: %s (%.0f ms)", friendly, _listed(effects), ms
            )
            names = [effect for _, effect in on]
            telling = (friendly, tuple(names))
            if self._told.get(friendly) == names or telling in self._telling:
                return  # said already, or about to be (the same microphone checked twice)
            self._telling.add(telling)
            try:
                if await self.say(_warning(friendly, on)):  # waits while Claudio is off
                    self._remember(friendly, names)
            finally:
                self._telling.discard(telling)

    async def _read(self, name: str) -> Reading:
        """`self.read` in a daemon thread of its own: a COM call stuck in Windows must not hold
        up Claudio's exit, as a stuck asyncio.to_thread would (its executor joins its threads)."""
        loop = asyncio.get_running_loop()
        answer: asyncio.Future[Reading] = loop.create_future()

        def settle(outcome: Reading | Exception) -> None:
            if answer.done():  # too late: the wait timed out
                return
            if isinstance(outcome, Exception):
                answer.set_exception(outcome)
            else:
                answer.set_result(outcome)

        def work() -> None:
            outcome: Reading | Exception
            try:
                outcome = self.read(name)
            except Exception as exc:
                outcome = exc
            with contextlib.suppress(RuntimeError):  # the loop closed meanwhile: nobody waits
                loop.call_soon_threadsafe(settle, outcome)

        threading.Thread(target=work, name="claudio-effects", daemon=True).start()
        return await asyncio.wait_for(answer, self.timeout_s)

    def _load(self) -> dict[str, list[str]]:
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            data = None
        if not isinstance(data, dict):
            log.warning("File degli effetti del microfono illeggibile: riparto da zero")
            return {}
        return data

    def _remember(self, friendly: str, names: list[str]) -> None:
        if self._told.get(friendly, []) == names:
            return
        if names:
            self._told[friendly] = names
        else:
            self._told.pop(friendly, None)
        # Written whole to a temporary file, then renamed over the old one: never half of it.
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._told, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, self.state_file)
        except OSError as exc:
            log.warning("Effetti del microfono non salvati: %s", exc)

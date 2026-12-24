"""The real Windows effects of Windows' own microphone, through read_capture_effects.

Slow on purpose (`-m slow`, never in the normal suite): it opens a shared capture client on
the microphone, never starts it and changes nothing. No value is asserted: they are the user's
settings. Skipped with no microphone (CI) or before Windows build 22000."""

from __future__ import annotations

import sys

import pytest

from claudio.audio.devices import WindowsDefaultInput
from claudio.audio.effects import read_capture_effects

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        sys.platform != "win32" or sys.getwindowsversion().build < 22000,
        reason="IAudioEffectsManager: Windows build 22000 and later",
    ),
]


def test_the_effects_of_windows_microphone_are_read() -> None:
    name = WindowsDefaultInput()()
    if name is None:
        pytest.skip("nessun microfono")
    friendly, effects = read_capture_effects(name)
    assert friendly == name
    assert all(e.guid.startswith("{") and isinstance(e.on, bool) for e in effects)
    print(f"{friendly}: {effects}")

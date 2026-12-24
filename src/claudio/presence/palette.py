"""The colours to choose from (preview v10)."""

from __future__ import annotations

from typing import NamedTuple

Rgb = tuple[float, float, float]


class Palette(NamedTuple):
    accent: int  # the bar, 0xRRGGBB
    deep: Rgb  # the brain, from its darkest to its brightest
    mid: Rgb
    bright: Rgb


PALETTES = {
    "ghiaccio": Palette(0x4FD8FF, (0.05, 0.30, 0.78), (0.30, 0.84, 1.0), (0.88, 0.98, 1.0)),
    "plasma": Palette(0xD06BFF, (0.34, 0.08, 0.80), (0.84, 0.36, 1.0), (1.0, 0.90, 1.0)),
    "neon": Palette(0xFF5FB0, (0.04, 0.44, 0.86), (1.0, 0.28, 0.64), (1.0, 0.92, 0.98)),
    "smeraldo": Palette(0x3DF58A, (0.02, 0.42, 0.24), (0.22, 1.0, 0.52), (0.90, 1.0, 0.93)),
    "oro": Palette(0xFFC857, (0.58, 0.29, 0.03), (1.0, 0.76, 0.28), (1.0, 0.97, 0.85)),
    "argento": Palette(0xD5E2EE, (0.24, 0.30, 0.38), (0.76, 0.84, 0.92), (1.0, 1.0, 1.0)),
    "rubino": Palette(0xFF5264, (0.54, 0.03, 0.13), (1.0, 0.25, 0.33), (1.0, 0.90, 0.88)),
}
AMBER = 0xFFC14D  # he is waiting for a yes

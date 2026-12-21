"""The brain's shape: a loose net of nodes around a core of small cubes (preview v10,
«Rete con nucleo»). Plain numbers for the graphics card; the same seed gives the same brain."""

from __future__ import annotations

import math
import random
from typing import NamedTuple

Vec = tuple[float, float, float]
Spot = tuple[Vec, Vec]  # a point and its normal

NODES = 250
LOOSE = 0.17  # how far a node may sit from its even place, around and in depth
NEIGHBOURS = 4
CUBE = 0.07
CUBE_SAMPLES = 60_000  # points thrown on the core's surface to find the cubes it crosses
GOLDEN_ANGLE = 2.39996
DOT_FLOATS = 8  # position 3, normal 3, seed, size (negative: a cube)
WIRE_FLOATS = 13  # both ends 3+3, normal 3, seed, place along the wire, side, end
WIRE_CORNERS = ((0, -1), (0, 1), (1, 1), (0, -1), (1, 1), (1, -1))  # two triangles: end, side


class Shape(NamedTuple):
    dots: list[float]
    wires: list[float]


def build(seed: int) -> Shape:
    chance = random.Random(seed).random
    shape = Shape([], [])

    def dot(spot: Spot, size: float) -> None:
        shape.dots.extend((*spot[0], *spot[1], chance(), size))

    def wire(a: Spot, b: Spot) -> None:
        one = chance()
        for end, side in WIRE_CORNERS:
            shape.wires.extend((*a[0], *b[0], *(b if end else a)[1], one, end, side, end))

    nodes = []
    for i in range(NODES):
        x, y, z = (c + (chance() - 0.5) * (0.07 + LOOSE * 0.6) for c in _spiral(i, NODES))
        nodes.append(_surface(_unit((x, y, z)), 1 + (chance() - 0.5) * LOOSE))
    joined = set()
    for i, node in enumerate(nodes):
        dot(node, 2.4 if chance() < 0.22 else 1.2)
        near = sorted((math.dist(node[0], other[0]), j) for j, other in enumerate(nodes))
        for distance, j in near[1 : NEIGHBOURS + 1]:
            pair = (min(i, j), max(i, j))
            if distance < 7.2 / math.sqrt(NODES) and pair not in joined:
                joined.add(pair)
                wire(node, nodes[j])

    cubes: dict[tuple[int, int, int], Spot] = {}
    for i in range(CUBE_SAMPLES):
        (x, y, z), normal = _surface(_spiral(i, CUBE_SAMPLES), 0.5)
        cell = (round(x / CUBE), round(y / CUBE), round(z / CUBE))
        cubes.setdefault(cell, ((cell[0] * CUBE, cell[1] * CUBE, cell[2] * CUBE), normal))
    for (i, j, k), cube in cubes.items():
        dot(cube, -(2.7 if chance() < 0.1 else 1.5))
        for beside in ((i + 1, j, k), (i, j + 1, k), (i, j, k + 1)):
            if beside in cubes and chance() < 0.16:
                wire(cube, cubes[beside])
    return shape


def _unit(v: Vec) -> Vec:
    length = math.hypot(*v) or 1
    return v[0] / length, v[1] / length, v[2] / length


def _spiral(i: int, n: int) -> Vec:
    """Point i of n spread evenly on a sphere."""
    y = 1 - 2 * (i + 0.5) / n
    angle, radius = i * GOLDEN_ANGLE, math.sqrt(1 - y * y)
    return radius * math.cos(angle), y, radius * math.sin(angle)


def _surface(direction: Vec, radius: float) -> Spot:
    """A direction on the sphere -> a point of the brain, with a hint of a groove on top."""
    x, y, z = direction
    groove = 1 - 0.07 * math.exp(-((x / 0.15) ** 2)) if y > 0 else 1
    return (x * 0.86 * radius, y * 0.8 * radius * groove, z * 0.92 * radius), _unit(direction)

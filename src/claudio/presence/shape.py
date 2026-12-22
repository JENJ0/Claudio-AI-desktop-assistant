"""The brain's shapes (preview v11): «nucleo», a loose net of nodes around a core of small
cubes, and «esagoni», hexagonal cells with cubes between them. Plain numbers for the graphics
card; the same seed gives the same brain."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from typing import NamedTuple

Vec = tuple[float, float, float]
Spot = tuple[Vec, Vec]  # a point and its normal

NODES = 250
LOOSE = 0.17  # how far a node may sit from its even place, around and in depth
NEIGHBOURS = 4
CUBE = 0.07
CUBE_SAMPLES = 60_000  # points thrown on the core's surface to find the cubes it crosses
SPLIT = 7  # cuts of the icosahedron's sides: 980 cells' corners
GOLDEN_ANGLE = 2.39996
DOT_FLOATS = 8  # position 3, normal 3, seed, size (negative: a cube)
WIRE_FLOATS = 13  # both ends 3+3, normal 3, seed, place along the wire, side, end
WIRE_CORNERS = ((0, -1), (0, 1), (1, 1), (0, -1), (1, 1), (1, -1))  # two triangles: end, side
_G = (1 + math.sqrt(5)) / 2
# fmt: off
ICOSAHEDRON: tuple[Vec, ...] = (
    (-1, _G, 0), (1, _G, 0), (-1, -_G, 0), (1, -_G, 0), (0, -1, _G), (0, 1, _G),
    (0, -1, -_G), (0, 1, -_G), (_G, 0, -1), (_G, 0, 1), (-_G, 0, -1), (-_G, 0, 1),
)
ICOSAHEDRON_FACES = (
    (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
    (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
    (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
    (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
)
# fmt: on


class Shape(NamedTuple):
    dots: list[float]
    wires: list[float]


class _Draft:
    """A shape being made; `chance` is a number from 0 to 1, always the same for a seed."""

    def __init__(self, seed: int) -> None:
        self.chance = random.Random(seed).random
        self.shape = Shape([], [])

    def dot(self, spot: Spot, size: float) -> None:
        self.shape.dots.extend((*spot[0], *spot[1], self.chance(), size))

    def wire(self, a: Spot, b: Spot) -> None:
        one = self.chance()
        for end, side in WIRE_CORNERS:
            self.shape.wires.extend((*a[0], *b[0], *(b if end else a)[1], one, end, side, end))


def build(seed: int, shape: str = "nucleo") -> Shape:
    draft = _Draft(seed)
    _SHAPES[shape](draft)
    return draft.shape


def _net_with_core(draft: _Draft) -> None:
    dot, wire, chance = draft.dot, draft.wire, draft.chance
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


def _hexagons(draft: _Draft) -> None:
    """Join the middles of a sphere's triangles across the side they share: six triangles
    meet at almost every corner, so the wires go round it in a hexagon."""
    corners, triangles = _sphere_of_triangles(SPLIT)
    middles = []
    for a, b, c in triangles:
        x, y, z = (sum(corners[v][axis] for v in (a, b, c)) for axis in range(3))
        middles.append(_surface(_unit((x, y, z)), 1))
    beside: dict[tuple[int, int], int] = {}  # side -> the first triangle that has it
    for i, (a, b, c) in enumerate(triangles):
        for one, two in ((a, b), (b, c), (c, a)):
            other = beside.setdefault((min(one, two), max(one, two)), i)
            if other != i:
                draft.wire(middles[other], middles[i])
    for corner in corners:
        if draft.chance() < 0.45:
            draft.dot(_surface(corner, 0.985), -3.4 if draft.chance() < 0.2 else -1.5)


def _sphere_of_triangles(split: int) -> tuple[list[Vec], list[tuple[int, int, int]]]:
    """An icosahedron with every side cut in `split`, pushed out to the sphere."""
    ids: dict[tuple[int, ...], int] = {}
    corners: list[Vec] = []
    triangles = []

    def at(face: tuple[int, int, int], i: int, j: int) -> int:
        """The corner i steps towards the face's second point and j towards its third."""
        a, b, c = (ICOSAHEDRON[v] for v in face)
        x, y, z = (a[k] * (split - i - j) + b[k] * i + c[k] * j for k in range(3))
        corner = _unit((x, y, z))
        number = ids.setdefault(tuple(round(v * 1e4) for v in corner), len(corners))
        if number == len(corners):  # new: two faces share the corners of their side
            corners.append(corner)
        return number

    for face in ICOSAHEDRON_FACES:
        for i in range(split):
            for j in range(split - i):
                triangles.append((at(face, i, j), at(face, i + 1, j), at(face, i, j + 1)))
                if i + j < split - 1:
                    far = at(face, i + 1, j + 1)
                    triangles.append((at(face, i + 1, j), far, at(face, i, j + 1)))
    return corners, triangles


_SHAPES: dict[str, Callable[[_Draft], None]] = {"nucleo": _net_with_core, "esagoni": _hexagons}
SHAPES = tuple(_SHAPES)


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

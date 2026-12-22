"""The brain on the desktop: its window and its drawing, with OpenGL called through ctypes.

It never swaps the window's buffers: that is what makes NVIDIA's overlay take a program for a
game and open over the desktop. The picture is drawn aside and copied to the window's only
buffer in one go."""

from __future__ import annotations

import ctypes as C
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any, NamedTuple

from claudio.presence import shaders
from claudio.presence import win32 as w32
from claudio.presence.mood import HITS, Look
from claudio.presence.palette import Palette
from claudio.presence.shape import DOT_FLOATS, WIRE_FLOATS, Shape, build

SEED = 7
SAMPLES = 2  # smooth edges: 4 samples would take twice the video memory
WIRE_WIDTH, DOT_SIZE = {"nucleo": 0.0013, "esagoni": 0.0019}, 0.021

PFD_DOUBLEBUFFER, PFD_DRAW_TO_WINDOW, PFD_SUPPORT_OPENGL, PFD_GENERIC = 0x1, 0x4, 0x20, 0x40
PFD_DEPTH_DONTCARE = 0x20000000  # without it: a depth buffer nobody uses, 33 MB on a 4K screen
GL_POINTS, GL_TRIANGLES, GL_ONE = 0, 4, 1
GL_BLEND, GL_FLOAT, GL_COLOR_BUFFER_BIT, GL_NEAREST = 0x0BE2, 0x1406, 0x4000, 0x2600
GL_VERTEX_PROGRAM_POINT_SIZE, GL_POINT_SPRITE = 0x8642, 0x8861
GL_ARRAY_BUFFER, GL_STATIC_DRAW = 0x8892, 0x88E4
GL_FRAGMENT_SHADER, GL_VERTEX_SHADER = 0x8B30, 0x8B31
GL_COMPILE_STATUS, GL_LINK_STATUS = 0x8B81, 0x8B82
GL_RGBA8, GL_RENDERBUFFER, GL_COLOR_ATTACHMENT0 = 0x8058, 0x8D41, 0x8CE0
GL_READ_FRAMEBUFFER, GL_DRAW_FRAMEBUFFER, GL_FRAMEBUFFER = 0x8CA8, 0x8CA9, 0x8D40
GL_FRAMEBUFFER_COMPLETE = 0x8CD5

_F, _I, _U, _P, _S = C.c_float, C.c_int, C.c_uint, C.c_void_p, C.c_char_p
_OPENGL32 = w32.typed(
    "opengl32",
    {
        "glBlendFunc": (None, (_U, _U)),
        "glDisable": (None, (_U,)),
        "glDrawArrays": (None, (_U, _I, _I)),
        "glEnable": (None, (_U,)),
        "glFlush": (None, ()),
        "glViewport": (None, (_I, _I, _I, _I)),
        "wglCreateContext": (_P, (_P,)),
        "wglDeleteContext": (_I, (_P,)),
        "wglGetProcAddress": (_P, (_S,)),
        "wglMakeCurrent": (_I, (_P, _P)),
    },
)
# Newer than Windows' own opengl32.dll: the card's driver gives them once a context exists.
_FROM_DRIVER: dict[str, tuple[Any, ...]] = {
    "glAttachShader": (None, _U, _U),
    "glBindBuffer": (None, _U, _U),
    "glBindFramebuffer": (None, _U, _U),
    "glBindRenderbuffer": (None, _U, _U),
    "glBindVertexArray": (None, _U),
    "glBlitFramebuffer": (None, _I, _I, _I, _I, _I, _I, _I, _I, _U, _U),
    "glBufferData": (None, _U, C.c_ssize_t, _P, _U),
    "glCheckFramebufferStatus": (_U, _U),
    "glCompileShader": (None, _U),
    "glCreateProgram": (_U,),
    "glCreateShader": (_U, _U),
    "glEnableVertexAttribArray": (None, _U),
    "glFramebufferRenderbuffer": (None, _U, _U, _U, _U),
    "glGenBuffers": (None, _I, _P),
    "glGenFramebuffers": (None, _I, _P),
    "glGenRenderbuffers": (None, _I, _P),
    "glGenVertexArrays": (None, _I, _P),
    "glGetAttribLocation": (_I, _U, _S),
    "glGetProgramiv": (None, _U, _U, C.POINTER(_I)),
    "glGetShaderInfoLog": (None, _U, _I, _P, _P),
    "glGetShaderiv": (None, _U, _U, C.POINTER(_I)),
    "glGetUniformLocation": (_I, _U, _S),
    "glLinkProgram": (None, _U),
    "glRenderbufferStorageMultisample": (None, _U, _I, _U, _I, _I),
    "glShaderSource": (None, _U, _I, C.POINTER(_S), _P),
    "glUniform1f": (None, _I, _F),
    "glUniform2f": (None, _I, _F, _F),
    "glUniform3f": (None, _I, _F, _F, _F),
    "glUniform4fv": (None, _I, _I, _P),
    "glUseProgram": (None, _U),
    "glVertexAttribPointer": (None, _U, _I, _U, C.c_ubyte, _I, _P),
}


class GraphicsError(RuntimeError):
    """The graphics card or its driver cannot draw the brain."""


class _Program(NamedTuple):
    id: int
    places: dict[str, int]  # where each uniform is, asked once


class _Mesh(NamedTuple):
    id: int
    points: int


class Brain:
    """Everything here dies with the window: when Explorer restarts, a new Brain is made."""

    def __init__(self, size: tuple[int, int], palette: Palette, shape: str = "nucleo") -> None:
        self._size = size
        self._meshes: dict[str, tuple[_Mesh, _Mesh]] = {}  # wires and dots of each shape worn
        self.hwnd = w32.create_window(0, size)
        self._dc = w32.user32.GetDC(self.hwnd)
        self._context: int | None = None
        try:
            self._context = _new_context(self._dc)
            self.gl = _functions()
            self.picture = self._new_picture()
            self._load()
            self.dress(palette, shape)
        except GraphicsError:
            self.close()
            raise

    def dress(self, palette: Palette, shape: str) -> None:
        """Another colour, another shape, in the same window: from the next picture."""
        if shape not in self._meshes:
            self._meshes[shape] = self._mesh_of(build(SEED, shape))
        self._palette, self._shape = palette, shape

    def alive(self) -> bool:
        return bool(w32.user32.IsWindow(self.hwnd))

    def close(self) -> None:
        _OPENGL32.wglMakeCurrent(None, None)
        if self._context:
            _OPENGL32.wglDeleteContext(self._context)
            self._context = None
        w32.destroy_window(self.hwnd)

    def draw(self, look: Look) -> None:
        gl, (width, height) = self.gl, self._size
        gl.glBindFramebuffer(GL_FRAMEBUFFER, self.picture)
        _OPENGL32.glViewport(0, 0, width, height)
        _OPENGL32.glDisable(GL_BLEND)
        self._use(self._back, look, E=look.glow * (0.25 + 0.75 * look.light), F=look.flow)
        gl.glUniform4fv(self._at(self._back, "W"), 1, (_F * 4)(*look.waves))
        gl.glUniform4fv(self._at(self._back, "G"), 1, (_F * 4)(*look.forces))
        self._paint(self._screen, GL_TRIANGLES)
        _OPENGL32.glEnable(GL_BLEND)
        hits = (_F * (4 * HITS))(*look.hits)
        wires, dots = self._meshes[self._shape]
        self._use(self._wire, look, P=look.pulses, wide=WIRE_WIDTH[self._shape])
        gl.glUniform4fv(self._at(self._wire, "H"), HITS, hits)
        self._paint(wires, GL_TRIANGLES)
        self._use(self._dot, look, px=height * DOT_SIZE)
        gl.glUniform4fv(self._at(self._dot, "H"), HITS, hits)
        self._paint(dots, GL_POINTS)
        self._copy_to_window()

    def _copy_to_window(self) -> None:
        gl, whole = self.gl, (0, 0, *self._size)
        gl.glBindFramebuffer(GL_READ_FRAMEBUFFER, self.picture)
        gl.glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0)
        gl.glBlitFramebuffer(*whole, *whole, GL_COLOR_BUFFER_BIT, GL_NEAREST)
        _OPENGL32.glFlush()

    def _use(self, program: _Program, look: Look, **more: float) -> None:
        gl, (width, height), palette = self.gl, self._size, self._palette
        gl.glUseProgram(program.id)
        gl.glUniform2f(self._at(program, "asp"), height / width, 1)
        gl.glUniform2f(self._at(program, "rot"), look.turn, look.tilt)
        numbers = {
            "T": look.time,
            "E": look.glow,
            "L": look.listen,
            "K": look.think,
            "V": look.voice,
            "S": look.size,
            "B": look.light,
            "N": look.wave,
            **more,
        }
        for name, value in numbers.items():
            gl.glUniform1f(self._at(program, name), value)
        for name, color in (("c1", palette.deep), ("c2", palette.mid), ("c3", palette.bright)):
            gl.glUniform3f(self._at(program, name), *color)

    def _at(self, program: _Program, name: str) -> int:
        if name not in program.places:  # -1 when the program does not use it: it is ignored
            program.places[name] = self.gl.glGetUniformLocation(program.id, name.encode())
        return program.places[name]

    def _paint(self, mesh: _Mesh, kind: int) -> None:
        self.gl.glBindVertexArray(mesh.id)
        _OPENGL32.glDrawArrays(kind, 0, mesh.points)

    def _load(self) -> None:
        self._back = self._program(shaders.BACK_VERTEX, shaders.BACK_FRAGMENT)
        self._wire = self._program(shaders.WIRE_VERTEX, shaders.WIRE_FRAGMENT)
        self._dot = self._program(shaders.DOT_VERTEX, shaders.DOT_FRAGMENT)
        one_big_triangle = (-1, -1, 3, -1, -1, 3)
        self._screen = self._mesh(self._back, one_big_triangle, (("p", 2),), 2)
        _OPENGL32.glEnable(GL_POINT_SPRITE)
        _OPENGL32.glEnable(GL_VERTEX_PROGRAM_POINT_SIZE)
        _OPENGL32.glBlendFunc(GL_ONE, GL_ONE)

    def _mesh_of(self, shape: Shape) -> tuple[_Mesh, _Mesh]:
        wire = (("p", 3), ("p2", 3), ("n", 3), ("seed", 1), ("t", 1), ("side", 1), ("end", 1))
        dot = (("p", 3), ("n", 3), ("seed", 1), ("size", 1))
        return (
            self._mesh(self._wire, shape.wires, wire, WIRE_FLOATS),
            self._mesh(self._dot, shape.dots, dot, DOT_FLOATS),
        )

    def _new_picture(self) -> int:
        """The hidden picture, with SAMPLES samples a pixel."""
        gl, frame, color = self.gl, _U(), _U()
        gl.glGenFramebuffers(1, C.byref(frame))
        gl.glBindFramebuffer(GL_FRAMEBUFFER, frame)
        gl.glGenRenderbuffers(1, C.byref(color))
        gl.glBindRenderbuffer(GL_RENDERBUFFER, color)
        gl.glRenderbufferStorageMultisample(GL_RENDERBUFFER, SAMPLES, GL_RGBA8, *self._size)
        gl.glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, color)
        if gl.glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
            raise GraphicsError(f"no hidden picture of {self._size}")
        return frame.value

    def _program(self, vertex: str, fragment: str) -> _Program:
        gl, ok = self.gl, _I()
        program = gl.glCreateProgram()
        for kind, text in ((GL_VERTEX_SHADER, vertex), (GL_FRAGMENT_SHADER, fragment)):
            shader = gl.glCreateShader(kind)
            gl.glShaderSource(shader, 1, C.byref(_S(text.encode())), None)
            gl.glCompileShader(shader)
            gl.glGetShaderiv(shader, GL_COMPILE_STATUS, C.byref(ok))
            if not ok.value:
                why = C.create_string_buffer(1000)
                gl.glGetShaderInfoLog(shader, len(why), None, why)
                raise GraphicsError(why.value.decode(errors="replace"))
            gl.glAttachShader(program, shader)
        gl.glLinkProgram(program)
        gl.glGetProgramiv(program, GL_LINK_STATUS, C.byref(ok))
        if not ok.value:
            raise GraphicsError("the shaders do not link")
        return _Program(program, {})

    def _mesh(
        self,
        program: _Program,
        numbers: Sequence[float],
        fields: Sequence[tuple[str, int]],
        floats: int,
    ) -> _Mesh:
        gl, mesh, buffer = self.gl, _U(), _U()
        gl.glGenVertexArrays(1, C.byref(mesh))
        gl.glBindVertexArray(mesh)
        gl.glGenBuffers(1, C.byref(buffer))
        gl.glBindBuffer(GL_ARRAY_BUFFER, buffer)
        raw = (_F * len(numbers))(*numbers)
        gl.glBufferData(GL_ARRAY_BUFFER, C.sizeof(raw), raw, GL_STATIC_DRAW)
        offset = 0
        for name, count in fields:
            place = gl.glGetAttribLocation(program.id, name.encode())
            if place >= 0:
                gl.glEnableVertexAttribArray(place)
                gl.glVertexAttribPointer(place, count, GL_FLOAT, 0, floats * 4, offset * 4)
            offset += count
        return _Mesh(mesh.value, len(numbers) // floats)


def _new_context(dc: int) -> int:
    """OpenGL on a window with one buffer only, drawn by the card."""
    wanted = w32.PixelFormat(
        size=C.sizeof(w32.PixelFormat),
        version=1,
        flags=PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DEPTH_DONTCARE,
        color_bits=32,
    )
    number = w32.gdi32.ChoosePixelFormat(dc, C.byref(wanted))
    given = w32.PixelFormat()
    w32.gdi32.DescribePixelFormat(dc, number, C.sizeof(given), C.byref(given))
    if not number or given.flags & (PFD_DOUBLEBUFFER | PFD_GENERIC):
        raise GraphicsError(f"no one-buffer format from the graphics card ({given.flags:#x})")
    if not w32.gdi32.SetPixelFormat(dc, number, C.byref(given)):
        raise GraphicsError("the window refuses the pixel format")
    context = _OPENGL32.wglCreateContext(dc)
    if not context or not _OPENGL32.wglMakeCurrent(dc, context):
        raise GraphicsError("no OpenGL context")
    return int(context)


def _functions() -> SimpleNamespace:
    found = {}
    for name, (result, *arguments) in _FROM_DRIVER.items():
        address = _OPENGL32.wglGetProcAddress(name.encode())
        if not address:
            raise GraphicsError(f"the driver has no {name}")
        found[name] = C.WINFUNCTYPE(result, *arguments)(address)
    return SimpleNamespace(**found)

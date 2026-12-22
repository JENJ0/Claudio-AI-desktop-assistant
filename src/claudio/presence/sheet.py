"""A see-through window with its own picture, born on top, drawn with GDI+ (part of Windows)."""

from __future__ import annotations

import ctypes as C
import functools
import logging
from ctypes import wintypes as W

from claudio.presence import win32 as w32

log = logging.getLogger(__name__)

FONT = "Segoe UI"
PIXEL_FORMAT_PARGB = 0x000E200B  # 32 bits, colours already multiplied by alpha: Windows wants it
TRIES = 4  # to put a window on top: 1, or 2 after a click in another program (22/12)
ANTIALIAS, UNIT_PIXEL, ROUND_CAP = 4, 2, 2
NO_WRAP, ELLIPSIS, CENTRE = 0x1000, 3, 1

_F, _I, _U, _P = C.c_float, C.c_int, C.c_uint32, C.c_void_p
_OUT = C.POINTER(_P)
_GDIPLUS = w32.typed(
    "gdiplus",
    {
        "GdiplusStartup": (_I, (C.POINTER(C.c_size_t), _P, _P)),
        "GdipAddPathArc": (_I, (_P, _F, _F, _F, _F, _F, _F)),
        "GdipAddPathLine": (_I, (_P, _F, _F, _F, _F)),
        "GdipClosePathFigure": (_I, (_P,)),
        "GdipCreateBitmapFromScan0": (_I, (_I, _I, _I, _I, _P, _OUT)),
        "GdipCreateFont": (_I, (_P, _F, _I, _I, _OUT)),
        "GdipCreateFontFamilyFromName": (_I, (W.LPCWSTR, _P, _OUT)),
        "GdipCreatePath": (_I, (_I, _OUT)),
        "GdipCreatePen1": (_I, (_U, _F, _I, _OUT)),
        "GdipCreateSolidFill": (_I, (_U, _OUT)),
        "GdipCreateStringFormat": (_I, (_I, W.WORD, _OUT)),
        "GdipDeleteBrush": (_I, (_P,)),
        "GdipDeleteGraphics": (_I, (_P,)),
        "GdipDeletePath": (_I, (_P,)),
        "GdipDeletePen": (_I, (_P,)),
        "GdipDisposeImage": (_I, (_P,)),
        "GdipDrawArc": (_I, (_P, _P, _F, _F, _F, _F, _F, _F)),
        "GdipDrawPath": (_I, (_P, _P, _P)),
        "GdipDrawString": (_I, (_P, W.LPCWSTR, _I, _P, _P, _P, _P)),
        "GdipFillEllipse": (_I, (_P, _P, _F, _F, _F, _F)),
        "GdipFillPath": (_I, (_P, _P, _P)),
        "GdipFillRectangle": (_I, (_P, _P, _F, _F, _F, _F)),
        "GdipFlush": (_I, (_P, _I)),
        "GdipGetImageGraphicsContext": (_I, (_P, _OUT)),
        "GdipGraphicsClear": (_I, (_P, _U)),
        "GdipMeasureString": (_I, (_P, W.LPCWSTR, _I, _P, _P, _P, _P, _P, _P)),
        "GdipSetPenEndCap": (_I, (_P, _I)),
        "GdipSetPenStartCap": (_I, (_P, _I)),
        "GdipSetSmoothingMode": (_I, (_P, _I)),
        "GdipSetStringFormatLineAlign": (_I, (_P, _I)),
        "GdipSetStringFormatTrimming": (_I, (_P, _I)),
        "GdipSetTextRenderingHint": (_I, (_P, _I)),
    },
)


def _made(function: str, *arguments: object) -> C.c_void_p:
    """A new GDI+ object: every maker returns a status and fills its last argument."""
    out = _P()
    status = getattr(_GDIPLUS, function)(*arguments, C.byref(out))
    if status:
        raise OSError(f"{function}: GDI+ status {status}")
    return out


@functools.cache
def _start() -> None:
    token, options = C.c_size_t(), (_U * 6)(1)  # version 1, everything else as usual
    if status := _GDIPLUS.GdiplusStartup(C.byref(token), options, None):
        raise OSError(f"GdiplusStartup: status {status}")


@functools.cache
def _font(pixels: int, bold: bool) -> C.c_void_p:
    family = _made("GdipCreateFontFamilyFromName", FONT, None)
    return _made("GdipCreateFont", family, pixels, int(bold), UNIT_PIXEL)


@functools.cache
def _one_line() -> C.c_void_p:
    """One line, centred in height, that ends with «…» when there is no room."""
    line = _made("GdipCreateStringFormat", NO_WRAP, 0)
    _GDIPLUS.GdipSetStringFormatTrimming(line, ELLIPSIS)
    _GDIPLUS.GdipSetStringFormatLineAlign(line, CENTRE)
    return line


class Sheet:
    """Colours are 0xAARRGGBB, places in pixels from the top left corner."""

    def __init__(
        self, width: int, height: int, *, clicks: bool, on_message: w32.OnMessage | None = None
    ) -> None:
        _start()
        self.width, self.height, self._shown = width, height, False
        extra = w32.WS_EX_LAYERED | w32.WS_EX_TOPMOST
        extra |= 0 if clicks else w32.WS_EX_TRANSPARENT
        self.hwnd = w32.create_window(extra, (width, height), on_message)
        info = w32.BitmapInfo(size=40, width=width, height=-height, planes=1, bits=32)
        self.bits = _P()
        self._dc = w32.gdi32.CreateCompatibleDC(None)
        self._picture = w32.gdi32.CreateDIBSection(
            None, C.byref(info), 0, C.byref(self.bits), None, 0
        )
        w32.gdi32.SelectObject(self._dc, self._picture)
        self._bitmap = _made(
            "GdipCreateBitmapFromScan0", width, height, width * 4, PIXEL_FORMAT_PARGB, self.bits
        )
        self._pencil = _made("GdipGetImageGraphicsContext", self._bitmap)
        _GDIPLUS.GdipSetSmoothingMode(self._pencil, ANTIALIAS)
        _GDIPLUS.GdipSetTextRenderingHint(self._pencil, ANTIALIAS)

    def close(self) -> None:
        w32.destroy_window(self.hwnd)
        _GDIPLUS.GdipDeleteGraphics(self._pencil)
        _GDIPLUS.GdipDisposeImage(self._bitmap)
        w32.gdi32.DeleteDC(self._dc)
        w32.gdi32.DeleteObject(self._picture)

    # ---------- the window ----------

    def show(self, on: bool) -> None:
        if on == self._shown:
            return
        self._shown = on
        if on:  # ShowWindow would bring it over the others: after a film nobody has asked for it
            flags = w32.SWP_SHOWWINDOW | w32.SWP_NOZORDER | w32.SWP_NOSIZE | w32.SWP_NOMOVE
            w32.user32.SetWindowPos(self.hwnd, None, 0, 0, 0, 0, flags | w32.SWP_NOACTIVATE)
        else:
            w32.user32.ShowWindow(self.hwnd, w32.SW_HIDE)

    def move(self, x: int, y: int) -> None:
        flags = w32.SWP_NOSIZE | w32.SWP_NOZORDER | w32.SWP_NOACTIVATE
        w32.user32.SetWindowPos(self.hwnd, None, x, y, 0, 0, flags)

    def to_top(self, stay: bool) -> None:
        """Over every other window; `stay` False: until another one is clicked. On top of all is
        the only way up for a program that is not the one in use."""
        flags = w32.SWP_NOSIZE | w32.SWP_NOMOVE | w32.SWP_NOACTIVATE
        for _ in range(TRIES):
            w32.user32.SetWindowPos(self.hwnd, w32.HWND_TOPMOST, 0, 0, 0, 0, flags)
            if w32.user32.GetWindowLongPtrW(self.hwnd, w32.GWL_EXSTYLE) & w32.WS_EX_TOPMOST:
                break
            # Windows says «done» and has not done it; without this it never does.
            w32.user32.SetWindowPos(self.hwnd, w32.HWND_NOTOPMOST, 0, 0, 0, 0, flags)
        if not stay:
            w32.user32.SetWindowPos(self.hwnd, w32.HWND_NOTOPMOST, 0, 0, 0, 0, flags)

    def take_clicks(self, on: bool) -> None:
        """Or they go to the window behind. Where nothing is drawn they always do."""
        extra = w32.user32.GetWindowLongPtrW(self.hwnd, w32.GWL_EXSTYLE)
        extra = extra & ~w32.WS_EX_TRANSPARENT if on else extra | w32.WS_EX_TRANSPARENT
        w32.user32.SetWindowLongPtrW(self.hwnd, w32.GWL_EXSTYLE, extra)

    def leave_photo(self, out: bool) -> None:
        how = w32.WDA_EXCLUDEFROMCAPTURE if out else w32.WDA_NONE
        if not w32.user32.SetWindowDisplayAffinity(self.hwnd, how):
            log.warning("Barra: Windows non la toglie dalle foto (errore %d)", C.get_last_error())

    # ---------- the picture ----------

    def clear(self) -> None:
        _GDIPLUS.GdipGraphicsClear(self._pencil, 0)

    def push(self, alpha: float) -> None:
        """Give the picture to Windows; alpha 0-1 fades the whole window."""
        _GDIPLUS.GdipFlush(self._pencil, 1)
        blend = w32.Blend(alpha=round(255 * alpha), format=1)
        size, corner = W.SIZE(self.width, self.height), W.POINT(0, 0)
        w32.user32.UpdateLayeredWindow(
            self.hwnd, None, None, size, self._dc, corner, 0, blend, w32.ULW_ALPHA
        )

    def disc(self, x: float, y: float, radius: float, color: int) -> None:
        brush = _made("GdipCreateSolidFill", color)
        across = 2 * radius
        _GDIPLUS.GdipFillEllipse(self._pencil, brush, x - radius, y - radius, across, across)
        _GDIPLUS.GdipDeleteBrush(brush)

    def box(self, x: float, y: float, width: float, height: float, color: int) -> None:
        brush = _made("GdipCreateSolidFill", color)
        _GDIPLUS.GdipFillRectangle(self._pencil, brush, x, y, width, height)
        _GDIPLUS.GdipDeleteBrush(brush)

    def arc(
        self,
        x: float,
        y: float,
        radius: float,
        start: float,
        sweep: float,
        thick: float,
        color: int,
    ) -> None:
        """Angles in degrees, clockwise."""
        pen, across = _made("GdipCreatePen1", color, thick, UNIT_PIXEL), 2 * radius
        _GDIPLUS.GdipSetPenStartCap(pen, ROUND_CAP)
        _GDIPLUS.GdipSetPenEndCap(pen, ROUND_CAP)
        _GDIPLUS.GdipDrawArc(
            self._pencil, pen, x - radius, y - radius, across, across, start, sweep
        )
        _GDIPLUS.GdipDeletePen(pen)

    def pill(self, x: float, width: float, fill: int, edge: int, *, square_foot: bool) -> None:
        """As high as the window, round at both ends, or only at the top to stand on something."""
        across, right, foot = self.height - 2, x + width - 1, self.height - 1
        path = _made("GdipCreatePath", 0)
        start, sweep = (180, 90) if square_foot else (90, 180)
        _GDIPLUS.GdipAddPathArc(path, x + 1, 1, across, across, start, sweep)
        _GDIPLUS.GdipAddPathArc(path, right - across, 1, across, across, 270, sweep)
        if square_foot:
            _GDIPLUS.GdipAddPathLine(path, right, foot, x + 1, foot)
        _GDIPLUS.GdipClosePathFigure(path)
        brush, pen = _made("GdipCreateSolidFill", fill), _made("GdipCreatePen1", edge, 1.5, 2)
        _GDIPLUS.GdipFillPath(self._pencil, brush, path)
        _GDIPLUS.GdipDrawPath(self._pencil, pen, path)
        _GDIPLUS.GdipDeletePen(pen)
        _GDIPLUS.GdipDeleteBrush(brush)
        _GDIPLUS.GdipDeletePath(path)

    def measure(self, words: str, pixels: int, bold: bool) -> float:
        """The least width at which `text` writes them whole."""
        room, found = (_F * 4)(0, 0, 1e6, self.height), (_F * 4)()
        font = _font(pixels, bold)
        _GDIPLUS.GdipMeasureString(
            self._pencil, words, -1, font, room, _one_line(), found, None, None
        )
        return float(found[2])

    def text(
        self,
        words: str,
        x: float,
        width: float,
        pixels: int,
        bold: bool,
        color: int,
        down: float = 0.0,
    ) -> None:
        """In the middle of the height, or `down` from there."""
        brush = _made("GdipCreateSolidFill", color)
        room = (_F * 4)(x, down, width, self.height)
        font = _font(pixels, bold)
        _GDIPLUS.GdipDrawString(self._pencil, words, -1, font, room, _one_line(), brush)
        _GDIPLUS.GdipDeleteBrush(brush)

"""The Windows functions the graphics uses, with their types: without them ctypes cuts a 64-bit
handle to 32 bits. `WinDLL` gives this process its own copies, so these types reach nobody else."""

from __future__ import annotations

import ctypes as C
from collections.abc import Callable
from ctypes import wintypes as W
from typing import Any

HWND = W.HWND
LONG_PTR = C.c_ssize_t
EnumProc = C.WINFUNCTYPE(W.BOOL, HWND, W.LPARAM)

GWL_STYLE, GWL_EXSTYLE = -16, -20
WS_CAPTION = 0x00C00000
WS_CHILD = 0x40000000
WS_POPUP = 0x80000000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_LAYERED = 0x00080000
WS_EX_NOREDIRECTIONBITMAP = 0x00200000
WS_EX_NOACTIVATE = 0x08000000
SWP_NOACTIVATE = 0x0010
SWP_SHOWWINDOW = 0x0040
LWA_ALPHA = 2
SPI_GETWORKAREA = 0x0030
DWMWA_EXTENDED_FRAME_BOUNDS = 9
DWMWA_CLOAKED = 14

_INT = C.c_int
_USER32: dict[str, tuple[Any, tuple[Any, ...]]] = {
    "EnumWindows": (W.BOOL, (EnumProc, W.LPARAM)),
    "FindWindowExW": (HWND, (HWND, HWND, W.LPCWSTR, W.LPCWSTR)),
    "FindWindowW": (HWND, (W.LPCWSTR, W.LPCWSTR)),
    "GetClassNameW": (_INT, (HWND, W.LPWSTR, _INT)),
    "GetForegroundWindow": (HWND, ()),
    "GetSystemMetrics": (_INT, (_INT,)),
    "GetWindowLongPtrW": (LONG_PTR, (HWND, _INT)),
    "GetWindowRect": (W.BOOL, (HWND, C.POINTER(W.RECT))),
    "IsIconic": (W.BOOL, (HWND,)),
    "IsWindowVisible": (W.BOOL, (HWND,)),
    "ScreenToClient": (W.BOOL, (HWND, C.POINTER(W.POINT))),
    "SendMessageTimeoutW": (
        LONG_PTR,
        (HWND, W.UINT, W.WPARAM, W.LPARAM, W.UINT, W.UINT, C.POINTER(C.c_size_t)),
    ),
    "SetLayeredWindowAttributes": (W.BOOL, (HWND, W.DWORD, W.BYTE, W.DWORD)),
    "SetParent": (HWND, (HWND, HWND)),
    "SetWindowLongPtrW": (LONG_PTR, (HWND, _INT, LONG_PTR)),
    "SetWindowPos": (W.BOOL, (HWND, HWND, _INT, _INT, _INT, _INT, W.UINT)),
    "SystemParametersInfoW": (W.BOOL, (W.UINT, W.UINT, C.c_void_p, W.UINT)),
}


def _typed(name: str, table: dict[str, tuple[Any, tuple[Any, ...]]]) -> C.WinDLL:
    dll = C.WinDLL(name, use_last_error=True)
    for function, (result, arguments) in table.items():
        found: Callable[..., Any] = getattr(dll, function)
        found.restype, found.argtypes = result, arguments  # type: ignore[attr-defined]
    return dll


user32 = _typed("user32", _USER32)
dwmapi = _typed(
    "dwmapi", {"DwmGetWindowAttribute": (C.c_long, (HWND, W.DWORD, C.c_void_p, W.DWORD))}
)

"""The Windows functions the graphics uses, with their types: without them ctypes cuts a 64-bit
handle to 32 bits. `WinDLL` gives this process its own copies, so these types reach nobody else."""

from __future__ import annotations

import ctypes as C
import functools
import logging
import uuid
from collections.abc import Callable
from ctypes import wintypes as W
from typing import Any

from claudio.presence import WINDOW_CLASS

log = logging.getLogger(__name__)

HWND = W.HWND
LONG_PTR = C.c_ssize_t
EnumProc = C.WINFUNCTYPE(W.BOOL, HWND, W.LPARAM)
WindowProc = C.WINFUNCTYPE(LONG_PTR, HWND, W.UINT, W.WPARAM, W.LPARAM)

GWL_STYLE, GWL_EXSTYLE = -16, -20
WS_CAPTION = 0x00C00000
WS_CHILD = 0x40000000
WS_POPUP = 0x80000000
WS_EX_TOPMOST = 0x00000008
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_APPWINDOW = 0x00040000  # a button on the taskbar, whatever the others say
WS_EX_LAYERED = 0x00080000
WS_EX_NOREDIRECTIONBITMAP = 0x00200000
WS_EX_NOACTIVATE = 0x08000000
HWND_TOPMOST, HWND_NOTOPMOST = -1, -2
SWP_NOSIZE, SWP_NOMOVE, SWP_NOZORDER = 0x0001, 0x0002, 0x0004
SWP_NOACTIVATE = 0x0010
SWP_SHOWWINDOW = 0x0040
SWP_ASYNCWINDOWPOS = 0x4000  # only asks: never waits for the window's own thread
LWA_ALPHA = 2
SPI_GETWORKAREA = 0x0030
DWMWA_EXTENDED_FRAME_BOUNDS = 9
DWMWA_CLOAKED = 14
SW_HIDE, SW_SHOWNOACTIVATE, SW_SHOWNA = 0, 4, 8
ULW_ALPHA = 2
WDA_NONE, WDA_EXCLUDEFROMCAPTURE = 0x00, 0x11
IDC_ARROW = 32512
VK_LBUTTON, VK_RBUTTON, VK_MBUTTON, GA_ROOT = 0x01, 0x02, 0x04, 2
GA_ROOTOWNER = 3
WM_MOUSEACTIVATE, MA_NOACTIVATE = 0x0021, 3
WM_MOUSEMOVE, WM_LBUTTONDOWN, WM_MOUSELEAVE = 0x0200, 0x0201, 0x02A3
TME_LEAVE = 2
WM_APP = 0x8000
PM_REMOVE = 1
QS_ALLINPUT, MWMO_INPUTAVAILABLE = 0x04FF, 0x0004
DPI_PER_MONITOR_V2 = -4
SESSION_DISPLAY = "2B84C20E-AD23-4DDF-93DB-05FFBD7EFCA5"  # GUID_SESSION_DISPLAY_STATUS
DEVICE_NOTIFY_CALLBACK = 2


class PowerSetting(C.Structure):
    """POWERBROADCAST_SETTING, with a number inside."""

    _fields_ = (("guid", C.c_byte * 16), ("length", W.DWORD), ("value", W.DWORD))


PowerProc = C.WINFUNCTYPE(W.ULONG, C.c_void_p, W.ULONG, C.POINTER(PowerSetting))


WinEventProc = C.WINFUNCTYPE(None, W.HANDLE, W.DWORD, HWND, W.LONG, W.LONG, W.DWORD, W.DWORD)
EVENT_SYSTEM_FOREGROUND = 0x0003


class PowerAsk(C.Structure):
    _fields_ = (("call", PowerProc), ("context", C.c_void_p))


class WindowClass(C.Structure):
    _fields_ = (
        ("style", W.UINT),
        ("proc", WindowProc),
        ("class_extra", C.c_int),
        ("window_extra", C.c_int),
        ("instance", W.HINSTANCE),
        ("icon", W.HICON),
        ("cursor", W.HANDLE),
        ("background", W.HBRUSH),
        ("menu", W.LPCWSTR),
        ("name", W.LPCWSTR),
    )


class PixelFormat(C.Structure):
    _fields_ = (
        ("size", W.WORD),
        ("version", W.WORD),
        ("flags", W.DWORD),
        ("type", W.BYTE),
        ("color_bits", W.BYTE),
        ("rest", W.BYTE * 30),
    )


class BitmapInfo(C.Structure):
    _fields_ = (
        ("size", W.DWORD),
        ("width", W.LONG),
        ("height", W.LONG),
        ("planes", W.WORD),
        ("bits", W.WORD),
        ("rest", W.DWORD * 6),
    )


class Blend(C.Structure):
    _fields_ = (
        ("operation", W.BYTE),
        ("flags", W.BYTE),
        ("alpha", W.BYTE),
        ("format", W.BYTE),
    )


class TrackMouse(C.Structure):
    _fields_ = (("size", W.DWORD), ("flags", W.DWORD), ("hwnd", HWND), ("hover", W.DWORD))


_INT = C.c_int
_PTR = C.c_void_p
_Table = dict[str, tuple[Any, tuple[Any, ...]]]
_USER32: _Table = {
    "CreateWindowExW": (
        HWND,
        (W.DWORD, W.LPCWSTR, W.LPCWSTR, W.DWORD, _INT, _INT, _INT, _INT, HWND, _PTR, _PTR, _PTR),
    ),
    "DefWindowProcW": (LONG_PTR, (HWND, W.UINT, W.WPARAM, W.LPARAM)),
    "DestroyWindow": (W.BOOL, (HWND,)),
    "DispatchMessageW": (LONG_PTR, (C.POINTER(W.MSG),)),
    "EnumWindows": (W.BOOL, (EnumProc, W.LPARAM)),
    "FindWindowExW": (HWND, (HWND, HWND, W.LPCWSTR, W.LPCWSTR)),
    "FindWindowW": (HWND, (W.LPCWSTR, W.LPCWSTR)),
    "GetAncestor": (HWND, (HWND, W.UINT)),
    "GetAsyncKeyState": (W.SHORT, (_INT,)),
    "GetClassNameW": (_INT, (HWND, W.LPWSTR, _INT)),
    "GetCursorPos": (W.BOOL, (C.POINTER(W.POINT),)),
    "GetDC": (W.HDC, (HWND,)),
    "GetForegroundWindow": (HWND, ()),
    "GetPropW": (W.HANDLE, (HWND, W.LPCWSTR)),
    "GetSystemMetrics": (_INT, (_INT,)),
    "GetWindowLongPtrW": (LONG_PTR, (HWND, _INT)),
    "GetWindowRect": (W.BOOL, (HWND, C.POINTER(W.RECT))),
    "IsIconic": (W.BOOL, (HWND,)),
    "IsWindow": (W.BOOL, (HWND,)),
    "IsWindowVisible": (W.BOOL, (HWND,)),
    "LoadCursorW": (W.HANDLE, (_PTR, _PTR)),
    "MsgWaitForMultipleObjectsEx": (W.DWORD, (W.DWORD, _PTR, W.DWORD, W.DWORD, W.DWORD)),
    "PeekMessageW": (W.BOOL, (C.POINTER(W.MSG), HWND, W.UINT, W.UINT, W.UINT)),
    "PostThreadMessageW": (W.BOOL, (W.DWORD, W.UINT, W.WPARAM, W.LPARAM)),
    "RegisterClassW": (W.ATOM, (C.POINTER(WindowClass),)),
    "ScreenToClient": (W.BOOL, (HWND, C.POINTER(W.POINT))),
    "SendMessageW": (LONG_PTR, (HWND, W.UINT, W.WPARAM, W.LPARAM)),
    "SendMessageTimeoutW": (
        LONG_PTR,
        (HWND, W.UINT, W.WPARAM, W.LPARAM, W.UINT, W.UINT, C.POINTER(C.c_size_t)),
    ),
    "SetLayeredWindowAttributes": (W.BOOL, (HWND, W.DWORD, W.BYTE, W.DWORD)),
    "SetParent": (HWND, (HWND, HWND)),
    "SetProcessDpiAwarenessContext": (W.BOOL, (_PTR,)),
    "SetPropW": (W.BOOL, (HWND, W.LPCWSTR, W.HANDLE)),
    "SetWindowDisplayAffinity": (W.BOOL, (HWND, W.DWORD)),
    "SetWindowLongPtrW": (LONG_PTR, (HWND, _INT, LONG_PTR)),
    "SetWindowPos": (W.BOOL, (HWND, HWND, _INT, _INT, _INT, _INT, W.UINT)),
    "SetWindowRgn": (_INT, (HWND, W.HRGN, W.BOOL)),
    "SetWinEventHook": (
        W.HANDLE,
        (W.DWORD, W.DWORD, W.HMODULE, WinEventProc, W.DWORD, W.DWORD, W.DWORD),
    ),
    "ShowWindow": (W.BOOL, (HWND, _INT)),
    "ShowWindowAsync": (W.BOOL, (HWND, _INT)),
    "SystemParametersInfoW": (W.BOOL, (W.UINT, W.UINT, _PTR, W.UINT)),
    "TrackMouseEvent": (W.BOOL, (C.POINTER(TrackMouse),)),
    "UpdateLayeredWindow": (
        W.BOOL,
        (
            HWND,
            W.HDC,
            _PTR,
            C.POINTER(W.SIZE),
            W.HDC,
            C.POINTER(W.POINT),
            W.DWORD,
            C.POINTER(Blend),
            W.DWORD,
        ),
    ),
    "WindowFromPoint": (HWND, (W.POINT,)),
}
_GDI32: _Table = {
    "ChoosePixelFormat": (_INT, (W.HDC, C.POINTER(PixelFormat))),
    "CreateCompatibleDC": (W.HDC, (W.HDC,)),
    "CreateDIBSection": (
        _PTR,
        (W.HDC, C.POINTER(BitmapInfo), W.UINT, C.POINTER(_PTR), W.HANDLE, W.DWORD),
    ),
    "CreateRoundRectRgn": (W.HRGN, (_INT, _INT, _INT, _INT, _INT, _INT)),
    "DeleteDC": (W.BOOL, (W.HDC,)),
    "DeleteObject": (W.BOOL, (_PTR,)),
    "DescribePixelFormat": (_INT, (W.HDC, _INT, W.UINT, C.POINTER(PixelFormat))),
    "SelectObject": (_PTR, (W.HDC, _PTR)),
    "SetPixelFormat": (W.BOOL, (W.HDC, _INT, C.POINTER(PixelFormat))),
}


def typed(name: str, table: _Table) -> C.WinDLL:
    dll = C.WinDLL(name, use_last_error=True)
    for function, (result, arguments) in table.items():
        found: Callable[..., Any] = getattr(dll, function)
        found.restype, found.argtypes = result, arguments  # type: ignore[attr-defined]
    return dll


user32 = typed("user32", _USER32)
gdi32 = typed("gdi32", _GDI32)
kernel32 = typed(
    "kernel32",
    {"GetCurrentThreadId": (W.DWORD, ()), "GetModuleHandleW": (W.HMODULE, (W.LPCWSTR,))},
)
dwmapi = typed("dwmapi", {"DwmGetWindowAttribute": (C.c_long, (HWND, W.DWORD, _PTR, W.DWORD))})
powrprof = typed(
    "powrprof",
    {"PowerSettingRegisterNotification": (W.DWORD, (_PTR, W.DWORD, _PTR, C.POINTER(W.HANDLE)))},
)

OnMessage = Callable[[int, int], None]  # message, lparam
_heard: list[Any] = []  # what Windows calls must live as long as the process


def watch_front(came: Callable[[int], None]) -> None:
    """Each window that comes in front, from now on. To be asked on a thread that reads Windows'
    messages: it is called there."""

    @WinEventProc
    def heard(_hook: int, _event: int, hwnd: int | None, *_more: int) -> None:
        came(hwnd or 0)

    _heard.append(heard)
    if not user32.SetWinEventHook(
        EVENT_SYSTEM_FOREGROUND, EVENT_SYSTEM_FOREGROUND, None, heard, 0, 0, 0
    ):
        raise C.WinError(C.get_last_error())
    came(user32.GetForegroundWindow() or 0)  # who is there already


def name_app(name: str) -> None:
    """Windows puts this process's windows under the taskbar button of that name."""
    C.windll.shell32.SetCurrentProcessExplicitAppUserModelID(C.c_wchar_p(name))


_listeners: dict[int, OnMessage] = {}


@WindowProc
def _window_proc(hwnd: int, message: int, wparam: int, lparam: int) -> int:
    if message == WM_MOUSEACTIVATE:  # a click never takes the keyboard away from the user
        return MA_NOACTIVATE
    if hwnd in _listeners:
        _listeners[hwnd](message, lparam)
    return int(user32.DefWindowProcW(hwnd, message, wparam, lparam))


@functools.cache
def _register_class() -> None:
    cursor = user32.LoadCursorW(None, IDC_ARROW)
    kind = WindowClass(proc=_window_proc, instance=_instance(), cursor=cursor, name=WINDOW_CLASS)
    if not user32.RegisterClassW(C.byref(kind)):
        raise C.WinError(C.get_last_error())


def _instance() -> int | None:
    return kernel32.GetModuleHandleW(None)


def create_window(extra: int, size: tuple[int, int], on_message: OnMessage | None = None) -> int:
    """A window without a frame, hidden and at 0,0, that never takes the focus."""
    _register_class()
    extra |= WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
    hwnd = user32.CreateWindowExW(
        extra, WINDOW_CLASS, "Claudio", WS_POPUP, 0, 0, *size, None, None, _instance(), None
    )
    if not hwnd:
        raise C.WinError(C.get_last_error())
    if on_message:
        _listeners[hwnd] = on_message
    return int(hwnd)


def destroy_window(hwnd: int) -> None:
    _listeners.pop(hwnd, None)
    user32.DestroyWindow(hwnd)


def watch_mouse_leave(hwnd: int) -> None:
    """Ask for one WM_MOUSELEAVE: Windows does not send it by itself."""
    ask = TrackMouse(size=C.sizeof(TrackMouse), flags=TME_LEAVE, hwnd=hwnd)
    user32.TrackMouseEvent(C.byref(ask))


def pump() -> None:
    """Hand Windows' messages to the windows: a program that does not is taken for frozen."""
    message = W.MSG()
    while user32.PeekMessageW(C.byref(message), None, 0, 0, PM_REMOVE):
        user32.DispatchMessageW(C.byref(message))


def idle(seconds: float) -> None:
    """Sleep until a message comes, from Windows or from `waker`."""
    user32.MsgWaitForMultipleObjectsEx(
        0, None, int(seconds * 1000), QS_ALLINPUT, MWMO_INPUTAVAILABLE
    )
    pump()


def waker() -> Callable[[], None]:
    """What another thread calls to end the `idle` of this one."""
    thread = kernel32.GetCurrentThreadId()
    return lambda: user32.PostThreadMessageW(thread, WM_APP, 0, 0) and None


class Screen:
    """Has Windows switched the screen off? One switched off by its own button may not be known."""

    def __init__(self, power: Any = powrprof) -> None:
        self._on = True
        # Windows calls it for as long as this process lives, at once the first time: kept here.
        self._ask = PowerAsk(call=PowerProc(self._changed))
        guid = (C.c_byte * 16).from_buffer_copy(uuid.UUID(SESSION_DISPLAY).bytes_le)
        error = power.PowerSettingRegisterNotification(
            C.byref(guid), DEVICE_NOTIFY_CALLBACK, C.byref(self._ask), C.byref(W.HANDLE())
        )
        if error:
            log.warning("Non saprò se lo schermo è spento (errore %d)", error)

    def _changed(self, _context: Any, _kind: int, setting: Any) -> int:
        self._on = setting.contents.value != 0  # 0 off, 1 on, 2 dimmed
        return 0

    def lit(self) -> bool:
        return self._on

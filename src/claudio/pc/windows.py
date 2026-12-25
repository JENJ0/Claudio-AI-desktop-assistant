"""The real `Desktop`: Windows APIs behind the PC tools. Runs only on Windows, on the tools'
single worker thread (COM is initialised there once, single-threaded apartment).

- windows: the Alt+Tab list (Win32 EnumWindows: fast), text read through UI Automation
  (pywinauto), walked breadth-first with a time and character budget (Chrome can hold
  thousands of elements);
- apps: the Start menu "All apps" folder (shell:AppsFolder), classic and Store apps alike;
- files: the Windows Search index (the same one as the Start menu search), via OLE DB;
- screen: a screenshot of a window or of the primary screen (Pillow), in physical pixels;
- commands: PowerShell without profile, never elevated (pc/terminal.py)."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import subprocess
import time
from collections import deque
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from claudio.pc import privacy, shell, terminal
from claudio.pc.files import INDEX_KINDS, SHORTCUTS, Found, index_path, shortcuts
from claudio.pc.privacy import Layer
from claudio.pc.terminal import CommandResult
from claudio.pc.tools import READ_CUT, App, Window
from claudio.presence import WINDOW_CLASS

log = logging.getLogger(__name__)

WM_CLOSE = 0x0010
GW_OWNER = 4
GWL_EXSTYLE = -20
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_TRANSPARENT = 0x00000020  # with WS_EX_LAYERED: clicks pass through to the window below
WS_EX_LAYERED = 0x00080000
INCOGNITO_YES_TTL_S = 10.0  # a "yes" is not read again for this long: a hung Chrome costs once
DWMWA_CLOAKED = 14
PASTE_SETTLE_S = 0.3
READ_MAX_NODES = 2000  # elements visited by read_window: next to the time cap, for a huge tree
CLIPBOARD_OPEN_TRIES = 10  # another app (or the Win+V history) may hold the clipboard a moment
CLIPBOARD_RETRY_S = 0.05
WDA_EXCLUDEFROMCAPTURE = 0x11
DWMWA_EXTENDED_FRAME_BOUNDS = 9  # the visible frame, without the invisible resize border
DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
UIA_VALUE_PROPERTY = 30045
TEXT_TYPES = frozenset({"Edit", "Document"})  # their value is the text, not their name


def _app_path(exe: str) -> Path | None:
    """Where `exe` (chrome.exe) is installed, from the "App Paths" registry keys that also
    let "Esegui" start it by name. None when it is not installed."""
    import winreg

    key = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe}"
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(hive, key) as k:
                value = str(winreg.QueryValue(k, None) or "").strip().strip('"')
        except OSError:
            continue
        if value and Path(value).is_file():
            return Path(value)
    return None


def _node_names(handle: int) -> Iterator[str]:
    """Names of a window's UI Automation nodes, breadth-first from the window itself. Lazy:
    the caller stops reading when it has seen enough."""
    from pywinauto.uia_element_info import UIAElementInfo

    queue: deque[Any] = deque([UIAElementInfo(handle_or_elem=handle)])
    while queue:
        info = queue.popleft()
        yield info.name or ""
        queue.extend(info.children())


def _hung(hwnd: int) -> bool:
    """True when Windows says the window's program has stopped answering. A failed call counts
    as not hung."""
    try:
        return bool(ctypes.windll.user32.IsHungAppWindow(hwnd))
    except Exception:
        return False


def _click_through(style: int) -> bool:
    """A transparent overlay: layered and transparent (the bit alone does not pass clicks)."""
    return bool(style & WS_EX_TRANSPARENT) and bool(style & WS_EX_LAYERED)


class WindowsDesktop:
    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        photo: Callable[[], contextlib.AbstractContextManager[None]] = contextlib.nullcontext,
    ) -> None:
        """`photo`: around every picture of the screen, it takes Claudio's own bar out."""
        self._clock, self._photo = clock, photo
        # (handle, process id) of windows found not incognito after a complete read: kept for
        # good. A "yes" can be a slow, failed or hung read: it is kept INCOGNITO_YES_TTL_S only,
        # as the time it was answered.
        # shortcut: a handle reused by the same Chrome process between two lists keeps the old
        # answer, upgrade if a live session shows it
        self._not_incognito: set[tuple[int, int]] = set()
        self._incognito_until: dict[tuple[int, int], float] = {}

    def thread_init(self) -> None:
        try:
            import pythoncom

            pythoncom.CoInitializeEx(pythoncom.COINIT_APARTMENTTHREADED)
        except Exception:
            log.exception("COM non inizializzato per le azioni sul PC")

    # --- apps ---------------------------------------------------------------------------

    def apps(self) -> list[App]:
        import win32com.client

        shell = win32com.client.Dispatch("Shell.Application")
        folder = shell.NameSpace("shell:AppsFolder")
        found = []
        for item in folder.Items():
            name, target = str(item.Name or ""), str(item.Path or "")
            if name and target and not name.lower().startswith(("uninstall", "disinstalla")):
                found.append(App(name, target))
        names = {app.name.casefold() for app in found}
        for name, path in _shortcut_files():
            if name.casefold() not in names:  # games: .url shortcuts the list leaves out
                names.add(name.casefold())
                found.append(App(name, str(path)))
        log.debug("App nel menu Start: %d", len(found))
        return found

    def launch(self, app: App) -> None:
        target = Path(app.target)
        if target.suffix.lower() in SHORTCUTS and target.is_file():
            os.startfile(str(target))  # a Steam/Epic game shortcut (steam://, epic...://)
            return
        # explorer resolves both Store apps (their AUMID) and classic shortcuts.
        subprocess.Popen(["explorer.exe", f"shell:AppsFolder\\{app.target}"])

    def open_path(self, path: Path) -> None:
        shell.open_item(path)

    def open_url(self, url: str, browser: str | None) -> bool:
        if not url.startswith("https://"):
            raise ValueError(f"not an https URL: {url!r}")
        exe = _app_path(browser) if browser else None
        if exe is not None:
            subprocess.Popen([str(exe), url])  # no shell: the URL is one argument
            return True
        os.startfile(url)  # the default browser
        return browser is None

    # --- files --------------------------------------------------------------------------

    def search_index(
        self, terms: list[str], kind: str | None, roots: list[Path], limit: int
    ) -> list[Found] | None:
        try:
            return self._query_index(terms, kind, roots, limit)
        except Exception as exc:  # index off or service stopped: walk the folders instead
            log.warning("Indice di Windows non disponibile (%s): cerco nelle cartelle", exc)
            return None

    def _query_index(
        self, terms: list[str], kind: str | None, roots: list[Path], limit: int
    ) -> list[Found]:
        import win32com.client

        where = [f"System.FileName LIKE '%{t}%'" for t in terms]  # terms: letters/digits only
        if roots and not any(r.anchor == str(r) for r in roots):
            scopes = " OR ".join(
                "SCOPE='file:" + str(r).replace("\\", "/").replace("'", "''") + "'" for r in roots
            )
            where.append(f"({scopes})")
        if kind == "folder":
            where.append("System.Kind = 'folder'")
        elif kind in INDEX_KINDS:
            where.append(f"System.Kind = '{INDEX_KINDS[kind]}'")
        sql = (
            f"SELECT TOP {int(limit)} System.ItemUrl, System.DateModified "
            f"FROM SystemIndex WHERE {' AND '.join(where)} ORDER BY System.DateModified DESC"
        )
        conn = win32com.client.Dispatch("ADODB.Connection")
        conn.Open("Provider=Search.CollatorDSO;Extended Properties='Application=Windows';")
        try:
            rs = win32com.client.Dispatch("ADODB.Recordset")
            rs.Open(sql, conn)
            found = []
            while not rs.EOF:
                path = index_path(str(rs.Fields.Item("System.ItemUrl").Value))
                modified = rs.Fields.Item("System.DateModified").Value
                stamp = modified.timestamp() if isinstance(modified, datetime) else 0.0
                if path is not None:
                    found.append(Found(path, stamp))
                rs.MoveNext()
            rs.Close()
            return found
        finally:
            conn.Close()

    # --- windows ------------------------------------------------------------------------

    def windows(self) -> list[Window]:
        import win32gui

        active = _foreground()
        found: list[Window] = []

        def visit(hwnd: int, _: Any) -> bool:
            if not _alt_tab_window(hwnd):
                return True
            title = win32gui.GetWindowText(hwnd)
            if title:
                found.append(self._window_of(hwnd, title, active))
            return True

        win32gui.EnumWindows(visit, None)
        self._forget_gone()
        return found  # front to back (Z order)

    def layers(self) -> list[Layer]:
        """Every visible top-level window with a rectangle on screen, front to back: owned
        windows, tool windows and overlays too, since all of them can cover or hold a secret."""
        import win32gui

        active = _foreground()
        found: list[Layer] = []

        def visit(hwnd: int, _: Any) -> bool:
            if not win32gui.IsWindowVisible(hwnd) or _cloaked(hwnd):
                return True
            if _ours(hwnd):
                return True  # not in the pictures, or painted black by `screenshot`
            box = _window_box(hwnd)
            if box is None:
                return True
            window = self._window_of(hwnd, win32gui.GetWindowText(hwnd), active)
            see_through = _click_through(win32gui.GetWindowLong(hwnd, GWL_EXSTYLE))
            found.append(Layer(window, box, see_through))
            return True

        win32gui.EnumWindows(visit, None)
        self._forget_gone()
        return found

    def _window_of(self, hwnd: int, title: str, active: int) -> Window:
        import psutil
        import win32process

        pid = 0
        try:
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            name = psutil.Process(pid).name()
        except Exception:
            name = "?"
        incognito = self._is_incognito(hwnd, pid, name)
        return Window(hwnd, title, name, hwnd == active, incognito)

    def _is_incognito(self, hwnd: int, pid: int, process: str) -> bool:
        if process.casefold() not in privacy.INCOGNITO_PROCESSES:
            return False
        key = (hwnd, pid)
        if key in self._not_incognito:
            return False
        if self._incognito_until.get(key, -float("inf")) > self._clock():
            return True
        incognito = self._read_incognito(hwnd, key)
        if incognito:
            self._incognito_until[key] = self._clock() + INCOGNITO_YES_TTL_S
        return incognito

    def _read_incognito(self, hwnd: int, key: tuple[int, int]) -> bool:
        """A hung window is private without a read (it would block the walk). A "no" is kept
        only when all the nodes were read: a window just created may not have its mark yet."""
        if _hung(hwnd):
            return True
        read = 0

        def counted() -> Iterator[str]:
            nonlocal read
            for name in _node_names(hwnd):
                read += 1
                yield name

        incognito = privacy.incognito_in(counted())
        if not incognito and read >= privacy.INCOGNITO_NODES:
            self._not_incognito.add(key)
        return incognito

    def _forget_gone(self) -> None:
        """Only the closed ones: `windows` and `layers` do not list the same windows, and each
        would throw away what the other has read."""
        import win32gui

        self._not_incognito = {k for k in self._not_incognito if win32gui.IsWindow(k[0])}
        self._incognito_until = {
            k: t for k, t in self._incognito_until.items() if win32gui.IsWindow(k[0])
        }

    def read_window(self, window: Window, max_chars: int, timeout_s: float) -> str:
        from pywinauto.uia_element_info import UIAElementInfo

        deadline = time.monotonic() + timeout_s
        root = UIAElementInfo(handle_or_elem=window.handle)
        lines: list[str] = []
        total = 0
        queue: deque[Any] = deque([root])
        visited = 0
        cut = False  # a branch failed or a field gave nothing: the text is not whole
        while queue and total < max_chars and visited < READ_MAX_NODES:
            if time.monotonic() >= deadline:
                log.info("Lettura di %r interrotta dopo %.1f s", window.title, timeout_s)
                break
            info = queue.popleft()
            visited += 1
            text, known = _element_text(info)
            cut = cut or not known
            if text and (not lines or lines[-1] != text) and text != window.title:
                lines.append(text)
                total += len(text) + 1
            try:
                queue.extend(info.children())
            except Exception:
                cut = True
        if queue or cut:  # time, characters, nodes or a failed branch: say so on the last line
            lines.append(READ_CUT)
        return "\n".join(lines)

    def focus(self, window: Window) -> None:
        import win32api
        from pywinauto.controls.hwndwrapper import HwndWrapper

        if _hung(window.handle):  # ShowWindow would wait for it, and with it every other tool
            raise OSError("the window is not responding")
        mouse = win32api.GetCursorPos()
        try:
            HwndWrapper(window.handle).set_focus()  # also restores a minimised window
        finally:  # pywinauto leaves the pointer at the left edge of the screen
            win32api.SetCursorPos(mouse)

    def close(self, window: Window) -> None:
        import win32gui

        win32gui.PostMessage(window.handle, WM_CLOSE, 0, 0)  # as the X button: may ask to save

    def send_keys(self, sequence: str) -> None:
        from pywinauto.keyboard import send_keys

        send_keys(sequence, pause=0.02, with_spaces=True, with_tabs=True, with_newlines=True)

    def paste(self, text: str) -> None:
        """Ctrl+V of `text`; the user's clipboard is put back afterwards, error or not."""
        from pywinauto.keyboard import send_keys

        saved = _save_clipboard()
        try:
            _set_clipboard(text.replace("\r\n", "\n").replace("\n", "\r\n"))
            send_keys("^v", pause=0.02)
            time.sleep(PASTE_SETTLE_S)  # the app reads the clipboard after the key press
        finally:
            _restore_clipboard(saved)

    # --- screen and commands (v0.3.2) -----------------------------------------------------

    def screenshot(self, window: Window | None) -> Any | None:
        from PIL import ImageGrab

        with self._photo():
            ours = _ours_in_sight()
            if window is None:
                image, corner = ImageGrab.grab(), (0, 0)  # the primary screen
            else:
                box = _window_box(window.handle)
                if box is None:  # minimised or off screen: never the whole screen in its place
                    return None
                image, corner = ImageGrab.grab(bbox=box, all_screens=True), box[:2]
        return privacy.black_out(image, ours, corner) if ours else image

    def idle_s(self) -> float:
        import win32api

        # Both are 32-bit counters of milliseconds, which start again every 49 days.
        return ((win32api.GetTickCount() - win32api.GetLastInputInfo()) & 0xFFFFFFFF) / 1000

    def is_admin(self) -> bool:
        try:
            return bool(ctypes.windll.shell32.IsUserAnAdmin())
        except Exception:
            return True  # unknown: treated as elevated, so commands stay off

    def run_command(self, command: str, timeout_s: float, cwd: Path) -> CommandResult:
        return terminal.run_process(terminal.powershell_argv(command), timeout_s, cwd)


def _shortcut_files() -> list[tuple[str, Path]]:
    """Shortcuts in both Start menus (all levels) and on the desktops (top level only)."""
    env = os.environ
    menus = [
        Path(env.get(var, "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
        for var in ("APPDATA", "ProgramData")
        if env.get(var)
    ]
    home = Path.home()
    desks = [home / "Desktop", home / "OneDrive" / "Desktop"]
    if env.get("PUBLIC"):
        desks.append(Path(env["PUBLIC"]) / "Desktop")
    return shortcuts(menus, deep=True) + shortcuts(desks, deep=False)


def window_titles() -> list[str]:
    """The titles of the Alt+Tab list, front to back. No COM: any thread can call it (the
    names of the open windows go into Whisper's prompt)."""
    import win32gui

    titles: list[str] = []

    def visit(hwnd: int, _: Any) -> bool:
        if _alt_tab_window(hwnd):
            title = win32gui.GetWindowText(hwnd)
            if title:
                titles.append(title)
        return True

    win32gui.EnumWindows(visit, None)
    return titles


def _ours(hwnd: int) -> bool:
    """The bar or the panel under it (the brain lives inside the desktop: never listed)."""
    import win32gui

    return win32gui.GetClassName(hwnd) == WINDOW_CLASS or bool(_mark(hwnd))


def _in_pictures(hwnd: int) -> bool:
    """Windows would copy it into a picture of the screen; also when it does not say."""
    how = ctypes.c_ulong()
    told = ctypes.windll.user32.GetWindowDisplayAffinity(ctypes.c_void_p(hwnd), ctypes.byref(how))
    return not told or how.value != WDA_EXCLUDEFROMCAPTURE


def _ours_in_sight() -> list[privacy.Box]:
    """Where our own windows would still be in the picture: one that did not answer in time,
    was just being born, or that Windows refused to leave out."""
    import win32gui

    found: list[privacy.Box] = []

    def visit(hwnd: int, _: Any) -> bool:
        seen = win32gui.IsWindowVisible(hwnd) and _ours(hwnd) and _in_pictures(hwnd)
        if seen and (box := _window_box(hwnd)):
            found.append(box)
        return True

    win32gui.EnumWindows(visit, None)
    if found:
        log.warning("Finestre di Claudio ancora in vista: coperte di nero nella foto")
    return found


def _mark(hwnd: int) -> int:
    """Not 0 on the panel under the wide bar (chat/panel.py), whose class is not ours."""
    return int(ctypes.windll.user32.GetPropW(ctypes.c_void_p(hwnd), WINDOW_CLASS))


def _alt_tab_window(hwnd: int) -> bool:
    """Visible, not owned, not a tool window, not cloaked (hidden Store apps) and not Claudio's
    own: nothing is typed in his chat, and nobody closes it by name."""
    import win32gui

    if not win32gui.IsWindowVisible(hwnd) or win32gui.GetWindow(hwnd, GW_OWNER):
        return False
    if win32gui.GetWindowLong(hwnd, GWL_EXSTYLE) & WS_EX_TOOLWINDOW:
        return False
    return not _ours(hwnd) and not _cloaked(hwnd)


def _cloaked(hwnd: int) -> bool:
    """Hidden by DWM (a Store app in the background, a window on another virtual desktop)."""
    cloaked = ctypes.c_int(0)
    try:
        ctypes.windll.dwmapi.DwmGetWindowAttribute(
            hwnd, DWMWA_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked)
        )
    except Exception:
        return False
    return cloaked.value != 0


def _foreground() -> int:
    import win32gui

    return int(win32gui.GetForegroundWindow())


def _kept_formats() -> list[int]:
    """The clipboard formats paste keeps. shortcut: other clipboard formats are lost, widen the
    list if the user misses one."""
    import win32clipboard

    return [
        win32clipboard.CF_UNICODETEXT,
        win32clipboard.CF_DIB,  # an image (a CF_BITMAP-only one is converted to it by Windows)
        win32clipboard.CF_HDROP,  # copied files
        win32clipboard.RegisterClipboardFormat("HTML Format"),
        win32clipboard.RegisterClipboardFormat("Rich Text Format"),
    ]


def _save_clipboard() -> dict[int, bytes]:
    """The raw bytes of every kept format the clipboard holds now."""
    import win32clipboard

    saved: dict[int, bytes] = {}
    _open_clipboard()
    try:
        for fmt in _kept_formats():
            if win32clipboard.IsClipboardFormatAvailable(fmt):
                handle = win32clipboard.GetClipboardDataHandle(fmt)
                saved[fmt] = bytes(cast(bytes, win32clipboard.GetGlobalMemory(handle)))
    finally:
        win32clipboard.CloseClipboard()
    return saved


def _restore_clipboard(saved: dict[int, bytes]) -> None:
    """Put `saved` back. Never raises: a failed restore is logged and the error that made the
    paste fail (if any) stays the one the caller sees."""
    import win32clipboard

    try:
        _open_clipboard()
        try:
            win32clipboard.EmptyClipboard()
            for fmt, data in saved.items():
                try:
                    win32clipboard.SetClipboardData(fmt, data)  # raw bytes, whatever they hold
                except Exception:
                    log.exception("Appunti: formato %s non ripristinato", fmt)
        finally:
            win32clipboard.CloseClipboard()
    except Exception:
        log.exception("Appunti non ripristinati")


def _open_clipboard() -> None:
    """OpenClipboard, tried CLIPBOARD_OPEN_TRIES times: it fails at once while another app (or
    the Win+V history reacting to our own change) holds it. The last error is raised."""
    import win32clipboard

    for attempt in range(CLIPBOARD_OPEN_TRIES):
        try:
            win32clipboard.OpenClipboard()
            return
        except Exception:
            if attempt == CLIPBOARD_OPEN_TRIES - 1:
                raise
            time.sleep(CLIPBOARD_RETRY_S)


def _set_clipboard(text: str) -> None:
    import win32clipboard

    _open_clipboard()
    try:
        win32clipboard.EmptyClipboard()
        win32clipboard.SetClipboardData(win32clipboard.CF_UNICODETEXT, text)
    finally:
        win32clipboard.CloseClipboard()


def _window_box(hwnd: int) -> tuple[int, int, int, int] | None:
    """The window's visible frame in physical pixels (Pillow grabs per-monitor DPI aware, so
    the rectangle must be read the same way), or None when minimised or empty."""
    import ctypes.wintypes

    import win32gui

    if win32gui.IsIconic(hwnd):
        return None
    user32 = ctypes.windll.user32
    previous = None
    try:
        user32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p  # a handle, not an int
        previous = user32.SetThreadDpiAwarenessContext(
            ctypes.c_void_p(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
        )
    except Exception:
        pass  # older Windows: coordinates may be scaled, the crop is then approximate
    try:
        rect = ctypes.wintypes.RECT()
        ok = ctypes.windll.dwmapi.DwmGetWindowAttribute(
            hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(rect), ctypes.sizeof(rect)
        )
        if ok != 0:
            left, top, right, bottom = win32gui.GetWindowRect(hwnd)
        else:
            left, top, right, bottom = rect.left, rect.top, rect.right, rect.bottom
    finally:
        if previous:
            user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(previous))
    if right - left < 10 or bottom - top < 10:
        return None
    return left, top, right, bottom


def _element_text(info: Any) -> tuple[str, bool]:
    """The element's text, and False when what it holds stays unknown (a text field that gives
    nothing, or a failure): such a read can never say that a text is not in the window."""
    try:
        name = str(info.name or "").strip()
        if info.control_type not in TEXT_TYPES:
            return name, True
        value = info.element.GetCurrentPropertyValue(UIA_VALUE_PROPERTY)
        if value:
            return str(value).strip(), True
        # The TextPattern, where Notepad on Windows 11 may keep its text. Without that pattern
        # rich_text gives the name back, which says nothing about the content.
        # shortcut: GetText(-1) has no cap, so a huge document overruns the read's time limit;
        # upgrade to DocumentRange.GetText(max_chars) when a live session shows it.
        rich = str(info.rich_text or "").strip()
        return rich or name, bool(rich) and rich != name
    except Exception:
        return "", False

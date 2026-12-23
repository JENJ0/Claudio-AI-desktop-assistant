"""Opening a file or a folder through the Windows shell, for Claude's tools and the router alike."""

from __future__ import annotations

from pathlib import Path

SW_SHOWNORMAL = 1
# What ShellExecute sets by itself and ShellExecuteEx does not. Without the first a failure opens
# a window that stops the caller until a click; the second is for threads with no message loop.
SEE_MASK_FLAG_NO_UI = 0x400
SEE_MASK_NOASYNC = 0x100


def open_item(path: Path | str) -> None:
    """Open a folder in Explorer, or a file with its program. Windows gets the item itself, not
    its name: asked by name for the folder `fattura`, ShellExecute may start `fattura.exe` beside
    it (bugzilla.mozilla.org/show_bug.cgi?id=211894). Raises OSError when nothing can be opened."""
    import pythoncom
    import pywintypes
    from win32com.shell import shell, shellcon  # pyright: ignore[reportMissingModuleSource]

    pythoncom.CoInitialize()  # the shell needs COM on this thread; again is harmless
    try:
        item, _ = shell.SHParseDisplayName(str(path), 0)
        shell.ShellExecuteEx(
            fMask=shellcon.SEE_MASK_INVOKEIDLIST | SEE_MASK_FLAG_NO_UI | SEE_MASK_NOASYNC,
            lpIDList=item,  # pyright: ignore[reportCallIssue]  its stubs name it another way
            nShow=SW_SHOWNORMAL,
        )
    except (pywintypes.error, pywintypes.com_error) as exc:
        raise OSError(f"Windows did not open {path}: {exc}") from exc

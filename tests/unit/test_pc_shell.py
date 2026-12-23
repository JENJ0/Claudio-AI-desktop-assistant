"""Opening a file or a folder hands Windows the item itself, never a name it may complete."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from claudio.pc import shell as pc_shell

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="the Windows shell")


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """What would be opened: the last step alone is replaced, nothing opens."""
    from win32com.shell import shell

    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(shell, "ShellExecuteEx", lambda **kw: calls.append(kw))
    return calls


@pytest.mark.parametrize("twin", [".exe", ".com", ".bat", ".cmd", ".pif", ".lnk"])
@pytest.mark.parametrize("name", ["fattura", "Progetto v1.2 finale"])
def test_a_folder_opens_even_with_a_program_of_its_name_beside_it(
    tmp_path: Path, started: list[dict[str, Any]], name: str, twin: str
) -> None:
    """Asked by name for `fattura`, Windows may start `fattura.exe` next to it."""
    from win32com.shell import shell, shellcon

    (tmp_path / name).mkdir()
    (tmp_path / (name + twin)).write_text("x")
    pc_shell.open_item(tmp_path / name)
    (call,) = started
    assert Path(shell.SHGetPathFromIDListW(call["lpIDList"])) == tmp_path / name
    assert call["fMask"] & shellcon.SEE_MASK_INVOKEIDLIST == shellcon.SEE_MASK_INVOKEIDLIST
    # as os.startfile did: no error window that would stop Claudio, no return before it is done
    assert call["fMask"] & 0x400 and call["fMask"] & 0x100
    assert "lpFile" not in call and call["nShow"] == 1  # 0, the default, is a hidden window


def test_a_path_that_is_gone_opens_nothing(tmp_path: Path, started: list[dict[str, Any]]) -> None:
    with pytest.raises(OSError):
        pc_shell.open_item(tmp_path / "gone")
    assert started == []


def test_an_item_windows_cannot_open_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pywintypes
    from win32com.shell import shell

    def refused(**_: Any) -> None:
        raise pywintypes.error(5, "ShellExecuteEx", "Accesso negato.")

    monkeypatch.setattr(shell, "ShellExecuteEx", refused)
    with pytest.raises(OSError, match="Accesso negato"):
        pc_shell.open_item(tmp_path)


def test_the_tools_and_the_router_open_the_same_way(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from claudio.pc.windows import WindowsDesktop
    from claudio.router.actions import ActionContext

    opened: list[str] = []
    monkeypatch.setattr(pc_shell, "open_item", lambda path: opened.append(str(path)))
    WindowsDesktop().open_path(tmp_path)
    ActionContext.real().open_path(str(tmp_path))
    assert opened == [str(tmp_path)] * 2

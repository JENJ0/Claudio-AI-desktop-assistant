"""The icons on the desktop and in the Start menu, made in a folder of the test."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PIL import Image

from claudio import shortcuts
from claudio.autostart import TaskSpec
from claudio.presence import APP_ID
from claudio.shortcuts import ICON_SIZES, app_icon, main, read_shortcut

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows shortcuts")


@pytest.fixture
def places(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Desktop and Start menu of the test: the real ones are never touched."""
    project = tmp_path / "progetto è qui"  # accents and spaces, like in a user's name
    python = project / ".venv" / "Scripts" / "pythonw.exe"
    python.parent.mkdir(parents=True)
    python.write_bytes(b"")
    (project / "src" / "claudio").mkdir(parents=True)
    folders = [tmp_path / "Desktop", tmp_path / "Programs"]
    for folder in folders:
        folder.mkdir()
    monkeypatch.setattr(shortcuts, "places", lambda: folders)
    monkeypatch.setattr(shortcuts, "default_spec", lambda: TaskSpec("PC\\Io", python, project))
    return folders


@windows_only
def test_installed_twice_and_removed_twice(places: list[Path], tmp_path: Path) -> None:
    links = [folder / "Claudio.lnk" for folder in places]
    project = tmp_path / "progetto è qui"
    for _ in range(2):
        assert main(["install"]) == 0
        for link in links:
            found = read_shortcut(link)
            assert found.target == project / ".venv" / "Scripts" / "pythonw.exe"
            assert found.arguments == "-m claudio.supervisor"  # started again after a crash
            assert found.folder == project
            assert found.icon == project / "data" / "claudio.ico" and found.icon.is_file()
    for _ in range(2):
        assert main(["uninstall"]) == 0
        assert not any(link.exists() for link in links)
    assert not (project / "data" / "claudio.ico").exists()


@windows_only
def test_the_button_on_the_taskbar_is_the_same_as_the_chat(places: list[Path]) -> None:
    """Without the name, the open chat would have a button of its own next to his."""
    from win32com.propsys import propsys, pscon

    assert main(["install"]) == 0
    store = propsys.SHGetPropertyStoreFromParsingName(str(places[0] / "Claudio.lnk"))
    assert store.GetValue(pscon.PKEY_AppUserModel_ID).GetValue() == APP_ID


@windows_only
def test_status_and_dry_run_change_nothing(
    places: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    for arguments in (["status"], ["install", "--dry-run"], ["uninstall", "--dry-run"]):
        assert main(arguments) == 0
        assert str(places[0] / "Claudio.lnk") in capsys.readouterr().out
    assert not any(any(folder.iterdir()) for folder in places)


@windows_only
def test_only_what_he_made_is_removed(places: list[Path]) -> None:
    """A shortcut of the same name that starts something else is not ours."""
    other = places[0] / "Claudio.lnk"
    shortcuts.write_shortcut(
        other, shortcuts.Shortcut(Path("C:/Windows/notepad.exe"), "", places[0], Path())
    )
    assert main(["install"]) == 1
    assert main(["uninstall"]) == 0
    assert read_shortcut(other).target == Path("C:/Windows/notepad.exe")


@windows_only
def test_without_the_environment_nothing_is_made(
    places: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    shortcuts.default_spec().python.unlink()
    assert main(["install"]) == 1
    assert "uv sync" in capsys.readouterr().err
    assert not any(any(folder.iterdir()) for folder in places)


def test_the_icon_is_drawn_at_every_size(tmp_path: Path) -> None:
    file = tmp_path / "claudio.ico"
    shortcuts.write_icon(file)
    with Image.open(file) as icon:
        assert icon.info["sizes"] == {(size, size) for size in ICON_SIZES}
    assert b"PNG" not in file.read_bytes()  # .NET draws those as noise, in Alt+Tab (seen 23/12)
    for size in ICON_SIZES:
        picture = app_icon(size)
        assert picture.size == (size, size)
        assert picture.getpixel((0, 0))[3] < 10  # round corners
        red, _, blue, alpha = picture.getpixel((size // 2, size // 2))
        assert alpha == 255 and blue > 200 and blue > red  # the core, in «Ghiaccio»


@windows_only
def test_what_windows_refuses_is_said_in_a_line(
    places: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    places[1].rmdir()
    assert main(["install"]) == 1  # the error of Windows is not an OSError
    assert capsys.readouterr().err.startswith("Error: ")


@windows_only
def test_a_dry_run_says_what_would_change(
    places: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["install", "--dry-run"]) == 0
    assert "would write" in capsys.readouterr().out
    assert main(["install"]) == 0
    capsys.readouterr()
    assert main(["uninstall", "--dry-run"]) == 0
    assert "would remove" in capsys.readouterr().out
    assert (places[0] / "Claudio.lnk").exists()

"""Claude's library in one file: here a small one, with what the real one has. No network."""

from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest

from claudio import bundle

LIBRARY = "tinylib"


@pytest.fixture
def library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A package with a folder without `__init__.py`, like `anthropic/_decoders`."""
    root = tmp_path / "site" / LIBRARY
    (root / "decoders").mkdir(parents=True)
    (root / "__init__.py").write_text(
        "from tinylib.decoders.lines import SPLIT\nNAME = 'è'\n", "utf-8"
    )
    (root / "decoders" / "lines.py").write_text(
        "SPLIT = 3\ndef fail(): raise ValueError\n", "utf-8"
    )
    monkeypatch.setattr(bundle, "LIBRARY", LIBRARY)
    monkeypatch.setattr(bundle, "version", lambda _name: "1.2.3")
    monkeypatch.syspath_prepend(str(root.parent))
    monkeypatch.setenv("PYTHONPATH", str(root.parent))  # for the process that tries the archive
    return root


def in_a_new_process(archive: Path, code: str) -> str:
    start = f"import sys; sys.path.insert(0, {str(archive)!r}); import tinylib; "
    done = subprocess.run([sys.executable, "-c", start + code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_the_library_is_imported_from_one_file(library: Path, tmp_path: Path) -> None:
    folder = tmp_path / "data" / "bundle"
    assert bundle.build(folder)
    file = bundle.archive(folder)
    assert [f.name for f in folder.iterdir()] == [file.name]
    assert "1.2.3" in file.name
    said = in_a_new_process(file, "print(tinylib.__file__, tinylib.SPLIT, ascii(tinylib.NAME))")
    assert said == f"{file / LIBRARY / '__init__.pyc'} 3 '\\xe8'"
    where = in_a_new_process(
        file,
        "import traceback, tinylib.decoders.lines as l\n"
        "try: l.fail()\nexcept ValueError: print(traceback.format_exc())",
    )
    assert str(library / "decoders" / "lines.py") in where  # an error still says the real file


def test_an_archive_that_does_not_import_is_never_used(library: Path, tmp_path: Path) -> None:
    (library / "__init__.py").write_text("open(__file__)\n", "utf-8")  # there is no such file
    assert not bundle.build(tmp_path)
    assert not list(tmp_path.glob(f"{LIBRARY}*"))


def test_a_new_version_takes_the_place_of_the_old_one(library: Path, tmp_path: Path) -> None:
    folder = tmp_path / "bundle"
    folder.mkdir()
    (folder / f"{LIBRARY}-1.0.0-cpython-312.zip").write_bytes(b"old")
    (folder / "notes.txt").write_text("not ours")
    assert bundle.build(folder)
    assert sorted(f.name for f in folder.iterdir()) == ["notes.txt", bundle.archive(folder).name]


def test_it_goes_first_among_the_places_of_the_imports(library: Path, tmp_path: Path) -> None:
    before = list(sys.path)
    assert not bundle.use(tmp_path)  # not made yet: as always
    assert sys.path == before
    bundle.build(tmp_path)
    assert bundle.use(tmp_path)
    assert sys.path == [str(bundle.archive(tmp_path)), *before]


def test_too_late_it_changes_nothing(
    library: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Half from the folder and half from the archive, a library is two."""
    bundle.build(tmp_path)
    monkeypatch.setitem(sys.modules, LIBRARY, object())
    before = list(sys.path)
    assert not bundle.use(tmp_path)
    assert sys.path == before


def test_a_ruined_archive_goes_away(
    library: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    bundle.archive(tmp_path).write_bytes(b"PK half of it")
    before = list(sys.path)
    assert not bundle.use(tmp_path)
    assert sys.path == before
    assert not bundle.archive(tmp_path).exists()  # so that it is made again
    assert len(caplog.records) == 1


@pytest.mark.parametrize("where", ["header", "code"])
def test_an_archive_ruined_inside_goes_away(library: Path, tmp_path: Path, where: str) -> None:
    """A bad sector, or the current gone while it was written: the list of the files is whole, the
    import would fail at every start, and Claudio would never come up again."""
    assert bundle.build(tmp_path)
    file = bundle.archive(tmp_path)
    with zipfile.ZipFile(file) as made:
        entry = made.getinfo(f"{LIBRARY}/__init__.pyc")
    content = bytearray(file.read_bytes())
    start = entry.header_offset + (0 if where == "header" else 30 + len(entry.filename) + 16)
    content[start : start + 40] = bytes(40)
    file.write_bytes(content)
    before = list(sys.path)
    assert not bundle.use(tmp_path)
    assert sys.path == before and not file.exists()


def test_it_is_made_only_when_it_is_not_there(
    library: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[Any] = []
    monkeypatch.setattr(bundle.subprocess, "Popen", lambda command, **how: started.append(command))
    bundle.make_later(tmp_path)
    assert started == [[sys.executable, "-m", "claudio.bundle", str(tmp_path)]]
    bundle.archive(tmp_path).write_bytes(b"there")
    bundle.make_later(tmp_path)
    assert len(started) == 1


def test_a_process_that_does_not_start_is_only_a_warning(
    library: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def refused(*_: Any, **__: Any) -> None:
        raise OSError("no")

    monkeypatch.setattr(bundle.subprocess, "Popen", refused)
    bundle.make_later(tmp_path)
    assert len(caplog.records) == 1

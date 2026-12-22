"""Claude's library in one file, for the first start after the PC is switched on.

Windows Defender looks at every file the first time it is opened, 3.6 ms each, and `anthropic`
opens 3,650 of them when it is imported (measured 22/12/2026). Python can import from a zip: one
file, 5-20 ms. `use` puts the archive first among the places where imports are looked for;
without one everything goes as always.

`python -m claudio.bundle <folder>` makes it. CLAUDIO starts that when he is ready, if the archive
for this version of the library is not there."""

from __future__ import annotations

import contextlib
import logging
import marshal
import os
import subprocess
import sys
import zipfile
from importlib.metadata import version
from importlib.util import MAGIC_NUMBER, find_spec
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

LIBRARY = "anthropic"
TRY_S = 120.0  # an import takes 1-2 s, much more on a busy PC


def archive(folder: Path) -> Path:
    """Its name says the version of the library and of Python: with others, it is another one."""
    return folder / f"{LIBRARY}-{version(LIBRARY)}-{sys.implementation.cache_tag}.zip"


def use(folder: Path) -> bool:
    """Import the library from its archive, from now on; False when it cannot be."""
    file = archive(folder)
    if LIBRARY in sys.modules or not file.is_file():
        return False
    try:
        with zipfile.ZipFile(file) as made:
            ruined: Any = made.testzip()  # all of it, 33 ms: the import would fail at every start
    except Exception as exc:  # what a ruined file raises depends on where it is
        ruined = exc
    if ruined:
        log.warning("Archivio della libreria di Claude rovinato (%s): lo rifaccio", ruined)
        with contextlib.suppress(OSError):
            file.unlink()
        return False
    sys.path.insert(0, str(file))
    return True


def make_later(folder: Path) -> None:
    """Make it for the next start, in a process that gives way to everything else."""
    if archive(folder).is_file():
        return
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.IDLE_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW
    try:
        subprocess.Popen(
            [sys.executable, "-m", "claudio.bundle", str(folder)],
            creationflags=flags,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError as exc:
        log.warning("Archivio della libreria di Claude non creato (%s)", exc)


def build(folder: Path) -> bool:
    """It gets its name only once the library has been imported from it."""
    file, root = archive(folder), Path(str(find_spec(LIBRARY).origin)).parent  # type: ignore[union-attr]
    folder.mkdir(parents=True, exist_ok=True)
    draft = file.with_suffix(".tmp")
    with zipfile.ZipFile(draft, "w") as out:
        for source in sorted(root.rglob("*.py")):
            name = source.relative_to(root.parent)
            if name.parent.as_posix() + "/" not in out.NameToInfo:  # not all have __init__.py
                out.mkdir(name.parent.as_posix())
            code = compile(source.read_bytes(), str(source), "exec", dont_inherit=True)
            # As in __pycache__; date and size of the source are zero: there is none to compare.
            out.writestr(f"{name.as_posix()}c", MAGIC_NUMBER + bytes(12) + marshal.dumps(code))
    trial = f"import sys; sys.path.insert(0, sys.argv[1]); import {LIBRARY} as it; "
    trial += "sys.exit(not it.__file__.startswith(sys.argv[1]))"
    done = subprocess.run(
        [sys.executable, "-c", trial, str(draft)], capture_output=True, timeout=TRY_S, check=False
    )
    if done.returncode:
        draft.unlink()
        return False
    os.replace(draft, file)
    for old in folder.glob(f"{LIBRARY}-*.zip"):
        if old != file:
            with contextlib.suppress(OSError):
                old.unlink()
    return True


if __name__ == "__main__":
    sys.exit(not build(Path(sys.argv[1])))

"""CLAUDIO's icon on the desktop and in the Start menu, installed and removed on request:
`python -m claudio.shortcuts install`. It starts what the login task starts (autostart.py): the
supervisor, without a console window. Clicked while CLAUDIO runs, it opens the conversation
(single_instance.py). Windows lets nobody pin himself to the taskbar unseen: from the Start
menu it is a right click."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from claudio.autostart import ARGUMENTS, TaskSpec, default_spec
from claudio.presence import APP_ID
from claudio.presence.palette import PALETTES

LINK, ICON = "Claudio.lnk", Path("data") / "claudio.ico"
ICON_SIZES = (16, 20, 24, 32, 48, 64, 128, 256)
SMALL = 24  # up to here the ring is thicker, or it disappears
FINER = 8  # drawn this many times bigger, then made smaller: PIL draws jagged edges
PLATE = (11, 18, 27)


@dataclass(frozen=True)
class Shortcut:
    target: Path
    arguments: str
    folder: Path
    icon: Path

    @property
    def is_ours(self) -> bool:
        return self.arguments == ARGUMENTS


def app_icon(size: int) -> Image.Image:
    """The ring of the bar, in «Ghiaccio», on a dark plate that shows on any background."""
    accent = PALETTES["ghiaccio"].accent
    red, green, blue = accent >> 16 & 0xFF, accent >> 8 & 0xFF, accent & 0xFF
    side, middle = size * FINER, size * FINER / 2
    small, radius = size <= SMALL, side * 0.36

    def around(far: float) -> tuple[float, float, float, float]:
        return middle - far, middle - far, middle + far, middle + far

    image = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    edge = (red // 3, green // 3, blue // 3, 255)
    plate = (side * 0.03, side * 0.03, side * 0.97, side * 0.97)
    draw.rounded_rectangle(plate, side * 0.22, (*PLATE, 255), edge, max(8, round(side * 0.012)))
    for start in (-60, 60, 180):
        thick = round(side * (0.1 if small else 0.065))
        draw.arc(around(radius), start, start + 77, (red, green, blue, 255), thick)
    halo = tuple(round(c * 0.35 + p * 0.65) for c, p in zip((red, green, blue), PLATE, strict=True))
    draw.ellipse(around(radius * 0.58), (*halo, 255))
    draw.ellipse(around(radius * (0.4 if small else 0.32)), (red, green, blue, 255))
    return image.resize((size, size), Image.Resampling.LANCZOS)


def write_icon(file: Path) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    *others, biggest = (app_icon(size) for size in ICON_SIZES)
    sizes = [(size, size) for size in ICON_SIZES]
    biggest.save(file, format="ICO", sizes=sizes, append_images=others, bitmap_format="bmp")


# ---------- Windows ----------


def places() -> list[Path]:
    """The desktop, wherever OneDrive has moved it, and the Start menu, of this user only."""
    from win32com.shell import shell  # pyright: ignore[reportMissingModuleSource]

    ids = (shell.FOLDERID_Desktop, shell.FOLDERID_Programs)
    return [Path(shell.SHGetKnownFolderPath(one)) for one in ids]


def _link() -> tuple[Any, Any]:
    """An empty shortcut, and the side of it that reads and writes files."""
    import pythoncom
    from win32com.shell import shell  # pyright: ignore[reportMissingModuleSource]

    link = pythoncom.CoCreateInstance(
        shell.CLSID_ShellLink, None, pythoncom.CLSCTX_INPROC_SERVER, shell.IID_IShellLink
    )
    return link, link.QueryInterface(pythoncom.IID_IPersistFile)


def write_shortcut(file: Path, shortcut: Shortcut) -> None:
    from win32com.propsys import propsys, pscon

    link, on_disk = _link()
    link.SetPath(str(shortcut.target))
    link.SetArguments(shortcut.arguments)
    link.SetWorkingDirectory(str(shortcut.folder))
    link.SetIconLocation(str(shortcut.icon), 0)
    link.SetDescription("CLAUDIO, l'assistente vocale")
    named = link.QueryInterface(propsys.IID_IPropertyStore)
    named.SetValue(pscon.PKEY_AppUserModel_ID, propsys.PROPVARIANTType(APP_ID))
    named.Commit()
    on_disk.Save(str(file), True)


def read_shortcut(file: Path) -> Shortcut:
    from win32com.shell import shell  # pyright: ignore[reportMissingModuleSource]

    link, on_disk = _link()
    on_disk.Load(str(file))
    target, icon = link.GetPath(shell.SLGP_RAWPATH)[0], link.GetIconLocation()[0]
    folder = link.GetWorkingDirectory()
    return Shortcut(Path(target), link.GetArguments(), Path(folder), Path(icon))


# ---------- the command ----------


def install(spec: TaskSpec, links: list[Path]) -> None:
    spec.validate()
    for link in links:
        if link.exists() and not read_shortcut(link).is_ours:
            raise FileExistsError(f"{link} starts something else: move it away first")
    icon = spec.project / ICON
    write_icon(icon)
    for link in links:
        write_shortcut(link, Shortcut(spec.python, ARGUMENTS, spec.project, icon))


def uninstall(spec: TaskSpec, links: list[Path]) -> None:
    for link in links:
        if link.exists() and read_shortcut(link).is_ours:
            link.unlink()
    (spec.project / ICON).unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CLAUDIO's icon on the desktop and in Start.")
    parser.add_argument("action", choices=["install", "uninstall", "status"])
    parser.add_argument(
        "--dry-run", action="store_true", help="show what would change, change nothing"
    )
    args = parser.parse_args(argv)
    if sys.platform != "win32":
        print("Shortcuts exist only on Windows.", file=sys.stderr)
        return 2
    from pythoncom import com_error  # what Windows refuses: not an OSError

    try:
        links, spec = [place / LINK for place in places()], default_spec()
        if args.dry_run and args.action != "status":
            verb = "write" if args.action == "install" else "remove"
            print(f"would {verb} {spec.project / ICON}, and:")
        elif args.action != "status":
            (install if args.action == "install" else uninstall)(spec, links)
        for link in links:
            print(f"{link}: {'there' if link.exists() else 'not there'}")
    except (OSError, ValueError, com_error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Which paths Claudio may touch, folder search without the index, moving files (v0.3.1)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from claudio.pc import files
from claudio.pc.files import PathPolicy, PathRefused


@pytest.fixture
def home(tmp_path: Path) -> Path:
    home = tmp_path / "utente"
    (home / "Downloads").mkdir(parents=True)
    (home / "Documents").mkdir()
    (home / "Downloads" / "fattura luce.pdf").write_text("x")
    (home / "Downloads" / "setup.exe").write_text("x")
    (tmp_path / "outside.txt").write_text("x")
    return home


@pytest.fixture
def policy(home: Path) -> PathPolicy:
    return PathPolicy(["~"], home)


def test_tilde_and_absolute_paths_inside_home(policy: PathPolicy, home: Path) -> None:
    assert policy.check("~" + os.sep + "Downloads") == (home / "Downloads").resolve()
    assert policy.check("~/Downloads/fattura luce.pdf").name == "fattura luce.pdf"
    assert policy.check(str(home / "Documents")) == (home / "Documents").resolve()


@pytest.mark.parametrize("bad", ["", "  ", "Downloads", "\\\\server\\share\\x", "//server/x"])
def test_refused_paths(policy: PathPolicy, bad: str) -> None:
    with pytest.raises(PathRefused):
        policy.check(bad)


@pytest.mark.parametrize("bad", ["~~:", "~nobody", r"~nobody\x"])
def test_the_folder_of_an_unknown_user_is_refused(
    policy: PathPolicy, home: Path, monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    """Python cannot say where it is: that error is not the caller's."""
    monkeypatch.setenv("USERNAME", "not-the-folder")  # else it guesses a folder beside
    for refused in (
        lambda: policy.check(bad),
        lambda: files.move_target(home / "Downloads" / "setup.exe", bad, policy),
    ):
        with pytest.raises(PathRefused, match="use an absolute path or one starting with ~"):
            refused()


NETWORK, NOT_ABSOLUTE = "network paths are not allowed", "use an absolute path"
# As Claude may write them -> why they are refused. %SHARE% is set by `watch_network`.
NETWORK_PATHS = {
    r"\\h\x": NETWORK,
    "//h/x": NETWORK,
    r'"\\h\x"': NETWORK,
    r"\/h/x": NETWORK,
    "%SHARE%": NETWORK,
    r"\??\UNC\h\x": NOT_ABSOLUTE,
}


def watch_network(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The network paths whose disk is asked for, from now on: none is really touched. A list,
    not an error: the code under test could swallow an error."""
    touched: list[str] = []
    monkeypatch.setenv("SHARE", r"\\h\x")

    def guard(name: str) -> None:
        real = getattr(Path, name)

        def guarded(self: Path, *args: object, **kwargs: object) -> object:
            if str(self).replace("/", "\\").startswith(("\\\\", "\\??\\")):
                touched.append(f"{name} {self}")
                raise OSError("a test never touches the network")
            return real(self, *args, **kwargs)

        monkeypatch.setattr(Path, name, guarded)

    for name in ("exists", "is_dir", "is_file", "iterdir", "resolve", "stat"):
        guard(name)
    return touched


@pytest.mark.parametrize(("raw", "why"), NETWORK_PATHS.items())
def test_a_network_path_is_refused_before_the_disk_is_asked(
    policy: PathPolicy, home: Path, monkeypatch: pytest.MonkeyPatch, raw: str, why: str
) -> None:
    """Asking Windows whether it exists would already reach the server it names."""
    touched = watch_network(monkeypatch)
    for refused in (
        lambda: policy.check(raw),
        lambda: files.move_target(home / "Downloads" / "setup.exe", raw, policy),
    ):
        with pytest.raises((PathRefused, OSError)) as caught:
            refused()
        assert touched == []
        assert why in str(caught.value)


def test_outside_home_is_refused(policy: PathPolicy, home: Path) -> None:
    with pytest.raises(PathRefused, match="outside"):
        policy.check(str(home.parent / "outside.txt"))
    with pytest.raises(PathRefused, match="outside"):
        policy.check("~/../outside.txt")  # .. resolved before the check


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="no symlinks")
def test_a_link_out_of_home_is_refused(policy: PathPolicy, home: Path) -> None:
    link = home / "link"
    try:
        link.symlink_to(home.parent)
    except OSError:
        pytest.skip("symlinks need privileges here")
    with pytest.raises(PathRefused, match="outside"):
        policy.check("~/link/outside.txt")


def test_anywhere(home: Path) -> None:
    free = PathPolicy(["*"], home)
    assert free.check(str(home.parent / "outside.txt")).name == "outside.txt"


def test_programs_are_not_opened(policy: PathPolicy) -> None:
    files.check_openable(policy.check("~/Downloads/fattura luce.pdf"))
    files.check_openable(policy.check("~/Downloads"))
    with pytest.raises(PathRefused, match="program"):
        files.check_openable(policy.check("~/Downloads/setup.exe"))


@pytest.mark.parametrize("twin", [".exe", ".COM", ".bat", ".cmd", ".pif", ".lnk"])
def test_a_file_without_an_extension_beside_a_program_is_not_opened(
    policy: PathPolicy, home: Path, twin: str
) -> None:
    """Asked for `LEGGIMI`, Windows may start `LEGGIMI.cmd` next to it."""
    for name in ("LEGGIMI", "relazione.pdf copia", "nota.txt", "BLOODBORNE.lnk"):
        (home / name).write_text("x")
    (home / "BLOODBORNE").mkdir()
    files.check_openable(policy.check("~/LEGGIMI"))
    for name in (f"LEGGIMI{twin}", f"relazione.pdf copia{twin}", f"nota.txt{twin}"):
        (home / name).write_text("x")
    for name in ("LEGGIMI", "relazione.pdf copia"):
        with pytest.raises(PathRefused, match="program"):
            files.check_openable(policy.check(f"~/{name}"))
    files.check_openable(policy.check("~/nota.txt"))  # .txt is known: nothing is added to it
    files.check_openable(policy.check("~/BLOODBORNE"))  # a folder is opened as itself
    files.check_openable(Path(Path.cwd().anchor))


@pytest.mark.parametrize("name", [".bat", ".CMD", ".js"])
def test_a_file_that_is_only_an_extension_is_a_program(
    policy: PathPolicy, home: Path, name: str
) -> None:
    (home / name).write_text("x")  # pathlib sees no suffix here, Windows does
    with pytest.raises(PathRefused, match="program"):
        files.check_openable(policy.check(f"~/{name}"))


@pytest.mark.parametrize(
    "suffix", [".pyz", ".pyzw", ".pyc", ".pyo", ".sh", ".chm", ".jnlp", ".XLL"]
)
def test_archives_scripts_and_add_ins_that_run_code_are_programs(
    policy: PathPolicy, home: Path, suffix: str
) -> None:
    (home / f"fattura{suffix}").write_text("x")
    with pytest.raises(PathRefused, match="program"):
        files.check_openable(policy.check(f"~/fattura{suffix}"))


@pytest.mark.parametrize(
    "suffix",
    [
        *(".msu", ".diagcab", ".psc1", ".wsb"),  # install, repair, a console, a sandbox
        *(".theme", ".themepack", ".deskthemepack"),  # applied at once, pictures from the network
        *(".website", ".library-ms", ".searchConnector-ms"),  # they lead to another computer
    ],
)
def test_what_installs_or_leads_elsewhere_is_not_opened(
    policy: PathPolicy, home: Path, suffix: str
) -> None:
    (home / f"fattura{suffix}").write_text("x")
    with pytest.raises(PathRefused, match="program"):
        files.check_openable(policy.check(f"~/fattura{suffix}"))


def test_a_file_named_like_an_extension_is_not_a_program(policy: PathPolicy, home: Path) -> None:
    (home / "PY").write_text("x")  # no dot: for Windows it has no extension at all
    files.check_openable(policy.check("~/PY"))


def test_search_terms_are_cleaned() -> None:
    assert files.search_terms("fattura' OR 1=1; --") == ["fattura", "OR", "1", "1"]
    assert files.search_terms("report_2026.pdf") == ["report_2026.pdf"]
    with pytest.raises(PathRefused):
        files.search_terms("'%;")


def test_walk_found(policy: PathPolicy, home: Path) -> None:
    (home / "AppData").mkdir()
    (home / "AppData" / "fattura cache.pdf").write_text("x")
    found = files.walk(["FATTURA"], policy.search_roots(), None, 5, 2.0).found
    assert [f.path.name for f in found] == ["fattura luce.pdf"]  # AppData skipped
    assert files.walk(["fattura"], policy.search_roots(), "picture", 5, 2.0).found == []
    folders = files.walk(["down"], policy.search_roots(), "folder", 5, 2.0).found
    assert [f.path.name for f in folders] == ["Downloads"]


def test_move_into_a_folder(policy: PathPolicy, home: Path) -> None:
    src = policy.check("~/Downloads/fattura luce.pdf")
    target = files.move(src, "~/Documents", policy)
    assert target == (home / "Documents" / "fattura luce.pdf").resolve() and target.exists()
    assert not src.exists()


def test_move_never_overwrites(policy: PathPolicy, home: Path) -> None:
    (home / "Documents" / "fattura luce.pdf").write_text("old")
    src = policy.check("~/Downloads/fattura luce.pdf")
    with pytest.raises(PathRefused, match="already exists"):
        files.move(src, "~/Documents", policy)
    assert (home / "Documents" / "fattura luce.pdf").read_text() == "old"


def test_move_out_of_home_or_of_home_itself_is_refused(policy: PathPolicy, home: Path) -> None:
    src = policy.check("~/Downloads/fattura luce.pdf")
    with pytest.raises(PathRefused):
        files.move(src, str(home.parent), policy)
    with pytest.raises(PathRefused):
        files.move(policy.check("~"), "~/Documents", policy)
    with pytest.raises(PathRefused, match="inside itself"):
        files.move(policy.check("~/Downloads"), "~/Downloads/sub", policy)


def test_move_and_rename(policy: PathPolicy, home: Path) -> None:
    src = policy.check("~/Downloads/fattura luce.pdf")
    target = files.move(src, "~/Documents/luce ottobre.pdf", policy)
    assert target.name == "luce ottobre.pdf"


@pytest.mark.parametrize("name", ["Nota: luce.pdf", "altro.txt:flusso"])
def test_a_colon_in_the_new_name_loses_nothing(policy: PathPolicy, home: Path, name: str) -> None:
    """Windows would write a hidden stream, and the file would be gone."""
    src = policy.check("~/Downloads/fattura luce.pdf")
    with pytest.raises(PathRefused, match="name"):
        files.move(src, f"~/Documents/{name}", policy)
    assert src.read_text() == "x" and not list((home / "Documents").iterdir())


def test_a_move_to_another_drive_is_refused_before_the_question(
    policy: PathPolicy, home: Path
) -> None:
    """A rename never crosses drives: it failed after the yes, "open in a program"."""
    with pytest.raises(PathRefused, match="another drive"):
        files.move_target(Path("Q:\\foto.jpg"), "~/Documents", policy)


def test_a_move_that_fails_leaves_everything_where_it_was(
    policy: PathPolicy, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A move is a rename or nothing: never a copy that deletes behind itself."""

    def busy(*_: object) -> None:
        raise PermissionError(13, "in use")

    monkeypatch.setattr(os, "rename", busy)
    with pytest.raises(PathRefused, match=r"not moved.*open in a program"):
        files.move(policy.check("~/Downloads"), "~/Documents", policy)
    assert (home / "Downloads" / "fattura luce.pdf").exists()
    assert not list((home / "Documents").iterdir())


def test_shorten(home: Path) -> None:
    assert files.shorten(home / "Downloads" / "a.pdf", home) == os.sep.join(
        ["~", "Downloads", "a.pdf"]
    )
    assert files.shorten(Path("/other/a.pdf"), home) == str(Path("/other/a.pdf"))

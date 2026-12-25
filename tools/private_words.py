"""Look for the user's own words in everything a push sends, not in the files on disk.

The repository is public: a word in a commit that a later one corrects, in a message, in an
author or in a tag leaves the PC all the same. The words are in data/private_words.txt of the
main folder, out of Git, a regular expression a line ("#" starts a note). Run by
tools/pre_push.py with the arguments and the input lines Git gives to the pre-push hook; by
hand, with a ref as the only argument, it checks the whole history of that ref.
When in doubt the push is blocked, and the output says where a word is, never which one.

Known limits, not found:
- a word written with escape sequences (a tab or a letter given by its code);
- a word written with decomposed accents;
- a rule that goes across a folder and a file name, only when the content is not listed under
  that path: it is already on the remote, or the same push has it in another file too.
"""

from __future__ import annotations

import io
import re
import subprocess
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import BinaryIO

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def read_rules(path: Path) -> list[re.Pattern[str]]:
    # utf-8-sig: a byte order mark would be part of the first rule, which would never match.
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    rules = [line.strip() for line in lines]
    return [re.compile(rule) for rule in rules if rule and not rule.startswith("#")]


def found_in(text: str, rules: list[re.Pattern[str]]) -> list[int]:
    """The numbers of the lines where a rule begins: a phrase may go on in the next line, and a
    "\\n" written in a string is a space."""
    text = text.replace("\\n", "  ")
    return sorted({text.count("\n", 0, m.start()) + 1 for r in rules for m in r.finditer(text)})


def _git(cwd: Path, *args: str, stdin: bytes | None = None) -> bytes:
    # --no-replace-objects: a push sends the original objects, not their replacements.
    command = ["git", "--no-replace-objects", *args]
    return subprocess.run(command, cwd=cwd, input=stdin, capture_output=True, check=True).stdout


def words_file(cwd: Path) -> Path:
    """The one file for every working folder: the one of the main folder."""
    common = _git(cwd, "rev-parse", "--path-format=absolute", "--git-common-dir")
    return Path(common.decode("utf-8").strip()).parent / "data" / "private_words.txt"


def _is_deletion(line: str) -> bool:
    return set(_fields(line)[1]) == {"0"}


def _fields(line: str) -> list[str]:
    """Local ref, local oid, remote ref, remote oid. From the right: the local one may have
    spaces, and a ref may have characters that str.split() takes for spaces."""
    return line.rsplit(" ", 3)


def _oid_lines(oids: list[str]) -> bytes:
    return "".join(f"{oid}\n" for oid in oids).encode("ascii")


def _on_remote(cwd: Path, url: str) -> list[str]:
    """What the remote really has (not what the local refs remember), among the objects here."""
    listed = _git(cwd, "ls-remote", url).decode("utf-8").splitlines()
    oids = list(dict.fromkeys(line.split("\t")[0] for line in listed))
    known = _git(cwd, "cat-file", "--batch-check", stdin=_oid_lines(oids))
    return [line.split()[0] for line in known.decode("ascii").splitlines() if "missing" not in line]


def _named_refs(lines: list[str], rules: list[re.Pattern[str]]) -> list[str]:
    """Where a pushed branch or tag is published under a name with a private word."""
    return [
        f"riga {number} dell'ingresso: nome del riferimento"
        for number, line in enumerate(lines, 1)
        if not _is_deletion(line) and found_in(_fields(line)[2], rules)
    ]


def _read_objects(cwd: Path, oids: list[str]) -> Iterator[tuple[str, str, bytes]]:
    """(oid, type, raw content) of every object, read by one `git cat-file` process."""
    out = _git(cwd, "cat-file", "--batch", stdin=_oid_lines(oids))
    start = 0
    for _ in oids:
        end = out.index(b"\n", start)
        oid, kind, size = out[start:end].decode("ascii").split()
        start = end + 1 + int(size) + 1
        yield oid, kind, out[end + 1 : start - 1]


def _tree_entries(raw: bytes, oid_bytes: int) -> Iterator[tuple[str, str, bytes]]:
    """(oid, type, name) of the entries of a raw tree: "<mode> <name>\\0<binary oid>" each."""
    start = 0
    while start < len(raw):
        space = raw.index(b" ", start)
        nul = raw.index(b"\0", space)
        kind = "tree" if raw[start:space] == b"40000" else "blob"
        name = raw[space + 1 : nul]
        start = nul + 1 + oid_bytes
        yield raw[nul + 1 : start].hex(), kind, name


def _readable(raw: bytes) -> str | None:
    """The text of a content, or None if the rules cannot be trusted on it (UTF-16, another
    code page, compressed data)."""
    # shortcut: every binary file is refused; the first one wanted in the repository (an image)
    # needs an explicit list of exceptions.
    if b"\0" in raw:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _findings(cwd: Path, revisions: bytes, rules: list[re.Pattern[str]]) -> list[tuple[str, str]]:
    """(oid, where) for every place with a private word, or that cannot be read, among the
    objects the push sends."""
    listed = _git(cwd, "rev-list", "--objects", "--stdin", stdin=revisions)
    paths: dict[str, str] = {}
    for line in listed.decode("utf-8", errors="replace").split("\n"):
        if line:
            oid, _, path = line.partition(" ")
            paths[oid] = path
    found: list[tuple[str, str]] = []
    for oid, kind, raw in _read_objects(cwd, list(paths)):
        if kind == "tree":
            # rev-list names a blob once: a second name of the same content is only here.
            for child, child_kind, raw_name in _tree_entries(raw, len(oid) // 2):
                name = _readable(raw_name)
                if name is None:
                    found.append((child, f"{child_kind}: nome non leggibile"))
                elif found_in(name, rules):
                    found.append((child, f"{child_kind}: nome (non mostrato)"))
            continue
        path = paths[oid] if kind == "blob" else ""
        shown = f" {path}" if path else ""
        if found_in(path, rules) or "\ufffd" in path:
            shown = " (percorso non mostrato)"
            found.append((oid, f"{kind}: nome (non mostrato)"))
        text = _readable(raw)
        if text is None:
            found.append((oid, f"{kind}{shown}: non leggibile"))
            continue
        found += [(oid, f"{kind}{shown}:{number}") for number in found_in(text, rules)]
    return found


def _first_commit(cwd: Path, oid: str, revisions: bytes) -> str:
    """The oldest commit of the push that brings in this file or folder."""
    options = ["-m", "-t", "--reverse", "--format=%h", "--no-patch", f"--find-object={oid}"]
    commits = _git(cwd, "log", *options, "--stdin", stdin=revisions).decode("ascii").split()
    return commits[0] if commits else ""


def main(argv: Sequence[str], cwd: Path, stdin: BinaryIO) -> int:
    """0 if nothing the push sends has a private word, 1 if it has or if it cannot be told."""
    if isinstance(sys.stdout, io.TextIOWrapper):  # a path the console cannot write still shows
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    if not argv:  # Git always gives the remote and its URL: this is a run by hand
        print("parole private: a mano serve un riferimento: tools/private_words.py <riferimento>")
        return 1
    where = "data/private_words.txt nella cartella principale"
    try:
        path = words_file(cwd)
        where = str(path)
        rules = read_rules(path) if path.is_file() else []
        if not rules:
            problem = "nessuna regola in" if path.is_file() else "manca il file"
            print(f"parole private: {problem} {path}, push bloccato")
            return 1
        lines: list[str] = []
        excluded: list[str] = []
        if len(argv) == 1:  # by hand: the whole history of a ref
            ref = _git(cwd, "rev-parse", "--verify", "--end-of-options", argv[0])
            pushed = [ref.decode("ascii").strip()]
        else:
            text = "" if stdin.isatty() else stdin.read().decode("utf-8")
            lines = [line for line in text.split("\n") if line.strip()]
            pushed = [_fields(line)[1] for line in lines if not _is_deletion(line)]
            if pushed:
                excluded = _on_remote(cwd, argv[1])
        if not pushed:
            print("parole private: niente da mandare")
            return 0
        revisions = _oid_lines(pushed + [f"^{oid}" for oid in excluded])
        refs = _named_refs(lines, rules)
        for place in refs:
            print(place)
        found = list(dict.fromkeys(_findings(cwd, revisions, rules)))
        commits: dict[str, str] = {}
        for oid, place in found:
            commit = ""
            if place.startswith(("blob", "tree")):
                if oid not in commits:
                    commits[oid] = _first_commit(cwd, oid, revisions)
                commit = commits[oid]
            print(f"{oid[:7]} {place}" + (f" (commit {commit})" if commit else ""))
    except (OSError, ValueError, IndexError, re.error, subprocess.CalledProcessError) as error:
        # Only the type: the message of an error can quote a rule or the content of an object.
        print(f"parole private: controllo non riuscito ({type(error).__name__}), push bloccato")
        print(f"Il file delle parole deve stare in {where}")
        return 1
    if found or refs:
        print(f"parole private: trovate in {len(found) + len(refs)} punti, push bloccato")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], PROJECT_ROOT, sys.stdin.buffer))

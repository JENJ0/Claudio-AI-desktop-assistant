"""Look for the user's own words in everything a push sends, not in the files on disk.

The repository is public: a word in a commit that a later one corrects, in a message, in an
author or in a tag leaves the PC all the same. The words are in data/private_words.txt of the
main folder, out of Git, a regular expression a line ("#" starts a note). Run by
tools/pre_push.py with the arguments and the input lines Git gives to the pre-push hook.
When in doubt the push is blocked, and the output says where a word is, never which one.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TextIO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOT_CHECKED = "uv.lock"


def read_rules(path: Path) -> list[re.Pattern[str]]:
    # utf-8-sig: a byte order mark would be part of the first rule, which would never match.
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    return [re.compile(line) for line in lines if line.strip() and not line.startswith("#")]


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
    return set(line.split()[1]) == {"0"}


def _pushed_oids(cwd: Path, lines: list[str]) -> list[str]:
    if not lines:  # run by hand
        return [_git(cwd, "rev-parse", "HEAD").decode("ascii").strip()]
    return [line.split()[1] for line in lines if not _is_deletion(line)]


def _named_refs(lines: list[str], rules: list[re.Pattern[str]]) -> list[str]:
    """Where a pushed branch or tag is published under a name with a private word."""
    return [
        f"riga {number} dell'ingresso: nome del riferimento"
        for number, line in enumerate(lines, 1)
        if not _is_deletion(line) and found_in(line.split()[2], rules)
    ]


def _read_objects(cwd: Path, oids: list[str]) -> Iterator[tuple[str, str, bytes]]:
    """(oid, type, raw content) of every object, read by one `git cat-file` process."""
    out = _git(cwd, "cat-file", "--batch", stdin="".join(f"{o}\n" for o in oids).encode("ascii"))
    start = 0
    for _ in oids:
        end = out.index(b"\n", start)
        oid, kind, size = out[start:end].decode("ascii").split()
        start = end + 1 + int(size) + 1
        yield oid, kind, out[end + 1 : start - 1]


def _tree_entries(raw: bytes, oid_bytes: int) -> Iterator[tuple[str, str, str]]:
    """(oid, type, name) of the entries of a raw tree: "<mode> <name>\\0<binary oid>" each."""
    start = 0
    while start < len(raw):
        space = raw.index(b" ", start)
        nul = raw.index(b"\0", space)
        kind = "tree" if raw[start:space] == b"40000" else "blob"
        name = raw[space + 1 : nul].decode("utf-8", errors="replace")
        start = nul + 1 + oid_bytes
        yield raw[nul + 1 : start].hex(), kind, name


def _findings(
    cwd: Path, pushed: list[str], not_sent: list[str], rules: list[re.Pattern[str]]
) -> list[tuple[str, str]]:
    """(oid, where) for every place with a private word among the objects the push sends."""
    listed = _git(cwd, "rev-list", "--objects", *pushed, *not_sent)
    paths: dict[str, str] = {}
    for line in listed.decode("utf-8", errors="replace").split("\n"):
        if line:
            oid, _, path = line.partition(" ")
            paths[oid] = path
    found: list[tuple[str, str]] = []
    for oid, kind, raw in _read_objects(cwd, list(paths)):
        if kind == "tree":
            # rev-list names a blob once: a second name of the same content is only here.
            for child, child_kind, name in _tree_entries(raw, len(oid) // 2):
                if found_in(name, rules):
                    found.append((child, f"{child_kind}: nome (non mostrato)"))
            continue
        path = paths[oid] if kind == "blob" else ""
        if path == NOT_CHECKED:
            continue
        shown = f" {path}" if path else ""
        if found_in(path, rules):
            shown = " (percorso non mostrato)"
            found.append((oid, f"{kind}: nome (non mostrato)"))
        text = raw.decode("utf-8", errors="replace")
        found += [(oid, f"{kind}{shown}:{number}") for number in found_in(text, rules)]
    return found


def _first_commit(cwd: Path, oid: str, pushed: list[str], not_sent: list[str]) -> str:
    """The oldest commit of the push that brings in this file or folder."""
    options = ["-m", "-t", "--reverse", "--format=%h", "--no-patch", f"--find-object={oid}"]
    commits = _git(cwd, "log", *options, *pushed, *not_sent).decode("ascii").split()
    return commits[0] if commits else ""


def main(argv: Sequence[str], cwd: Path, stdin: TextIO) -> int:
    """0 if nothing the push sends has a private word, 1 if it has or if it cannot be told."""
    where = "data/private_words.txt nella cartella principale"
    try:
        path = words_file(cwd)
        where = str(path)
        rules = read_rules(path) if path.is_file() else []
        if not rules:
            problem = "nessuna regola in" if path.is_file() else "manca il file"
            print(f"parole private: {problem} {path}, push bloccato")
            return 1
        lines = [] if stdin.isatty() else [line for line in stdin if line.strip()]
        pushed = _pushed_oids(cwd, lines)
        if not pushed:
            return 0
        not_sent = ["--not", f"--remotes={argv[0]}" if argv else "--remotes"]
        found = _findings(cwd, pushed, not_sent, rules)
        refs = _named_refs(lines, rules)
        for place in refs:
            print(place)
        found = list(dict.fromkeys(found))
        for oid, place in found:
            commit = ""
            if place.startswith(("blob", "tree")):
                commit = _first_commit(cwd, oid, pushed, not_sent)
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
    sys.exit(main(sys.argv[1:], PROJECT_ROOT, sys.stdin))

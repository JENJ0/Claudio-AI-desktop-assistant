"""The repository is public: nothing Git tracks has the words that are only the user's own. The
words are not here either: they are in data/private_words.txt, out of Git, a regular expression
a line ("#" starts a note). Without that file, as in CI, the check of the files is skipped."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
PRIVATE_WORDS = ROOT / "data" / "private_words.txt"


def read_rules(path: Path) -> list[re.Pattern[str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [re.compile(line) for line in lines if line.strip() and not line.startswith("#")]


def found_in(text: str, rules: list[re.Pattern[str]]) -> list[int]:
    """The numbers of the lines where a rule begins: a phrase may go on in the next line, and a
    "\\n" written in a string is a space."""
    text = text.replace("\\n", "  ")
    return sorted({text.count("\n", 0, m.start()) + 1 for r in rules for m in r.finditer(text)})


def tracked() -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True)
    names = out.stdout.decode("utf-8").split("\0")
    return [n for n in names if n and n != "uv.lock" and (ROOT / n).is_file()]


def test_a_phrase_is_found_across_lines_and_written_line_ends(tmp_path: Path) -> None:
    words = tmp_path / "words.txt"
    words.write_text("# a note\n\n(?i)red\\s+kite\n", encoding="utf-8")
    rules = read_rules(words)
    assert len(rules) == 1
    assert found_in("one\na Red\n  kite\nred kite", rules) == [2, 4]
    assert found_in('"red\\nkite"', rules) == [1]
    assert found_in("a kite, red", rules) == []


def test_no_tracked_file_has_a_private_word() -> None:
    if not PRIVATE_WORDS.exists():
        pytest.skip(f"{PRIVATE_WORDS.name} is only on the user's PC")
    rules, files = read_rules(PRIVATE_WORDS), tracked()
    assert rules and files
    found = [f"{name}: file name" for name in files if found_in(name, rules)]
    for name in files:
        text = (ROOT / name).read_text(encoding="utf-8", errors="replace")
        found += [f"{name}:{number}" for number in found_in(text, rules)]
    assert not found, f"{len(found)} lines:\n" + "\n".join(found)

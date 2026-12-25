"""The repository is public: nothing Git tracks has the words that are only the user's own. The
words are not here either: they are in data/private_words.txt of the main folder, out of Git, a
regular expression a line ("#" starts a note). Without that file, as in CI, the check of the files
is skipped. What a push sends is checked by tools/private_words.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from private_words import found_in, read_rules, words_file  # noqa: E402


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
    words = words_file(ROOT)
    if not words.exists():
        pytest.skip(f"{words.name} is only on the user's PC")
    rules, files = read_rules(words), tracked()
    assert rules and files
    found = [f"{name}: file name" for name in files if found_in(name, rules)]
    for name in files:
        text = (ROOT / name).read_text(encoding="utf-8", errors="replace")
        found += [f"{name}:{number}" for number in found_in(text, rules)]
    assert not found, f"{len(found)} lines:\n" + "\n".join(found)

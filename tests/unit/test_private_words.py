"""Tests for tools/private_words.py: a real repository in tmp_path with a bare remote."""

from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path

import pytest

from claudio.config import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "tools"))

import private_words

ZEROS = "0" * 40
WORD = "red kite"


def git(repo: Path, *args: str) -> str:
    out = subprocess.run(["git", *args], cwd=repo, capture_output=True, check=True)
    return out.stdout.decode("utf-8").strip()


def commit(repo: Path, name: str, text: str, message: str = "a change") -> str:
    (repo / name).write_text(text, encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-m", message)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # A GIT_DIR left by a hook would send these commands to the real repository.
    for key in [k for k in os.environ if k.startswith("GIT_")]:
        monkeypatch.delenv(key)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for who in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{who}_NAME", "tester")
        monkeypatch.setenv(f"GIT_{who}_EMAIL", "tester@example.invalid")
    remote, work = tmp_path / "remote.git", tmp_path / "work"
    git(tmp_path, "init", "--bare", "-b", "main", str(remote))
    git(tmp_path, "init", "-b", "main", str(work))
    git(work, "remote", "add", "origin", str(remote))
    (work / ".gitignore").write_text("data/\n", encoding="utf-8")
    (work / "data").mkdir()
    (work / "data" / "private_words.txt").write_text("(?i)red\\s+kite\n", encoding="utf-8")
    commit(work, "readme.txt", "hello\n")
    git(work, "push", "origin", "main")
    return work


def check(repo: Path, oid: str | None = None, ref: str = "refs/heads/main") -> int:
    oid = oid or git(repo, "rev-parse", "HEAD")
    line = f"{ref} {oid} {ref} {ZEROS}\n"
    return private_words.main(["origin", "url"], repo, io.StringIO(line))


def test_a_word_in_an_intermediate_commit_is_found(repo: Path, capsys) -> None:
    dirty = commit(repo, "notes.txt", f"one\nthe {WORD}\n")
    commit(repo, "notes.txt", "one\n")

    assert check(repo) == 1
    out = capsys.readouterr().out
    assert "notes.txt:2" in out
    assert f"commit {dirty[:7]}" in out


def test_a_word_in_a_commit_message_is_found(repo: Path, capsys) -> None:
    dirty = commit(repo, "a.txt", "a\n", message=f"about the {WORD}")

    assert check(repo) == 1
    assert f"{dirty[:7]} commit" in capsys.readouterr().out


def test_a_word_in_the_author_name_is_found(repo: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("GIT_AUTHOR_NAME", WORD)
    dirty = commit(repo, "a.txt", "a\n")

    assert check(repo) == 1
    assert f"{dirty[:7]} commit" in capsys.readouterr().out


def test_a_word_in_a_file_name_is_found(repo: Path, capsys) -> None:
    dirty = commit(repo, f"{WORD}.txt", "a\n")

    assert check(repo) == 1
    assert f"commit {dirty[:7]}" in capsys.readouterr().out


def test_a_name_is_found_when_the_content_is_already_on_the_remote(repo: Path) -> None:
    # rev-list does not list the blob again: only the new tree has the name.
    commit(repo, f"{WORD}.txt", "hello\n")

    assert check(repo) == 1


def test_a_word_in_an_annotated_tag_message_is_found(repo: Path, capsys) -> None:
    git(repo, "tag", "-a", "v1", "-m", f"the {WORD}")
    tag = git(repo, "rev-parse", "v1")

    assert check(repo, tag, "refs/tags/v1") == 1
    assert f"{tag[:7]} tag" in capsys.readouterr().out


def test_clean_commits_pass(repo: Path) -> None:
    commit(repo, "a.txt", "a\n")
    commit(repo, "a.txt", "b\n")

    assert check(repo) == 0


def test_commits_already_on_the_remote_are_not_checked_again(repo: Path) -> None:
    commit(repo, "notes.txt", f"{WORD}\n", message=WORD)
    git(repo, "push", "origin", "main")
    commit(repo, "a.txt", "a\n")

    assert check(repo) == 0


def test_without_input_lines_head_is_checked(repo: Path) -> None:
    commit(repo, "notes.txt", f"{WORD}\n")

    assert private_words.main([], repo, io.StringIO("")) == 1


def test_a_missing_words_file_blocks(repo: Path, capsys) -> None:
    words = repo / "data" / "private_words.txt"
    words.unlink()

    assert check(repo) == 1
    assert str(words) in capsys.readouterr().out


def test_a_words_file_with_no_rule_blocks(repo: Path, capsys) -> None:
    words = repo / "data" / "private_words.txt"
    words.write_text("# only a note\n\n", encoding="utf-8")

    assert check(repo) == 1
    assert str(words) in capsys.readouterr().out


def test_a_byte_order_mark_does_not_disarm_the_first_rule(repo: Path) -> None:
    words = repo / "data" / "private_words.txt"
    words.write_text("(?i)red\\s+kite\n", encoding="utf-8-sig")
    commit(repo, "notes.txt", f"{WORD}\n")

    assert check(repo) == 1


def test_a_failing_git_blocks(repo: Path, capsys) -> None:
    assert check(repo, "1" * 40) == 1
    assert "private_words.txt" in capsys.readouterr().out


def test_a_deletion_is_ignored(repo: Path) -> None:
    # HEAD is dirty: a deletion must not fall back to checking it.
    commit(repo, "notes.txt", f"{WORD}\n")
    line = f"(delete) {ZEROS} refs/heads/old {'1' * 40}\n"

    assert private_words.main(["origin", "url"], repo, io.StringIO(line)) == 0


def test_a_worktree_reads_the_file_of_the_main_folder(repo: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    git(repo, "worktree", "add", str(other))

    assert (
        private_words.words_file(other).resolve() == (repo / "data" / "private_words.txt").resolve()
    )


def test_the_output_never_has_the_word(repo: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("GIT_AUTHOR_NAME", WORD)
    commit(repo, f"{WORD}.txt", f"the {WORD}\n", message=WORD)
    git(repo, "tag", "-a", "v1", "-m", WORD)

    assert check(repo, git(repo, "rev-parse", "v1"), "refs/tags/v1") == 1
    assert "kite" not in capsys.readouterr().out.lower()


def one_word_rule(repo: Path) -> None:
    # A ref name has no spaces: the two words of the other tests cannot be in one.
    (repo / "data" / "private_words.txt").write_text("(?i)kite\n", encoding="utf-8")


def test_a_word_in_a_branch_name_is_found(repo: Path, capsys) -> None:
    one_word_rule(repo)
    commit(repo, "a.txt", "a\n")

    assert check(repo, ref="refs/heads/kite-work") == 1
    assert "riga 1 dell'ingresso: nome del riferimento" in capsys.readouterr().out


def test_a_word_in_a_lightweight_tag_name_is_found(repo: Path) -> None:
    one_word_rule(repo)

    assert check(repo, ref="refs/tags/kite") == 1


def test_the_output_never_has_the_ref_name(repo: Path, capsys) -> None:
    one_word_rule(repo)

    assert check(repo, ref="refs/heads/kite-work") == 1
    assert "kite" not in capsys.readouterr().out.lower()

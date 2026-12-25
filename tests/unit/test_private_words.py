"""Tests for tools/private_words.py: a real repository in tmp_path with a bare remote."""

from __future__ import annotations

import gzip
import io
import os
import shutil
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
    return out.stdout.decode("utf-8", errors="replace").strip()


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


def run_check(repo: Path, lines: str, url: Path | None = None) -> int:
    """What the hook does: the name and the URL of the remote, the lines of Git as bytes."""
    url = url or repo.parent / "remote.git"
    return private_words.main(["origin", str(url)], repo, io.BytesIO(lines.encode("utf-8")))


def check(
    repo: Path, oid: str | None = None, ref: str = "refs/heads/main", url: Path | None = None
) -> int:
    oid = oid or git(repo, "rev-parse", "HEAD")
    return run_check(repo, f"{ref} {oid} {ref} {ZEROS}\n", url)


def assert_found(out: str, place: str) -> None:
    """Blocked for the right reason: the finding is there, and the check did run."""
    assert place in out
    assert "non riuscito" not in out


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


def test_a_name_is_found_when_the_content_is_already_on_the_remote(repo: Path, capsys) -> None:
    # rev-list does not list the blob again: only the new tree has the name.
    dirty = commit(repo, f"{WORD}.txt", "hello\n")

    assert check(repo) == 1
    assert_found(capsys.readouterr().out, f"blob: nome (non mostrato) (commit {dirty[:7]})")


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


def test_without_input_lines_there_is_nothing_to_send(repo: Path, capsys) -> None:
    # Git gives no line when the remote is already up to date.
    commit(repo, "notes.txt", f"{WORD}\n")

    assert run_check(repo, "") == 0
    assert "niente da mandare" in capsys.readouterr().out


def test_a_ref_given_by_hand_is_checked(repo: Path, capsys) -> None:
    commit(repo, "notes.txt", f"{WORD}\n")

    assert private_words.main(["HEAD"], repo, io.BytesIO()) == 1
    assert_found(capsys.readouterr().out, "notes.txt:1")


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


def test_a_byte_order_mark_does_not_disarm_the_first_rule(repo: Path, capsys) -> None:
    words = repo / "data" / "private_words.txt"
    words.write_text("red\\s+kite\n", encoding="utf-8-sig")
    commit(repo, "notes.txt", f"{WORD}\n")

    assert check(repo) == 1
    assert_found(capsys.readouterr().out, "notes.txt:1")


def test_a_failing_git_blocks(repo: Path, capsys) -> None:
    assert check(repo, "1" * 40) == 1
    assert "private_words.txt" in capsys.readouterr().out


def test_a_deletion_is_ignored(repo: Path) -> None:
    commit(repo, "notes.txt", f"{WORD}\n")

    assert run_check(repo, f"(delete) {ZEROS} refs/heads/old {'1' * 40}\n") == 0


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
    out = capsys.readouterr().out
    for place in ("tag:", "commit:", "blob (percorso non mostrato):1", "blob: nome"):
        assert_found(out, place)
    assert "kite" not in out.lower()


def one_word_rule(repo: Path) -> None:
    # A ref name has no spaces: the two words of the other tests cannot be in one.
    (repo / "data" / "private_words.txt").write_text("(?i)kite\n", encoding="utf-8")


def test_a_word_in_a_branch_name_is_found(repo: Path, capsys) -> None:
    one_word_rule(repo)
    commit(repo, "a.txt", "a\n")

    assert check(repo, ref="refs/heads/kite-work") == 1
    assert "riga 1 dell'ingresso: nome del riferimento" in capsys.readouterr().out


def test_a_word_in_a_lightweight_tag_name_is_found(repo: Path, capsys) -> None:
    one_word_rule(repo)

    assert check(repo, ref="refs/tags/kite") == 1
    assert_found(capsys.readouterr().out, "riga 1 dell'ingresso: nome del riferimento")


def test_the_output_never_has_the_ref_name(repo: Path, capsys) -> None:
    one_word_rule(repo)

    assert check(repo, ref="refs/heads/kite-work") == 1
    out = capsys.readouterr().out
    assert_found(out, "nome del riferimento")
    assert "kite" not in out.lower()


def rewritten_remote(repo: Path, tmp_path: Path) -> str:
    """The remote is made anew from another copy: the local origin/main stays on a dirty commit
    that the new remote never had."""
    base = git(repo, "rev-parse", "HEAD")
    commit(repo, "notes.txt", f"{WORD}\n")
    git(repo, "push", "origin", "main")
    remote = tmp_path / "remote.git"
    git(remote, "update-ref", "refs/heads/main", base)
    git(remote, "reflog", "expire", "--expire=now", "--all")
    git(remote, "gc", "--prune=now")
    return commit(repo, "notes.txt", "clean\n")


def test_commits_the_real_remote_does_not_have_are_checked(
    repo: Path, tmp_path: Path, capsys
) -> None:
    rewritten_remote(repo, tmp_path)

    assert check(repo) == 1
    assert_found(capsys.readouterr().out, "notes.txt:1")


def test_the_push_url_is_asked_not_the_fetch_one(repo: Path, tmp_path: Path, capsys) -> None:
    elsewhere = tmp_path / "elsewhere.git"
    git(tmp_path, "init", "--bare", "-b", "main", str(elsewhere))
    commit(repo, "notes.txt", f"{WORD}\n")
    git(repo, "push", "origin", "main")
    commit(repo, "notes.txt", "clean\n")

    assert check(repo, url=elsewhere) == 1
    assert_found(capsys.readouterr().out, "notes.txt:1")


def test_a_remote_that_cannot_be_asked_blocks(repo: Path, tmp_path: Path, capsys) -> None:
    assert check(repo, url=tmp_path / "nowhere.git") == 1
    assert "non riuscito" in capsys.readouterr().out


def test_a_remote_with_objects_unknown_here_is_fine(repo: Path, tmp_path: Path) -> None:
    other = tmp_path / "second"
    git(tmp_path, "clone", str(tmp_path / "remote.git"), str(other))
    commit(other, "theirs.txt", "theirs\n")
    git(other, "push", "origin", "HEAD:theirs")
    commit(repo, "a.txt", "a\n")

    assert check(repo) == 0


def test_a_branch_name_with_an_accent_is_found(repo: Path, capsys) -> None:
    (repo / "data" / "private_words.txt").write_text("città-kite\n", encoding="utf-8")

    assert check(repo, ref="refs/heads/città-kite") == 1
    assert_found(capsys.readouterr().out, "nome del riferimento")


def test_a_clean_branch_name_with_an_accent_passes(repo: Path) -> None:
    one_word_rule(repo)

    assert check(repo, ref="refs/heads/città-nuova") == 0


@pytest.mark.parametrize(
    "content",
    [
        "a clean line\n".encode("utf-16"),  # what `>` of PowerShell 5.1 writes
        "città\n".encode("cp1252"),
        gzip.compress(b"a clean line\n", mtime=0),
        "a clean line\n".encode("utf-16-le"),  # no byte order mark: valid UTF-8, with NULs
    ],
    ids=["utf-16", "cp1252", "gzip", "utf-16-le"],
)
def test_a_file_that_cannot_be_read_blocks(repo: Path, content: bytes, capsys) -> None:
    (repo / "data.bin").write_bytes(content)
    git(repo, "add", "-A")
    git(repo, "commit", "-m", "a file")

    assert check(repo) == 1
    assert_found(capsys.readouterr().out, "data.bin: non leggibile")


def test_a_commit_message_that_cannot_be_read_blocks(repo: Path, tmp_path: Path, capsys) -> None:
    message = tmp_path / "message"
    message.write_bytes("città\n".encode("iso-8859-1"))
    (repo / "a.txt").write_text("a\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "-c", "i18n.commitEncoding=ISO-8859-1", "commit", "-F", str(message))

    assert check(repo) == 1
    assert_found(capsys.readouterr().out, "commit: non leggibile")


def test_a_file_with_accents_in_utf8_passes(repo: Path) -> None:
    commit(repo, "città.txt", "perché è così\n", message="città")

    assert check(repo) == 0


def test_uv_lock_is_checked_too(repo: Path, capsys) -> None:
    commit(repo, "uv.lock", f"{WORD}\n")

    assert check(repo) == 1
    assert_found(capsys.readouterr().out, "uv.lock:1")


def test_a_space_at_the_end_of_a_rule_does_not_disarm_it(repo: Path, capsys) -> None:
    (repo / "data" / "private_words.txt").write_text("red\\s+kite \n", encoding="utf-8")
    commit(repo, "notes.txt", f"{WORD}\n")

    assert check(repo) == 1
    assert_found(capsys.readouterr().out, "notes.txt:1")


def test_a_path_the_console_cannot_write_is_still_shown(repo: Path, monkeypatch) -> None:
    commit(repo, "\u03b1.txt", f"{WORD}\n")  # a Greek letter: not in cp1252
    console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", console)

    assert check(repo) == 1
    console.flush()
    assert_found(console.buffer.getvalue().decode("utf-8"), "\u03b1.txt:1")


def test_the_commit_of_a_file_is_looked_for_once(repo: Path, monkeypatch) -> None:
    commit(repo, "notes.txt", f"{WORD}\nclean\n{WORD}\n")
    real, logs = private_words._git, []

    def spy(cwd: Path, *args: str, **kwargs) -> bytes:
        logs.extend(a for a in args if a == "log")
        return real(cwd, *args, **kwargs)

    monkeypatch.setattr(private_words, "_git", spy)

    assert check(repo) == 1
    assert len(logs) == 1


def test_a_badly_written_rule_blocks_and_is_not_quoted(repo: Path, capsys) -> None:
    # The error of this rule quotes what is written in it.
    (repo / "data" / "private_words.txt").write_text("(?P<1kite>x)\n", encoding="utf-8")

    assert check(repo) == 1
    out = capsys.readouterr().out
    assert "non riuscito" in out
    assert "kite" not in out


def install_hook(repo: Path) -> None:
    """A real pre-push hook that runs a copy of the check inside the temporary repository."""
    (repo / "tools").mkdir()
    shutil.copy(PROJECT_ROOT / "tools" / "private_words.py", repo / "tools")
    with (repo / ".gitignore").open("a", encoding="utf-8") as ignored:
        ignored.write("tools/\nhooks/\n")
    (repo / "hooks").mkdir()
    hook = repo / "hooks" / "pre-push"
    python = Path(sys.executable).as_posix()
    hook.write_text(f'#!/bin/sh\nexec "{python}" tools/private_words.py "$@"\n', newline="\n")
    hook.chmod(0o755)
    git(repo, "config", "core.hooksPath", "hooks")


def remote_branches(repo: Path) -> set[str]:
    out = git(repo, "ls-remote", "--heads", "origin")
    return {line.split("refs/heads/")[1] for line in out.splitlines()}


def test_a_real_push_of_two_branches_is_refused_whole(repo: Path) -> None:
    install_hook(repo)
    git(repo, "switch", "-c", "clean")
    commit(repo, "a.txt", "a\n")
    git(repo, "switch", "-c", "dirty", "main")
    commit(repo, "notes.txt", f"{WORD}\n")

    pushed = subprocess.run(
        ["git", "push", "origin", "clean", "dirty"], cwd=repo, capture_output=True
    )

    assert pushed.returncode != 0
    assert "notes.txt:1" in (pushed.stdout + pushed.stderr).decode("utf-8")
    assert remote_branches(repo) == {"main"}


def test_a_real_deletion_of_a_branch_with_the_word_is_allowed(repo: Path) -> None:
    one_word_rule(repo)
    git(repo, "push", "origin", "main:kite-work")
    install_hook(repo)

    # With a new branch in the same push, or a deletion alone would never reach the names.
    git(repo, "push", "origin", ":kite-work", "main:other")

    assert remote_branches(repo) == {"main", "other"}


def test_a_rule_across_folder_and_file_blocks(repo: Path, capsys) -> None:
    (repo / "data" / "private_words.txt").write_text("red/kite\n", encoding="utf-8")
    (repo / "red").mkdir()
    dirty = commit(repo, "red/kite", "a clean line\n")

    assert check(repo) == 1
    out = capsys.readouterr().out
    assert_found(out, f"blob: nome (non mostrato) (commit {dirty[:7]})")
    assert "kite" not in out


def test_a_rule_across_folder_and_file_lets_a_clean_push_through(repo: Path) -> None:
    (repo / "data" / "private_words.txt").write_text("red/kite\n", encoding="utf-8")
    (repo / "red").mkdir()
    commit(repo, "red/hawk", "a clean line\n")

    assert check(repo) == 0


def test_a_word_in_a_file_name_is_one_finding(repo: Path, capsys) -> None:
    one_word_rule(repo)
    commit(repo, "kite.txt", "a clean line\n")

    assert check(repo) == 1
    out = capsys.readouterr().out
    assert out.count("blob: nome (non mostrato)") == 1
    assert_found(out, "trovate in 1 punti")


def test_by_hand_without_arguments_it_says_how_to_use_it(repo: Path, capsys) -> None:
    commit(repo, "notes.txt", f"{WORD}\n")

    assert private_words.main([], repo, io.BytesIO()) == 1
    assert "private_words.py <riferimento>" in capsys.readouterr().out


def test_the_name_on_the_remote_is_checked_not_the_local_one(repo: Path, capsys) -> None:
    one_word_rule(repo)
    oid = git(repo, "rev-parse", "HEAD")

    assert run_check(repo, f"refs/heads/main {oid} refs/heads/kite {ZEROS}\n") == 1
    assert_found(capsys.readouterr().out, "riga 1 dell'ingresso: nome del riferimento")


def test_every_pushed_name_is_checked(repo: Path, capsys) -> None:
    one_word_rule(repo)
    oid = git(repo, "rev-parse", "HEAD")
    lines = "".join(
        f"refs/heads/{name} {oid} refs/heads/{name} {ZEROS}\n" for name in ("clean", "kite")
    )

    assert run_check(repo, lines) == 1
    assert_found(capsys.readouterr().out, "riga 2 dell'ingresso: nome del riferimento")


def test_the_script_of_the_hook_exits_with_the_code_of_the_check(repo: Path) -> None:
    # Copies in the temporary repository: a broken script must not start the real checks.
    (repo / "tools").mkdir()
    for name in ("pre_push.py", "private_words.py"):
        shutil.copy(PROJECT_ROOT / "tools" / name, repo / "tools")
    (repo / "data" / "private_words.txt").unlink()

    done = subprocess.run(
        [sys.executable, "tools/pre_push.py", "origin", "url"],
        cwd=repo,
        input=b"",
        capture_output=True,
    )

    assert done.returncode == 1

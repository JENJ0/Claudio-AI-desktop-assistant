"""Tests for tools/check_vulnerabilities.py (no network: OSV is faked)."""

import http.client
import json
import sys

import pytest

from claudio.config import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "tools"))

import check_vulnerabilities as cv

EXPORT_TEXT = "filelock==4.2.2 ; sys_platform == 'win32'\n# comment\nanthropic==1.15.0\n-e .\n"


def fake_post_returning(payload: dict):
    def post(url: str, body: bytes) -> bytes:
        return json.dumps(payload).encode()

    return post


def test_pinned_packages_reads_export_lines() -> None:
    assert cv.pinned_packages(EXPORT_TEXT) == [("filelock", "4.2.2"), ("anthropic", "1.15.0")]


def test_vulnerable_maps_osv_results() -> None:
    post = fake_post_returning({"results": [{"vulns": [{"id": "GHSA-x"}]}, {}]})
    packages = [("filelock", "4.2.2"), ("anthropic", "1.15.0")]
    assert cv.vulnerable(packages, post) == {"filelock==4.2.2": ["GHSA-x"]}


def raising_os_error(url: str, body: bytes) -> bytes:
    raise OSError("network down")


def raising_http_exception(url: str, body: bytes) -> bytes:
    raise http.client.IncompleteRead(b"")


@pytest.mark.parametrize(
    ("post", "expected_code"),
    [
        (fake_post_returning({"results": [{}, {}]}), 0),
        (fake_post_returning({"results": [{"vulns": [{"id": "GHSA-x"}]}, {}]}), 1),
        (raising_os_error, 2),
        (raising_http_exception, 2),  # an answer cut short is "could not check", not "vulnerable"
        (fake_post_returning({"error": "nope"}), 2),
        (fake_post_returning({"results": [{}]}), 2),
        (lambda url, body: b"not json", 2),
        (lambda url, body: b"\x80 not utf-8", 2),
    ],
)
def test_main_exit_codes(monkeypatch, capsys, post, expected_code) -> None:
    monkeypatch.setattr(cv, "export_pinned_text", lambda: EXPORT_TEXT)
    monkeypatch.setattr(cv, "post_to_osv", post)
    assert cv.main([]) == expected_code
    if expected_code == 1:
        assert "https://osv.dev/vulnerability/GHSA-x" in capsys.readouterr().out


def test_an_empty_package_list_is_not_a_clean_result(monkeypatch, capsys) -> None:
    """Nothing to check (a broken export) must not read as "no vulnerabilities"."""
    monkeypatch.setattr(cv, "export_pinned_text", lambda: "# nothing pinned\n")
    monkeypatch.setattr(cv, "post_to_osv", fake_post_returning({"results": []}))
    assert cv.main([]) == 2
    assert "no pinned packages" in capsys.readouterr().err


def test_the_export_never_rewrites_the_lock_file() -> None:
    assert "--frozen" in cv.UV_EXPORT_COMMAND


def test_the_export_includes_every_dependency_group() -> None:
    # The echo-lab group (livekit, pywebrtc-audio) is outside the default groups: without
    # --all-groups the pre-push check would never look at it.
    assert "--all-groups" in cv.UV_EXPORT_COMMAND

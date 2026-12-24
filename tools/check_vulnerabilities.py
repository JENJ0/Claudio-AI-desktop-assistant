"""Check the pinned dependencies against the OSV vulnerability database.

Exit codes: 0 = no known vulnerability, 1 = at least one, 2 = OSV (or uv)
could not be reached or answered badly. Only package names and versions
are sent to OSV.
"""

import http.client
import json
import subprocess
import sys
import urllib.request
from collections.abc import Callable

OSV_QUERY_BATCH_URL = "https://api.osv.dev/v1/querybatch"
OSV_VULNERABILITY_URL = "https://osv.dev/vulnerability/"
REQUEST_TIMEOUT_SECONDS = 30
UV_EXPORT_COMMAND = [
    "uv",
    "export",
    "--frozen",  # never rewrite uv.lock from a hook
    "--all-groups",  # also a group outside the default ones, if one is added
    "--no-hashes",
    "--no-header",
    "--no-annotate",
    "--format",
    "requirements-txt",
]

PostFunction = Callable[[str, bytes], bytes]


class OsvError(Exception):
    """OSV did not answer, or answered in an unexpected way."""


def export_pinned_text() -> str:
    """Run `uv export` and return its requirements text."""
    result = subprocess.run(
        UV_EXPORT_COMMAND, capture_output=True, text=True, check=True, timeout=120
    )
    return result.stdout


def post_to_osv(url: str, body: bytes) -> bytes:
    """POST a JSON body to OSV and return the raw response."""
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        return response.read()


def pinned_packages(export_text: str) -> list[tuple[str, str]]:
    """Return (name, version) for each `name==version` line, ignoring the rest."""
    packages: list[tuple[str, str]] = []
    for line in export_text.splitlines():
        requirement = line.split(";", 1)[0].strip()
        if not requirement or requirement.startswith(("#", "-")) or "==" not in requirement:
            continue
        name, version = requirement.split("==", 1)
        packages.append((name.strip(), version.strip()))
    return packages


def vulnerable(packages: list[tuple[str, str]], post: PostFunction) -> dict[str, list[str]]:
    """Map `name==version` to its advisory ids, for packages with known advisories."""
    queries = [
        {"package": {"name": name, "ecosystem": "PyPI"}, "version": version}
        for name, version in packages
    ]
    body = json.dumps({"queries": queries}).encode()
    try:
        answer = json.loads(post(OSV_QUERY_BATCH_URL, body))
    except ValueError as error:  # invalid JSON or bytes that are not UTF-8
        raise OsvError("OSV returned invalid JSON") from error
    results = answer.get("results") if isinstance(answer, dict) else None
    if not isinstance(results, list) or len(results) != len(packages):
        raise OsvError("OSV returned an unexpected number of results")
    found: dict[str, list[str]] = {}
    for (name, version), result in zip(packages, results, strict=True):
        ids = [vuln["id"] for vuln in result.get("vulns", [])]
        if ids:
            found[f"{name}=={version}"] = ids
    return found


def main(argv: list[str] | None = None) -> int:
    """Print vulnerable pinned packages; return the exit code."""
    try:
        packages = pinned_packages(export_pinned_text())
        if not packages:  # a broken export is "could not check", never "no vulnerabilities"
            raise OsvError("no pinned packages found in the uv export")
        found = vulnerable(packages, post_to_osv)
    except (
        OSError,
        http.client.HTTPException,  # an answer cut short: not an OSError
        OsvError,
        subprocess.SubprocessError,
        AttributeError,
        KeyError,
        TypeError,
    ) as error:
        print(f"Vulnerability check failed: {error}", file=sys.stderr)
        return 2
    for package, ids in found.items():
        print(f"{package}: {len(ids)} advisories, first {OSV_VULNERABILITY_URL}{ids[0]}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())

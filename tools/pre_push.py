"""Quick checks run by the Git pre-push hook (.githooks/pre-push).

First the private words (tools/private_words.py): if they are found nothing else starts.
Blocking steps stop the push when they fail. The vulnerability step only warns.
The full test suite is not run here: CI runs it on every push.
"""

import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import private_words

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPLAY_MANIFEST = PROJECT_ROOT / "samples" / "gate" / "manifest.jsonl"


@dataclass(frozen=True)
class Step:
    name: str
    command: list[str]
    blocking: bool
    # The step is skipped (with a warning) when this file does not exist.
    requires: Path | None = None
    # An extra line printed when a blocking step fails (a cause that is not in the code).
    hint: str = ""


# The hook already runs inside `uv run`, so sys.executable is the project's Python.
STEPS: list[Step] = [
    Step("ruff check", [sys.executable, "-m", "ruff", "check", "."], True),
    Step("ruff format", [sys.executable, "-m", "ruff", "format", "--check", "."], True),
    Step("mypy", [sys.executable, "-m", "mypy", "src"], True),
    Step(
        "banco di prova",
        [sys.executable, "scripts/replay_gate.py", "--report"],
        True,
        requires=REPLAY_MANIFEST,
        hint="Se Claudio è acceso, Whisper può non avere VRAM: chiudilo e riprova.",
    ),
    Step("vulnerabilità", [sys.executable, "tools/check_vulnerabilities.py"], False),
]


def run(steps: list[Step], runner: Callable[[list[str]], int]) -> int:
    """Run the steps in order; return 1 if a blocking step fails, else 0."""
    warnings: list[str] = []
    for step in steps:
        if step.requires is not None and not step.requires.exists():
            print(f"{step.name}: saltato, {step.requires.name} non c'è su questo PC")
            continue
        print(f"== {step.name}", flush=True)
        code = runner(step.command)
        if code == 0:
            continue
        if step.blocking:
            print(f"{step.name}: FALLITO (codice {code}), push bloccato")
            if step.hint:
                print(step.hint)
            return 1
        warnings.append(f"{step.name}: avviso (codice {code}), il push prosegue")
    for warning in warnings:
        print(warning)
    print("controlli prima del push: ok")
    return 0


def main() -> int:
    # In CI it is too late, and the words are not there. Git's arguments and input go to it.
    print("== parole private", flush=True)
    if private_words.main(sys.argv[1:], PROJECT_ROOT, sys.stdin.buffer) != 0:
        return 1
    return run(STEPS, lambda command: subprocess.call(command, cwd=PROJECT_ROOT))


if __name__ == "__main__":
    sys.exit(main())

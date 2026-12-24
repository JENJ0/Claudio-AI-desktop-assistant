"""Tools that measure how much of the PC's audio comes back into the microphone."""

import sys
from pathlib import Path

# The one place that makes `import stt_bench` work: it lives in scripts/, not in a package.
_SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.append(_SCRIPTS)

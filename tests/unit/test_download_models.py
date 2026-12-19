"""Tests for scripts/download_models.py (nothing is downloaded)."""

import re
import sys

from claudio.config import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import download_models


def test_piper_voices_come_from_a_fixed_revision() -> None:
    """A voice taken from main changes under us: paola, retrained upstream on 13/11/2026, made
    the CI's round trip miss two commands of five."""
    url = download_models.piper_url("it_IT-paola-medium", ".onnx")

    assert re.search(r"/resolve/[0-9a-f]{40}/it/it_IT/paola/medium/it_IT-paola-medium\.onnx$", url)

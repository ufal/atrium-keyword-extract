"""
tests/test_cli_orchestration.py — every CLI entry point at least parses its arguments.

Lived in ``api_util/`` until 2026-09, outside ``pytest.ini``'s ``testpaths``, so none of
these ever ran.
"""

import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent


def test_keywords_cli_help():
    """Ensure the keyword extraction script compiles and parses arguments."""
    res = subprocess.run(
        [sys.executable, str(ROOT_DIR / "keywords.py"), "--help"], capture_output=True, text=True
    )
    assert res.returncode == 0
    assert "usage" in res.stdout.lower() or "help" in res.stdout.lower()
